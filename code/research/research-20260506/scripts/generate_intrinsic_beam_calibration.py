#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from intrinsic_anchor_utils import (
    build_intrinsic_anchor,
    compose_intrinsic_anchor_score,
    compute_block_profile_from_ids,
    ensure_dir,
    get_dtype,
    load_model_and_tokenizer,
    normalize_vector,
    resolve_linear_handles,
    score_block_profile,
    write_json,
    write_jsonl,
)


DEFAULT_MODEL = "/data01/home/chenzx/model/Qwen3-8B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a data-free calibration set with intrinsic-anchor-guided online beam search."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Floating-point base model path.")
    parser.add_argument("--out-file", required=True, help="Output packed JSONL path used by quantization.")
    parser.add_argument("--beam-width", type=int, default=128, help="Active beams kept after each round.")
    parser.add_argument("--final-select", type=int, default=128, help="Final selected sample count.")
    parser.add_argument("--branch-topk", type=int, default=2, help="Top-k next-token branches expanded per beam each round.")
    parser.add_argument("--target-length", type=int, default=512, help="Target non-special token count per sample.")
    parser.add_argument("--chunk-size", type=int, default=64, help="Chunk size used for online beam-search reranking.")
    parser.add_argument("--gen-batch-size", type=int, default=16, help="Batch size for greedy chunk completion.")
    parser.add_argument("--group-size", type=int, default=128, help="Quantization group size used in intrinsic anchor construction.")
    parser.add_argument("--bits", type=int, default=4, help="Quantization bit-width used in intrinsic anchor construction.")
    parser.add_argument("--topk-overlap", type=int, default=512, help="Top-k channels used in the intrinsic overlap term.")
    parser.add_argument("--length-floor-ratio", type=float, default=0.625, help="Length floor used by the under-length gate.")
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6)
    parser.add_argument("--min-mean-logprob", type=float, default=-4.5, help="Discard beams below this average token log-probability.")
    parser.add_argument("--novelty-weight", type=float, default=0.12, help="Small diversity weight used only in final greedy selection.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def block_special_tokens(logits: torch.Tensor, tokenizer: Any, allow_bos: bool = False) -> torch.Tensor:
    blocked_ids = []
    for token_id in tokenizer.all_special_ids:
        if token_id is None:
            continue
        if allow_bos and token_id == tokenizer.bos_token_id:
            continue
        blocked_ids.append(int(token_id))
    if blocked_ids:
        logits[:, blocked_ids] = float("-inf")
    return logits


def select_start_token(tokenizer: Any) -> int:
    for token_id in (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id):
        if token_id is not None:
            return int(token_id)
    return 0


@torch.no_grad()
def compute_topk_initial_tokens(model, tokenizer, k: int, device: torch.device) -> list[int]:
    bos = select_start_token(tokenizer)
    input_ids = torch.tensor([[bos]], dtype=torch.long, device=device)
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer, allow_bos=False)
    topk = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1)
    return [int(token_id) for token_id in topk.indices[0].tolist()]


@torch.no_grad()
def expand_beams_with_topk(
    model,
    tokenizer,
    beams: list[dict[str, Any]],
    branch_topk: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    expanded: list[dict[str, Any]] = []
    for batch_start in range(0, len(beams), batch_size):
        batch = beams[batch_start : batch_start + batch_size]
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        outputs = model(input_ids=input_ids, use_cache=False)
        logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer, allow_bos=False)
        log_probs = F.log_softmax(logits, dim=-1)
        topk = torch.topk(log_probs, k=min(branch_topk, logits.shape[-1]), dim=-1)
        for row_index, beam in enumerate(batch):
            for branch_rank in range(topk.indices.shape[1]):
                token_id = int(topk.indices[row_index, branch_rank].item())
                next_logprob = float(topk.values[row_index, branch_rank].item())
                next_tensor = torch.tensor([[token_id]], dtype=torch.long)
                branched_ids = torch.cat([beam["input_ids"], next_tensor], dim=1)
                expanded.append(
                    {
                        "input_ids": branched_ids,
                        "seed_rank": beam["seed_rank"],
                        "branch_rank": branch_rank,
                        "cumulative_logprob": float(beam["cumulative_logprob"] + next_logprob),
                    }
                )
    return expanded


@torch.no_grad()
def greedy_complete_chunks(
    model,
    tokenizer,
    beams: list[dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> list[dict[str, Any]]:
    if max_new_tokens <= 0:
        return beams

    device = next(model.parameters()).device
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    bad_words_ids = [[int(token_id)] for token_id in tokenizer.all_special_ids if token_id is not None]
    completed: list[dict[str, Any]] = []
    for batch_start in range(0, len(beams), batch_size):
        batch = beams[batch_start : batch_start + batch_size]
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=pad_token_id,
            eos_token_id=None,
            bad_words_ids=bad_words_ids or None,
        )
        for row_index, beam in enumerate(batch):
            completed.append(
                {
                    **beam,
                    "input_ids": generated[row_index : row_index + 1].cpu(),
                }
            )
    return completed


def build_signature_vector(score_payload: dict[str, Any]) -> np.ndarray:
    signature = np.asarray(
        score_payload["intrinsic_block_cosines"] + score_payload["intrinsic_block_topk_overlap"],
        dtype=np.float64,
    )
    return normalize_vector(signature)


def score_candidate_beam(
    model,
    block_handles,
    hidden_size: int,
    anchor,
    beam: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    device = next(model.parameters()).device
    input_ids = beam["input_ids"].to(device)
    profile = compute_block_profile_from_ids(
        model=model,
        block_handles=block_handles,
        hidden_size=hidden_size,
        input_ids=input_ids,
        attention_mask=None,
    )
    if profile is None:
        return None
    score_payload = score_block_profile(profile, anchor)
    composite = compose_intrinsic_anchor_score(
        score_payload,
        max_length=args.target_length,
        length_floor_ratio=args.length_floor_ratio,
    )
    if float(score_payload["mean_logprob"]) < args.min_mean_logprob:
        return None
    return {
        **beam,
        **score_payload,
        **composite,
        "search_score": float(composite["intrinsic_anchor_score"]),
        "signature_vector": build_signature_vector(score_payload).tolist(),
    }


def autoround_filter_passes(tokenizer: Any, text: str, seqlen: int) -> bool:
    input_ids = tokenizer(text, truncation=True, max_length=seqlen).input_ids
    if len(input_ids) < seqlen:
        return False
    if len(input_ids) > 1 and input_ids.count(input_ids[-1]) > seqlen // 2:
        return False
    return True


def deduplicate_ranked_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_texts: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        text = candidate["text"]
        if text in seen_texts:
            continue
        seen_texts.add(text)
        deduped.append(candidate)
    return deduped


def greedy_final_select(candidates: list[dict[str, Any]], select_size: int, novelty_weight: float) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    remaining = candidates[:]
    while remaining and len(selected) < select_size:
        best_index = None
        best_value = None
        for index, candidate in enumerate(remaining):
            base_score = float(candidate["search_score"])
            if not selected:
                total_value = base_score
            else:
                signature = np.asarray(candidate["signature_vector"], dtype=np.float64)
                max_similarity = max(
                    float(np.dot(signature, np.asarray(item["signature_vector"], dtype=np.float64)))
                    for item in selected
                )
                novelty = max(0.0, 1.0 - max_similarity)
                total_value = base_score * ((1.0 - novelty_weight) + novelty_weight * novelty)
            if best_value is None or total_value > best_value:
                best_index = index
                best_value = total_value
        if best_index is None:
            break
        selected.append(remaining.pop(best_index))
    return selected


def main() -> None:
    args = parse_args()
    if args.final_select > args.beam_width:
        raise ValueError("final-select must be <= beam-width for this online beam-search implementation.")

    out_path = Path(args.out_file)
    ensure_dir(out_path.parent)

    tokenizer, model, blocks = load_model_and_tokenizer(
        model_path=args.model,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    block_handles, hidden_size = resolve_linear_handles(blocks)
    anchor = build_intrinsic_anchor(
        block_handles,
        hidden_size=hidden_size,
        group_size=args.group_size,
        bits=args.bits,
        topk=args.topk_overlap,
    )

    device = next(model.parameters()).device
    initial_tokens = compute_topk_initial_tokens(model, tokenizer, args.beam_width, device)
    bos = select_start_token(tokenizer)
    beams: list[dict[str, Any]] = [
        {
            "input_ids": torch.tensor([[bos, token_id]], dtype=torch.long),
            "seed_rank": seed_rank,
            "branch_rank": -1,
            "cumulative_logprob": 0.0,
        }
        for seed_rank, token_id in enumerate(initial_tokens)
    ]

    num_rounds = math.ceil((args.target_length - 1) / args.chunk_size)
    print(
        f"Model={args.model} beams={args.beam_width} final={args.final_select} "
        f"branch_topk={args.branch_topk} rounds={num_rounds} chunk={args.chunk_size}",
        flush=True,
    )
    start_time = time.time()

    for round_index in range(num_rounds):
        current_len = beams[0]["input_ids"].shape[1] - 1
        remaining_tokens = args.target_length - current_len
        if remaining_tokens <= 0:
            break
        chunk_tokens = min(args.chunk_size, remaining_tokens)
        branch_first = 1 if chunk_tokens == 1 else args.branch_topk

        print(
            f"round {round_index + 1}/{num_rounds}: active={len(beams)} current_len={current_len} chunk={chunk_tokens}",
            flush=True,
        )

        expanded = expand_beams_with_topk(
            model=model,
            tokenizer=tokenizer,
            beams=beams,
            branch_topk=branch_first,
            batch_size=args.gen_batch_size,
        )
        completed = greedy_complete_chunks(
            model=model,
            tokenizer=tokenizer,
            beams=expanded,
            max_new_tokens=max(chunk_tokens - 1, 0),
            batch_size=args.gen_batch_size,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )

        scored: list[dict[str, Any]] = []
        for candidate_index, candidate in enumerate(completed, start=1):
            scored_candidate = score_candidate_beam(
                model=model,
                block_handles=block_handles,
                hidden_size=hidden_size,
                anchor=anchor,
                beam=candidate,
                args=args,
            )
            if scored_candidate is not None:
                scored.append(scored_candidate)
            if candidate_index == 1 or candidate_index % 32 == 0 or candidate_index == len(completed):
                print(f"  scored {candidate_index}/{len(completed)} candidates", flush=True)

        if not scored:
            raise RuntimeError("All candidate beams were filtered out during scoring.")

        scored.sort(
            key=lambda row: (
                row["search_score"],
                row["intrinsic_weighted_topk_overlap"],
                row["intrinsic_block_strength_cosine"],
                row["mean_logprob"],
            ),
            reverse=True,
        )
        beams = [
            {
                "input_ids": row["input_ids"].cpu(),
                "seed_rank": row["seed_rank"],
                "branch_rank": row["branch_rank"],
                "cumulative_logprob": row["cumulative_logprob"],
            }
            for row in scored[: args.beam_width]
        ]
        print(
            f"  kept {len(beams)} beams | best={scored[0]['search_score']:.6f} median={scored[len(beams)//2]['search_score']:.6f}",
            flush=True,
        )
        torch.cuda.empty_cache()

    final_records: list[dict[str, Any]] = []
    for beam in beams:
        scored_candidate = score_candidate_beam(
            model=model,
            block_handles=block_handles,
            hidden_size=hidden_size,
            anchor=anchor,
            beam=beam,
            args=args,
        )
        if scored_candidate is None:
            continue
        token_ids = scored_candidate["input_ids"][0].tolist()
        text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        if not text:
            continue
        if not autoround_filter_passes(tokenizer, text, args.target_length):
            continue
        final_records.append(
            {
                **{key: value for key, value in scored_candidate.items() if key != "input_ids"},
                "text": text,
                "token_ids": token_ids,
            }
        )

    final_records = deduplicate_ranked_candidates(
        sorted(
            final_records,
            key=lambda row: (
                row["search_score"],
                row["intrinsic_weighted_topk_overlap"],
                row["intrinsic_block_strength_cosine"],
                row["mean_logprob"],
            ),
            reverse=True,
        )
    )
    selected = greedy_final_select(final_records, args.final_select, args.novelty_weight)
    if len(selected) < args.final_select:
        raise RuntimeError(f"Only {len(selected)} valid unique candidates remained, expected {args.final_select}.")

    packed_rows = [{"text": row["text"]} for row in selected]
    write_jsonl(out_path, packed_rows)
    write_jsonl(Path(str(out_path) + ".scored.jsonl"), final_records)

    summary = {
        "method": "intrinsic_anchor_beam",
        "model": args.model,
        "beam_width": args.beam_width,
        "final_select": args.final_select,
        "branch_topk": args.branch_topk,
        "target_length": args.target_length,
        "chunk_size": args.chunk_size,
        "group_size": args.group_size,
        "bits": args.bits,
        "topk_overlap": args.topk_overlap,
        "length_floor_ratio": args.length_floor_ratio,
        "min_mean_logprob": args.min_mean_logprob,
        "novelty_weight": args.novelty_weight,
        "num_rounds": num_rounds,
        "num_valid_final_records": len(final_records),
        "elapsed_seconds": float(time.time() - start_time),
        "selected_summary": {
            "mean_anchor_score": float(np.mean([row["intrinsic_anchor_score"] for row in selected])),
            "mean_topk_overlap": float(np.mean([row["intrinsic_weighted_topk_overlap"] for row in selected])),
            "mean_block_strength_cosine": float(np.mean([row["intrinsic_block_strength_cosine"] for row in selected])),
            "mean_logprob": float(np.mean([row["mean_logprob"] for row in selected])),
            "mean_length_utilization": float(np.mean([row["length_utilization"] for row in selected])),
        },
        "intrinsic_anchor": anchor.to_json(),
        "selected_rows": [
            {
                "index": index,
                "search_score": row["search_score"],
                "intrinsic_anchor_score": row["intrinsic_anchor_score"],
                "intrinsic_weighted_topk_overlap": row["intrinsic_weighted_topk_overlap"],
                "intrinsic_block_strength_cosine": row["intrinsic_block_strength_cosine"],
                "mean_logprob": row["mean_logprob"],
                "text_preview": row["text"][:180],
            }
            for index, row in enumerate(selected)
        ],
    }
    write_json(Path(str(out_path) + ".meta.json"), summary)
    print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
