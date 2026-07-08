#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model_utils import load_tokenizer_and_model
from online_metric_utils import (
    AllBlockTrajectoryScorer,
    TrajectoryReference,
    block_token_ids,
    get_dtype,
    sample_prefix,
    select_start_token,
    trajectory_pool_center_potential,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online decoding with delta-trajectory pool-center guidance.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--reference-file", required=True, help="Reference trajectory JSON.")
    parser.add_argument("--out-file", required=True, help="Output JSONL path.")
    parser.add_argument("--num-sequences", type=int, default=128, help="Number of exact-length sequences to keep.")
    parser.add_argument("--target-length", type=int, default=512, help="Exact number of tokens per sequence.")
    parser.add_argument("--chunk-size", type=int, default=128, help="Chunk size for online reranking.")
    parser.add_argument("--num-beams", type=int, default=2, help="Beam width.")
    parser.add_argument("--prefix-min", type=int, default=4, help="Minimum sampled prefix length.")
    parser.add_argument("--prefix-max", type=int, default=8, help="Maximum sampled prefix length.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling for the random prefix stage.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling for the random prefix stage.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--max-attempts", type=int, default=4096, help="Maximum generation attempts.")
    parser.add_argument("--guidance-scale", type=float, default=1.0, help="Scale applied to delta potential bonus.")
    parser.add_argument(
        "--loss-mode",
        default="prefix",
        choices=["prefix", "chunk"],
        help="Use full-prefix loss or last-chunk loss when computing online trajectory metrics.",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Penalty applied to previously used tokens.")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6, help="Block repeated ngrams of this size.")
    parser.add_argument("--seed", type=int, default=20260330, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used when the installed version lacks model support.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


@dataclass
class BeamState:
    token_ids: list[int]
    score: float
    past_key_values: Any
    next_logits: torch.Tensor
    last_potential: float


@torch.inference_mode()
def prepare_beam_prefix(model, prefix_ids: list[int]) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([prefix_ids], device=device)
    outputs = model(input_ids=input_ids, use_cache=True)
    return BeamState(
        token_ids=prefix_ids[:],
        score=0.0,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        last_potential=0.0,
    )


@torch.inference_mode()
def advance_beam(model, beam: BeamState, token_id: int) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([[token_id]], device=device)
    outputs = model(input_ids=input_ids, past_key_values=beam.past_key_values, use_cache=True)
    return BeamState(
        token_ids=beam.token_ids + [token_id],
        score=beam.score,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        last_potential=beam.last_potential,
    )


def banned_ngram_tokens(token_ids: list[int], ngram_size: int) -> set[int]:
    if ngram_size <= 0 or len(token_ids) + 1 < ngram_size:
        return set()
    prefix = tuple(token_ids[-(ngram_size - 1) :]) if ngram_size > 1 else tuple()
    seen: dict[tuple[int, ...], set[int]] = {}
    for start in range(len(token_ids) - ngram_size + 1):
        ngram = token_ids[start : start + ngram_size]
        key = tuple(ngram[:-1]) if ngram_size > 1 else tuple()
        seen.setdefault(key, set()).add(int(ngram[-1]))
    return seen.get(prefix, set())


def rerank_beams_with_delta_guidance(
    beams: list[BeamState],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    guidance_scale: float,
) -> tuple[list[BeamState], list[dict[str, float]]]:
    rescored: list[BeamState] = []
    payloads: list[dict[str, float]] = []
    for beam in beams:
        prefix_length = len(beam.token_ids)
        ref_stats = reference.stats_for_prefix(prefix_length)
        metrics = scorer.compute_prefix_metrics(beam.token_ids)
        current_potential, payload = trajectory_pool_center_potential(metrics, ref_stats)
        delta_potential = current_potential - beam.last_potential
        chunk_bonus = guidance_scale * delta_potential
        payload["delta_potential"] = float(delta_potential)
        payload["chunk_guidance_bonus"] = float(chunk_bonus)
        payload["chunk_end"] = float(prefix_length)
        payloads.append(payload)
        rescored.append(
            BeamState(
                token_ids=beam.token_ids,
                score=beam.score + chunk_bonus,
                past_key_values=beam.past_key_values,
                next_logits=beam.next_logits,
                last_potential=current_potential,
            )
        )
    rescored.sort(key=lambda row: row.score, reverse=True)
    return rescored, payloads


def manual_chunk_beam_search(
    model,
    prefix_ids: list[int],
    target_length: int,
    num_beams: int,
    chunk_size: int,
    blocked_token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    guidance_scale: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> tuple[BeamState, list[dict[str, float]]]:
    beams = [prepare_beam_prefix(model, prefix_ids)]
    best_payloads: list[dict[str, float]] = []
    while len(beams[0].token_ids) < target_length:
        candidates: list[tuple[BeamState, int, float]] = []
        for beam in beams:
            logits = beam.next_logits.clone()
            if blocked_token_ids:
                logits[blocked_token_ids] = float("-inf")
            if repetition_penalty > 1.0 and beam.token_ids:
                seen_token_ids = sorted(set(beam.token_ids))
                logits[seen_token_ids] = logits[seen_token_ids] / repetition_penalty
            banned_tokens = banned_ngram_tokens(beam.token_ids, no_repeat_ngram_size)
            if banned_tokens:
                logits[list(banned_tokens)] = float("-inf")
            log_probs = F.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, k=num_beams)
            for log_prob, token_id in zip(top_log_probs.tolist(), top_indices.tolist()):
                candidates.append((beam, int(token_id), float(beam.score + log_prob)))
        candidates.sort(key=lambda row: row[2], reverse=True)
        selected = candidates[:num_beams]
        new_beams: list[BeamState] = []
        for parent_beam, token_id, score in selected:
            child = advance_beam(model, parent_beam, token_id)
            child.score = score
            new_beams.append(child)

        if len(new_beams[0].token_ids) % chunk_size == 0:
            new_beams, current_payloads = rerank_beams_with_delta_guidance(
                beams=new_beams,
                scorer=scorer,
                reference=reference,
                guidance_scale=guidance_scale,
            )
            best_payloads = current_payloads
        else:
            new_beams.sort(key=lambda row: row.score, reverse=True)
        beams = new_beams[:num_beams]
    best_beam = beams[0]
    final_payloads = [payload for payload in best_payloads if int(payload["chunk_end"]) == len(best_beam.token_ids)]
    return best_beam, final_payloads


@torch.inference_mode()
def compute_sequence_logprob(model, token_ids: list[int]) -> float:
    device = next(model.parameters()).device
    input_ids = torch.tensor([token_ids], device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1)
    target_ids = input_ids[:, 1:]
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)[0]
    if token_log_probs.numel() == 0:
        return 0.0
    return float(token_log_probs.mean().item())


def summarize_chunk_records(chunk_records: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "cosine_to_center",
        "shape_match",
        "strength_match",
        "core_match",
        "current_potential",
        "delta_potential",
        "chunk_guidance_bonus",
        "log_strength",
        "decay_rate",
        "effective_blocks_ratio",
        "entropy_ratio",
    ]
    return {
        f"mean_{key}": float(np.mean([row[key] for row in chunk_records])) if chunk_records else 0.0
        for key in keys
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    reference = TrajectoryReference.from_path(args.reference_file)
    if reference.chunk_size != args.chunk_size:
        raise RuntimeError(
            f"chunk_size mismatch: reference={reference.chunk_size}, requested={args.chunk_size}"
        )
    if reference.loss_mode != args.loss_mode:
        raise RuntimeError(
            f"loss_mode mismatch: reference={reference.loss_mode}, requested={args.loss_mode}"
        )

    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    start_token_id = select_start_token(tokenizer)
    blocked_token_ids = block_token_ids(tokenizer)
    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=args.chunk_size, loss_mode=args.loss_mode)

    try:
        accepted: list[dict[str, Any]] = []
        seen_sequences: set[tuple[int, ...]] = set()
        attempts = 0
        total_start = time.time()

        while len(accepted) < args.num_sequences and attempts < args.max_attempts:
            attempts += 1
            prefix_len = random.randint(args.prefix_min, args.prefix_max)
            prefix_ids = sample_prefix(
                model=model,
                start_token_id=start_token_id,
                prefix_len=prefix_len,
                top_k=args.top_k,
                top_p=args.top_p,
                temperature=args.temperature,
                blocked_token_ids=blocked_token_ids,
            )
            best_beam, _ = manual_chunk_beam_search(
                model=model,
                prefix_ids=prefix_ids,
                target_length=args.target_length,
                num_beams=args.num_beams,
                chunk_size=args.chunk_size,
                blocked_token_ids=blocked_token_ids,
                scorer=scorer,
                reference=reference,
                guidance_scale=args.guidance_scale,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
            token_ids = best_beam.token_ids
            if len(token_ids) != args.target_length:
                continue
            key = tuple(token_ids)
            if key in seen_sequences:
                continue

            text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            retokenized = tokenizer(text, add_special_tokens=False).input_ids
            if len(retokenized) != args.target_length:
                continue
            if tuple(retokenized) in seen_sequences:
                continue

            sequence_logprob_mean = compute_sequence_logprob(model, retokenized)
            chunk_records: list[dict[str, float]] = []
            previous_potential = 0.0
            for chunk_end in range(args.chunk_size, len(retokenized) + 1, args.chunk_size):
                metrics = scorer.compute_prefix_metrics(retokenized[:chunk_end])
                current_potential, chunk_payload = trajectory_pool_center_potential(
                    metrics=metrics,
                    ref_stats=reference.stats_for_prefix(chunk_end),
                )
                delta_potential = current_potential - previous_potential
                previous_potential = current_potential
                chunk_payload["chunk_end"] = float(chunk_end)
                chunk_payload["delta_potential"] = float(delta_potential)
                chunk_payload["chunk_guidance_bonus"] = float(args.guidance_scale * delta_potential)
                chunk_records.append(chunk_payload)

            seen_sequences.add(tuple(retokenized))
            accepted.append(
                {
                    "index": len(accepted),
                    "strategy": "delta_traj_pool_center",
                    "text": text,
                    "token_ids": retokenized,
                    "num_tokens": len(retokenized),
                    "prefix_length": prefix_len,
                    "num_beams": args.num_beams,
                    "sequence_logprob_mean": sequence_logprob_mean,
                    "chunk_records": chunk_records,
                    "chunk_summary": summarize_chunk_records(chunk_records),
                    "attempt": attempts,
                }
            )
            if len(accepted) % 8 == 0:
                elapsed = time.time() - total_start
                print(
                    f"accepted {len(accepted)}/{args.num_sequences} sequences after {attempts} attempts in {elapsed:.1f}s",
                    flush=True,
                )

        if len(accepted) < args.num_sequences:
            raise RuntimeError(f"Only generated {len(accepted)} valid sequences after {attempts} attempts.")

        with out_file.open("w", encoding="utf-8") as handle:
            for row in accepted:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        mean_logprob = float(np.mean([row["sequence_logprob_mean"] for row in accepted]))
        mean_chunk_bonus = float(
            np.mean([row["chunk_summary"]["mean_chunk_guidance_bonus"] for row in accepted])
        )
        meta = {
            "model": args.model,
            "reference_file": args.reference_file,
            "strategy": "delta_traj_pool_center",
            "num_sequences": len(accepted),
            "target_length": args.target_length,
            "chunk_size": args.chunk_size,
            "num_beams": args.num_beams,
            "seed": args.seed,
            "attempts": attempts,
            "mean_sequence_logprob": mean_logprob,
            "mean_chunk_guidance_bonus": mean_chunk_bonus,
            "elapsed_seconds": float(time.time() - total_start),
            "guidance": {
                "scale": args.guidance_scale,
                "loss_mode": args.loss_mode,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
            },
        }
        out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        scorer.close()


if __name__ == "__main__":
    main()