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
from transformers import AutoModelForCausalLM, AutoTokenizer

from intrinsic_metric_utils import (
    AllBlockTrajectoryScorer,
    TrajectoryReference,
    block_token_ids,
    compute_prediction_profile,
    get_dtype,
    intrinsic_trajectory_potential,
    load_jsonl_rows,
    prefix_state_from_token_ids,
    sample_prefix_with_stats,
    select_start_token,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online decoding with teacher-free intrinsic equilibrium guidance.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--reference-file", required=True, help="Self-bootstrap reference trajectory JSON.")
    parser.add_argument("--out-file", required=True, help="Output JSONL path.")
    parser.add_argument("--num-sequences", type=int, default=128, help="Number of exact-length sequences to keep.")
    parser.add_argument("--target-length", type=int, default=512, help="Exact number of tokens per sequence.")
    parser.add_argument("--chunk-size", type=int, default=128, help="Chunk size for online reranking.")
    parser.add_argument("--num-beams", type=int, default=2, help="Beam width.")
    parser.add_argument(
        "--beam-branch-factor",
        type=int,
        default=4,
        help="How many stochastic token branches to sample from each beam at every decoding step.",
    )
    parser.add_argument("--prefix-min", type=int, default=32, help="Minimum sampled prefix length.")
    parser.add_argument("--prefix-max", type=int, default=96, help="Maximum sampled prefix length.")
    parser.add_argument(
        "--prefix-source",
        default="warmup",
        choices=["random", "warmup"],
        help="Whether to seed decoding from short random prefixes or from a self-bootstrap warmup prefix reservoir.",
    )
    parser.add_argument(
        "--warmup-dataset",
        default=None,
        help="Optional self-bootstrap JSONL used as the prefix reservoir when --prefix-source=warmup.",
    )
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling for the random prefix stage.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling for the random prefix stage.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--max-attempts", type=int, default=4096, help="Maximum generation attempts.")
    parser.add_argument("--guidance-scale", type=float, default=1.2, help="Scale applied to delta potential bonus.")
    parser.add_argument(
        "--token-typicality-scale",
        type=float,
        default=0.35,
        help="Penalty scale for token-level surprisal/entropy mismatch during online search.",
    )
    parser.add_argument(
        "--loss-mode",
        default="prefix",
        choices=["prefix", "chunk"],
        help="Use full-prefix loss or last-chunk loss when computing online trajectory metrics.",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Penalty applied to previously used tokens.")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6, help="Block repeated ngrams of this size.")
    parser.add_argument("--seed", type=int, default=20260331, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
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
    cumulative_raw_logprob: float
    cumulative_entropy: float
    cumulative_typicality_gap: float
    num_scored_tokens: int


@torch.inference_mode()
def prepare_beam_prefix(model, prefix_state: dict[str, Any]) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([prefix_state["token_ids"]], device=device)
    outputs = model(input_ids=input_ids, use_cache=True)
    return BeamState(
        token_ids=list(prefix_state["token_ids"]),
        score=0.0,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        last_potential=0.0,
        cumulative_raw_logprob=float(prefix_state["cumulative_raw_logprob"]),
        cumulative_entropy=float(prefix_state["cumulative_entropy"]),
        cumulative_typicality_gap=float(prefix_state["cumulative_typicality_gap"]),
        num_scored_tokens=int(prefix_state["num_scored_tokens"]),
    )


@torch.inference_mode()
def advance_beam(
    model,
    beam: BeamState,
    token_id: int,
    raw_token_logprob: float,
    raw_entropy: float,
) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([[token_id]], device=device)
    outputs = model(input_ids=input_ids, past_key_values=beam.past_key_values, use_cache=True)
    return BeamState(
        token_ids=beam.token_ids + [token_id],
        score=beam.score,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        last_potential=beam.last_potential,
        cumulative_raw_logprob=float(beam.cumulative_raw_logprob + raw_token_logprob),
        cumulative_entropy=float(beam.cumulative_entropy + raw_entropy),
        cumulative_typicality_gap=float(beam.cumulative_typicality_gap + abs(-raw_token_logprob - raw_entropy)),
        num_scored_tokens=int(beam.num_scored_tokens + 1),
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


def rerank_beams_with_intrinsic_guidance(
    beams: list[BeamState],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    guidance_scale: float,
) -> list[BeamState]:
    rescored: list[BeamState] = []
    for beam in beams:
        prefix_length = len(beam.token_ids)
        ref_stats = reference.stats_for_prefix(prefix_length)
        metrics = scorer.compute_prefix_metrics(beam.token_ids)
        mean_typicality_gap = beam.cumulative_typicality_gap / max(beam.num_scored_tokens, 1)
        current_potential, _ = intrinsic_trajectory_potential(
            metrics=metrics,
            ref_stats=ref_stats,
            typicality_gap=mean_typicality_gap,
            prefix_logprob_mean=beam.cumulative_raw_logprob / max(beam.num_scored_tokens, 1),
            prefix_entropy_mean=beam.cumulative_entropy / max(beam.num_scored_tokens, 1),
        )
        delta_potential = current_potential - beam.last_potential
        chunk_bonus = guidance_scale * delta_potential
        rescored.append(
            BeamState(
                token_ids=beam.token_ids,
                score=beam.score + chunk_bonus,
                past_key_values=beam.past_key_values,
                next_logits=beam.next_logits,
                last_potential=current_potential,
                cumulative_raw_logprob=beam.cumulative_raw_logprob,
                cumulative_entropy=beam.cumulative_entropy,
                cumulative_typicality_gap=beam.cumulative_typicality_gap,
                num_scored_tokens=beam.num_scored_tokens,
            )
        )
    rescored.sort(key=lambda row: row.score, reverse=True)
    return rescored


def manual_chunk_beam_search(
    model,
    prefix_state: dict[str, Any],
    target_length: int,
    num_beams: int,
    beam_branch_factor: int,
    chunk_size: int,
    blocked_token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    guidance_scale: float,
    token_typicality_scale: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> BeamState:
    beams = [prepare_beam_prefix(model, prefix_state)]
    while len(beams[0].token_ids) < target_length:
        candidates: list[tuple[BeamState, int, float, float, float]] = []
        for beam in beams:
            raw_logits = beam.next_logits.clone()
            raw_log_probs = F.log_softmax(raw_logits, dim=-1)
            raw_probs = torch.softmax(raw_logits, dim=-1)
            raw_entropy = float((-(raw_probs * raw_log_probs).sum()).item())

            adjusted_logits = raw_logits.clone()
            if blocked_token_ids:
                adjusted_logits[blocked_token_ids] = float("-inf")
            if repetition_penalty > 1.0 and beam.token_ids:
                seen_token_ids = sorted(set(beam.token_ids))
                adjusted_logits[seen_token_ids] = adjusted_logits[seen_token_ids] / repetition_penalty
            banned_tokens = banned_ngram_tokens(beam.token_ids, no_repeat_ngram_size)
            if banned_tokens:
                adjusted_logits[list(banned_tokens)] = float("-inf")

            adjusted_probs = torch.softmax(adjusted_logits, dim=-1)
            finite_token_count = int(torch.isfinite(adjusted_logits).sum().item())
            current_branch_factor = max(1, min(beam_branch_factor, finite_token_count))
            sampled_indices = torch.multinomial(adjusted_probs, num_samples=current_branch_factor, replacement=False)
            for token_id in sampled_indices.tolist():
                token_typicality_gap = abs(-float(raw_log_probs[int(token_id)].item()) - raw_entropy)
                token_score = float(raw_log_probs[int(token_id)].item()) - token_typicality_scale * token_typicality_gap
                candidates.append(
                    (
                        beam,
                        int(token_id),
                        float(beam.score + token_score),
                        float(raw_log_probs[int(token_id)].item()),
                        raw_entropy,
                    )
                )

        candidates.sort(key=lambda row: row[2], reverse=True)
        selected = candidates[:num_beams]
        new_beams: list[BeamState] = []
        for parent_beam, token_id, score, raw_token_logprob, raw_entropy in selected:
            child = advance_beam(
                model=model,
                beam=parent_beam,
                token_id=token_id,
                raw_token_logprob=raw_token_logprob,
                raw_entropy=raw_entropy,
            )
            child.score = score
            new_beams.append(child)

        if len(new_beams[0].token_ids) % chunk_size == 0:
            new_beams = rerank_beams_with_intrinsic_guidance(
                beams=new_beams,
                scorer=scorer,
                reference=reference,
                guidance_scale=guidance_scale,
            )
        else:
            new_beams.sort(key=lambda row: row.score, reverse=True)
        beams = new_beams[:num_beams]

    return beams[0]


def summarize_chunk_records(chunk_records: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "shape_match",
        "strength_match",
        "decay_match",
        "coverage_match",
        "entropy_match",
        "typicality_match",
        "logprob_match",
        "predictive_entropy_match",
        "intrinsic_core",
        "current_potential",
        "delta_potential",
        "log_strength",
        "decay_rate",
        "effective_blocks_ratio",
        "entropy_ratio",
        "typicality_gap",
        "prefix_logprob_mean",
        "prefix_entropy_mean",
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

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=get_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    start_token_id = select_start_token(tokenizer)
    blocked_token_ids = block_token_ids(tokenizer)
    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=args.chunk_size, loss_mode=args.loss_mode)
    warmup_rows = load_jsonl_rows(args.warmup_dataset) if args.warmup_dataset else []
    if args.prefix_source == "warmup" and not warmup_rows:
        raise RuntimeError("--prefix-source=warmup requires --warmup-dataset")

    try:
        accepted: list[dict[str, Any]] = []
        seen_sequences: set[tuple[int, ...]] = set()
        attempts = 0
        total_start = time.time()

        while len(accepted) < args.num_sequences and attempts < args.max_attempts:
            attempts += 1
            if args.prefix_source == "warmup":
                warmup_row = random.choice(warmup_rows)
                warmup_token_ids = [int(token_id) for token_id in warmup_row.get("token_ids", [])]
                if not warmup_token_ids:
                    continue
                prefix_upper = min(args.prefix_max, len(warmup_token_ids), args.target_length - 1)
                prefix_lower = min(args.prefix_min, prefix_upper)
                if prefix_upper < 2:
                    continue
                prefix_len = random.randint(prefix_lower, prefix_upper)
                prefix_state = prefix_state_from_token_ids(model, warmup_token_ids[:prefix_len])
            else:
                prefix_len = random.randint(args.prefix_min, args.prefix_max)
                prefix_state = sample_prefix_with_stats(
                    model=model,
                    start_token_id=start_token_id,
                    prefix_len=prefix_len,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    temperature=args.temperature,
                    blocked_token_ids=blocked_token_ids,
                )
            best_beam = manual_chunk_beam_search(
                model=model,
                prefix_state=prefix_state,
                target_length=args.target_length,
                num_beams=args.num_beams,
                beam_branch_factor=args.beam_branch_factor,
                chunk_size=args.chunk_size,
                blocked_token_ids=blocked_token_ids,
                scorer=scorer,
                reference=reference,
                guidance_scale=args.guidance_scale,
                token_typicality_scale=args.token_typicality_scale,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )

            token_ids = best_beam.token_ids
            if len(token_ids) != args.target_length:
                continue
            signature = tuple(token_ids)
            if signature in seen_sequences:
                continue

            text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            retokenized = tokenizer(text, add_special_tokens=False).input_ids
            if len(retokenized) != args.target_length:
                continue
            if tuple(retokenized) in seen_sequences:
                continue

            profile = compute_prediction_profile(model, retokenized)
            chunk_records: list[dict[str, float]] = []
            previous_potential = 0.0
            for chunk_end in range(args.chunk_size, len(retokenized) + 1, args.chunk_size):
                metrics = scorer.compute_prefix_metrics(retokenized[:chunk_end])
                typicality_gap = float(np.mean(profile["token_typicality_gaps"][: chunk_end - 1])) if chunk_end > 1 else 0.0
                current_potential, chunk_payload = intrinsic_trajectory_potential(
                    metrics=metrics,
                    ref_stats=reference.stats_for_prefix(chunk_end),
                    typicality_gap=typicality_gap,
                    prefix_logprob_mean=float(np.mean(profile["token_log_probs"][: chunk_end - 1])) if chunk_end > 1 else 0.0,
                    prefix_entropy_mean=float(np.mean(profile["token_entropies"][: chunk_end - 1])) if chunk_end > 1 else 0.0,
                )
                delta_potential = current_potential - previous_potential
                previous_potential = current_potential
                chunk_payload["chunk_end"] = float(chunk_end)
                chunk_payload["delta_potential"] = float(delta_potential)
                chunk_payload["prefix_sequence_logprob_mean"] = float(
                    np.mean(profile["token_log_probs"][: chunk_end - 1])
                ) if chunk_end > 1 else 0.0
                chunk_payload["prefix_mean_token_entropy"] = float(
                    np.mean(profile["token_entropies"][: chunk_end - 1])
                ) if chunk_end > 1 else 0.0
                chunk_records.append(chunk_payload)

            accepted.append(
                {
                    "index": int(len(accepted)),
                    "attempt": int(attempts),
                    "strategy": "intrinsic_equilibrium_online_candidates",
                    "text": text,
                    "token_ids": retokenized,
                    "num_tokens": int(len(retokenized)),
                    "prefix_length": int(prefix_len),
                    "num_beams": int(args.num_beams),
                    "sequence_logprob_mean": float(profile["sequence_logprob_mean"]),
                    "mean_token_entropy": float(profile["mean_token_entropy"]),
                    "mean_typicality_gap": float(profile["mean_typicality_gap"]),
                    "chunk_records": chunk_records,
                    **summarize_chunk_records(chunk_records),
                }
            )
            seen_sequences.add(tuple(retokenized))

        with out_file.open("w", encoding="utf-8") as handle:
            for row in accepted:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        meta = {
            "model": args.model,
            "reference_file": args.reference_file,
            "strategy": "intrinsic_equilibrium_online_candidates",
            "num_sequences": len(accepted),
            "target_length": args.target_length,
            "chunk_size": args.chunk_size,
            "num_beams": args.num_beams,
            "beam_branch_factor": args.beam_branch_factor,
            "guidance_scale": args.guidance_scale,
            "token_typicality_scale": args.token_typicality_scale,
            "loss_mode": args.loss_mode,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "prefix_source": args.prefix_source,
            "warmup_dataset": args.warmup_dataset,
            "seed": args.seed,
            "attempts": attempts,
            "elapsed_seconds": float(time.time() - total_start),
            "accepted_preview": [
                {
                    "index": int(row["index"]),
                    "sequence_logprob_mean": float(row["sequence_logprob_mean"]),
                    "mean_typicality_gap": float(row["mean_typicality_gap"]),
                    "mean_intrinsic_core": float(row["mean_intrinsic_core"]),
                    "text": str(row["text"])[:200],
                }
                for row in accepted[:8]
            ],
        }
        out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        scorer.close()


if __name__ == "__main__":
    main()