#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_utils import load_tokenizer_and_model
from online_metric_utils import (
    AllBlockTrajectoryScorer,
    EPS,
    TrajectoryReference,
    cosine_similarity,
    get_dtype,
    load_jsonl_rows,
    trajectory_pool_center_potential,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the hybrid online+rerrank calibration set from online-guided candidates."
    )
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--reference-file", required=True, help="Teacher trajectory reference JSON.")
    parser.add_argument("--candidate-file", required=True, help="JSONL candidate pool produced by online decoding.")
    parser.add_argument("--out-file", required=True, help="Selected hybrid calibration set JSONL.")
    parser.add_argument("--target-size", type=int, default=128, help="Number of selected samples.")
    parser.add_argument(
        "--candidate-score-file",
        default=None,
        help="Optional JSON file containing all candidate scores. Defaults next to --out-file.",
    )
    parser.add_argument(
        "--loss-mode",
        default="prefix",
        choices=["prefix", "chunk"],
        help="Loss mode used when recomputing sequence-level block responses.",
    )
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


def sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + math.exp(-value)))


def sequence_token_ids(row: dict[str, Any], tokenizer) -> list[int]:
    token_ids = row.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return [int(token_id) for token_id in token_ids]
    text = str(row.get("text", ""))
    if not text:
        raise RuntimeError("Candidate row does not contain usable token_ids or text.")
    return tokenizer(text, add_special_tokens=False).input_ids


def recompute_chunk_records(
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
) -> list[dict[str, float]]:
    if len(token_ids) % reference.chunk_size != 0:
        raise RuntimeError(
            f"token length {len(token_ids)} is not divisible by chunk_size={reference.chunk_size}"
        )
    chunk_records: list[dict[str, float]] = []
    previous_potential = 0.0
    for chunk_end in range(reference.chunk_size, len(token_ids) + 1, reference.chunk_size):
        metrics = scorer.compute_prefix_metrics(token_ids[:chunk_end])
        current_potential, payload = trajectory_pool_center_potential(
            metrics=metrics,
            ref_stats=reference.stats_for_prefix(chunk_end),
        )
        delta_potential = current_potential - previous_potential
        previous_potential = current_potential
        payload["chunk_end"] = float(chunk_end)
        payload["delta_potential"] = float(delta_potential)
        chunk_records.append(payload)
    return chunk_records


def ensure_chunk_records(
    row: dict[str, Any],
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
) -> list[dict[str, float]]:
    chunk_records = row.get("chunk_records")
    if isinstance(chunk_records, list) and chunk_records:
        chunk_ends = [int(chunk.get("chunk_end", -1)) for chunk in chunk_records]
        if chunk_ends and chunk_ends[-1] == len(token_ids) and chunk_ends[0] == reference.chunk_size:
            return [{key: float(value) for key, value in chunk.items()} for chunk in chunk_records]
    return recompute_chunk_records(token_ids=token_ids, scorer=scorer, reference=reference)


def candidate_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    token_ids = row.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return tuple(int(token_id) for token_id in token_ids)
    return ("text", str(row.get("text", "")))


def select_unique_topk(ranked: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_signatures: set[tuple[Any, ...]] = set()
    for row in ranked:
        signature = candidate_signature(row)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        selected.append(row)
        if len(selected) >= limit:
            break
    return selected


def build_candidate_record(
    candidate_id: int,
    row: dict[str, Any],
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    chunk_records: list[dict[str, float]],
) -> dict[str, Any]:
    metrics = scorer.compute_prefix_metrics(token_ids)
    final_potential, final_payload = trajectory_pool_center_potential(
        metrics=metrics,
        ref_stats=reference.stats_for_prefix(len(token_ids)),
    )
    negative_deltas = [max(0.0, -float(chunk["delta_potential"])) for chunk in chunk_records]
    backward_penalty = float(np.mean(negative_deltas)) if negative_deltas else 0.0
    path_monotonicity = float(math.exp(-backward_penalty))
    sequence_logprob_mean = float(row.get("sequence_logprob_mean", 0.0))

    return {
        "candidate_id": int(candidate_id),
        "index": int(row.get("index", len(token_ids))),
        "source_index": int(row.get("index", len(token_ids))),
        "text": str(row.get("text", "")),
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
        "prefix_length": int(row.get("prefix_length", 0)),
        "num_beams": int(row.get("num_beams", 0)),
        "attempt": int(row.get("attempt", 0)),
        "sequence_logprob_mean": sequence_logprob_mean,
        "online_chunk_records": chunk_records,
        "block_response": metrics.response_vector.tolist(),
        "shape_vector": metrics.shape_vector.tolist(),
        "total_strength": float(metrics.total_strength),
        "log_strength": float(metrics.log_strength),
        "decay_rate": float(metrics.decay_rate),
        "entropy_ratio": float(metrics.entropy_ratio),
        "effective_blocks_ratio": float(metrics.effective_blocks_ratio),
        "final_potential": float(final_potential),
        "final_shape_match": float(final_payload["shape_match"]),
        "final_strength_match": float(final_payload["strength_match"]),
        "final_core_match": float(final_payload["core_match"]),
        "path_backward_penalty": backward_penalty,
        "path_monotonicity": path_monotonicity,
        "mean_delta_potential": float(np.mean([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
        "min_delta_potential": float(np.min([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
        "max_delta_potential": float(np.max([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
    }


def enrich_pool_scores(candidates: list[dict[str, Any]]) -> dict[str, float]:
    shape_matrix = np.asarray([candidate["shape_vector"] for candidate in candidates], dtype=np.float64)
    pooled_centroid = shape_matrix.mean(axis=0)
    pooled_centroid = pooled_centroid / max(np.linalg.norm(pooled_centroid), EPS)
    pooled_log_strength = float(np.mean([math.log(max(candidate["total_strength"], EPS)) for candidate in candidates]))

    seq_logprobs = np.asarray([candidate["sequence_logprob_mean"] for candidate in candidates], dtype=np.float64)
    seq_logprob_mean = float(seq_logprobs.mean())
    seq_logprob_std = float(seq_logprobs.std())

    for candidate in candidates:
        centroid_cosine = cosine_similarity(np.asarray(candidate["shape_vector"], dtype=np.float64), pooled_centroid)
        strength_match_to_pool = float(
            math.exp(-abs(math.log(max(candidate["total_strength"], EPS)) - pooled_log_strength))
        )
        z_score = (candidate["sequence_logprob_mean"] - seq_logprob_mean) / max(seq_logprob_std, EPS)
        logit_term = sigmoid(float(z_score))
        pool_center_score = float(centroid_cosine * strength_match_to_pool)
        rerank_score = float(math.sqrt(max(pool_center_score * logit_term, EPS)))
        trajectory_score = float(
            math.sqrt(max(candidate["final_core_match"] * candidate["path_monotonicity"], EPS))
        )
        hybrid_score = float(math.sqrt(max(trajectory_score * rerank_score, EPS)))

        candidate["centroid_cosine"] = float(centroid_cosine)
        candidate["strength_match_to_pool"] = strength_match_to_pool
        candidate["pool_center_score"] = pool_center_score
        candidate["logit_term"] = logit_term
        candidate["rerank_score"] = rerank_score
        candidate["trajectory_score"] = trajectory_score
        candidate["hybrid_score"] = hybrid_score

    return {
        "pooled_log_strength": pooled_log_strength,
        "sequence_logprob_mean": seq_logprob_mean,
        "sequence_logprob_std": seq_logprob_std,
        "pooled_centroid": pooled_centroid.tolist(),
    }


def write_selected(out_file: Path, rows: list[dict[str, Any]]) -> None:
    with out_file.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    candidate_score_file = (
        Path(args.candidate_score_file)
        if args.candidate_score_file is not None
        else out_file.with_suffix(out_file.suffix + ".candidate_scores.json")
    )

    reference = TrajectoryReference.from_path(args.reference_file)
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

    candidate_rows = load_jsonl_rows(args.candidate_file)
    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=reference.chunk_size, loss_mode=args.loss_mode)

    try:
        candidates: list[dict[str, Any]] = []
        for candidate_id, row in enumerate(candidate_rows):
            token_ids = sequence_token_ids(row, tokenizer)
            chunk_records = ensure_chunk_records(
                row=row,
                token_ids=token_ids,
                scorer=scorer,
                reference=reference,
            )
            candidate = build_candidate_record(
                candidate_id=candidate_id,
                row=row,
                token_ids=token_ids,
                scorer=scorer,
                reference=reference,
                chunk_records=chunk_records,
            )
            candidates.append(candidate)

        pool_stats = enrich_pool_scores(candidates)
        ranked = sorted(candidates, key=lambda row: row["hybrid_score"], reverse=True)
        selected = select_unique_topk(ranked, args.target_size)
        if len(selected) < args.target_size:
            raise RuntimeError(
                f"Only found {len(selected)} unique candidates for target_size={args.target_size}."
            )

        for row in selected:
            row["strategy"] = "hybrid_online_rerank"

        write_selected(out_file, selected)
        candidate_score_file.write_text(
            json.dumps(ranked, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        meta = {
            "model": args.model,
            "reference_file": args.reference_file,
            "candidate_file": args.candidate_file,
            "strategy": "hybrid_online_rerank",
            "candidate_pool_size": len(candidates),
            "target_size": len(selected),
            "chunk_size": reference.chunk_size,
            "loss_mode": args.loss_mode,
            "pool_stats": pool_stats,
            "mean_hybrid_score": float(np.mean([row["hybrid_score"] for row in selected])) if selected else 0.0,
            "mean_trajectory_score": float(np.mean([row["trajectory_score"] for row in selected])) if selected else 0.0,
            "mean_rerank_score": float(np.mean([row["rerank_score"] for row in selected])) if selected else 0.0,
            "mean_sequence_logprob": float(np.mean([row["sequence_logprob_mean"] for row in selected])) if selected else 0.0,
            "selected_candidate_ids": [int(row["candidate_id"]) for row in selected],
            "selected_source_indices": [int(row["source_index"]) for row in selected],
            "selected_unique_texts": len({row["text"] for row in selected}),
            "selected_preview": [
                {
                    "candidate_id": int(row["candidate_id"]),
                    "source_index": int(row["source_index"]),
                    "hybrid_score": float(row["hybrid_score"]),
                    "trajectory_score": float(row["trajectory_score"]),
                    "rerank_score": float(row["rerank_score"]),
                    "text": row["text"][:200],
                }
                for row in selected[:8]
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