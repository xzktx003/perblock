#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from intrinsic_metric_utils import (
    AllBlockTrajectoryScorer,
    EPS,
    TrajectoryReference,
    compute_prediction_profile,
    get_dtype,
    intrinsic_trajectory_potential,
    load_jsonl_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the final teacher-free intrinsic equilibrium calibration set from guided candidates."
    )
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--reference-file", required=True, help="Self-bootstrap trajectory reference JSON.")
    parser.add_argument("--candidate-file", required=True, help="JSONL candidate pool produced by online decoding.")
    parser.add_argument("--out-file", required=True, help="Selected calibration set JSONL.")
    parser.add_argument("--target-size", type=int, default=128, help="Number of selected samples.")
    parser.add_argument(
        "--candidate-score-file",
        default=None,
        help="Optional JSON file containing candidate scores and selection trace. Defaults next to --out-file.",
    )
    parser.add_argument(
        "--loss-mode",
        default="prefix",
        choices=["prefix", "chunk"],
        help="Loss mode used when recomputing sequence-level block responses.",
    )
    parser.add_argument("--dopt-prior", type=float, default=1.0, help="Diagonal prior used in greedy D-opt selection.")
    parser.add_argument(
        "--feature-scalar-weight",
        type=float,
        default=0.5,
        help="Relative weight of scalar features against the shape vector.",
    )
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + math.exp(-value)))


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def lexical_repetition_ratio(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    return float(1.0 - len(set(tokens)) / len(tokens))


def distinct2(text: str) -> float:
    tokens = tokenize(text)
    if len(tokens) < 2:
        return 0.0
    grams = [tuple(tokens[index : index + 2]) for index in range(len(tokens) - 1)]
    return float(len(set(grams)) / len(grams)) if grams else 0.0


def punctuation_ratio(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    punct_count = sum(1 for token in tokens if not token.isalnum())
    return float(punct_count / len(tokens))


def max_run_length(text: str) -> int:
    tokens = tokenize(text)
    if not tokens:
        return 0
    best = 1
    current = 1
    for index in range(1, len(tokens)):
        if tokens[index] == tokens[index - 1]:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def lexical_support_score(text: str) -> tuple[float, dict[str, float]]:
    rep_ratio = lexical_repetition_ratio(text)
    d2 = distinct2(text)
    punct = punctuation_ratio(text)
    run_length = max_run_length(text)
    score = math.sqrt(max(d2, EPS)) * math.exp(-rep_ratio - 0.5 * punct - 0.05 * math.log1p(run_length))
    return float(score), {
        "lexical_repetition_ratio": float(rep_ratio),
        "lexical_distinct2": float(d2),
        "punctuation_ratio": float(punct),
        "max_run_length": float(run_length),
    }


def sequence_token_ids(row: dict[str, Any], tokenizer) -> list[int]:
    token_ids = row.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return [int(token_id) for token_id in token_ids]
    text = str(row.get("text", ""))
    if not text:
        raise RuntimeError("Candidate row does not contain usable token_ids or text.")
    return tokenizer(text, add_special_tokens=False).input_ids


def candidate_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    token_ids = row.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return tuple(int(token_id) for token_id in token_ids)
    return ("text", str(row.get("text", "")))


def recompute_chunk_records(
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    profile: dict[str, Any],
) -> list[dict[str, float]]:
    if len(token_ids) % reference.chunk_size != 0:
        raise RuntimeError(
            f"token length {len(token_ids)} is not divisible by chunk_size={reference.chunk_size}"
        )
    chunk_records: list[dict[str, float]] = []
    previous_potential = 0.0
    for chunk_end in range(reference.chunk_size, len(token_ids) + 1, reference.chunk_size):
        metrics = scorer.compute_prefix_metrics(token_ids[:chunk_end])
        typicality_gap = float(np.mean(profile["token_typicality_gaps"][: chunk_end - 1])) if chunk_end > 1 else 0.0
        current_potential, payload = intrinsic_trajectory_potential(
            metrics=metrics,
            ref_stats=reference.stats_for_prefix(chunk_end),
            typicality_gap=typicality_gap,
            prefix_logprob_mean=float(np.mean(profile["token_log_probs"][: chunk_end - 1])) if chunk_end > 1 else 0.0,
            prefix_entropy_mean=float(np.mean(profile["token_entropies"][: chunk_end - 1])) if chunk_end > 1 else 0.0,
        )
        payload["chunk_end"] = float(chunk_end)
        payload["delta_potential"] = float(current_potential - previous_potential)
        previous_potential = current_potential
        chunk_records.append(payload)
    return chunk_records


def ensure_chunk_records(
    row: dict[str, Any],
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
    profile: dict[str, Any],
) -> list[dict[str, float]]:
    chunk_records = row.get("chunk_records")
    if isinstance(chunk_records, list) and chunk_records:
        chunk_ends = [int(chunk.get("chunk_end", -1)) for chunk in chunk_records]
        if chunk_ends and chunk_ends[0] == reference.chunk_size and chunk_ends[-1] == len(token_ids):
            return [{key: float(value) for key, value in chunk.items()} for chunk in chunk_records]
    return recompute_chunk_records(token_ids=token_ids, scorer=scorer, reference=reference, profile=profile)


def build_candidate_record(
    candidate_id: int,
    row: dict[str, Any],
    token_ids: list[int],
    scorer: AllBlockTrajectoryScorer,
    reference: TrajectoryReference,
) -> dict[str, Any]:
    profile = compute_prediction_profile(scorer.model, token_ids)
    chunk_records = ensure_chunk_records(
        row=row,
        token_ids=token_ids,
        scorer=scorer,
        reference=reference,
        profile=profile,
    )
    metrics = scorer.compute_prefix_metrics(token_ids)
    final_potential, final_payload = intrinsic_trajectory_potential(
        metrics=metrics,
        ref_stats=reference.stats_for_prefix(len(token_ids)),
        typicality_gap=float(profile["mean_typicality_gap"]),
        prefix_logprob_mean=float(profile["sequence_logprob_mean"]),
        prefix_entropy_mean=float(profile["mean_token_entropy"]),
    )
    negative_deltas = [max(0.0, -float(chunk["delta_potential"])) for chunk in chunk_records]
    backward_penalty = float(np.mean(negative_deltas)) if negative_deltas else 0.0
    path_monotonicity = float(math.exp(-backward_penalty))
    lexical_score, lexical_payload = lexical_support_score(str(row.get("text", "")))
    return {
        "candidate_id": int(candidate_id),
        "index": int(row.get("index", candidate_id)),
        "source_index": int(row.get("index", candidate_id)),
        "text": str(row.get("text", "")),
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
        "prefix_length": int(row.get("prefix_length", 0)),
        "num_beams": int(row.get("num_beams", 0)),
        "attempt": int(row.get("attempt", 0)),
        "sequence_logprob_mean": float(profile["sequence_logprob_mean"]),
        "mean_token_entropy": float(profile["mean_token_entropy"]),
        "mean_typicality_gap": float(profile["mean_typicality_gap"]),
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
        "final_decay_match": float(final_payload["decay_match"]),
        "final_coverage_match": float(final_payload["coverage_match"]),
        "final_entropy_match": float(final_payload["entropy_match"]),
        "final_typicality_match": float(final_payload["typicality_match"]),
        "final_logprob_match": float(final_payload["logprob_match"]),
        "final_predictive_entropy_match": float(final_payload["predictive_entropy_match"]),
        "final_intrinsic_core": float(final_payload["intrinsic_core"]),
        "path_backward_penalty": backward_penalty,
        "path_monotonicity": path_monotonicity,
        "lexical_support_score": float(lexical_score),
        **lexical_payload,
        "mean_delta_potential": float(np.mean([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
        "min_delta_potential": float(np.min([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
        "max_delta_potential": float(np.max([chunk["delta_potential"] for chunk in chunk_records])) if chunk_records else 0.0,
    }


def compute_pool_stats(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        "log_strength",
        "decay_rate",
        "effective_blocks_ratio",
        "entropy_ratio",
        "mean_typicality_gap",
        "sequence_logprob_mean",
    ]
    scalar_means = {key: float(np.mean([row[key] for row in candidates])) for key in scalar_keys}
    scalar_stds = {key: float(max(np.std([row[key] for row in candidates]), EPS)) for key in scalar_keys}
    return {
        "scalar_means": scalar_means,
        "scalar_stds": scalar_stds,
        "sequence_logprob_mean": scalar_means["sequence_logprob_mean"],
        "sequence_logprob_std": scalar_stds["sequence_logprob_mean"],
    }


def enrich_quality_scores(candidates: list[dict[str, Any]], pool_stats: dict[str, Any]) -> None:
    for candidate in candidates:
        trajectory_score = float(
            math.sqrt(max(candidate["final_intrinsic_core"] * candidate["path_monotonicity"], EPS))
        )
        quality_score = float(math.sqrt(max(trajectory_score * candidate["lexical_support_score"], EPS)))
        candidate["trajectory_score"] = trajectory_score
        candidate["quality_score"] = quality_score


def build_feature_vectors(
    candidates: list[dict[str, Any]],
    pool_stats: dict[str, Any],
    feature_scalar_weight: float,
) -> dict[int, np.ndarray]:
    scalar_keys = [
        "log_strength",
        "decay_rate",
        "effective_blocks_ratio",
        "entropy_ratio",
        "mean_typicality_gap",
        "sequence_logprob_mean",
    ]
    features: dict[int, np.ndarray] = {}
    for candidate in candidates:
        shape = np.asarray(candidate["shape_vector"], dtype=np.float64)
        scalars = np.asarray(
            [
                (candidate[key] - pool_stats["scalar_means"][key]) / max(pool_stats["scalar_stds"][key], EPS)
                for key in scalar_keys
            ],
            dtype=np.float64,
        )
        feature = np.concatenate([shape, feature_scalar_weight * scalars])
        feature = feature / max(np.linalg.norm(feature), EPS)
        features[int(candidate["candidate_id"])] = feature
    return features


def greedy_select(
    candidates: list[dict[str, Any]],
    features: dict[int, np.ndarray],
    target_size: int,
    dopt_prior: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dim = len(next(iter(features.values())))
    a_inv = np.eye(dim, dtype=np.float64) / max(dopt_prior, EPS)
    remaining = [int(candidate["candidate_id"]) for candidate in candidates]
    candidate_map = {int(candidate["candidate_id"]): candidate for candidate in candidates}
    seen_signatures: set[tuple[Any, ...]] = set()
    selected: list[dict[str, Any]] = []
    selection_trace: list[dict[str, Any]] = []

    while len(selected) < target_size:
        best_id: int | None = None
        best_quad = 0.0
        best_gain = 0.0
        best_dopt_term = 0.0
        best_score = -1.0
        for candidate_id in remaining:
            candidate = candidate_map[candidate_id]
            signature = candidate_signature(candidate)
            if signature in seen_signatures:
                continue
            feature = features[candidate_id]
            quad = float(feature @ a_inv @ feature)
            gain = float(math.log1p(quad))
            dopt_term = float(1.0 - math.exp(-gain))
            selection_score = float(math.sqrt(max(candidate["quality_score"] * dopt_term, EPS)))
            if selection_score > best_score:
                best_id = candidate_id
                best_quad = quad
                best_gain = gain
                best_dopt_term = dopt_term
                best_score = selection_score

        if best_id is None:
            raise RuntimeError(f"Only found {len(selected)} unique candidates for target_size={target_size}.")

        candidate = dict(candidate_map[best_id])
        candidate["dopt_quad_form"] = float(best_quad)
        candidate["dopt_gain"] = float(best_gain)
        candidate["dopt_term"] = float(best_dopt_term)
        candidate["selection_score"] = float(best_score)
        candidate["selection_step"] = int(len(selected) + 1)
        selected.append(candidate)
        seen_signatures.add(candidate_signature(candidate))
        selection_trace.append(
            {
                "selection_step": int(candidate["selection_step"]),
                "candidate_id": int(best_id),
                "quality_score": float(candidate["quality_score"]),
                "dopt_gain": float(best_gain),
                "selection_score": float(best_score),
                "text_preview": str(candidate["text"])[:160],
            }
        )

        feature = features[best_id]
        denom = 1.0 + best_quad
        projection = a_inv @ feature
        a_inv = a_inv - np.outer(projection, projection) / max(denom, EPS)
        remaining = [candidate_id for candidate_id in remaining if candidate_id != best_id]

    return selected, selection_trace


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

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=get_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    candidate_rows = load_jsonl_rows(args.candidate_file)
    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=reference.chunk_size, loss_mode=args.loss_mode)

    try:
        candidates: list[dict[str, Any]] = []
        for candidate_id, row in enumerate(candidate_rows):
            token_ids = sequence_token_ids(row, tokenizer)
            candidate = build_candidate_record(
                candidate_id=candidate_id,
                row=row,
                token_ids=token_ids,
                scorer=scorer,
                reference=reference,
            )
            candidates.append(candidate)

        pool_stats = compute_pool_stats(candidates)
        enrich_quality_scores(candidates, pool_stats)
        features = build_feature_vectors(
            candidates=candidates,
            pool_stats=pool_stats,
            feature_scalar_weight=args.feature_scalar_weight,
        )
        selected, selection_trace = greedy_select(
            candidates=candidates,
            features=features,
            target_size=args.target_size,
            dopt_prior=args.dopt_prior,
        )

        for row in selected:
            row["strategy"] = "intrinsic_equilibrium_dopt"

        write_selected(out_file, selected)
        candidate_score_file.write_text(
            json.dumps(
                {
                    "pool_stats": pool_stats,
                    "selection_trace": selection_trace,
                    "candidates": sorted(candidates, key=lambda row: row["quality_score"], reverse=True),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        meta = {
            "model": args.model,
            "reference_file": args.reference_file,
            "candidate_file": args.candidate_file,
            "strategy": "intrinsic_equilibrium_dopt",
            "candidate_pool_size": len(candidates),
            "target_size": len(selected),
            "chunk_size": reference.chunk_size,
            "loss_mode": args.loss_mode,
            "dopt_prior": args.dopt_prior,
            "feature_scalar_weight": args.feature_scalar_weight,
            "pool_stats": pool_stats,
            "mean_quality_score": float(np.mean([row["quality_score"] for row in selected])) if selected else 0.0,
            "mean_trajectory_score": float(np.mean([row["trajectory_score"] for row in selected])) if selected else 0.0,
            "mean_dopt_gain": float(np.mean([row["dopt_gain"] for row in selected])) if selected else 0.0,
            "mean_selection_score": float(np.mean([row["selection_score"] for row in selected])) if selected else 0.0,
            "mean_sequence_logprob": float(np.mean([row["sequence_logprob_mean"] for row in selected])) if selected else 0.0,
            "mean_typicality_gap": float(np.mean([row["mean_typicality_gap"] for row in selected])) if selected else 0.0,
            "selected_candidate_ids": [int(row["candidate_id"]) for row in selected],
            "selected_source_indices": [int(row["source_index"]) for row in selected],
            "selected_unique_texts": len({row["text"] for row in selected}),
            "selection_trace_preview": selection_trace[:12],
        }
        out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        scorer.close()


if __name__ == "__main__":
    main()