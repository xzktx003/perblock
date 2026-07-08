#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build generated calibration sets from self-generated gradient responses.")
    parser.add_argument("--candidate-file", required=True, help="Generated candidate jsonl.")
    parser.add_argument("--gradient-root", required=True, help="Root output of compute_all_block_gradients.py")
    parser.add_argument("--dataset-name", default="self_gen", help="Dataset name under gradient-root.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--target-size", type=int, default=128, help="Number of selected samples.")
    parser.add_argument("--seed", type=int, default=20260323, help="Random seed for the random baseline.")
    return parser.parse_args()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    value = float(np.dot(a, b) / denom)
    return max(min(value, 1.0), -1.0)


def normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    total = float(probs.sum())
    if total <= eps:
        return 0.0
    normalized = np.clip(probs / total, eps, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(entropy / math.log(len(normalized)))


def effective_blocks_ratio(probs: np.ndarray, eps: float = 1e-12) -> float:
    total = float(probs.sum())
    if total <= eps:
        return 0.0
    normalized = np.clip(probs / total, eps, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(math.exp(entropy) / len(normalized))


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_selection(out_file: Path, strategy_name: str, selected: list[dict[str, Any]]) -> dict[str, Any]:
    with out_file.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")
    meta = {
        "strategy": strategy_name,
        "target_size": len(selected),
        "selected": selected,
    }
    out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return meta


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    candidate_file = Path(args.candidate_file)
    gradient_root = Path(args.gradient_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows = load_rows(candidate_file)
    dataset_dir = gradient_root / args.dataset_name
    summary = json.loads((dataset_dir / f"{args.dataset_name}_summary.json").read_text(encoding="utf-8"))
    grad_npz = np.load(dataset_dir / f"{args.dataset_name}_all_block_input_gradients.npz")
    response_matrix = grad_npz["response_matrix"]
    log_response_matrix = grad_npz["log_response_matrix"]
    normalized_response_matrix = grad_npz["normalized_response_matrix"]

    if len(candidate_rows) != response_matrix.shape[0]:
        raise RuntimeError(
            f"Candidate count mismatch: {len(candidate_rows)} texts vs {response_matrix.shape[0]} gradient rows"
        )

    candidates: list[dict[str, Any]] = []
    shape_rows: list[np.ndarray] = []
    total_strength_rows: list[float] = []
    seq_logprobs: list[float] = []

    for sample_info in summary["sample_records"]:
        sample_index = int(sample_info["sample_index"])
        response = response_matrix[sample_index]
        log_response = log_response_matrix[sample_index]
        normalized_response = normalized_response_matrix[sample_index]
        candidate_row = candidate_rows[sample_index]
        centered_shape = log_response - log_response.mean()
        centered_shape = centered_shape / max(np.linalg.norm(centered_shape), 1e-12)
        total_strength = float(response.sum())
        strength_term = float(total_strength / (1.0 + total_strength))
        coverage_term = effective_blocks_ratio(normalized_response)
        second_diff = np.diff(log_response, n=2)
        smoothness_term = float(np.exp(-np.mean(np.abs(second_diff)))) if second_diff.size else 1.0

        candidate = {
            "sample_index": sample_index,
            "text": candidate_row["text"],
            "num_tokens": candidate_row["num_tokens"],
            "sequence_logprob_mean": float(candidate_row["sequence_logprob_mean"]),
            "sampled_prefix_logprob_mean": float(candidate_row["sampled_prefix_logprob_mean"]),
            "greedy_logprob_mean": float(candidate_row["greedy_logprob_mean"]),
            "total_strength": total_strength,
            "response_entropy_ratio": normalized_entropy(normalized_response),
            "effective_blocks_ratio": coverage_term,
            "smoothness_term": smoothness_term,
            "strength_term": strength_term,
            "prior_free_score": strength_term * coverage_term * smoothness_term,
            "block_response": response.tolist(),
        }
        candidates.append(candidate)
        shape_rows.append(centered_shape)
        total_strength_rows.append(total_strength)
        seq_logprobs.append(float(candidate_row["sequence_logprob_mean"]))

    shape_matrix = np.stack(shape_rows, axis=0)
    pooled_centroid = shape_matrix.mean(axis=0)
    pooled_centroid = pooled_centroid / max(np.linalg.norm(pooled_centroid), 1e-12)
    pooled_log_strength = float(np.log(np.asarray(total_strength_rows)).mean())
    seq_logprobs_array = np.asarray(seq_logprobs, dtype=np.float64)
    seq_logprob_mean = float(seq_logprobs_array.mean())
    seq_logprob_std = float(seq_logprobs_array.std())

    for candidate, shape_vector in zip(candidates, shape_matrix):
        centroid_cosine = cosine_similarity(shape_vector, pooled_centroid)
        strength_match = float(np.exp(-abs(np.log(candidate["total_strength"]) - pooled_log_strength)))
        z_score = (candidate["sequence_logprob_mean"] - seq_logprob_mean) / max(seq_logprob_std, 1e-12)
        logit_term = float(1.0 / (1.0 + np.exp(-z_score)))
        candidate["centroid_cosine"] = centroid_cosine
        candidate["strength_match_to_pool"] = strength_match
        candidate["pool_center_score"] = centroid_cosine * strength_match
        candidate["logit_term"] = logit_term
        candidate["guided_score"] = float(np.sqrt(max(candidate["pool_center_score"] * logit_term, 1e-12)))

    candidate_scores_path = out_dir / "candidate_scores.json"
    candidate_scores_path.write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")

    guided_ranked = sorted(candidates, key=lambda row: row["guided_score"], reverse=True)
    prior_ranked = sorted(candidates, key=lambda row: row["prior_free_score"], reverse=True)
    random_ranked = candidates[:]
    random.shuffle(random_ranked)

    guided_meta = write_selection(out_dir / "self_guided_mix128.jsonl", "self_guided", guided_ranked[: args.target_size])
    prior_meta = write_selection(out_dir / "self_prior_free_mix128.jsonl", "self_prior_free", prior_ranked[: args.target_size])
    random_meta = write_selection(out_dir / "self_random_mix128.jsonl", "self_random", random_ranked[: args.target_size])

    summary_payload = {
        "num_candidates": len(candidates),
        "pooled_log_strength": pooled_log_strength,
        "sequence_logprob_mean": seq_logprob_mean,
        "sequence_logprob_std": seq_logprob_std,
        "strategies": {
            "self_guided": guided_meta,
            "self_prior_free": prior_meta,
            "self_random": random_meta,
        },
    }
    (out_dir / "selection_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()