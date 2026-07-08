#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build mixed calibration sets from full-block gradient responses.")
    parser.add_argument("--gradient-root", required=True, help="Root output of compute_all_block_gradients.py")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset spec in the form name=path, matching names in gradient-root.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--target-size", type=int, default=128, help="Number of selected samples per strategy.")
    parser.add_argument("--max-per-dataset", type=int, default=40, help="Maximum picks from one source dataset.")
    return parser.parse_args()


def parse_name_map(specs: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for spec in specs:
        name, value = spec.split("=", 1)
        result[name.strip()] = value.strip()
    return result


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


def load_texts(path: str) -> list[str]:
    texts: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str):
                texts.append(text)
    return texts


def write_selection(
    out_file: Path,
    strategy_name: str,
    ranked_candidates: list[dict[str, Any]],
    target_size: int,
    max_per_dataset: int,
) -> dict[str, Any]:
    dataset_pick_counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for candidate in ranked_candidates:
        dataset_name = candidate["dataset_name"]
        current = dataset_pick_counts.get(dataset_name, 0)
        if current >= max_per_dataset:
            continue
        selected.append(candidate)
        dataset_pick_counts[dataset_name] = current + 1
        if len(selected) >= target_size:
            break

    if len(selected) < target_size:
        raise RuntimeError(f"Unable to reach target size under max-per-dataset constraint for {strategy_name}")

    with out_file.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")

    meta = {
        "strategy": strategy_name,
        "target_size": target_size,
        "max_per_dataset": max_per_dataset,
        "dataset_pick_counts": dataset_pick_counts,
        "selected": selected,
    }
    out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return meta


def main() -> None:
    args = parse_args()
    gradient_root = Path(args.gradient_root)
    dataset_paths = parse_name_map(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_texts = {name: load_texts(path) for name, path in dataset_paths.items()}
    candidates: list[dict[str, Any]] = []
    shape_rows: list[np.ndarray] = []
    total_strength_rows: list[float] = []

    for dataset_name in dataset_paths.keys():
        dataset_dir = gradient_root / dataset_name
        summary = json.loads((dataset_dir / f"{dataset_name}_summary.json").read_text(encoding="utf-8"))
        grad_npz = np.load(dataset_dir / f"{dataset_name}_all_block_input_gradients.npz")
        response_matrix = grad_npz["response_matrix"]
        log_response_matrix = grad_npz["log_response_matrix"]
        normalized_response_matrix = grad_npz["normalized_response_matrix"]

        for sample_info in summary["sample_records"]:
            sample_index = int(sample_info["sample_index"])
            raw_index = int(sample_info["raw_index"])
            response = response_matrix[sample_index]
            log_response = log_response_matrix[sample_index]
            normalized_response = normalized_response_matrix[sample_index]
            centered_shape = log_response - log_response.mean()
            centered_shape = centered_shape / max(np.linalg.norm(centered_shape), 1e-12)
            total_strength = float(response.sum())
            strength_term = float(total_strength / (1.0 + total_strength))
            coverage_term = effective_blocks_ratio(normalized_response)
            second_diff = np.diff(log_response, n=2)
            smoothness_term = float(np.exp(-np.mean(np.abs(second_diff)))) if second_diff.size else 1.0
            prior_free_score = strength_term * coverage_term * smoothness_term

            candidate = {
                "dataset_name": dataset_name,
                "sample_index": sample_index,
                "raw_index": raw_index,
                "text": raw_texts[dataset_name][raw_index],
                "total_strength": total_strength,
                "response_entropy_ratio": normalized_entropy(normalized_response),
                "effective_blocks_ratio": coverage_term,
                "smoothness_term": smoothness_term,
                "strength_term": strength_term,
                "prior_free_score": prior_free_score,
                "block_response": response.tolist(),
            }
            candidates.append(candidate)
            shape_rows.append(centered_shape)
            total_strength_rows.append(total_strength)

    shape_matrix = np.stack(shape_rows, axis=0)
    pooled_centroid = shape_matrix.mean(axis=0)
    pooled_centroid = pooled_centroid / max(np.linalg.norm(pooled_centroid), 1e-12)
    pooled_log_strength = float(np.log(np.asarray(total_strength_rows)).mean())

    for candidate, shape_vector in zip(candidates, shape_matrix):
        centroid_cosine = cosine_similarity(shape_vector, pooled_centroid)
        strength_match = float(np.exp(-abs(np.log(candidate["total_strength"]) - pooled_log_strength)))
        candidate["centroid_cosine"] = centroid_cosine
        candidate["strength_match_to_pool"] = strength_match
        candidate["pool_center_score"] = centroid_cosine * strength_match

    candidates_path = out_dir / "candidate_scores.json"
    candidates_path.write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")

    pool_center_ranked = sorted(candidates, key=lambda row: row["pool_center_score"], reverse=True)
    prior_free_ranked = sorted(candidates, key=lambda row: row["prior_free_score"], reverse=True)

    pool_meta = write_selection(
        out_dir / "pool_center_mix128.jsonl",
        "pool_center",
        pool_center_ranked,
        args.target_size,
        args.max_per_dataset,
    )
    prior_meta = write_selection(
        out_dir / "prior_free_mix128.jsonl",
        "prior_free",
        prior_free_ranked,
        args.target_size,
        args.max_per_dataset,
    )

    summary = {
        "pooled_log_strength": pooled_log_strength,
        "num_candidates": len(candidates),
        "strategies": {
            "pool_center": pool_meta,
            "prior_free": prior_meta,
        },
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()