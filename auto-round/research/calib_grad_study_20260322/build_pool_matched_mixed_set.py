#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a mixed calibration set using pool-matched gradient strength.")
    parser.add_argument("--gradient-root", required=True, help="Root output of compute_first_block_gradients.py")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset spec in the form name=path, matching names in gradient-root.",
    )
    parser.add_argument("--out-file", required=True, help="Output jsonl path.")
    parser.add_argument("--target-size", type=int, default=128, help="Number of selected samples.")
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


def main() -> None:
    args = parse_args()
    gradient_root = Path(args.gradient_root)
    dataset_paths = parse_name_map(args.dataset)
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    profile_rows: list[np.ndarray] = []
    strength_rows: list[float] = []
    dataset_pick_counts = {name: 0 for name in dataset_paths.keys()}
    raw_texts = {name: load_texts(path) for name, path in dataset_paths.items()}

    for dataset_name in dataset_paths.keys():
        dataset_dir = gradient_root / dataset_name
        summary = json.loads((dataset_dir / f"{dataset_name}_summary.json").read_text(encoding="utf-8"))
        profiles = np.load(dataset_dir / f"{dataset_name}_input_grad_profiles.npz")["normalized_profiles"]
        for sample_info in summary["sample_records"]:
            sample_index = sample_info["sample_index"]
            raw_index = sample_info["raw_index"]
            candidates.append(
                {
                    "dataset_name": dataset_name,
                    "sample_index": sample_index,
                    "raw_index": raw_index,
                    "text": raw_texts[dataset_name][raw_index],
                    "strength": float(sample_info["input_grad_l2_sq"]),
                }
            )
            profile_rows.append(profiles[sample_index])
            strength_rows.append(float(sample_info["input_grad_l2_sq"]))

    profile_matrix = np.stack(profile_rows, axis=0)
    pooled_centroid = profile_matrix.mean(axis=0)
    pooled_centroid = pooled_centroid / np.linalg.norm(pooled_centroid)
    pooled_log_strength = float(np.log(np.asarray(strength_rows)).mean())

    for idx, candidate in enumerate(candidates):
        candidate_profile = profile_matrix[idx]
        centroid_cosine = cosine_similarity(candidate_profile, pooled_centroid)
        strength_match = float(np.exp(-abs(np.log(candidate["strength"]) - pooled_log_strength)))
        candidate["centroid_cosine"] = centroid_cosine
        candidate["strength_match_to_pool"] = strength_match
        candidate["pool_match_score"] = centroid_cosine * strength_match

    candidates.sort(key=lambda row: row["pool_match_score"], reverse=True)

    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        dataset_name = candidate["dataset_name"]
        if dataset_pick_counts[dataset_name] >= args.max_per_dataset:
            continue
        selected.append(candidate)
        dataset_pick_counts[dataset_name] += 1
        if len(selected) >= args.target_size:
            break

    if len(selected) < args.target_size:
        raise RuntimeError("Unable to reach target size under max-per-dataset constraint.")

    with out_file.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")

    metadata = {
        "target_size": args.target_size,
        "max_per_dataset": args.max_per_dataset,
        "pooled_log_strength": pooled_log_strength,
        "dataset_pick_counts": dataset_pick_counts,
        "selected": selected,
    }
    metadata_file = out_file.with_suffix(out_file.suffix + ".meta.json")
    metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()