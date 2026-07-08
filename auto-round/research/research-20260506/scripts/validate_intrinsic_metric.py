#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from intrinsic_anchor_utils import (
    build_intrinsic_anchor,
    compose_intrinsic_anchor_score,
    compute_block_profile,
    ensure_dir,
    extract_text,
    format_preview,
    get_dtype,
    load_model_and_tokenizer,
    pearson_correlation,
    read_jsonl_rows,
    resolve_linear_handles,
    score_block_profile,
    select_evenly_spaced,
    spearman_correlation,
    write_json,
    write_jsonl,
)


DEFAULT_MODEL = "/data01/home/chenzx/model/Qwen3-8B"
DEFAULT_DATASETS = (
    "gsm8k_high=research/research-20260424/data/gsm8k_high_128x512.jsonl",
    "gsm8k_mid=research/research-20260424/data/gsm8k_mid_128x512.jsonl",
    "gsm8k_low=research/research-20260424/data/gsm8k_low_128x512.jsonl",
    "webfine_edu_high=research/research-20260424/data/webfine_edu_high_128x512.jsonl",
    "webfine_edu_mid=research/research-20260424/data/webfine_edu_mid_128x512.jsonl",
    "webfine_edu_low=research/research-20260424/data/webfine_edu_low_128x512.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate whether an intrinsic parameter anchor reproduces the 20260424 high/mid/low ranking trend."
    )
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", action="append", default=None, help="name=path jsonl. Can be passed multiple times.")
    parser.add_argument("--samples-per-dataset", type=int, default=16, help="Evenly spaced samples drawn from each bucket.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument(
        "--length-floor-ratio",
        type=float,
        default=0.625,
        help="Only sequences below this length-utilization ratio receive an under-length penalty.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--out-dir", default="research/research-20260506/results/metric_validation")
    return parser.parse_args()


def parse_name_value(specs: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid name=value spec: {spec}")
        name, value = spec.split("=", 1)
        parsed[name.strip()] = value.strip()
    return parsed


def summarize_group(rows: list[dict[str, Any]], score_key: str, ref_key: str | None) -> dict[str, Any]:
    score_values = [float(row[score_key]) for row in rows]
    summary = {
        "num_samples": len(rows),
        "score_mean": float(np.mean(score_values)),
        "score_min": float(np.min(score_values)),
        "score_max": float(np.max(score_values)),
        "mean_logprob": float(np.mean([float(row["mean_logprob"]) for row in rows])),
        "mean_length_utilization": float(np.mean([float(row["length_utilization"]) for row in rows])),
    }
    if ref_key is not None and any(ref_key in row for row in rows):
        reference_values = [float(row[ref_key]) for row in rows if ref_key in row]
        aligned_scores = [float(row[score_key]) for row in rows if ref_key in row]
        summary["reference_mean"] = float(np.mean(reference_values))
        summary["pearson_to_reference"] = pearson_correlation(aligned_scores, reference_values)
        summary["spearman_to_reference"] = spearman_correlation(aligned_scores, reference_values)
    return summary


def main() -> None:
    args = parse_args()
    dataset_specs = parse_name_value(list(args.dataset or DEFAULT_DATASETS))

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    tokenizer, model, blocks = load_model_and_tokenizer(
        model_path=args.base_model,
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
        topk=args.topk,
    )
    write_json(out_dir / "intrinsic_anchor_summary.json", anchor.to_json())

    scored_rows: list[dict[str, Any]] = []
    per_dataset_rows: dict[str, list[dict[str, Any]]] = {}
    for dataset_name, dataset_path in dataset_specs.items():
        rows = read_jsonl_rows(Path(dataset_path))
        selected_rows = select_evenly_spaced(rows, args.samples_per_dataset)
        dataset_results: list[dict[str, Any]] = []
        for local_index, row in enumerate(selected_rows):
            text = extract_text(row)
            profile = compute_block_profile(
                tokenizer=tokenizer,
                model=model,
                block_handles=block_handles,
                hidden_size=hidden_size,
                text=text,
                max_length=args.max_length,
                device=args.device,
            )
            if profile is None:
                continue
            score_payload = score_block_profile(profile, anchor)
            composite_payload = compose_intrinsic_anchor_score(
                score_payload,
                max_length=args.max_length,
                length_floor_ratio=args.length_floor_ratio,
            )
            result = {
                "dataset": dataset_name,
                "dataset_path": dataset_path,
                "local_index": local_index,
                "text_preview": format_preview(text),
                **score_payload,
                **composite_payload,
            }
            for maybe_key in (
                "weighted_mean_cosine",
                "mean_cosine",
                "min_block_cosine",
                "block_strength_cosine",
                "mean_abs_linear_delta",
                "source_rank",
                "subset_index",
            ):
                if maybe_key in row:
                    result[maybe_key] = row[maybe_key]
            dataset_results.append(result)
            scored_rows.append(result)
        per_dataset_rows[dataset_name] = dataset_results

    write_jsonl(out_dir / "scored_rows.jsonl", scored_rows)

    grouped_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dataset_name, rows in per_dataset_rows.items():
        source_name = dataset_name.rsplit("_", 1)[0]
        grouped_by_source[source_name].extend(rows)

    dataset_summary = {}
    for dataset_name, rows in per_dataset_rows.items():
        dataset_summary[dataset_name] = {
            "intrinsic_anchor_score": summarize_group(rows, "intrinsic_anchor_score", "weighted_mean_cosine"),
            "intrinsic_weighted_topk_overlap": summarize_group(rows, "intrinsic_weighted_topk_overlap", "weighted_mean_cosine"),
            "intrinsic_weighted_cosine": summarize_group(rows, "intrinsic_weighted_cosine", "weighted_mean_cosine"),
        }

    source_trend_summary: dict[str, Any] = {}
    for source_name, rows in grouped_by_source.items():
        ordered = sorted(rows, key=lambda row: row["dataset"])
        high_rows = [row for row in ordered if row["dataset"].endswith("_high")]
        mid_rows = [row for row in ordered if row["dataset"].endswith("_mid")]
        low_rows = [row for row in ordered if row["dataset"].endswith("_low")]
        high_mean = float(np.mean([row["intrinsic_anchor_score"] for row in high_rows])) if high_rows else None
        mid_mean = float(np.mean([row["intrinsic_anchor_score"] for row in mid_rows])) if mid_rows else None
        low_mean = float(np.mean([row["intrinsic_anchor_score"] for row in low_rows])) if low_rows else None
        source_trend_summary[source_name] = {
            "high_mean": high_mean,
            "mid_mean": mid_mean,
            "low_mean": low_mean,
            "high_ge_mid": None if high_mean is None or mid_mean is None else bool(high_mean >= mid_mean),
            "mid_ge_low": None if mid_mean is None or low_mean is None else bool(mid_mean >= low_mean),
            "high_ge_low": None if high_mean is None or low_mean is None else bool(high_mean >= low_mean),
        }

    overall_reference_rows = [row for row in scored_rows if "weighted_mean_cosine" in row]
    overall_summary = {
        "num_rows": len(scored_rows),
        "pearson_anchor_score_vs_reference": pearson_correlation(
            [float(row["intrinsic_anchor_score"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
        "spearman_anchor_score_vs_reference": spearman_correlation(
            [float(row["intrinsic_anchor_score"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
        "pearson_intrinsic_vs_reference": pearson_correlation(
            [float(row["intrinsic_weighted_cosine"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
        "spearman_intrinsic_vs_reference": spearman_correlation(
            [float(row["intrinsic_weighted_cosine"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
        "pearson_topk_vs_reference": pearson_correlation(
            [float(row["intrinsic_weighted_topk_overlap"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
        "spearman_topk_vs_reference": spearman_correlation(
            [float(row["intrinsic_weighted_topk_overlap"]) for row in overall_reference_rows],
            [float(row["weighted_mean_cosine"]) for row in overall_reference_rows],
        ),
    }

    payload = {
        "config": {
            "base_model": args.base_model,
            "samples_per_dataset": args.samples_per_dataset,
            "max_length": args.max_length,
            "group_size": args.group_size,
            "bits": args.bits,
            "topk": args.topk,
            "length_floor_ratio": args.length_floor_ratio,
            "device": args.device,
            "dtype": args.dtype,
            "datasets": dataset_specs,
        },
        "overall_summary": overall_summary,
        "dataset_summary": dataset_summary,
        "source_trend_summary": source_trend_summary,
    }
    write_json(out_dir / "validation_summary.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()