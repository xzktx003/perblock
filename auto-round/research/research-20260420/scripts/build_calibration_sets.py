#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build low/mid/high GSM8K calibration subsets aligned to WikiText2 correlation scores.")
    parser.add_argument(
        "--ranked-samples",
        default="research/research-20260416/results/qwen3_8b_channel_anchor/gsm8k_ranked_samples.json",
        help="Path to ranked GSM8K samples produced by the 20260416 channel-anchor study.",
    )
    parser.add_argument(
        "--gsm8k-source",
        default="research/research-20260416/data/gsm8k_train_official.jsonl",
        help="Path to the full GSM8K training JSONL source.",
    )
    parser.add_argument(
        "--wikitext2-source",
        default="research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl",
        help="Path to the WikiText2 calibration JSONL used as the control group.",
    )
    parser.add_argument(
        "--out-dir",
        default="research/research-20260420/data",
        help="Directory where subset JSONL files and the manifest will be written.",
    )
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration samples per subset.")
    parser.add_argument(
        "--metric",
        default="network_spearman_weighted",
        help="Ranking metric taken from the ranked samples JSON.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def text_metrics(text: str) -> dict[str, float]:
    word_matches = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?", text)
    sentence_count = len(re.findall(r"[.!?]+", text)) or 1
    digit_matches = re.findall(r"\d", text)
    capitalized_words = re.findall(r"\b[A-Z][a-z]{2,}\b", text)
    return {
        "char_count": float(len(text)),
        "word_count": float(len(word_matches)),
        "sentence_count": float(sentence_count),
        "equation_markers": float(text.count("<<")),
        "digit_count": float(len(digit_matches)),
        "capitalized_word_count": float(len(capitalized_words)),
    }


def build_examples(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    chosen_indices = sorted({0, len(rows) // 2, len(rows) - 1})
    examples: list[dict[str, Any]] = []
    for index in chosen_indices:
        row = rows[index]
        preview = row["text"].replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:217] + "..."
        example = {
            "subset_index": index,
            "raw_index": row.get("raw_index", row.get("index")),
            "preview": preview,
        }
        if metric in row:
            example[metric] = float(row[metric])
        if "source_rank" in row:
            example["source_rank"] = row["source_rank"]
        examples.append(example)
    return examples


def summarize_rows(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    metrics = [text_metrics(row["text"]) for row in rows]
    summary: dict[str, Any] = {
        "num_samples": len(rows),
        "mean_char_count": statistics.fmean(item["char_count"] for item in metrics),
        "mean_word_count": statistics.fmean(item["word_count"] for item in metrics),
        "mean_sentence_count": statistics.fmean(item["sentence_count"] for item in metrics),
        "mean_equation_markers": statistics.fmean(item["equation_markers"] for item in metrics),
        "mean_digit_count": statistics.fmean(item["digit_count"] for item in metrics),
        "mean_capitalized_word_count": statistics.fmean(item["capitalized_word_count"] for item in metrics),
        "examples": build_examples(rows, metric),
    }
    if rows and metric in rows[0]:
        scores = [float(row[metric]) for row in rows]
        summary.update(
            {
                f"{metric}_min": min(scores),
                f"{metric}_max": max(scores),
                f"{metric}_mean": statistics.fmean(scores),
                f"{metric}_median": statistics.median(scores),
            }
        )
    return summary


def enrich_ranked_subset(
    subset_name: str,
    ranked_rows: list[dict[str, Any]],
    gsm8k_by_raw_index: dict[int, dict[str, Any]],
    metric: str,
) -> list[dict[str, Any]]:
    enriched_rows: list[dict[str, Any]] = []
    for subset_index, ranked_row in enumerate(ranked_rows):
        raw_index = int(ranked_row["raw_index"])
        raw_row = dict(gsm8k_by_raw_index[raw_index])
        raw_row.update(
            {
                "subset": subset_name,
                "subset_index": subset_index,
                "ranking_metric": metric,
                metric: float(ranked_row[metric]),
                "network_spearman_mean": float(ranked_row.get("network_spearman_mean", 0.0)),
                "network_pearson_log_weighted": float(ranked_row.get("network_pearson_log_weighted", 0.0)),
                "network_cosine_log_weighted": float(ranked_row.get("network_cosine_log_weighted", 0.0)),
                "source_rank": int(ranked_row.get("rank", subset_index + 1)),
                "source_sample_index": int(ranked_row.get("sample_index", raw_index)),
                "num_tokens": int(ranked_row.get("num_tokens", 0)),
                "loss": float(ranked_row.get("loss", 0.0)),
            }
        )
        enriched_rows.append(raw_row)
    return enriched_rows


def enrich_wikitext2_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched_rows: list[dict[str, Any]] = []
    for subset_index, row in enumerate(rows):
        enriched = dict(row)
        enriched.update(
            {
                "subset": "wikitext2",
                "subset_index": subset_index,
                "source_rank": subset_index + 1,
            }
        )
        enriched_rows.append(enriched)
    return enriched_rows


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[3]
    ranked_path = workspace_root / args.ranked_samples
    gsm8k_path = workspace_root / args.gsm8k_source
    wikitext2_path = workspace_root / args.wikitext2_source
    out_dir = workspace_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ranked_samples = json.loads(ranked_path.read_text(encoding="utf-8"))
    ranked_samples = sorted(ranked_samples, key=lambda row: float(row[args.metric]), reverse=True)
    gsm8k_rows = read_jsonl(gsm8k_path)
    gsm8k_by_raw_index = {int(row["raw_index"]): row for row in gsm8k_rows}
    wikitext2_rows = read_jsonl(wikitext2_path)[: args.nsamples]

    total_ranked = len(ranked_samples)
    if args.nsamples > total_ranked:
        raise ValueError(f"Requested {args.nsamples} samples, but only found {total_ranked} ranked GSM8K rows.")
    mid_start = max(0, min(total_ranked - args.nsamples, total_ranked // 2 - args.nsamples // 2))

    subsets = {
        "gsm8k_high": ranked_samples[: args.nsamples],
        "gsm8k_mid": ranked_samples[mid_start : mid_start + args.nsamples],
        "gsm8k_low": ranked_samples[-args.nsamples :],
    }

    manifest: dict[str, Any] = {
        "selection_strategy": {
            "metric": args.metric,
            "nsamples": args.nsamples,
            "high": "top 128 by weighted correlation to the WikiText2 anchor",
            "mid": f"128-sample window centered around the global median score starting at sorted index {mid_start}",
            "low": "bottom 128 by weighted correlation to the WikiText2 anchor",
            "control": "original WikiText2 128x512 calibration set reused as-is",
        },
        "source_files": {
            "ranked_samples": str(ranked_path),
            "gsm8k_source": str(gsm8k_path),
            "wikitext2_source": str(wikitext2_path),
        },
        "datasets": {},
    }

    for subset_name, ranked_rows in subsets.items():
        enriched_rows = enrich_ranked_subset(subset_name, ranked_rows, gsm8k_by_raw_index, args.metric)
        subset_path = out_dir / f"{subset_name}_128x512.jsonl"
        write_jsonl(subset_path, enriched_rows)
        subset_summary = summarize_rows(enriched_rows, args.metric)
        subset_summary["path"] = str(subset_path)
        manifest["datasets"][subset_name] = subset_summary

    wikitext2_enriched = enrich_wikitext2_rows(wikitext2_rows)
    wikitext2_subset_path = out_dir / "wikitext2_128x512.jsonl"
    write_jsonl(wikitext2_subset_path, wikitext2_enriched)
    wikitext2_summary = summarize_rows(wikitext2_enriched, args.metric)
    wikitext2_summary["path"] = str(wikitext2_subset_path)
    manifest["datasets"]["wikitext2"] = wikitext2_summary

    manifest_path = out_dir / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"manifest": str(manifest_path), "datasets": list(manifest["datasets"].keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()