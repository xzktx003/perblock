#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize existing calibration sources into reusable JSONL baselines.")
    parser.add_argument(
        "--source-dir",
        default="calib_dataset_128samples_512seqlen",
        help="Directory containing historical calibration json/jsonl files.",
    )
    parser.add_argument(
        "--out-dir",
        default="research/research-20260403/data/existing_calibration_sets",
        help="Output directory for normalized JSONL files.",
    )
    parser.add_argument(
        "--mix-samples-per-source",
        type=int,
        default=32,
        help="Number of samples drawn from each legacy source when building the mixed 128-sample baseline.",
    )
    parser.add_argument("--seed", type=int, default=20260403, help="Sampling seed for the mixed baseline.")
    return parser.parse_args()


def read_rows(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise RuntimeError(f"Expected list payload in {path}")
        return payload

    rows: list[Any] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def normalize_text_rows(rows: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, str):
            text = row.strip()
        elif isinstance(row, dict):
            text = str(row.get("text", "")).strip()
        else:
            text = ""
        if text:
            normalized.append({"text": text})
    if not normalized:
        raise RuntimeError("No usable text rows were found.")
    return normalized


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_files = {
        "gpqa": source_dir / "gpqa_calib.json",
        "gsm8k_train": source_dir / "gsm8k_train_calib.json",
        "humaneval": source_dir / "humaneval_calib.json",
        "mmlu_val": source_dir / "mmlu_val_calib.json",
    }

    normalized_sets: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {
        "source_dir": str(source_dir.resolve()),
        "seed": args.seed,
        "mix_samples_per_source": args.mix_samples_per_source,
        "files": {},
    }

    for name, path in source_files.items():
        normalized_rows = normalize_text_rows(read_rows(path))
        normalized_sets[name] = normalized_rows
        out_file = out_dir / f"existing_{name}_128x512.jsonl"
        write_jsonl(out_file, normalized_rows)
        manifest["files"][name] = {
            "source_path": str(path.resolve()),
            "normalized_path": str(out_file.resolve()),
            "num_rows": len(normalized_rows),
        }

    mixed_rows: list[dict[str, Any]] = []
    rng = random.Random(args.seed)
    mixed_counts: dict[str, int] = {}
    for name, rows in normalized_sets.items():
        if len(rows) < args.mix_samples_per_source:
            raise RuntimeError(
                f"Source {name} only has {len(rows)} rows, fewer than requested {args.mix_samples_per_source}."
            )
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        selected = [dict(rows[index], source=name) for index in indices[: args.mix_samples_per_source]]
        mixed_rows.extend(selected)
        mixed_counts[name] = len(selected)

    mixed_out_file = out_dir / "existing_mix4_128x512.jsonl"
    write_jsonl(mixed_out_file, mixed_rows)
    manifest["mixed"] = {
        "normalized_path": str(mixed_out_file.resolve()),
        "num_rows": len(mixed_rows),
        "source_counts": mixed_counts,
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()