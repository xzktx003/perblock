#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from model_utils import load_tokenizer_and_model
from online_metric_utils import AllBlockTrajectoryScorer, get_dtype, load_jsonl_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute chunk-wise reference trajectory statistics.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--dataset", required=True, help="JSONL file containing calibration texts.")
    parser.add_argument("--out-file", required=True, help="Output reference trajectory JSON.")
    parser.add_argument("--records-file", required=True, help="Output JSONL with per-sample chunk records.")
    parser.add_argument("--chunk-size", type=int, default=128, help="Chunk size used for prefix trajectory.")
    parser.add_argument("--max-samples", type=int, default=-1, help="Maximum number of samples to process.")
    parser.add_argument(
        "--loss-mode",
        default="prefix",
        choices=["prefix", "chunk"],
        help="Use full-prefix loss or last-chunk loss when computing trajectory metrics.",
    )
    parser.add_argument("--strength-std-floor", type=float, default=0.35, help="Minimum std used for log-strength matching.")
    parser.add_argument("--decay-std-floor", type=float, default=0.02, help="Minimum std used for decay matching.")
    parser.add_argument(
        "--coverage-std-floor",
        type=float,
        default=0.002,
        help="Minimum std used for effective-block coverage matching.",
    )
    parser.add_argument(
        "--entropy-std-floor",
        type=float,
        default=0.01,
        help="Minimum std used for entropy-ratio matching.",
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


def normalize_center(matrix: np.ndarray) -> np.ndarray:
    center = matrix.mean(axis=0)
    return center / max(np.linalg.norm(center), 1e-12)


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    records_file = Path(args.records_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    records_file.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl_rows(args.dataset)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=args.chunk_size, loss_mode=args.loss_mode)
    chunk_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    written_records = 0

    try:
        with records_file.open("w", encoding="utf-8") as handle:
            for sample_index, row in enumerate(rows):
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                token_ids = tokenizer(text, add_special_tokens=False).input_ids
                if len(token_ids) < args.chunk_size:
                    continue
                max_prefix = len(token_ids) - (len(token_ids) % args.chunk_size)
                for chunk_end in range(args.chunk_size, max_prefix + 1, args.chunk_size):
                    metrics = scorer.compute_prefix_metrics(token_ids[:chunk_end])
                    record = {
                        "sample_index": sample_index,
                        "chunk_end": int(chunk_end),
                        "num_tokens": int(len(token_ids)),
                        "total_strength": float(metrics.total_strength),
                        "log_strength": float(metrics.log_strength),
                        "decay_rate": float(metrics.decay_rate),
                        "entropy_ratio": float(metrics.entropy_ratio),
                        "effective_blocks_ratio": float(metrics.effective_blocks_ratio),
                        "shape_vector": metrics.shape_vector.tolist(),
                        "response_vector": metrics.response_vector.tolist(),
                    }
                    chunk_records[chunk_end].append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written_records += 1
                if (sample_index + 1) % 8 == 0:
                    print(f"processed {sample_index + 1}/{len(rows)} reference sequences", flush=True)

        if not chunk_records:
            raise RuntimeError("No reference chunk records were generated.")

        summary_chunks: list[dict[str, Any]] = []
        for chunk_end in sorted(chunk_records):
            records = chunk_records[chunk_end]
            shape_matrix = np.stack([np.asarray(row["shape_vector"], dtype=np.float64) for row in records], axis=0)
            log_strengths = np.asarray([row["log_strength"] for row in records], dtype=np.float64)
            decay_rates = np.asarray([row["decay_rate"] for row in records], dtype=np.float64)
            effective_blocks = np.asarray([row["effective_blocks_ratio"] for row in records], dtype=np.float64)
            entropy_ratios = np.asarray([row["entropy_ratio"] for row in records], dtype=np.float64)
            summary_chunks.append(
                {
                    "chunk_end": int(chunk_end),
                    "num_samples": len(records),
                    "shape_center": normalize_center(shape_matrix).tolist(),
                    "log_strength_mean": float(log_strengths.mean()),
                    "log_strength_std": float(max(log_strengths.std(), args.strength_std_floor)),
                    "decay_mean": float(decay_rates.mean()),
                    "decay_std": float(max(decay_rates.std(), args.decay_std_floor)),
                    "effective_blocks_ratio_mean": float(effective_blocks.mean()),
                    "effective_blocks_ratio_std": float(
                        max(effective_blocks.std(), args.coverage_std_floor)
                    ),
                    "entropy_ratio_mean": float(entropy_ratios.mean()),
                    "entropy_ratio_std": float(max(entropy_ratios.std(), args.entropy_std_floor)),
                }
            )

        out_payload = {
            "model": args.model,
            "dataset": args.dataset,
            "chunk_size": args.chunk_size,
            "loss_mode": args.loss_mode,
            "std_floors": {
                "strength": args.strength_std_floor,
                "decay": args.decay_std_floor,
                "coverage": args.coverage_std_floor,
                "entropy": args.entropy_std_floor,
            },
            "num_blocks": len(scorer.blocks),
            "num_reference_sequences": len(rows),
            "num_chunk_records": written_records,
            "chunks": summary_chunks,
        }
        out_file.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        scorer.close()


if __name__ == "__main__":
    main()