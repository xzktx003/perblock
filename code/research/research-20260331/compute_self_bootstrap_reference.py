#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from intrinsic_metric_utils import AllBlockTrajectoryScorer, compute_prediction_profile, get_dtype, load_jsonl_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute self-bootstrap trajectory reference statistics.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--dataset", required=True, help="JSONL file containing self-generated warmup texts.")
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
    parser.add_argument(
        "--typicality-std-floor",
        type=float,
        default=0.08,
        help="Minimum std used for mean token typicality-gap matching.",
    )
    parser.add_argument("--logprob-std-floor", type=float, default=0.12, help="Minimum std used for prefix logprob matching.")
    parser.add_argument(
        "--token-entropy-std-floor",
        type=float,
        default=0.12,
        help="Minimum std used for prefix predictive-entropy matching.",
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


def normalize_center(matrix: np.ndarray) -> np.ndarray:
    center = matrix.mean(axis=0)
    return center / max(np.linalg.norm(center), 1e-12)


def sequence_token_ids(row: dict[str, Any], tokenizer) -> list[int]:
    token_ids = row.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return [int(token_id) for token_id in token_ids]
    text = str(row.get("text", ""))
    if not text:
        raise RuntimeError("Row does not contain usable token_ids or text.")
    return tokenizer(text, add_special_tokens=False).input_ids


def mean_prefix(values: np.ndarray, prefix_length: int) -> float:
    if prefix_length <= 1 or values.size == 0:
        return 0.0
    usable = values[: prefix_length - 1]
    return float(np.mean(usable)) if usable.size else 0.0


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    records_file = Path(args.records_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    records_file.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl_rows(args.dataset)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=get_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    scorer = AllBlockTrajectoryScorer(model=model, chunk_size=args.chunk_size, loss_mode=args.loss_mode)
    chunk_records: dict[int, list[dict[str, Any]]] = defaultdict(list)

    try:
        with records_file.open("w", encoding="utf-8") as handle:
            for sample_index, row in enumerate(rows):
                token_ids = sequence_token_ids(row, tokenizer)
                if len(token_ids) % args.chunk_size != 0:
                    raise RuntimeError(
                        f"Token length {len(token_ids)} is not divisible by chunk_size={args.chunk_size}"
                    )
                profile = compute_prediction_profile(model, token_ids)
                sample_chunk_records: list[dict[str, Any]] = []
                for chunk_end in range(args.chunk_size, len(token_ids) + 1, args.chunk_size):
                    metrics = scorer.compute_prefix_metrics(token_ids[:chunk_end])
                    record = {
                        "sample_index": int(sample_index),
                        "chunk_end": int(chunk_end),
                        "shape_vector": metrics.shape_vector.tolist(),
                        "log_strength": float(metrics.log_strength),
                        "decay_rate": float(metrics.decay_rate),
                        "effective_blocks_ratio": float(metrics.effective_blocks_ratio),
                        "entropy_ratio": float(metrics.entropy_ratio),
                        "typicality_gap": mean_prefix(profile["token_typicality_gaps"], chunk_end),
                        "prefix_logprob_mean": mean_prefix(profile["token_log_probs"], chunk_end),
                        "prefix_entropy_mean": mean_prefix(profile["token_entropies"], chunk_end),
                    }
                    chunk_records[chunk_end].append(record)
                    sample_chunk_records.append(record)
                handle.write(
                    json.dumps(
                        {
                            "sample_index": int(sample_index),
                            "num_tokens": int(len(token_ids)),
                            "text_preview": str(row.get("text", ""))[:200],
                            "chunk_records": sample_chunk_records,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        reference_chunks: list[dict[str, Any]] = []
        for chunk_end in sorted(chunk_records):
            records = chunk_records[chunk_end]
            shape_matrix = np.asarray([record["shape_vector"] for record in records], dtype=np.float64)
            reference_chunks.append(
                {
                    "chunk_end": int(chunk_end),
                    "shape_center": normalize_center(shape_matrix).tolist(),
                    "log_strength_mean": float(np.mean([record["log_strength"] for record in records])),
                    "log_strength_std": float(max(np.std([record["log_strength"] for record in records]), args.strength_std_floor)),
                    "decay_mean": float(np.mean([record["decay_rate"] for record in records])),
                    "decay_std": float(max(np.std([record["decay_rate"] for record in records]), args.decay_std_floor)),
                    "effective_blocks_ratio_mean": float(np.mean([record["effective_blocks_ratio"] for record in records])),
                    "effective_blocks_ratio_std": float(
                        max(np.std([record["effective_blocks_ratio"] for record in records]), args.coverage_std_floor)
                    ),
                    "entropy_ratio_mean": float(np.mean([record["entropy_ratio"] for record in records])),
                    "entropy_ratio_std": float(max(np.std([record["entropy_ratio"] for record in records]), args.entropy_std_floor)),
                    "typicality_gap_mean": float(np.mean([record["typicality_gap"] for record in records])),
                    "typicality_gap_std": float(
                        max(np.std([record["typicality_gap"] for record in records]), args.typicality_std_floor)
                    ),
                    "prefix_logprob_mean": float(np.mean([record["prefix_logprob_mean"] for record in records])),
                    "prefix_logprob_std": float(
                        max(np.std([record["prefix_logprob_mean"] for record in records]), args.logprob_std_floor)
                    ),
                    "prefix_entropy_mean": float(np.mean([record["prefix_entropy_mean"] for record in records])),
                    "prefix_entropy_std": float(
                        max(np.std([record["prefix_entropy_mean"] for record in records]), args.token_entropy_std_floor)
                    ),
                }
            )

        payload = {
            "model": args.model,
            "dataset": args.dataset,
            "num_samples": len(rows),
            "chunk_size": args.chunk_size,
            "num_blocks": len(scorer.blocks),
            "loss_mode": args.loss_mode,
            "chunks": reference_chunks,
        }
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        scorer.close()


if __name__ == "__main__":
    main()