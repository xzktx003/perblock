#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from model_utils import build_device_map, prepare_tokenizer, read_model_type


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a model with GPTQModel using a local calibration dataset.")
    parser.add_argument("--model", required=True, help="Base model path.")
    parser.add_argument("--dataset", required=True, help="Calibration dataset path (json or jsonl).")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument("--bits", type=int, default=4, help="GPTQ bit width.")
    parser.add_argument("--group-size", type=int, default=128, help="GPTQ group size.")
    parser.add_argument("--batch-size", type=int, default=1, help="Calibration batch size.")
    parser.add_argument(
        "--calibration-dataset-concat-size",
        type=int,
        default=None,
        help="Optional concat size passed to GPTQModel.quantize.",
    )
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def load_json_dataset(path: str | Path) -> Any:
    dataset_path = Path(path)
    if dataset_path.suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with dataset_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def normalize_calibration_dataset(raw_rows: Any, tokenizer) -> list[dict[str, list[int]]]:
    if not isinstance(raw_rows, list):
        raise RuntimeError("Calibration dataset must decode to a JSON array or JSONL row list.")

    normalized: list[dict[str, list[int]]] = []

    def append_tokenized(input_ids: list[int]) -> None:
        if not input_ids:
            return
        normalized.append(
            {
                "input_ids": [int(token_id) for token_id in input_ids],
                "attention_mask": [1] * len(input_ids),
            }
        )

    for row in raw_rows:
        if isinstance(row, str):
            tokenized = tokenizer(row, add_special_tokens=False)
            append_tokenized(tokenized["input_ids"])
            continue
        if not isinstance(row, dict):
            continue
        token_ids = row.get("token_ids")
        if isinstance(token_ids, list) and token_ids:
            append_tokenized(token_ids)
            continue
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            tokenized = tokenizer(text, add_special_tokens=False)
            append_tokenized(tokenized["input_ids"])

    if not normalized:
        raise RuntimeError("No usable calibration samples were found in the dataset file.")
    return normalized


def main() -> None:
    args = parse_args()
    model_type = read_model_type(args.model)
    if model_type == "qwen3_5":
        raise RuntimeError("GPTQModel in calib_bench does not support qwen3_5 yet. Run AutoRound-only for this model.")

    from gptqmodel import GPTQModel, QuantizeConfig, __version__ as gptqmodel_version
    from transformers import AutoTokenizer

    raw_rows = load_json_dataset(args.dataset)
    tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    )
    calibration_dataset = normalize_calibration_dataset(raw_rows, tokenizer)

    quantize_config = QuantizeConfig(bits=args.bits, group_size=args.group_size)
    model = GPTQModel.load(
        args.model,
        quantize_config=quantize_config,
        device_map=build_device_map(args.device),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    quant_log = model.quantize(
        calibration_dataset=calibration_dataset,
        calibration_dataset_concat_size=args.calibration_dataset_concat_size,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(output_dir), meta_quantizer=f"research-20260403-gptqmodel:{gptqmodel_version}")
    metadata = {
        "model": args.model,
        "dataset": args.dataset,
        "bits": args.bits,
        "group_size": args.group_size,
        "batch_size": args.batch_size,
        "device": args.device,
        "gptqmodel_version": gptqmodel_version,
        "quant_log": quant_log,
    }
    (output_dir / "research_20260403_gptq_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()