"""Prepare physically separated PEX-AQCT train segments.

PEX uses construction rows 4--6, calibration rows 7--8, and a fresh held-out
audit split at logical rows 11--12.  The preparer only writes files and hashes;
downstream freeze code must bind the audit hashes before any audit tensor is
loaded.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file


CONSTRUCTION_LOGICAL_SEGMENTS = (4, 5, 6)
CALIBRATION_LOGICAL_SEGMENTS = (7, 8)
AUDIT_LOGICAL_SEGMENTS = (11, 12)
SEQLEN = 2048
MIN_ROWS = max(AUDIT_LOGICAL_SEGMENTS) + 1
PROTOCOL = "pareto_certified_exchange_aqct"
PROTOCOL_REPORT = "report/pareto_certified_exchange_aqct_protocol_20260914-223000.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def _load_input_ids(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("source safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.long, torch.int64, torch.int32):
        raise ValueError("source input_ids must be integer typed")
    ids = ids.long().cpu().contiguous()
    validate_source_input_ids(ids)
    return ids


def validate_source_input_ids(input_ids: torch.Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] < MIN_ROWS or input_ids.shape[1] != SEQLEN:
        raise ValueError("PEX source input_ids must have shape [at least 13, 2048]")


def split_pex_aqct_segments(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    validate_source_input_ids(input_ids)
    return {
        "construction": input_ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)].clone().contiguous(),
        "calibration": input_ids[list(CALIBRATION_LOGICAL_SEGMENTS)].clone().contiguous(),
        "audit": input_ids[list(AUDIT_LOGICAL_SEGMENTS)].clone().contiguous(),
    }


def write_split_outputs(
    *,
    input_ids: torch.Tensor,
    output: Path,
    anchor_tokenizer: str,
    source: str,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    splits = split_pex_aqct_segments(input_ids)
    rows: dict[str, Mapping[str, Any]] = {
        "construction": {
            "logical_segments": list(CONSTRUCTION_LOGICAL_SEGMENTS),
            "filename": "construction_4_6.safetensors",
        },
        "calibration": {
            "logical_segments": list(CALIBRATION_LOGICAL_SEGMENTS),
            "filename": "calibration_7_8.safetensors",
        },
        "audit": {
            "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
            "filename": "audit_11_12.safetensors",
        },
    }
    manifest: dict[str, Any] = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "wikitext/wikitext-2-raw-v1 train",
        "source": source,
        "anchor_tokenizer": anchor_tokenizer,
        "seqlen": SEQLEN,
        "minimum_source_rows": MIN_ROWS,
        "physical_separation": True,
        "source_sha256": sha256_file(Path(__file__)),
    }
    for name, row in rows.items():
        path = output / str(row["filename"])
        save_file({"input_ids": splits[name]}, str(path))
        manifest[name] = {
            "path": str(path),
            "logical_segments": row["logical_segments"],
            "shape": list(splits[name].shape),
            "file_sha256": sha256_file(path),
            "input_ids_tensor_sha256": tensor_sha256(splits[name]),
        }
    manifest_path = output / "pex_aqct_segments_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def tokenize_wikitext_train(anchor: str, *, rows: int = MIN_ROWS) -> torch.Tensor:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(anchor, use_fast=True)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].long()
    needed = rows * SEQLEN
    if encoded.numel() < needed:
        raise ValueError("WikiText train tokenization produced insufficient tokens")
    return encoded[:needed].reshape(rows, SEQLEN).contiguous()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-ids", type=Path, help="safetensors with at least 13 rows of 2048 train token ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor", required=True, help="anchor model/tokenizer used when --input-ids is absent")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ids = _load_input_ids(args.input_ids) if args.input_ids is not None else tokenize_wikitext_train(args.anchor)
    manifest = write_split_outputs(
        input_ids=ids,
        output=args.output,
        anchor_tokenizer=args.anchor,
        source=str(args.input_ids) if args.input_ids is not None else "wikitext/wikitext-2-raw-v1:train",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
