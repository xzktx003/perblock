"""Prepare physically separated RSE-AQCT WikiText-2 test segments.

RSE uses a fresh contiguous WikiText-2 test token stream:

* proposal: logical segment 13, shape [1, 2048]
* construction: logical segments 14/15, shape [2, 2048]
* calibration: logical segments 16/17, shape [2, 2048]
* audit: logical segments 18/19, shape [2, 2048]

This tool is CPU-only.  It writes split safetensors plus a manifest that
precommits file and tensor SHA256 values, including held-out audit 18/19.  It
does not load any old audit data and does not run a model.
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


PROPOSAL_LOGICAL_SEGMENTS = (13,)
CONSTRUCTION_LOGICAL_SEGMENTS = (14, 15)
CALIBRATION_LOGICAL_SEGMENTS = (16, 17)
AUDIT_LOGICAL_SEGMENTS = (18, 19)
SEQLEN = 2048
MIN_ROWS = max(AUDIT_LOGICAL_SEGMENTS) + 1
PROTOCOL = "reached_state_exchange_aqct"
PROTOCOL_REPORT = "report/reached_state_exchange_aqct_protocol_20260914-231928.md"
DATASET = "wikitext/wikitext-2-raw-v1 test"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def _load_input_ids(path: Path) -> torch.Tensor:
    ids = _read_input_ids(path)
    validate_source_input_ids(ids)
    return ids


def _read_input_ids(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("source safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.long, torch.int64, torch.int32):
        raise ValueError("source input_ids must be integer typed")
    return ids.long().cpu().contiguous()


def validate_source_input_ids(input_ids: torch.Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] < MIN_ROWS or input_ids.shape[1] != SEQLEN:
        raise ValueError("RSE source input_ids must have shape [at least 20, 2048]")


def split_rse_segments(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    validate_source_input_ids(input_ids)
    return {
        "proposal": input_ids[list(PROPOSAL_LOGICAL_SEGMENTS)].clone().contiguous(),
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
    splits = split_rse_segments(input_ids)
    rows: dict[str, Mapping[str, Any]] = {
        "proposal": {
            "logical_segments": list(PROPOSAL_LOGICAL_SEGMENTS),
            "filename": "proposal_13.safetensors",
        },
        "construction": {
            "logical_segments": list(CONSTRUCTION_LOGICAL_SEGMENTS),
            "filename": "construction_14_15.safetensors",
        },
        "calibration": {
            "logical_segments": list(CALIBRATION_LOGICAL_SEGMENTS),
            "filename": "calibration_16_17.safetensors",
        },
        "audit": {
            "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
            "filename": "audit_18_19.safetensors",
        },
    }
    manifest: dict[str, Any] = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET,
        "source": source,
        "anchor_tokenizer": anchor_tokenizer,
        "seqlen": SEQLEN,
        "minimum_source_rows": MIN_ROWS,
        "continuous_token_stream": True,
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
    manifest_path = output / "rse_segments_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def validate_rse_manifest(path: Path, *, anchor: str | None = None, verify_files: bool = True) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("RSE manifest protocol mismatch")
    if manifest.get("protocol_report") != PROTOCOL_REPORT:
        raise ValueError("RSE manifest protocol report mismatch")
    if manifest.get("dataset") != DATASET or int(manifest.get("seqlen", -1)) != SEQLEN:
        raise ValueError("RSE manifest dataset/seqlen mismatch")
    if manifest.get("continuous_token_stream") is not True or manifest.get("physical_separation") is not True:
        raise ValueError("RSE manifest must assert continuous stream and physical separation")
    if manifest.get("source_sha256") != sha256_file(Path(__file__)):
        raise ValueError("RSE manifest preparer source hash mismatch")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("RSE manifest anchor/tokenizer mismatch")
    expected = {
        "proposal": (list(PROPOSAL_LOGICAL_SEGMENTS), [1, SEQLEN]),
        "construction": (list(CONSTRUCTION_LOGICAL_SEGMENTS), [2, SEQLEN]),
        "calibration": (list(CALIBRATION_LOGICAL_SEGMENTS), [2, SEQLEN]),
        "audit": (list(AUDIT_LOGICAL_SEGMENTS), [2, SEQLEN]),
    }
    for name, (segments, shape) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"RSE manifest missing {name}")
        if section.get("logical_segments") != segments or section.get("shape") != shape:
            raise ValueError(f"RSE manifest invalid {name} split")
        if not _is_sha256(section.get("file_sha256")):
            raise ValueError(f"RSE manifest invalid {name} file hash")
        if not _is_sha256(section.get("input_ids_tensor_sha256")):
            raise ValueError(f"RSE manifest invalid {name} tensor hash")
        if verify_files:
            split_path = Path(str(section.get("path", "")))
            if sha256_file(split_path) != section["file_sha256"]:
                raise ValueError(f"RSE manifest {name} file hash mismatch")
            tensor = _read_input_ids(split_path)
            if list(tensor.shape) != shape or tensor_sha256(tensor) != section["input_ids_tensor_sha256"]:
                raise ValueError(f"RSE manifest {name} tensor hash mismatch")
    return manifest


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def tokenize_wikitext_test(anchor: str, *, rows: int = MIN_ROWS) -> torch.Tensor:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(anchor, use_fast=True)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].long()
    needed = rows * SEQLEN
    if encoded.numel() < needed:
        raise ValueError("WikiText test tokenization produced insufficient tokens")
    return encoded[:needed].reshape(rows, SEQLEN).contiguous()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-ids", type=Path, help="safetensors with at least 20 rows of 2048 test token ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor", required=True, help="anchor model/tokenizer used when --input-ids is absent")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ids = _load_input_ids(args.input_ids) if args.input_ids is not None else tokenize_wikitext_test(args.anchor)
    manifest = write_split_outputs(
        input_ids=ids,
        output=args.output,
        anchor_tokenizer=args.anchor,
        source=str(args.input_ids) if args.input_ids is not None else "wikitext/wikitext-2-raw-v1:test",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
