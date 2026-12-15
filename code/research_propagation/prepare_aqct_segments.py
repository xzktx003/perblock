"""Freeze physically separated WikiText train inputs for the AQCT pilot.

This is data preparation only: no model, gradient, candidate, or selection is
loaded.  The construction program receives only segments 4--6; the audit
program receives a different file containing segments 7--8 after selection is
already frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer


SEQLEN = 2048
CONSTRUCTION_SEGMENTS = (4, 5, 6)
AUDIT_SEGMENTS = (7, 8)


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_aqct_segments(input_ids: torch.Tensor, *, seqlen: int = SEQLEN) -> tuple[torch.Tensor, torch.Tensor]:
    """Return construction and audit tensors without changing token order."""

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must be a single flat token stream")
    if seqlen <= 1:
        raise ValueError("seqlen must exceed one token")
    required = (max(AUDIT_SEGMENTS) + 1) * seqlen
    if input_ids.shape[1] < required:
        raise ValueError("insufficient tokens for AQCT segments 4--8")
    rows = input_ids[:, :required].reshape(max(AUDIT_SEGMENTS) + 1, seqlen)
    construction = rows[list(CONSTRUCTION_SEGMENTS)].long().cpu().contiguous()
    audit = rows[list(AUDIT_SEGMENTS)].long().cpu().contiguous()
    return construction, audit


def write_aqct_segments(
    output: Path,
    *,
    anchor: str,
    construction: torch.Tensor,
    audit: torch.Tensor,
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(output)
    if tuple(construction.shape) != (3, SEQLEN) or tuple(audit.shape) != (2, SEQLEN):
        raise ValueError("AQCT construction/audit tensors must be [3,2048] and [2,2048]")
    output.mkdir(parents=True)
    construction_path = output / "construction_segments_4_5_6.safetensors"
    audit_path = output / "audit_segments_7_8.safetensors"
    save_file({"input_ids": construction.long().contiguous()}, str(construction_path))
    save_file({"input_ids": audit.long().contiguous()}, str(audit_path))
    manifest: dict[str, object] = {
        "scope": "input freeze only; no model or selection was evaluated",
        "anchor_tokenizer": anchor,
        "dataset": "wikitext/wikitext-2-raw-v1 train",
        "seqlen": SEQLEN,
        "construction": {
            "path": str(construction_path),
            "logical_segments": list(CONSTRUCTION_SEGMENTS),
            "shape": list(construction.shape),
            "tensor_sha256": tensor_sha256(construction),
            "file_sha256": file_sha256(construction_path),
        },
        "audit": {
            "path": str(audit_path),
            "logical_segments": list(AUDIT_SEGMENTS),
            "shape": list(audit.shape),
            "tensor_sha256": tensor_sha256(audit),
            "file_sha256": file_sha256(audit_path),
        },
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_at_unix": time.time(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True, help="Tokenizer/model path used by the W3 anchor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(data["text"])
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    construction, audit = split_aqct_segments(tokens)
    result = write_aqct_segments(
        args.output,
        anchor=args.anchor,
        construction=construction,
        audit=audit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
