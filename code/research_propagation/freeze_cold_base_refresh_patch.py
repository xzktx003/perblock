#!/usr/bin/env python3
"""Freeze an SCST cold base as a small DSST-compatible reference patch."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from research_propagation.freeze_dsst_reference_patch import PROTOCOL, source_hashes


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    scst = json.loads(args.scst_result.read_text(encoding="utf-8"))
    historical = json.loads(args.historical_patch.read_text(encoding="utf-8"))
    selected_ids = [str(item) for item in scst["cold_core_result"]["selected_ids"]]
    by_id = {str(row["id"]): row for row in scst["streaming_candidates"]}
    if len(selected_ids) != 128 or len(set(selected_ids)) != 128:
        raise ValueError("SCST cold base must contain 128 unique ids")
    missing = [item for item in selected_ids if item not in by_id]
    if missing:
        raise ValueError(f"selected ids missing packed rows: {missing[:3]}")
    base_rows = [by_id[item] for item in selected_ids]
    old = historical["old_asre_k16"]
    now = datetime.now(timezone.utc).isoformat()
    patch = {
        "protocol": PROTOCOL,
        "created_at": now,
        "anchor": scst["anchor"],
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": sha256(args.source_manifest),
        "input_manifest": str(args.input_manifest),
        "input_manifest_sha256": sha256(args.input_manifest),
        "base_k0": {"transport_ids": selected_ids, "transports": base_rows},
        "old_asre_k16": old,
        "counts": {
            "base_transport_count": 128,
            "old_asre_transport_count": 128,
            "patch_transport_records_written": 256,
            "source_bank_records_read": 512,
            "source_bank_records_materialized": 512,
            "checkpoint_exports": 0,
        },
        "cold_base_origin": str(args.scst_result),
        "cold_base_origin_sha256": sha256(args.scst_result),
        "historical_control_origin": str(args.historical_patch),
        "historical_control_origin_sha256": sha256(args.historical_patch),
        "source_hashes": source_hashes(),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    patch_path = args.output / "reference_patch.json"
    write(patch_path, patch)
    receipt = {
        "protocol": PROTOCOL,
        "created_at": now,
        "reference_patch_sha256": sha256(patch_path),
        "source_manifest_sha256": patch["source_manifest_sha256"],
        "input_manifest_sha256": patch["input_manifest_sha256"],
        **source_hashes(),
    }
    write(args.output / "reference_patch_receipt.json", receipt)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scst-result", type=Path, required=True)
    p.add_argument("--historical-patch", type=Path, required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    run(parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
