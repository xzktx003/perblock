"""Export the immutable 128+128 DSST pilot reference patch.

The patch is intentionally small: it contains the inherited ``base_k0`` 128
transports and the frozen confirmation ``asre_k16`` 128 transports as full
``PackedTransport`` records.  It is the only transport source the streaming
pilot runner needs; the runner must not read the original 16k candidate banks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation import select_anchor_safe_reached_confirmation_aqct as confirmation
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates


PROTOCOL = "dsst_reference_patch"
PROTOCOL_REPORT = "report/dsst_streaming_onpolicy_pilot_protocol_20260915-141407.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return confirmation.bcrse.sha256_file(path)


def source_hashes() -> dict[str, str]:
    return {
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "patch_exporter_source_sha256": sha256_file(Path(__file__)),
        "confirmation_selector_source_sha256": sha256_file(Path(confirmation.__file__)),
    }


def extract_patch(selection_dir: Path, base_candidates: Path) -> dict[str, Any]:
    frozen, frozen_sha, receipt = confirmation.load_confirmation_frozen(selection_dir)
    if sha256_file(base_candidates) != frozen.get("base_candidates_sha256"):
        raise ValueError("base candidates hash mismatch")
    if frozen.get("base_candidates") and Path(str(frozen["base_candidates"])).resolve() != base_candidates.resolve():
        raise ValueError("base candidates path mismatch")
    chosen = frozen.get("chosen", {}).get("asre", {})
    if chosen.get("label") != "asre_k16" or int(chosen.get("k", -1)) != 16:
        raise ValueError("DSST reference patch requires frozen chosen asre_k16")
    selections = frozen.get("selections", {})
    base_ids = [str(item) for item in selections.get("base_k0", {}).get("transport_ids", [])]
    asre_ids = [str(item) for item in selections.get("asre_k16", {}).get("transport_ids", [])]
    if len(base_ids) != 128 or len(set(base_ids)) != 128:
        raise ValueError("base_k0 must contain 128 unique transports")
    if len(asre_ids) != 128 or len(set(asre_ids)) != 128:
        raise ValueError("asre_k16 must contain 128 unique transports")
    source_candidates = load_v1_candidates(base_candidates)
    by_id = {candidate.id: candidate for candidate in source_candidates}
    missing = [candidate_id for candidate_id in set(base_ids).union(asre_ids) if candidate_id not in by_id]
    if missing:
        raise ValueError(f"reference patch ids missing from base candidate bank: {missing[:3]}")
    base_records = [by_id[candidate_id].to_dict() for candidate_id in base_ids]
    asre_records = [by_id[candidate_id].to_dict() for candidate_id in asre_ids]
    return {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "selection_dir": str(selection_dir),
        "frozen_selection_sha256": frozen_sha,
        "freeze_receipt_sha256": sha256_file(selection_dir / "freeze_receipt.json"),
        "score_bank_sha256": frozen.get("score_bank_sha256"),
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": sha256_file(base_candidates),
        "anchor": frozen.get("anchor"),
        "source_manifest": frozen.get("source_manifest"),
        "source_manifest_sha256": frozen.get("source_manifest_sha256"),
        "input_manifest": frozen.get("input_manifest"),
        "input_manifest_sha256": frozen.get("input_manifest_sha256"),
        "chosen_asre": dict(chosen),
        "base_k0": {"transport_ids": base_ids, "transports": base_records},
        "old_asre_k16": {"transport_ids": asre_ids, "transports": asre_records},
        "counts": {
            "base_transport_count": len(base_records),
            "old_asre_transport_count": len(asre_records),
            "source_bank_records_read": len(source_candidates),
            "source_bank_records_materialized": len(source_candidates),
            "patch_transport_records_written": len(base_records) + len(asre_records),
            "checkpoint_exports": 0,
        },
        "source_hashes": source_hashes(),
        "confirmation_receipt_protocol": receipt.get("protocol"),
    }


def command_export(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    patch = extract_patch(args.selection_dir, args.base_candidates)
    args.output.mkdir(parents=True, exist_ok=False)
    patch_path = args.output / "reference_patch.json"
    write_json(patch_path, patch)
    receipt = {
        "protocol": PROTOCOL,
        "reference_patch_sha256": sha256_file(patch_path),
        "created_at": utc_now(),
        "selection_dir": str(args.selection_dir),
        "frozen_selection_sha256": patch["frozen_selection_sha256"],
        "base_candidates_sha256": patch["base_candidates_sha256"],
        "source_manifest_sha256": patch.get("source_manifest_sha256"),
        "input_manifest_sha256": patch.get("input_manifest_sha256"),
        **source_hashes(),
    }
    write_json(args.output / "reference_patch_receipt.json", receipt)
    return patch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = command_export(args)
    print(json.dumps({"output": str(args.output), "counts": payload["counts"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
