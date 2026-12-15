"""Freeze multiple train-only selector lanes before shared candidate training."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--bir-probe", type=Path)
    parser.add_argument("--transport-selector", type=Path)
    parser.add_argument("--ids-selector", type=Path)
    parser.add_argument("--dcep-bir-selector", type=Path)
    parser.add_argument("--dcep-guard-selector", type=Path)
    parser.add_argument("--lanes", required=True, help="JSON object lane -> ordered block list")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--gpu-bus", required=True)
    parser.add_argument("--gpu-memory-mib", type=int, required=True)
    parser.add_argument("--gpu-utilization-pct", type=int, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source = args.source.resolve()
    anchor = args.anchor.resolve()
    probe = args.probe.resolve()
    lanes = json.loads(args.lanes)
    if not isinstance(lanes, dict) or not lanes:
        raise ValueError("lanes must be a non-empty JSON object")
    lanes = {str(name): [int(value) for value in blocks] for name, blocks in lanes.items()}
    for name, blocks in lanes.items():
        if len(blocks) != 6 or len(set(blocks)) != 6 or any(block < 0 or block >= 40 for block in blocks):
            raise ValueError(f"lane {name} must contain six unique block IDs in [0,40)")
    probe_payload = json.loads(probe.read_text(encoding="utf-8"))
    if [int(value) for value in probe_payload.get("selected_blocks", [])] != lanes.get("dcep_sketch", []):
        raise ValueError("DCEP lane does not match the frozen probe selected_blocks")
    controls = probe_payload.get("controls", {})
    if "bir_only" in lanes:
        if args.bir_probe is None:
            raise ValueError("bir_only lane requires --bir-probe")
        bir_payload = json.loads(args.bir_probe.resolve().read_text(encoding="utf-8"))
        if [int(value) for value in bir_payload.get("selected_blocks", [])] != lanes["bir_only"]:
            raise ValueError("BIR lane does not match BIR probe selected_blocks")
        if bir_payload.get("audit", {}).get("heldout_or_test_read") is not False:
            raise ValueError("BIR probe is not marked train-only")
        for key, expected in (("source", source), ("anchor", anchor)):
            if key in bir_payload and Path(str(bir_payload[key])).resolve() != expected:
                raise ValueError(f"BIR probe {key} path does not match freeze input")
    if "dcep_transport" in lanes:
        if args.transport_selector is None:
            raise ValueError("dcep_transport lane requires --transport-selector")
        transport_payload = json.loads(args.transport_selector.resolve().read_text(encoding="utf-8"))
        if [int(value) for value in transport_payload.get("selected_blocks", [])] != lanes["dcep_transport"]:
            raise ValueError("DCEP-TR lane does not match transport selector output")
        if transport_payload.get("heldout_or_test_read") is not False:
            raise ValueError("DCEP-TR selector is not marked train-only")
    if "dcep_ids" in lanes:
        if args.ids_selector is None:
            raise ValueError("dcep_ids lane requires --ids-selector")
        ids_payload = json.loads(args.ids_selector.resolve().read_text(encoding="utf-8"))
        if [int(value) for value in ids_payload.get("selected_blocks", [])] != lanes["dcep_ids"]:
            raise ValueError("DCEP-IDS lane does not match selector output")
        if ids_payload.get("heldout_or_test_read") is not False:
            raise ValueError("DCEP-IDS selector is not marked train-only")
    if "dcep_bir" in lanes:
        if args.dcep_bir_selector is None:
            raise ValueError("dcep_bir lane requires --dcep-bir-selector")
        bir_payload = json.loads(args.dcep_bir_selector.resolve().read_text(encoding="utf-8"))
        if [int(value) for value in bir_payload.get("selected_blocks", [])] != lanes["dcep_bir"]:
            raise ValueError("DCEP-BIR lane does not match selector output")
        if bir_payload.get("heldout_or_test_read") is not False:
            raise ValueError("DCEP-BIR selector is not marked train-only")
    if "dcep_guard" in lanes:
        if args.dcep_guard_selector is None:
            raise ValueError("dcep_guard lane requires --dcep-guard-selector")
        guard_payload = json.loads(args.dcep_guard_selector.resolve().read_text(encoding="utf-8"))
        if [int(value) for value in guard_payload.get("selected_blocks", [])] != lanes["dcep_guard"]:
            raise ValueError("DCEP decision-guard lane does not match selector output")
        if guard_payload.get("heldout_or_test_read") is not False:
            raise ValueError("DCEP decision-guard selector is not marked train-only")
        for key, expected in (("source", source), ("anchor", anchor)):
            if key in guard_payload and Path(str(guard_payload[key])).resolve() != expected:
                raise ValueError(f"DCEP decision-guard {key} path does not match freeze input")
    for lane, key in (("signed_linear", "signed_linear"), ("local_error", "local_error"), ("riub_proxy", "riub_proxy")):
        if lane in lanes and [int(value) for value in controls.get(key, [])] != lanes[lane]:
            raise ValueError(f"{lane} lane does not match probe control {key}")
    for key, expected in (("source", source), ("anchor", anchor)):
        if key in probe_payload and Path(str(probe_payload[key])).resolve() != expected:
            raise ValueError(f"probe {key} path does not match freeze input")

    run_dir.mkdir(parents=True, exist_ok=True)
    frozen_at = time.time()
    manifest_path = run_dir / "manifest.json"
    union = sorted({block for blocks in lanes.values() for block in blocks})
    manifest = {
        "method": "DCEP multi-selector Qwen3-14B matched K=6 replay",
        "source": str(source),
        "anchor": str(anchor),
        "probe": str(probe),
        "probe_sha256": sha256(probe),
        "lanes": lanes,
        "union_blocks": union,
        "candidate_training_blocks": len(union),
        "selection_frozen_before_candidate_training": True,
        "selection_files_written_before_candidate_training": True,
        "test_metrics_used_for_selection": False,
        "candidate_training": {
            "dataset": "NeelNanda/pile-10k", "seqlen": 2048, "nsamples": 32,
            "batch_size": 4, "iterations_per_block": 50, "bits": 3,
            "group_size": 128, "mode": "loq", "optimizer": "signsgd",
            "seed": 42, "qdq_displacement_budget": 0.1,
        },
        "physical_gpu": args.gpu,
        "gpu_bus_id": args.gpu_bus,
        "prelaunch_memory_mib": args.gpu_memory_mib,
        "prelaunch_utilization_pct": args.gpu_utilization_pct,
        "selection_frozen_at_unix": frozen_at,
    }
    if args.transport_selector is not None:
        transport_selector = args.transport_selector.resolve()
        manifest["transport_selector"] = str(transport_selector)
        manifest["transport_selector_sha256"] = sha256(transport_selector)
    if args.ids_selector is not None:
        ids_selector = args.ids_selector.resolve()
        manifest["ids_selector"] = str(ids_selector)
        manifest["ids_selector_sha256"] = sha256(ids_selector)
    if args.dcep_bir_selector is not None:
        dcep_bir_selector = args.dcep_bir_selector.resolve()
        manifest["dcep_bir_selector"] = str(dcep_bir_selector)
        manifest["dcep_bir_selector_sha256"] = sha256(dcep_bir_selector)
    if args.dcep_guard_selector is not None:
        dcep_guard_selector = args.dcep_guard_selector.resolve()
        manifest["dcep_guard_selector"] = str(dcep_guard_selector)
        manifest["dcep_guard_selector_sha256"] = sha256(dcep_guard_selector)
    if args.bir_probe is not None:
        bir_probe = args.bir_probe.resolve()
        manifest["bir_probe"] = str(bir_probe)
        manifest["bir_probe_sha256"] = sha256(bir_probe)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records = {}
    candidate_path = (run_dir / "candidate").resolve()
    for lane, blocks in lanes.items():
        selection_path = run_dir / lane / "selection.json"
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection = {
            "anchor": str(anchor),
            "candidate": str(candidate_path),
            "accepted_blocks": blocks,
            "selection_basis": "frozen train-only selector/control probe",
            "source_manifest": str(manifest_path),
            "source_manifest_sha256": sha256(manifest_path),
            "frozen_before_candidate_training": True,
            "test_metrics_used_for_selection": False,
            "frozen_at_unix": frozen_at,
        }
        selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        records[lane] = {"path": str(selection_path.resolve()), "sha256": sha256(selection_path), "accepted_blocks": blocks}
    frozen = {
        "method": "pretraining_selection_freeze",
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": sha256(manifest_path),
        "frozen_at_unix": frozen_at,
        "candidate_path": str(candidate_path),
        "candidate_exists_at_freeze": False,
        "lanes": records,
        "selection_changes_allowed_after_freeze": False,
        "test_metrics_used_for_selection": False,
    }
    if args.transport_selector is not None:
        frozen["transport_selector"] = str(args.transport_selector.resolve())
        frozen["transport_selector_sha256"] = sha256(args.transport_selector.resolve())
    if args.ids_selector is not None:
        frozen["ids_selector"] = str(args.ids_selector.resolve())
        frozen["ids_selector_sha256"] = sha256(args.ids_selector.resolve())
    if args.dcep_bir_selector is not None:
        frozen["dcep_bir_selector"] = str(args.dcep_bir_selector.resolve())
        frozen["dcep_bir_selector_sha256"] = sha256(args.dcep_bir_selector.resolve())
    if args.dcep_guard_selector is not None:
        frozen["dcep_guard_selector"] = str(args.dcep_guard_selector.resolve())
        frozen["dcep_guard_selector_sha256"] = sha256(args.dcep_guard_selector.resolve())
    if args.bir_probe is not None:
        frozen["bir_probe"] = str(args.bir_probe.resolve())
        frozen["bir_probe_sha256"] = sha256(args.bir_probe.resolve())
    (run_dir / "frozen_selection_manifest.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"lanes": lanes, "union": union}, ensure_ascii=False))


if __name__ == "__main__":
    main()
