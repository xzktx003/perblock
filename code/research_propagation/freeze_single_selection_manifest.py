"""Write a hash-bound, pre-training single-lane selection manifest."""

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
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--gpu-bus", required=True)
    parser.add_argument("--gpu-memory-mib", type=int, required=True)
    parser.add_argument("--gpu-utilization-pct", type=int, required=True)
    parser.add_argument("--blocks", default="35", help="ordered comma-separated frozen block IDs")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source = args.source.resolve()
    anchor = args.anchor.resolve()
    probe = args.probe.resolve()
    try:
        blocks = [int(value.strip()) for value in args.blocks.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("--blocks must be comma-separated integers") from exc
    if not blocks or len(blocks) != len(set(blocks)) or any(block < 0 for block in blocks):
        raise ValueError("--blocks must be non-empty, unique, non-negative integers")
    probe_payload = json.loads(probe.read_text(encoding="utf-8"))
    probe_selected = probe_payload.get("selected_blocks")
    if isinstance(probe_selected, list):
        probe_selected = [int(value) for value in probe_selected]
        if probe_selected[: len(blocks)] != blocks:
            raise ValueError(
                f"frozen blocks {blocks} do not match probe prefix {probe_selected[:len(blocks)]}"
            )
    for key, expected in (("source", source), ("anchor", anchor)):
        if key in probe_payload and Path(str(probe_payload[key])).resolve() != expected:
            raise ValueError(f"probe {key} path does not match freeze input")
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen_at = time.time()
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "method": f"DCEP-Sketch Qwen3-14B K={len(blocks)} quality pilot",
        "source": str(source),
        "anchor": str(anchor),
        "lanes": {"dcep": blocks},
        "union_blocks": sorted(blocks),
        "candidate_training_blocks": len(blocks),
        "selection_frozen_before_candidate_training": True,
        "selection_files_written_before_candidate_training": True,
        "test_metrics_used_for_selection": False,
        "selection_source_probe": str(probe),
        "selection_source_probe_sha256": sha256(probe),
        "candidate_training": {
            "dataset": "NeelNanda/pile-10k",
            "seqlen": 2048,
            "nsamples": 32,
            "batch_size": 4,
            "iterations_per_block": 50,
            "bits": 3,
            "group_size": 128,
            "mode": "loq",
            "optimizer": "signsgd",
            "seed": 42,
            "qdq_displacement_budget": 0.1,
        },
        "evaluation": {
            "wikitext": "test, seqlen=2048",
            "c4": "validation, 128 segments, seqlen=2048",
            "six_tasks": ["ARC-C", "ARC-E", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande"],
        },
        "physical_gpu": args.gpu,
        "gpu_bus_id": args.gpu_bus,
        "prelaunch_memory_mib": args.gpu_memory_mib,
        "prelaunch_utilization_pct": args.gpu_utilization_pct,
        "selection_frozen_at_unix": frozen_at,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    selection_path = run_dir / "dcep" / "selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection = {
        "anchor": str(anchor),
        "candidate": str((run_dir / "candidate").resolve()),
        "accepted_blocks": blocks,
        "selection_basis": "DCEP-Sketch Qwen3-14B Gate-0 train-fold ranking",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256(manifest_path),
        "frozen_before_candidate_training": True,
        "test_metrics_used_for_selection": False,
        "frozen_at_unix": frozen_at,
    }
    selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    frozen = {
        "method": "pretraining_selection_freeze",
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": sha256(manifest_path),
        "frozen_at_unix": frozen_at,
        "candidate_path": str((run_dir / "candidate").resolve()),
        "candidate_exists_at_freeze": False,
        "lanes": {
            "dcep": {
                "path": str(selection_path.resolve()),
                "sha256": sha256(selection_path),
                "accepted_blocks": blocks,
            }
        },
        "selection_changes_allowed_after_freeze": False,
        "test_metrics_used_for_selection": False,
    }
    (run_dir / "frozen_selection_manifest.json").write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"manifest": str(manifest_path), "selection": str(selection_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
