"""Run the CPC-LazyTCAP train-only gate and one exact TCAP probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(command: list[str]) -> None:
    print("command=", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--raw-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="cpc_lazytcap_adaptive")
    parser.add_argument("--exact-k", type=int, default=4)
    parser.add_argument("--min-budget", type=int, default=4)
    parser.add_argument("--max-budget", type=int, default=8)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.25)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--coverage-threshold", type=float, default=0.90)
    parser.add_argument("--depth-strata", type=int, default=4)
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.raw_probe):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    if args.exact_k <= 0 or args.min_budget < args.exact_k or args.max_budget < args.min_budget:
        raise SystemExit("require max_budget >= min_budget >= exact_k > 0")

    frozen_dir = args.run_dir / "frozen"
    lane_dir = args.run_dir / "exact" / args.lane
    frozen_dir.mkdir(parents=True)
    lane_dir.mkdir(parents=True)
    clean_probe = frozen_dir / "clean_probe.json"
    selector_path = frozen_dir / "selector.json"
    freeze_path = frozen_dir / "freeze_manifest.json"
    exact_path = lane_dir / "probe.json"
    candidate_root = lane_dir / "combined"

    raw_payload = _load(args.raw_probe)
    raw_payload.pop("historical_positive_recall_posthoc", None)
    raw_payload["provenance_cleaned_for_selector"] = True
    raw_payload["selection_inputs_allowed"] = [
        "scores.score",
        "scores.standard_error",
        "scores.modules",
        "train-only block_linear_displacement_gain/residual_norm/cotangent_norm",
    ]
    clean_probe.write_text(
        json.dumps(raw_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    selector_command = [
        sys.executable,
        str(Path(__file__).with_name("select_confidence_pareto_cover_lazytcap.py")),
        "--probe",
        str(clean_probe),
        "--output",
        str(selector_path),
        "--exact-k",
        str(args.exact_k),
        "--min-budget",
        str(args.min_budget),
        "--max-budget",
        str(args.max_budget),
        "--confidence-z",
        str(args.confidence_z),
        "--uncertainty-penalty",
        str(args.uncertainty_penalty),
        "--epsilon",
        str(args.epsilon),
        "--coverage-threshold",
        str(args.coverage_threshold),
        "--depth-strata",
        str(args.depth_strata),
    ]
    _run(selector_command)
    selector = _load(selector_path)
    blocks = sorted(int(block) for block in selector["selected_blocks"])
    if not args.exact_k <= len(blocks) <= args.max_budget:
        raise SystemExit(f"invalid adaptive CPC budget {blocks}")
    if selector.get("heldout_or_test_read") is not False:
        raise SystemExit("selector read held-out/test data")
    if selector.get("selection_split") != "train":
        raise SystemExit("selector is not train-only")
    if selector.get("quality_metrics_read") is not False:
        raise SystemExit("selector consumed quality metrics")

    freeze = {
        "method": "RAUBA-CPC-LazyTCAP",
        "lane": args.lane,
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "clean_probe": str(clean_probe.resolve()),
        "clean_probe_sha256": _sha256(clean_probe),
        "raw_probe": str(args.raw_probe.resolve()),
        "raw_probe_sha256": _sha256(args.raw_probe),
        "selector": str(selector_path.resolve()),
        "selector_sha256": _sha256(selector_path),
        "frozen_candidate_blocks": blocks,
        "adaptive_shortlist_budget": len(blocks),
        "exact_k": args.exact_k,
        "selector_hyperparameters": {
            "min_budget": args.min_budget,
            "max_budget": args.max_budget,
            "confidence_z": args.confidence_z,
            "uncertainty_penalty": args.uncertainty_penalty,
            "epsilon": args.epsilon,
            "coverage_threshold": args.coverage_threshold,
            "depth_strata": args.depth_strata,
        },
        "candidate_exists_at_freeze": False,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "selection_frozen_before_exact_probe": True,
        "selection_rule": selector["objective_formula"],
        "materialization_rule": "only exact selected top-K; do not materialize the frozen shortlist",
        "frozen_at_unix": time.time(),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exact_command = [
        sys.executable,
        "-u",
        "-m",
        "research_propagation.probe_tcap_suffix_counterfactual",
        "--source",
        str(args.source),
        "--anchor",
        str(args.anchor),
        "--output",
        str(exact_path),
        "--segments",
        "4",
        "--blocks",
        ",".join(str(block) for block in blocks),
        "--seqlen",
        "2048",
        "--k",
        str(args.exact_k),
        "--bits",
        "3",
        "--group-size",
        "128",
        "--trust-remote-code",
        "--materialize-selected-candidate-root",
        str(candidate_root),
    ]
    _run(exact_command)
    exact = _load(exact_path)
    if exact["configuration"]["probed_blocks"] != blocks:
        raise SystemExit("exact probe does not match frozen CPC shortlist")
    if exact["audit"].get("selected_candidate_materialized") is not True:
        raise SystemExit("selected candidate was not materialized")
    selected = sorted(int(block) for block in exact["selected_blocks"])
    materialized = sorted(int(block) for block in exact["audit"].get("materialized_blocks", []))
    if selected != materialized or not set(selected).issubset(blocks):
        raise SystemExit("exact selected/materialized audit mismatch")

    raw_seconds = float(_load(args.raw_probe)["timing"]["elapsed_seconds"])
    exact_seconds = float(exact["cost"]["elapsed_seconds"])
    lane_summary = {
        "method": "RAUBA-CPC-LazyTCAP",
        "lane": args.lane,
        "frozen_blocks": blocks,
        "exact_selected_blocks": selected,
        "materialized_blocks": materialized,
        "exact_probe": str(exact_path.resolve()),
        "candidate": str(candidate_root.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "cost": {
            "reused_train_probe_seconds": raw_seconds,
            "exact_probe_seconds": exact_seconds,
            "charged_preparation_seconds": raw_seconds + exact_seconds,
            "exact_probe_blocks": len(blocks),
            "candidate_checkpoints_written_at_selection": 0,
        },
        "recorded_at_unix": time.time(),
    }
    (lane_dir / "result_summary.json").write_text(
        json.dumps(lane_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = {
        "method": "RAUBA-CPC-LazyTCAP",
        "status": "complete",
        "lane": args.lane,
        "frozen_candidate_blocks": blocks,
        "adaptive_shortlist_budget": len(blocks),
        "exact_selected_blocks": selected,
        "materialized_blocks": materialized,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "lanes": [lane_summary],
        "recorded_at_unix": time.time(),
    }
    (args.run_dir / "result_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
