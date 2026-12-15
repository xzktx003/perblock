"""Run RC2A-ACE adaptive exact acquisition and write an auditable run.

RC2A-ACE freezes a train-only exploitation/reserve queue, evaluates the soft
prefix, and expands only when the exact train-fold positive gate is not met.
The quality runner can consume this directory exactly like a fixed CPC-TCAP
run; no quality or held-out field is read before the freeze boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from research_propagation.run_cpc_tcapsynth import _clean_probe, _load, _run, _sha256


def _write_selector(
    *,
    raw_probe: Path,
    clean_probe: Path,
    selector_path: Path,
    soft_budget: int,
    hard_budget: int,
    confidence_z: float,
    residual_weight: float,
    curvature_weight: float,
) -> dict:
    _clean_probe(raw_probe, clean_probe)
    _run(
        [
            sys.executable,
            str(Path(__file__).with_name("select_rc2a_anytime_policy.py")),
            "--probe",
            str(clean_probe),
            "--output",
            str(selector_path),
            "--soft-budget",
            str(soft_budget),
            "--hard-budget",
            str(hard_budget),
            "--confidence-z",
            str(confidence_z),
            "--residual-weight",
            str(residual_weight),
            "--curvature-weight",
            str(curvature_weight),
        ]
    )
    selector = _load(selector_path)
    if selector.get("selection_split") != "train":
        raise SystemExit("RC2A-ACE selector is not train-only")
    if selector.get("heldout_or_test_read") is not False:
        raise SystemExit("RC2A-ACE selector read held-out/test data")
    if selector.get("quality_metrics_read") is not False:
        raise SystemExit("RC2A-ACE selector consumed quality metrics")
    queue = selector.get("ordered_acquisition_queue")
    if not isinstance(queue, list) or len(queue) != hard_budget:
        raise SystemExit("RC2A-ACE queue does not match hard budget")
    return selector


def _run_adaptive_exact(
    *,
    args: argparse.Namespace,
    selector: dict,
    exact_path: Path,
    candidate_root: Path,
) -> dict:
    command = [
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
        str(args.segments),
        "--seqlen",
        str(args.seqlen),
        "--k",
        str(args.exact_k),
        "--bits",
        str(args.bits),
        "--group-size",
        str(args.group_size),
        "--trust-remote-code",
        "--adaptive-policy",
        str(args.run_dir / "frozen" / "selector.json"),
        "--adaptive-positive-stop",
        "--adaptive-confidence-z",
        "1.0",
        "--materialize-selected-candidate-root",
        str(candidate_root),
    ]
    if args.reuse_probed_candidate_tensors:
        command.append("--reuse-probed-candidate-tensors")
    _run(command)
    exact = _load(exact_path)
    configuration = exact.get("configuration", {})
    adaptive = configuration.get("adaptive_acquisition", {})
    if not adaptive.get("enabled"):
        raise SystemExit("RC2A-ACE exact probe did not enable adaptive acquisition")
    observed = [int(block) for block in adaptive.get("observed_blocks", [])]
    queue = [int(block) for block in selector["ordered_acquisition_queue"]]
    if observed != queue[: len(observed)]:
        raise SystemExit("RC2A-ACE exact probe is not a queue prefix")
    if configuration.get("probed_blocks") != observed:
        raise SystemExit("RC2A-ACE probed block audit mismatch")
    if exact.get("quality_metrics_read") is not False or exact.get("heldout_or_test_read") is not False:
        raise SystemExit("RC2A-ACE exact probe read forbidden quality/held-out fields")
    return exact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--raw-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="rc2a_ace_tcapsynth")
    parser.add_argument("--soft-budget", type=int, default=2)
    parser.add_argument("--hard-budget", type=int, default=3)
    parser.add_argument("--exact-k", type=int, default=3)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--rc2a-residual-weight", type=float, default=1.0)
    parser.add_argument("--rc2a-curvature-weight", type=float, default=2.0)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--reuse-probed-candidate-tensors", action="store_true")
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.raw_probe):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    if args.soft_budget <= 0 or args.hard_budget < args.soft_budget:
        raise SystemExit("require hard_budget >= soft_budget > 0")
    if args.exact_k <= 0 or args.exact_k > args.hard_budget:
        raise SystemExit("require hard_budget >= exact_k > 0")
    if args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("RC2A-ACE uses the four-fold 2048-token exact probe")

    frozen_dir = args.run_dir / "frozen"
    lane_dir = args.run_dir / "exact" / args.lane
    frozen_dir.mkdir(parents=True)
    lane_dir.mkdir(parents=True)
    clean_probe = frozen_dir / "clean_probe.json"
    selector_path = frozen_dir / "selector.json"
    freeze_path = frozen_dir / "freeze_manifest.json"
    exact_path = lane_dir / "probe.json"
    candidate_root = lane_dir / "combined"

    selector = _write_selector(
        raw_probe=args.raw_probe,
        clean_probe=clean_probe,
        selector_path=selector_path,
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
        confidence_z=args.confidence_z,
        residual_weight=args.rc2a_residual_weight,
        curvature_weight=args.rc2a_curvature_weight,
    )
    queue = [int(block) for block in selector["ordered_acquisition_queue"]]
    freeze = {
        "method": selector["method"],
        "lane": args.lane,
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "clean_probe": str(clean_probe.resolve()),
        "clean_probe_sha256": _sha256(clean_probe),
        "raw_probe": str(args.raw_probe.resolve()),
        "raw_probe_sha256": _sha256(args.raw_probe),
        "selector": str(selector_path.resolve()),
        "selector_sha256": _sha256(selector_path),
        "frozen_candidate_blocks": queue,
        "initial_exploitation_blocks": selector["initial_exploitation_blocks"],
        "reserved_exploration_blocks": selector["reserved_exploration_blocks"],
        "adaptive_shortlist_budget": len(queue),
        "soft_max_generate": args.soft_budget,
        "hard_max_generate": args.hard_budget,
        "exact_k": args.exact_k,
        "candidate_exists_at_freeze": False,
        "reuse_probed_candidate_tensors": bool(args.reuse_probed_candidate_tensors),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "selection_frozen_before_one_step_refinement": True,
        "selection_rule": selector["adaptive_stop"],
        "refinement_rule": "one-step SignSGD + QDQ projected TCAP-Synth on adaptive queue prefix",
        "materialization_rule": "materialize only strict-positive exact blocks observed before stop",
        "frozen_at_unix": time.time(),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exact = _run_adaptive_exact(
        args=args,
        selector=selector,
        exact_path=exact_path,
        candidate_root=candidate_root,
    )
    selected = sorted(int(block) for block in exact.get("selected_blocks", []))
    audit = exact.get("audit", {})
    materialized = sorted(int(block) for block in audit.get("materialized_blocks", []))
    observed = [int(block) for block in exact["configuration"]["probed_blocks"]]
    raw_payload = _load(args.raw_probe)
    raw_seconds = float(
        raw_payload.get("cost", {}).get(
            "elapsed_seconds",
            raw_payload.get("timing", {}).get("elapsed_seconds", raw_payload.get("elapsed_seconds", 0.0)),
        )
    )
    exact_seconds = float(exact["cost"]["elapsed_seconds"])
    lane_summary = {
        "method": selector["method"],
        "status": "complete" if selected else "no_positive_candidate",
        "lane": args.lane,
        "frozen_blocks": queue,
        "observed_blocks": observed,
        "exact_selected_blocks": selected,
        "materialized_blocks": materialized,
        "exact_probe": str(exact_path.resolve()),
        "candidate": str(candidate_root.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "adaptive_stop": exact["configuration"].get("adaptive_acquisition", {}).get("decision"),
        "cost": {
            "reused_train_probe_seconds": raw_seconds,
            "one_step_refinement_seconds": exact_seconds,
            "charged_preparation_seconds": raw_seconds + exact_seconds,
            "refinement_probe_blocks": len(observed),
            "hard_max_generate": args.hard_budget,
            "soft_max_generate": args.soft_budget,
            "parent_models_trained": 0,
            "candidate_checkpoints_written_at_selection": 0,
            "reuse_probed_candidate_tensors": bool(args.reuse_probed_candidate_tensors),
        },
        "recorded_at_unix": time.time(),
    }
    (lane_dir / "result_summary.json").write_text(
        json.dumps(lane_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = {
        "method": selector["method"],
        "selector_method": selector["method"],
        "status": lane_summary["status"],
        "lane": args.lane,
        "frozen_candidate_blocks": queue,
        "observed_blocks": observed,
        "adaptive_shortlist_budget": len(queue),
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
