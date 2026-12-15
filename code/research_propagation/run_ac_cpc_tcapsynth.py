"""Run prospective AC-CPC + one-step TCAP-Synth in one GPU process.

The selector manifest is frozen first.  The probe then loads source/anchor once,
evaluates the ordered queue one block at a time, applies the calibrated
train-only confidence rule after each block, and materialises only the final
selected block.  No validation or quality metric is available to either stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(command: list[str]) -> None:
    print("command=", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--raw-probe", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=1)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--delta-resolution", type=float, default=0.001)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.raw_probe, args.policy):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    if args.exact_k <= 0 or args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("AC-CPC-TCAP-Synth requires exact_k>0, four folds, and seqlen=2048")

    policy = _load(args.policy)
    queue = [int(block) for block in policy.get("ordered_acquisition_queue", [])]
    hard = int(policy.get("hard_max_generate", 0))
    soft = int(policy.get("soft_max_generate", 0))
    if not queue or hard < args.exact_k or hard < soft or hard > len(queue):
        raise SystemExit("invalid AC-CPC queue or budget")
    if policy.get("selection_split") != "train" or policy.get("heldout_or_test_read") is not False:
        raise SystemExit("AC-CPC policy is not train-only")
    if policy.get("quality_metrics_read") is not False:
        raise SystemExit("AC-CPC policy consumed quality metrics")

    raw_probe = _load(args.raw_probe)
    reused_probe_seconds = float(raw_probe.get("timing", {}).get("elapsed_seconds", 0.0))
    if reused_probe_seconds <= 0:
        raise SystemExit("raw probe does not expose a positive reusable train-only cost")

    frozen_dir = args.run_dir / "frozen"
    exact_dir = args.run_dir / "exact" / "ac_cpc_tcapsynth"
    frozen_dir.mkdir(parents=True)
    exact_dir.mkdir(parents=True)
    policy_copy = frozen_dir / "policy.json"
    policy_copy.write_text(
        json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    freeze_path = frozen_dir / "freeze_manifest.json"
    freeze = {
        "method": "RAUBA-AC-CPC-TCAP-Synth",
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "raw_probe": str(args.raw_probe.resolve()),
        "raw_probe_sha256": _sha256(args.raw_probe),
        "policy": str(policy_copy.resolve()),
        "policy_sha256": _sha256(policy_copy),
        "ordered_acquisition_queue": queue,
        "frozen_candidate_blocks": queue[:hard],
        "soft_max_generate": soft,
        "hard_max_generate": hard,
        "exact_k": args.exact_k,
        "confidence_z": args.confidence_z,
        "delta_resolution": args.delta_resolution,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "selection_frozen_before_exact_probe": True,
        "calibration": policy.get("calibration"),
        "frozen_at_unix": time.time(),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exact_path = exact_dir / "probe.json"
    candidate_root = exact_dir / "combined"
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
        "--adaptive-policy",
        str(policy_copy),
        "--adaptive-confidence-z",
        str(args.confidence_z),
        "--adaptive-delta-resolution",
        str(args.delta_resolution),
        "--trust-remote-code",
        "--reuse-probed-candidate-tensors",
        "--materialize-selected-candidate-root",
        str(candidate_root),
    ]
    _run(command)
    exact = _load(exact_path)
    configuration = exact.get("configuration", {})
    observed = configuration.get("probed_blocks", [])
    if not observed or observed != queue[: len(observed)] or len(observed) > hard:
        raise SystemExit("adaptive probe did not evaluate an ordered queue prefix")
    if exact.get("quality_metrics_read", False) is not False:
        raise SystemExit("adaptive probe unexpectedly read quality metrics")
    selected = sorted(int(block) for block in exact.get("selected_blocks", []))
    audit = exact.get("audit", {})
    materialized = sorted(int(block) for block in audit.get("materialized_blocks", []))
    if selected != materialized or not set(selected).issubset(observed):
        raise SystemExit("selected/materialized blocks are inconsistent with observed prefix")
    reused_candidate_tensors = bool(
        audit.get("selection_candidate_tensors_reused_for_materialization", False)
    )

    exact_cost = float(exact.get("cost", {}).get("elapsed_seconds", 0.0))
    charged_total = reused_probe_seconds + exact_cost
    summary = {
        "method": "RAUBA-AC-CPC-TCAP-Synth-LowOverhead",
        "raw_probe_reused_seconds": reused_probe_seconds,
        "exact_adaptive_probe_seconds": exact_cost,
        "charged_total_seconds": charged_total,
        "candidate_generation_count": len(observed),
        "selection_candidate_tensors_reused_for_materialization": reused_candidate_tensors,
        "selected_candidate_replay_optimizer_steps": int(
            audit.get("selected_candidate_replay_optimizer_steps", -1)
        ),
        "materialized_candidate_replay_optimizer_steps": int(
            audit.get("materialized_candidate_replay_optimizer_steps", -1)
        ),
        "optimizer_updates_executed": int(audit.get("optimizer_updates_executed", -1)),
        "hard_max_generate": hard,
        "soft_max_generate": soft,
        "ordered_queue": queue,
        "observed_prefix": observed,
        "selected_blocks": selected,
        "exact_selected_blocks": selected,
        "materialized_blocks": materialized,
        "frozen_candidate_blocks": queue[:hard],
        "adaptive_decision": configuration.get("adaptive_acquisition", {}).get("decision"),
        "policy": str(policy_copy.resolve()),
        "exact_probe": str(exact_path.resolve()),
        "freeze_manifest": str(freeze_path.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
    }
    (args.run_dir / "result_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (exact_dir / "result_summary.json").write_text(
        json.dumps(
            {
                "method": summary["method"],
                "exact_selected_blocks": selected,
                "materialized_blocks": materialized,
                "frozen_candidate_blocks": queue[:hard],
                "candidate_generation_count": len(observed),
                "selection_candidate_tensors_reused_for_materialization": reused_candidate_tensors,
                "selected_candidate_replay_optimizer_steps": summary[
                    "selected_candidate_replay_optimizer_steps"
                ],
                "quality_metrics_read": False,
                "heldout_or_test_read": False,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
