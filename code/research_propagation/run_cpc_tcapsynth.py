"""Run CPC routing followed by one-step TCAP-Synth refinement.

The two-stage method deliberately separates *where to spend exact work* from
*how to improve a selected block*.  CPC consumes only a train-only proxy probe
and freezes a small shortlist.  TCAP-Synth then performs one SignSGD/QDQ
counterfactual refinement only on that frozen shortlist, avoiding both a
full-depth one-step sweep and expensive multi-step parent checkpoints.
"""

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


def _clean_probe(raw_probe: Path, output: Path) -> None:
    payload = _load(raw_probe)
    payload.pop("historical_positive_recall_posthoc", None)
    payload["provenance_cleaned_for_selector"] = True
    payload["selection_inputs_allowed"] = [
        "scores.score",
        "scores.standard_error",
        "scores.modules",
        "train-only block_linear_displacement_gain/residual_norm/cotangent_norm",
        "train-only RC2A aligned_descent/reconstruction_norm/cosine/gradient_squared_norm",
    ]
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _select(args: argparse.Namespace, clean_probe: Path, selector_path: Path) -> dict:
    if args.selector_mode in ("rc2a", "residual_only"):
        selector_script = (
            "select_rc2a_candidate_blocks.py"
            if args.selector_mode == "rc2a"
            else "select_residual_only_candidate_blocks.py"
        )
        command = [
            sys.executable,
            str(Path(__file__).with_name(selector_script)),
            "--probe",
            str(clean_probe),
            "--output",
            str(selector_path),
            "--candidate-budget",
            str(args.max_budget),
            "--confidence-z",
            str(args.confidence_z),
        ]
        if args.selector_mode == "rc2a":
            command.extend(
                [
                    "--residual-weight",
                    str(args.rc2a_residual_weight),
                    "--curvature-weight",
                    str(args.rc2a_curvature_weight),
                ]
            )
        _run(command)
        selector = _load(selector_path)
        blocks = sorted(int(block) for block in selector["selected_blocks"])
        if not args.exact_k <= len(blocks) <= args.max_budget:
            raise SystemExit(f"invalid {args.selector_mode} shortlist {blocks}")
        if selector.get("heldout_or_test_read") is not False:
            raise SystemExit("selector read held-out/test data")
        if selector.get("selection_split") != "train":
            raise SystemExit("selector is not train-only")
        if selector.get("quality_metrics_read") is not False:
            raise SystemExit("selector consumed quality metrics")
        return selector

    selector_script = (
        "select_confidence_pareto_certificate.py"
        if args.selector_mode == "certificate"
        else "select_price_interaction_certificate.py"
        if args.selector_mode == "pi_cert"
        else "select_confidence_pareto_cover_lazytcap.py"
    )
    command = [
        sys.executable,
        str(Path(__file__).with_name(selector_script)),
        "--probe",
        str(clean_probe),
        "--output",
        str(selector_path),
        "--exact-k",
        str(args.exact_k),
        *(["--min-budget", str(args.min_budget), "--max-budget", str(args.max_budget)]
          if args.selector_mode == "cpc" else []),
        "--confidence-z",
        str(args.confidence_z),
        "--uncertainty-penalty",
        str(args.uncertainty_penalty),
        "--epsilon",
        str(args.epsilon),
        *(["--coverage-threshold", str(args.coverage_threshold)]
          if args.selector_mode == "cpc" else []),
        *([
            "--interaction-threshold",
            str(args.interaction_threshold),
            "--price-tolerance",
            str(args.price_tolerance),
            "--utility-tolerance",
            str(args.utility_tolerance),
        ] if args.selector_mode == "pi_cert" else []),
        "--depth-strata",
        str(args.depth_strata),
    ]
    _run(command)
    selector = _load(selector_path)
    blocks = sorted(int(block) for block in selector["selected_blocks"])
    if not args.exact_k <= len(blocks) <= args.max_budget:
        raise SystemExit(f"invalid {args.selector_mode} shortlist {blocks}")
    if selector.get("heldout_or_test_read") is not False:
        raise SystemExit("selector read held-out/test data")
    if selector.get("selection_split") != "train":
        raise SystemExit("selector is not train-only")
    if selector.get("quality_metrics_read") is not False:
        raise SystemExit("selector consumed quality metrics")
    return selector


def _run_one_step_refinement(
    *,
    args: argparse.Namespace,
    blocks: list[int],
    output: Path,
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
        str(output),
        "--segments",
        str(args.segments),
        "--blocks",
        ",".join(str(block) for block in blocks),
        "--seqlen",
        str(args.seqlen),
        "--k",
        str(args.exact_k),
        "--bits",
        str(args.bits),
        "--group-size",
        str(args.group_size),
        "--trust-remote-code",
        "--materialize-selected-candidate-root",
        str(candidate_root),
    ]
    if getattr(args, "reuse_probed_candidate_tensors", False):
        command.append("--reuse-probed-candidate-tensors")
    _run(command)
    exact = _load(output)
    configuration = exact.get("configuration", {})
    if configuration.get("probed_blocks") != blocks:
        raise SystemExit("one-step refinement does not match frozen CPC shortlist")
    selected = sorted(int(block) for block in exact.get("selected_blocks", []))
    audit = exact.get("audit", {})
    materialized = sorted(int(block) for block in audit.get("materialized_blocks", []))
    # A strict-positive exact gate is allowed to return no deployable block.
    # Preserve that negative result as a completed, auditable lane instead of
    # crashing after the probe has already established that every proposal is
    # non-positive.  Any non-empty selection still requires materialization.
    if not selected:
        if materialized or audit.get("selected_candidate_materialized") not in (False, None):
            raise SystemExit("empty exact selection has inconsistent materialization audit")
        return exact
    if audit.get("selected_candidate_materialized") is not True:
        raise SystemExit("one-step selected candidate was not materialized")
    if selected != materialized or not set(selected).issubset(blocks):
        raise SystemExit("one-step selected/materialized/frozen audit mismatch")
    if exact.get("quality_metrics_read", False) is not False:
        raise SystemExit("one-step probe unexpectedly read quality metrics")
    return exact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--raw-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="cpc_tcapsynth")
    parser.add_argument(
        "--selector-mode",
        choices=("cpc", "certificate", "pi_cert", "rc2a", "residual_only"),
        default="cpc",
        help="ordinary CPC, certificate, price-interaction certificate, RC2A screen, or residual-only control",
    )
    parser.add_argument("--exact-k", type=int, default=4)
    parser.add_argument("--min-budget", type=int, default=4)
    parser.add_argument("--max-budget", type=int, default=4)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument(
        "--rc2a-residual-weight",
        type=float,
        default=1.0,
        help="train-only RC2A residual-alignment coefficient",
    )
    parser.add_argument(
        "--rc2a-curvature-weight",
        type=float,
        default=3.0,
        help="train-only RC2A curvature-price coefficient",
    )
    parser.add_argument("--uncertainty-penalty", type=float, default=0.25)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--coverage-threshold", type=float, default=0.90)
    parser.add_argument("--interaction-threshold", type=float, default=0.70)
    parser.add_argument("--price-tolerance", type=float, default=0.05)
    parser.add_argument("--utility-tolerance", type=float, default=0.0)
    parser.add_argument("--depth-strata", type=int, default=4)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--reuse-probed-candidate-tensors",
        action="store_true",
        help=(
            "reuse exact-probed candidate tensors for selected materialization "
            "instead of replaying candidate construction"
        ),
    )
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.raw_probe):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    if args.exact_k <= 0 or args.min_budget < args.exact_k or args.max_budget < args.min_budget:
        raise SystemExit("require max_budget >= min_budget >= exact_k > 0")
    if args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("CPC-TCAP-Synth uses the four-fold 2048-token refinement probe")

    frozen_dir = args.run_dir / "frozen"
    lane_dir = args.run_dir / "exact" / args.lane
    frozen_dir.mkdir(parents=True)
    lane_dir.mkdir(parents=True)
    clean_probe = frozen_dir / "clean_probe.json"
    selector_path = frozen_dir / "selector.json"
    freeze_path = frozen_dir / "freeze_manifest.json"
    exact_path = lane_dir / "probe.json"
    candidate_root = lane_dir / "combined"

    _clean_probe(args.raw_probe, clean_probe)
    selector = _select(args, clean_probe, selector_path)
    blocks = sorted(int(block) for block in selector["selected_blocks"])

    # This manifest is written before the one-step refinement starts.  It is
    # the causal boundary used by the quality runner and later audits.
    freeze = {
        "method": selector.get("method", "RAUBA-CPC-TCAP-Synth"),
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
            "selector_mode": args.selector_mode,
            "min_budget": args.min_budget,
            "max_budget": args.max_budget,
            "confidence_z": args.confidence_z,
            "uncertainty_penalty": args.uncertainty_penalty,
            "epsilon": args.epsilon,
            "coverage_threshold": args.coverage_threshold,
            "interaction_threshold": args.interaction_threshold,
            "price_tolerance": args.price_tolerance,
            "utility_tolerance": args.utility_tolerance,
            "depth_strata": args.depth_strata,
        },
        "candidate_exists_at_freeze": False,
        "reuse_probed_candidate_tensors": bool(args.reuse_probed_candidate_tensors),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "selection_frozen_before_one_step_refinement": True,
        "selection_rule": selector.get(
            "objective_formula", selector.get("certificate_rule", {})
        ),
        "refinement_rule": (
            "one-step SignSGD + QDQ projected TCAP-Synth counterfactual on frozen CPC blocks; "
            "materialize only refined top-K"
        ),
        "materialization_rule": "only one-step exact selected top-K; do not materialize the frozen shortlist",
        "frozen_at_unix": time.time(),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exact = _run_one_step_refinement(
        args=args,
        blocks=blocks,
        output=exact_path,
        candidate_root=candidate_root,
    )
    selected = sorted(int(block) for block in exact["selected_blocks"])
    materialized = sorted(int(block) for block in exact["audit"].get("materialized_blocks", []))
    raw_payload = _load(args.raw_probe)
    raw_seconds = float(
        raw_payload.get("timing", {}).get(
            "elapsed_seconds",
            raw_payload.get("elapsed_seconds", raw_payload.get("cost", {}).get("elapsed_seconds", 0.0)),
        )
    )
    exact_seconds = float(exact["cost"]["elapsed_seconds"])
    lane_summary = {
        "method": selector.get("method", "RAUBA-CPC-TCAP-Synth"),
        "status": "complete" if selected else "no_positive_candidate",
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
            "one_step_refinement_seconds": exact_seconds,
            "charged_preparation_seconds": raw_seconds + exact_seconds,
            "refinement_probe_blocks": len(blocks),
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
        "method": selector.get("method", "RAUBA-CPC-TCAP-Synth"),
        "selector_method": selector.get("method", "RAUBA-CPC-TCAP-Synth"),
        "status": "complete" if selected else "no_positive_candidate",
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
