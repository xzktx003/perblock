"""Run AC-FS-CBA without a historical exact train candidate probe.

The train-only RC2A propagation probe supplies a frozen queue.  A validation
prefix is then probed once; its fold-wise gains calibrate the proxy units and
produce a finite-queue benefit/cost certificate.  The validation candidate
cache is reused after the selection boundary, and all held-out quality
evaluation is delegated to the common quality runner.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.run_cpc_tcapsynth import _load, _run, _sha256  # noqa: E402
from research_propagation.select_anchor_calibrated_fs_cba import build_certificate  # noqa: E402
from research_propagation.select_fs_cba_policy import _assert_train_selector  # noqa: E402


def _assert_train_proxy_probe(probe: dict) -> None:
    """Validate the raw train-only propagation probe used for cost accounting.

    Older raw propagation artifacts predate explicit boolean audit fields, so
    absence is accepted here; an explicit forbidden ``True`` is still rejected.
    """

    dataset = str(probe.get("dataset", "")).lower()
    if "validation" in dataset or "test" in dataset or ":train" not in dataset:
        raise ValueError("AC-FS-CBA selector probe must use a train split")
    if probe.get("quality_metrics_read") is True:
        raise ValueError("AC-FS-CBA selector probe consumed quality metrics")
    if probe.get("heldout_or_test_read") is True:
        raise ValueError("AC-FS-CBA selector probe consumed held-out/test input")
    summary = probe.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError("AC-FS-CBA selector probe must contain block summaries")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _probe_command(
    args: argparse.Namespace,
    *,
    output: Path,
    blocks: list[int],
    materialize: Path,
) -> list[str]:
    return [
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
        "--blocks",
        ",".join(str(block) for block in sorted(blocks)),
        "--segments",
        str(args.segments),
        "--seqlen",
        str(args.seqlen),
        "--k",
        str(len(blocks)),
        "--bits",
        str(args.bits),
        "--group-size",
        str(args.group_size),
        "--task-split",
        "validation",
        "--trust-remote-code",
        "--materialize-selected-candidate-root",
        str(materialize),
        "--reuse-probed-candidate-tensors",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument("--selector-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="ac_fs_cba_tcapsynth")
    parser.add_argument("--observed-count", type=int, default=1)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument("--max-relative-ppl-degradation", type=float, default=0.01)
    parser.add_argument(
        "--proxy-gate-mode",
        choices=("signed_mean", "conservative_ucb"),
        default="signed_mean",
        help="assumption-conditional signed gate or conservative UCB sensitivity control",
    )
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.train_selector, args.selector_probe):
        if not path.exists():
            raise SystemExit(f"missing required input: {path}")
    if args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("AC-FS-CBA currently requires four 2048-token folds")
    selector = _load(args.train_selector)
    selector_probe = _load(args.selector_probe)
    _assert_train_selector(selector)
    _assert_train_proxy_probe(selector_probe)
    queue = [int(block) for block in selector["ordered_acquisition_queue"]]
    if args.observed_count <= 0 or args.observed_count > len(queue):
        raise SystemExit("observed-count must be within the frozen queue")
    observed = queue[: args.observed_count]
    selector_seconds = float(selector_probe.get("cost", {}).get("elapsed_seconds", 0.0))
    if selector_seconds <= 0.0:
        raise SystemExit("selector probe must report a positive elapsed cost")

    frozen_dir = args.run_dir / "frozen"
    validation_dir = args.run_dir / "exact" / "validation"
    final_dir = args.run_dir / "exact" / args.lane
    frozen_dir.mkdir(parents=True)
    validation_dir.mkdir(parents=True)
    freeze_path = frozen_dir / "freeze_manifest.json"
    freeze = {
        "method": "RAUBA-FS-CBA-anchor-calibrated-v1",
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "train_selector": str(args.train_selector.resolve()),
        "train_selector_sha256": _sha256(args.train_selector),
        "selector_probe": str(args.selector_probe.resolve()),
        "selector_probe_sha256": _sha256(args.selector_probe),
        "frozen_candidate_blocks": queue,
        "validation_observed_prefix": observed,
        "budget_matched_control_sets": {args.lane: []},
        "selection_frozen_before_validation": True,
        "exact_train_candidate_probe_used": False,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        "validation_cache_created_during_validation": False,
        "frozen_at_unix": time.time(),
    }
    _write_json(freeze_path, freeze)

    validation_probe_path = validation_dir / "probe.json"
    validation_candidate_root = validation_dir / "combined"
    started = time.perf_counter()
    _run(
        _probe_command(
            args,
            output=validation_probe_path,
            blocks=observed,
            materialize=validation_candidate_root,
        )
    )
    validation_probe = _load(validation_probe_path)
    validation_seconds = float(validation_probe.get("cost", {}).get("elapsed_seconds", 0.0))
    if validation_seconds <= 0.0:
        raise SystemExit("validation probe did not report a positive elapsed cost")
    audit = validation_probe.get("audit", {})
    cache_written = bool(
        validation_probe.get("materialized_candidate_model") not in (None, "")
        or (isinstance(audit, dict) and audit.get("materialized_blocks", []))
    )
    freeze["validation_cache_created_during_validation"] = cache_written
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    certificate = build_certificate(
        selector,
        validation_probe,
        observed_blocks=observed,
        alpha=args.alpha,
        confidence_z=args.confidence_z,
        min_validation_gain=args.min_validation_gain,
        safety_margin_cap=args.safety_margin_cap,
        cost_per_candidate_seconds=validation_seconds / len(observed),
        cost_penalty=args.cost_penalty,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
        proxy_gate_mode=args.proxy_gate_mode,
    )
    certificate_path = frozen_dir / "stop_certificate.json"
    _write_json(certificate_path, certificate)
    accepted = [int(block) for block in certificate["accepted_blocks"]]
    freeze["certificate"] = str(certificate_path.resolve())
    freeze["certificate_sha256"] = _sha256(certificate_path)
    freeze["budget_matched_control_sets"][args.lane] = accepted
    freeze["accepted_blocks"] = accepted
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    result = {
        "method": certificate["method"],
        "lane": args.lane,
        "status": "no_validation_acceptance" if not accepted else "certificate_ready_for_quality",
        "frozen_candidate_blocks": queue,
        "observed_validation_blocks": observed,
        "accepted_blocks": accepted,
        "selector_probe": str(args.selector_probe.resolve()),
        "validation_probe": str(validation_probe_path.resolve()),
        "stop_certificate": str(certificate_path.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "cost": {
            "selector_proxy_probe_seconds": selector_seconds,
            "validation_probe_seconds": validation_seconds,
            "validation_probe_candidate_count": len(observed),
            "charged_preparation_seconds": selector_seconds + validation_seconds,
            "exact_train_candidate_probe_seconds": 0.0,
            "parent_models_trained": 0,
            "candidate_checkpoints_written_at_selection": 0,
            "validation_cache_checkpoint_written": cache_written,
            "from_scratch_cost_accounting": True,
        },
    }
    if accepted:
        final_dir.mkdir(parents=True)
        final_probe_path = final_dir / "probe.json"
        candidate_root = final_dir / "combined"
        os.symlink(os.path.relpath(validation_probe_path, final_dir), final_probe_path)
        os.symlink(os.path.relpath(validation_candidate_root, final_dir), candidate_root)
        cached_blocks = sorted(int(block) for block in audit.get("materialized_blocks", []))
        if not set(accepted).issubset(set(cached_blocks)):
            result["status"] = "certificate_cache_missing_accepted_block"
        result["final_validation_probe"] = str(final_probe_path.resolve())
        result["candidate"] = str(candidate_root.resolve())
        result["cached_materialized_blocks"] = cached_blocks
        lane_summary = {
            "method": certificate["method"],
            "selector_method": selector.get("method"),
            "status": result["status"],
            "lane": args.lane,
            "frozen_blocks": queue,
            "observed_blocks": observed,
            "exact_selected_blocks": sorted(accepted),
            "materialized_blocks": sorted(accepted),
            "validation_probe": str(validation_probe_path.resolve()),
            "exact_probe": str(final_probe_path.resolve()),
            "candidate": str(candidate_root.resolve()),
            "stop_certificate": str(certificate_path.resolve()),
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
            "cost": result["cost"],
        }
        _write_json(final_dir / "result_summary.json", lane_summary)
    result["recorded_at_unix"] = time.time()
    result["total_wall_seconds"] = time.perf_counter() - started
    _write_json(args.run_dir / "result_summary.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
