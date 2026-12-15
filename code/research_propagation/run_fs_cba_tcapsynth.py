"""Run the two-fold FS-CBA candidate-acquisition protocol.

The train RC2A queue and exact train probe are supplied by an existing
train-only run.  This runner freezes that queue, probes only its requested
prefix on a disjoint WikiText validation fold, emits the FS-CBA certificate,
and materialises accepted blocks only after the certificate is frozen.  It
never opens WikiText test, C4, lm-eval, or final quality metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Permit both ``python -m`` and direct script execution from the repository
# root without relying on an ambient PYTHONPATH.
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.run_cpc_tcapsynth import _load, _run, _sha256
from research_propagation.select_fs_cba_policy import build_certificate


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _probe_command(args: argparse.Namespace, *, output: Path, blocks: list[int], task_split: str, materialize: Path | None) -> list[str]:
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
        task_split,
        "--trust-remote-code",
    ]
    if materialize is not None:
        command.extend(
            [
                "--materialize-selected-candidate-root",
                str(materialize),
                "--reuse-probed-candidate-tensors",
            ]
        )
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument("--train-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="fs_cba_tcapsynth")
    parser.add_argument("--observed-count", type=int, default=2)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument(
        "--max-relative-ppl-degradation",
        type=float,
        default=0.01,
        help="Pre-registered relative PPL tolerance used to price one more candidate.",
    )
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.train_selector, args.train_probe):
        if not path.exists():
            raise SystemExit(f"missing required input: {path}")
    if args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("FS-CBA currently requires four 2048-token folds")

    selector = _load(args.train_selector)
    train_probe = _load(args.train_probe)
    queue = [int(block) for block in selector["ordered_acquisition_queue"]]
    if args.observed_count <= 0 or args.observed_count > len(queue):
        raise SystemExit("observed-count must be within the frozen queue")
    observed = queue[: args.observed_count]

    frozen_dir = args.run_dir / "frozen"
    validation_dir = args.run_dir / "exact" / "validation"
    final_dir = args.run_dir / "exact" / args.lane
    frozen_dir.mkdir(parents=True)
    validation_dir.mkdir(parents=True)

    # The manifest is written before the validation probe starts.  No later
    # validation result can expand or reorder the acquisition queue.
    freeze = {
        "method": "RAUBA-FS-CBA-fold-split-conformal-benefit-cost-v1",
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "train_selector": str(args.train_selector.resolve()),
        "train_selector_sha256": _sha256(args.train_selector),
        "train_probe": str(args.train_probe.resolve()),
        "train_probe_sha256": _sha256(args.train_probe),
        "frozen_candidate_blocks": queue,
        "validation_observed_prefix": observed,
        "budget_matched_control_sets": {args.lane: []},
        "selection_frozen_before_validation": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        # The cache does not exist at the freeze boundary; this is updated
        # after the validation probe finishes.
        "validation_cache_created_during_validation": False,
        "frozen_at_unix": time.time(),
    }
    freeze_path = frozen_dir / "freeze_manifest.json"
    _write_json(freeze_path, freeze)

    validation_probe_path = validation_dir / "probe.json"
    validation_candidate_root = validation_dir / "combined"
    started = time.perf_counter()
    _run(
        _probe_command(
            args,
            output=validation_probe_path,
            blocks=observed,
            task_split="validation",
            # Cache the one-step tensors while the validation candidate is
            # already resident.  The cache is not a final model decision;
            # the certificate still decides which cached blocks are usable.
            materialize=validation_candidate_root,
        )
    )
    validation_probe = _load(validation_probe_path)
    validation_audit = validation_probe.get("audit", {})
    validation_cache_written = bool(
        validation_probe.get("materialized_candidate_model") not in (None, "")
        or (
            isinstance(validation_audit, dict)
            and validation_audit.get("materialized_blocks", [])
        )
    )
    freeze["validation_cache_created_during_validation"] = validation_cache_written
    freeze_path.write_text(
        json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    validation_seconds = float(validation_probe.get("cost", {}).get("elapsed_seconds", 0.0))
    if validation_seconds <= 0.0:
        raise SystemExit("validation probe did not report a positive elapsed cost")
    certificate = build_certificate(
        selector,
        validation_probe,
        train_probe=train_probe,
        observed_blocks=observed,
        alpha=args.alpha,
        confidence_z=args.confidence_z,
        min_validation_gain=args.min_validation_gain,
        safety_margin_cap=args.safety_margin_cap,
        cost_per_candidate_seconds=validation_seconds / len(observed),
        cost_penalty=args.cost_penalty,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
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
        "status": "no_validation_acceptance" if not accepted else "certificate_ready_for_materialization",
        "frozen_candidate_blocks": queue,
        "observed_validation_blocks": observed,
        "accepted_blocks": accepted,
        "validation_probe": str(validation_probe_path.resolve()),
        "stop_certificate": str(certificate_path.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "cost": {
            "validation_probe_seconds": validation_seconds,
            "validation_probe_candidate_count": len(observed),
            "materialization_seconds": 0.0,
            "charged_preparation_seconds": validation_seconds,
            "parent_models_trained": 0,
            "candidate_checkpoints_written_at_selection": 0,
            "validation_cache_checkpoint_written": validation_cache_written,
        },
    }

    # A rejected/uncertified prefix is a valid negative result.  Do not spend
    # another candidate-generation pass or run final quality in that case.
    if accepted:
        # The validation probe already cached the projected tensors.  Reuse
        # that candidate directory instead of running a second train-fold
        # optimizer/materialisation pass.  The quality stage receives the
        # accepted subset through ``budget_matched_control_sets`` and can
        # ignore any extra positive-mean block cached by the probe.
        final_dir.mkdir(parents=True)
        final_probe_path = final_dir / "probe.json"
        candidate_root = final_dir / "combined"
        os.symlink(os.path.relpath(validation_probe_path, final_dir), final_probe_path)
        os.symlink(os.path.relpath(validation_candidate_root, final_dir), candidate_root)
        validation_audit = validation_probe.get("audit", {})
        cached_blocks = sorted(int(block) for block in validation_audit.get("materialized_blocks", []))
        if not set(accepted).issubset(set(cached_blocks)):
            result["status"] = "certificate_cache_missing_accepted_block"
            result["materialization_mismatch"] = {
                "accepted": sorted(accepted),
                "cached": cached_blocks,
            }
        else:
            result["status"] = "certificate_ready_for_quality"
        result["final_validation_probe"] = str(final_probe_path.resolve())
        result["candidate"] = str(candidate_root.resolve())
        result["cached_materialized_blocks"] = cached_blocks
        result["cost"]["materialization_seconds"] = 0.0
        result["cost"]["charged_preparation_seconds"] = validation_seconds
        lane_summary = {
            "method": certificate["method"],
            "selector_method": selector.get("method"),
            "status": result["status"],
            "lane": args.lane,
            "frozen_blocks": queue,
            "observed_blocks": sorted(
                int(block) for block in validation_probe.get("configuration", {}).get("probed_blocks", observed)
            ),
            "exact_selected_blocks": sorted(accepted),
            "materialized_blocks": sorted(accepted),
            "validation_accepted_blocks": sorted(accepted),
            "validation_probe": str(validation_probe_path.resolve()),
            "exact_probe": str(final_probe_path.resolve()),
            "candidate": str(candidate_root.resolve()),
            "stop_certificate": str(certificate_path.resolve()),
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
            "cost": {
                "validation_probe_seconds": validation_seconds,
                "charged_preparation_seconds": validation_seconds,
                "validation_candidate_count": len(observed),
                "parent_models_trained": 0,
                "candidate_checkpoints_written_at_selection": 0,
                "validation_cache_checkpoint_written": validation_cache_written,
            },
        }
        _write_json(final_dir / "result_summary.json", lane_summary)
    result["recorded_at_unix"] = time.time()
    result["total_wall_seconds"] = time.perf_counter() - started
    _write_json(args.run_dir / "result_summary.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
