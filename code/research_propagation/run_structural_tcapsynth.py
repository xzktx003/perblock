"""Run structural Top-M screening followed by exact TCAP-Synth.

The screening policy is frozen before exact candidate generation and is
allowed to shrink the candidate set only.  Exact train-fold TCAP remains the
deployment gate.  This runner charges the reusable structural probe time and
the exact probe time separately, and refuses any quality/held-out input in
the selection path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def _validate_policy_binding(
    policy: dict,
    *,
    structural_probe_path: Path,
    structural_probe: dict,
    source: Path,
    anchor: Path,
    exact_k: int,
) -> tuple[list[int], float]:
    """Validate that the frozen policy is bound to the charged probe."""

    # Re-run the selector's fail-closed audit on the exact probe that is being
    # charged.  Hash binding alone would prove identity, but not train-only
    # provenance when a caller supplies an external policy/probe pair.  ORCF
    # carries a stricter recursive post-hoc-field scan than the legacy
    # structural selector, so bind the audit implementation to the policy.
    selector_method = str(policy.get("method", ""))
    strict_selector_versions = {
        "RAUBA-orthogonal-rank-fusion-containment-TCAP-Synth": "orcf-train-only-v1",
        "RAUBA-PEAR-CIRS-event-acceptance-risk-TCAP-Synth": "pear-cirs-train-only-v1",
    }
    if selector_method in strict_selector_versions:
        expected_version = strict_selector_versions[selector_method]
        if policy.get("selector_audit_version") != expected_version:
            raise SystemExit(f"{selector_method} policy is missing its selector audit version")
        if policy.get("forbidden_posthoc_key_scan") is not True:
            raise SystemExit(f"{selector_method} policy is missing its post-hoc key scan")
        from research_propagation.select_rank_fusion_tcap_prefilter import _train_only_audit
    else:
        from research_propagation.select_structural_tcap_prefilter import _train_only_audit

    _train_only_audit(structural_probe)

    queue = [int(block) for block in policy.get("selected_blocks", [])]
    if not queue or len(queue) != len(set(queue)) or len(queue) < exact_k:
        raise SystemExit("invalid structural shortlist")
    if policy.get("selection_split") != "train" or policy.get("heldout_or_test_read") is not False:
        raise SystemExit("structural policy is not train-only")
    if policy.get("quality_metrics_read") is not False:
        raise SystemExit("structural policy consumed quality metrics")
    if Path(str(policy.get("source"))).resolve() != source.resolve():
        raise SystemExit("structural policy source mismatch")
    if Path(str(policy.get("anchor"))).resolve() != anchor.resolve():
        raise SystemExit("structural policy anchor mismatch")
    policy_probe = policy.get("probe")
    if not policy_probe or Path(str(policy_probe)).resolve() != structural_probe_path.resolve():
        raise SystemExit("structural policy probe path mismatch")
    expected_sha = policy.get("probe_sha256")
    actual_sha = _sha256(structural_probe_path)
    if expected_sha != actual_sha:
        raise SystemExit("structural policy probe hash mismatch")
    probe_seconds = float(structural_probe.get("timing", {}).get("elapsed_seconds", 0.0))
    policy_seconds = float(policy.get("screening_elapsed_seconds", probe_seconds))
    if not math.isfinite(probe_seconds) or probe_seconds <= 0:
        raise SystemExit("structural probe does not expose a positive reusable cost")
    if not math.isfinite(policy_seconds) or not math.isclose(
        policy_seconds, probe_seconds, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise SystemExit("structural policy screening cost does not match probe timing")
    return queue, probe_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--structural-probe", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=1)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    for path in (args.source / "config.json", args.anchor / "config.json", args.structural_probe, args.policy):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    if args.exact_k <= 0 or args.segments != 4 or args.seqlen != 2048:
        raise SystemExit("structural-TCAP requires exact_k>0, four folds, and seqlen=2048")

    policy = _load(args.policy)
    structural_probe = _load(args.structural_probe)
    queue, screen_seconds = _validate_policy_binding(
        policy,
        structural_probe_path=args.structural_probe,
        structural_probe=structural_probe,
        source=args.source,
        anchor=args.anchor,
        exact_k=args.exact_k,
    )
    pipeline_method = "RAUBA-structural-containment-prefilter-TCAP-Synth"
    selector_method = str(policy.get("method", pipeline_method))
    # The low-cost selector's queue is an acquisition ranking, whereas the
    # TCAP probe's legacy CLI requires an ascending block list.  Preserve the
    # frozen ranking in the manifest but pass the identical set in canonical
    # order to the exact kernel.
    probe_blocks = sorted(queue)

    frozen_dir = args.run_dir / "frozen"
    exact_dir = args.run_dir / "exact" / "structural_tcapsynth"
    frozen_dir.mkdir(parents=True)
    exact_dir.mkdir(parents=True)
    policy_copy = frozen_dir / "policy.json"
    policy_copy.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    freeze_path = frozen_dir / "freeze_manifest.json"
    freeze = {
        "method": selector_method,
        "pipeline_method": pipeline_method,
        "selector_method": selector_method,
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "structural_probe": str(args.structural_probe.resolve()),
        "structural_probe_sha256": _sha256(args.structural_probe),
        "policy": str(policy_copy.resolve()),
        "policy_sha256": _sha256(policy_copy),
        "frozen_candidate_blocks": queue,
        "exact_probe_blocks": probe_blocks,
        "exact_probe_block_order": "ascending_canonical_order",
        "shortlist_size": len(queue),
        "exact_k": args.exact_k,
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "selection_frozen_before_exact_probe": True,
        "proxy_is_not_deployment_decision": True,
        "frozen_at_unix": time.time(),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exact_path = exact_dir / "probe.json"
    candidate_root = exact_dir / "combined"
    _run(
        [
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
            "--blocks",
            ",".join(str(block) for block in probe_blocks),
            "--trust-remote-code",
            "--materialize-selected-candidate-root",
            str(candidate_root),
        ]
    )
    exact = _load(exact_path)
    probed = [int(block) for block in exact.get("configuration", {}).get("probed_blocks", [])]
    if probed != probe_blocks:
        raise SystemExit(
            "exact probe blocks differ from frozen structural shortlist: "
            f"{probed} vs canonical {probe_blocks}"
        )
    if exact.get("quality_metrics_read", False) is not False:
        raise SystemExit("exact probe unexpectedly read quality metrics")
    selected = sorted(int(block) for block in exact.get("selected_blocks", []))
    materialized = sorted(int(block) for block in exact.get("audit", {}).get("materialized_blocks", []))
    if selected != materialized or not set(selected).issubset(queue):
        raise SystemExit("selected/materialized blocks are inconsistent with frozen shortlist")
    exact_seconds = float(exact.get("cost", {}).get("elapsed_seconds", 0.0))
    summary = {
        "method": selector_method,
        "pipeline_method": pipeline_method,
        "selector_method": selector_method,
        "structural_screen_seconds": screen_seconds,
        "exact_probe_seconds": exact_seconds,
        "charged_total_seconds": screen_seconds + exact_seconds,
        "candidate_generation_count": len(probed),
        "frozen_candidate_blocks": queue,
        "probed_blocks": probed,
        "probe_block_order": "ascending_canonical_order",
        "selected_blocks": selected,
        "materialized_blocks": materialized,
        "structural_probe": str(args.structural_probe.resolve()),
        "exact_probe": str(exact_path.resolve()),
        "freeze_manifest": str(freeze_path.resolve()),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
    }
    (args.run_dir / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (exact_dir / "result_summary.json").write_text(
        json.dumps(
            {
                "method": summary["method"],
                "pipeline_method": pipeline_method,
                "selector_method": selector_method,
                "exact_selected_blocks": selected,
                "materialized_blocks": materialized,
                "frozen_candidate_blocks": queue,
                "candidate_generation_count": len(probed),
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
