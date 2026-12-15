"""Run frozen budget-matched exact TCAP controls serially on one visible GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


LANE_ORDER = (
    "bmc_pool20",
    "dcep_lcb_top8",
    "dcep_ucb_top8",
    "signed_linear_top8",
    "local_error_top8",
    "riub_proxy_top8",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _ordered_int_blocks(blocks: list[int] | tuple[int, ...]) -> list[int]:
    return [int(block) for block in blocks]


def _resolve_budget(*, budget: int | None, selected_count: int | None) -> int | None:
    if budget is not None and budget <= 0:
        raise SystemExit("--budget must be positive")
    if selected_count is not None and selected_count <= 0:
        raise SystemExit("--selected-count must be positive")
    if budget is not None and selected_count is not None and budget != selected_count:
        raise SystemExit("--budget and --selected-count must match when both are provided")
    return budget if budget is not None else selected_count


def _budget_match_control_sets(
    control_sets: dict[str, list[int]], lanes: tuple[str, ...], budget: int | None
) -> dict[str, list[int]]:
    matched = {}
    for lane in lanes:
        blocks = _ordered_int_blocks(control_sets[lane])
        matched[lane] = blocks if budget is None else blocks[:budget]
    return matched


def _exact_k_for_blocks(*, budget: int | None, blocks: list[int]) -> int:
    return 4 if budget is None else min(budget, len(blocks))


def _ascending_probe_blocks(blocks: list[int]) -> list[int]:
    return sorted(int(block) for block in blocks)


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--control-json", type=Path, required=True)
    parser.add_argument("--raw-probe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--lanes",
        default=",".join(LANE_ORDER),
        help="Comma-separated control-set names to probe; defaults to the original six lanes.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional per-lane prefix budget. Defaults to each full frozen control set.",
    )
    parser.add_argument(
        "--selected-count",
        type=int,
        default=None,
        help="Alias for --budget, kept for scripts that phrase the control budget as selected count.",
    )
    args = parser.parse_args()

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    controls = _load(args.control_json)
    raw_probe = _load(args.raw_probe)
    lanes = tuple(lane.strip() for lane in args.lanes.split(",") if lane.strip())
    if not lanes or len(set(lanes)) != len(lanes):
        raise SystemExit("--lanes must contain at least one unique lane")
    available = set(controls.get("sets", {}))
    unknown = set(lanes) - available
    if unknown:
        raise SystemExit(f"unknown lanes in --lanes: {sorted(unknown)}")
    required = set(lanes)
    missing = required - set(controls.get("sets", {}))
    if missing:
        raise SystemExit(f"missing control lanes: {sorted(missing)}")
    if raw_probe.get("input_audit", {}).get("heldout_or_test_read") is not False:
        raise SystemExit("raw probe is not train-only")
    if raw_probe.get("audit", {}).get("heldout_or_test_read") is not False:
        raise SystemExit("raw probe audit is not train-only")
    budget = _resolve_budget(budget=args.budget, selected_count=args.selected_count)
    budget_matched_control_sets = _budget_match_control_sets(controls["sets"], lanes, budget)

    (args.run_dir / "frozen").mkdir(parents=True)
    (args.run_dir / "exact").mkdir(parents=True)
    raw_seconds = float(raw_probe["timing"]["elapsed_seconds"])
    freeze = {
        "method": "RAUBA-budget-matched-exact-controls",
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "raw_probe": str(args.raw_probe.resolve()),
        "raw_probe_sha256": _sha256(args.raw_probe),
        "control_sets": controls["sets"],
        "budget_matched_control_sets": budget_matched_control_sets,
        "frozen_control_order": budget_matched_control_sets,
        "budget": budget,
        "control_sets_sha256": _sha256(args.control_json),
        "lanes": list(lanes),
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        "selection_frozen_before_exact_probe": True,
        "materialization_rule": "only exact selected blocks; never materialize the full frozen set",
        "frozen_at_unix": time.time(),
    }
    freeze_path = args.run_dir / "frozen" / "freeze_manifest.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lane_results = []
    for lane in lanes:
        frozen_control_order = budget_matched_control_sets[lane]
        probe_blocks = _ascending_probe_blocks(frozen_control_order)
        exact_k = _exact_k_for_blocks(budget=budget, blocks=probe_blocks)
        lane_dir = args.run_dir / "exact" / lane
        lane_dir.mkdir(parents=True)
        exact_path = lane_dir / "probe.json"
        candidate_root = lane_dir / "combined"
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
            "4",
            "--blocks",
            ",".join(str(block) for block in probe_blocks),
            "--seqlen",
            "2048",
            "--k",
            str(exact_k),
            "--bits",
            "3",
            "--group-size",
            "128",
            "--trust-remote-code",
            "--materialize-selected-candidate-root",
            str(candidate_root),
        ]
        print(f"lane={lane} frozen_order={frozen_control_order} probe_blocks={probe_blocks}", flush=True)
        _run(command)
        exact = _load(exact_path)
        if exact["configuration"]["probed_blocks"] != probe_blocks:
            raise SystemExit(f"{lane}: exact probed blocks do not match freeze")
        selected = sorted(int(block) for block in exact["selected_blocks"])
        materialized = sorted(int(block) for block in exact["audit"].get("materialized_blocks", []))
        if selected and exact["audit"].get("selected_candidate_materialized") is not True:
            raise SystemExit(f"{lane}: selected candidate was not materialized")
        if not selected and materialized:
            raise SystemExit(f"{lane}: empty selection should not materialize blocks")
        if selected != materialized or not set(selected).issubset(probe_blocks):
            raise SystemExit(f"{lane}: materialization audit mismatch")
        summary = {
            "method": "RAUBA-budget-matched-exact-control",
            "lane": lane,
            "status": "complete" if selected else "no_positive_candidate",
            "frozen_control_order": frozen_control_order,
            "frozen_blocks": probe_blocks,
            "exact_selected_blocks": selected,
            "materialized_blocks": materialized,
            "exact_probe": str(exact_path.resolve()),
            "candidate": str(candidate_root.resolve()),
            "cost": {
                "reused_train_probe_seconds": raw_seconds,
                "exact_probe_seconds": exact["cost"]["elapsed_seconds"],
                "charged_preparation_seconds": raw_seconds + float(exact["cost"]["elapsed_seconds"]),
                "exact_probe_blocks": len(probe_blocks),
                "exact_probe_k": exact_k,
                "candidate_checkpoints_written_at_selection": 0,
            },
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
            "recorded_at_unix": time.time(),
        }
        summary_path = lane_dir / "result_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        lane_results.append(summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    statuses = [lane["status"] for lane in lane_results]
    result = {
        "method": "RAUBA-budget-matched-exact-controls",
        "status": "complete" if any(status == "complete" for status in statuses) else "no_positive_candidate",
        "reused_train_probe_seconds": raw_seconds,
        "lanes": lane_results,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "recorded_at_unix": time.time(),
    }
    (args.run_dir / "result_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
