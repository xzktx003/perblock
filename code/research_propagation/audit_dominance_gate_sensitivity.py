"""Replay pre-candidate dominance bounds under alternative proxy gates.

This is a read-only audit over frozen runner artifacts.  It never constructs a
candidate and never reads held-out/test quality metrics.  The goal is to check
whether a recorded dominance skip relies on the signed-mean proxy gate or also
survives the conservative-UCB sensitivity mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_propagation.select_anchor_calibrated_fs_cba import build_certificate


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _probe_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "method": "RAUBA-dominance-gate-sensitivity-replay-v1",
        "dataset": "wikitext/wikitext-2-raw-v1:validation",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "records": result["records"],
        "cost": {"elapsed_seconds": 1.0},
    }


def replay_one(
    *,
    selector: Mapping[str, Any],
    result: Mapping[str, Any],
    observed_blocks: Sequence[int],
    target_blocks: Sequence[int],
    proxy_gate_mode: str,
) -> list[dict[str, Any]]:
    probe = _probe_from_result(result)
    rows_by_block: dict[int, list[dict[str, Any]]] = {}
    for record in result["records"]:
        for row in record.get("blocks", []):
            block = int(row["block"])
            rows_by_block.setdefault(block, []).append(dict(row))

    outputs: list[dict[str, Any]] = []
    for target in target_blocks:
        active_selector = dict(selector)
        active_selector["ordered_acquisition_queue"] = [
            *map(int, observed_blocks),
            int(target),
        ]
        certificate = build_certificate(
            active_selector,
            probe,
            alpha=0.10,
            confidence_z=1.0,
            min_validation_gain=0.0,
            safety_margin_cap=0.0,
            cost_per_candidate_seconds=1.0,
            cost_penalty=0.0,
            max_relative_ppl_degradation=0.0,
            observed_blocks=[int(block) for block in observed_blocks],
            proxy_gate_mode=proxy_gate_mode,
        )
        bound = next(
            row
            for row in certificate["remaining_block_bounds"]
            if int(row["block"]) == int(target)
        )
        accepted_lcb = max(
            float(row["validation_lcb"])
            for row in certificate["observed_summaries"]
            if bool(row["accepted"])
        )
        outputs.append(
            {
                "block": int(target),
                "proxy_gate_mode": proxy_gate_mode,
                "benefit_upper_bound": float(bound["benefit_upper_bound"]),
                "incumbent_lcb": accepted_lcb,
                "dominance_threshold": accepted_lcb,
                "skip_under_dominance": bool(
                    float(bound["benefit_upper_bound"]) <= accepted_lcb
                ),
                "proxy_mean": float(bound["proxy_mean"]),
                "proxy_ucb": float(bound["proxy_ucb"]),
                "conformal_radius": float(
                    certificate["certificate"]["conformal_radius"]
                ),
                "quality_metrics_read": False,
                "heldout_or_test_read": False,
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--observed-blocks", required=True)
    parser.add_argument("--target-blocks", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    observed = [int(value) for value in args.observed_blocks.split(",") if value]
    targets = [int(value) for value in args.target_blocks.split(",") if value]
    selector = _load(args.selector)
    result = _load(args.result)
    rows: list[dict[str, Any]] = []
    for mode in ("signed_mean", "conservative_ucb"):
        rows.extend(
            replay_one(
                selector=selector,
                result=result,
                observed_blocks=observed,
                target_blocks=targets,
                proxy_gate_mode=mode,
            )
        )
    payload = {
        "method": "RAUBA-dominance-gate-sensitivity-replay-v1",
        "selector": str(args.selector.resolve()),
        "result": str(args.result.resolve()),
        "observed_blocks": observed,
        "target_blocks": targets,
        "selection_frozen_before_quality": True,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "written", "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
