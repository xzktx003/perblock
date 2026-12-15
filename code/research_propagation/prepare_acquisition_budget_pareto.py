#!/usr/bin/env python3
"""Build an offline continuous-score/candidate-cost diagnostic table.

The curve re-ranks a scalar score at each budget. It is not the frozen RAUBA
10+1 set rule, which is defined only at its pre-registered budget.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_propagation.evaluate_acquisition_prediction import evaluate, load_json


def build_curve(probe: dict, oracle: dict, budgets: list[int], *, steps_per_block: int, seconds_per_block: float) -> dict:
    if steps_per_block <= 0 or not math.isfinite(seconds_per_block) or seconds_per_block <= 0:
        raise ValueError("positive finite cost calibration is required")
    block_count = len(oracle.get("blocks", []))
    normalized = sorted(set(map(int, budgets)))
    if not normalized or normalized[0] <= 0 or normalized[-1] > block_count:
        raise ValueError("budgets must lie inside the full block universe")
    probe_without_frozen_set = dict(probe)
    probe_without_frozen_set.pop("selected_blocks", None)
    points = []
    for budget in normalized:
        result = evaluate(probe_without_frozen_set, oracle, budget=budget)
        point = {
            "budget": budget,
            "candidate_fraction": budget / block_count,
            "candidate_block_steps": budget * steps_per_block,
            "projected_candidate_seconds": budget * seconds_per_block,
            "rules": {
                name: {
                    "selected_utility": row["selected_utility"],
                    "oracle_top_k_utility": row["oracle_top_k_utility"],
                    "top_k_utility_regret": row["top_k_utility_regret"],
                    "recall_at_k": row["recall_at_k"],
                    "ndcg_at_k": row["ndcg_at_k"],
                }
                for name, row in result["rules"].items()
            },
        }
        points.append(point)
    return {
        "scope": "offline post-generation continuous-score diagnostic; not frozen RAUBA 10+1",
        "cost_interpretation": "projected from measured sparse candidate generation; no checkpoint generated here",
        "block_count": block_count,
        "steps_per_block": steps_per_block,
        "seconds_per_block": seconds_per_block,
        "points": points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--steps-per-block", type=int, default=50)
    parser.add_argument("--seconds-per-block", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_curve(
        load_json(args.probe),
        load_json(args.oracle),
        args.budgets,
        steps_per_block=args.steps_per_block,
        seconds_per_block=args.seconds_per_block,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
