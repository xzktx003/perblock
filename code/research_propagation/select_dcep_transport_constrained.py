"""Select a fixed-size DCEP lane under a train-only transport-risk budget.

The selector maximizes the event-gain lower confidence bound while constraining
the sum of train-only residual norms.  It never reads held-out/test metrics and
is intended to be frozen before candidate training.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--z", type=float, default=1.96)
    parser.add_argument("--budget-factor", type=float, default=1.0)
    args = parser.parse_args()
    if args.k <= 0 or args.z <= 0 or args.budget_factor <= 0:
        raise ValueError("k, z, and budget-factor must be positive")

    probe = args.probe.resolve()
    payload = json.loads(probe.read_text(encoding="utf-8"))
    if payload.get("input_audit", {}).get("heldout_or_test_read") is not False:
        raise ValueError("transport selector requires a train-only probe")
    scores = payload.get("scores")
    residual = payload.get("residual_norm")
    if not isinstance(scores, list) or not isinstance(residual, list) or len(scores) != len(residual):
        raise ValueError("probe must contain aligned scores and residual_norm")
    blocks = sorted(int(item["block"]) for item in scores)
    if len(blocks) != len(set(blocks)) or any(block < 0 for block in blocks):
        raise ValueError("probe block IDs must be unique and non-negative")
    if args.k > len(blocks):
        raise ValueError("k exceeds probe block count")
    by_block = {int(item["block"]): item for item in scores}
    residual_by_block = {block: float(residual[block]) for block in blocks}
    if any(value < 0 for value in residual_by_block.values()):
        raise ValueError("residual norms must be non-negative")

    median_residual = statistics.median(residual_by_block.values())
    budget = args.k * median_residual * args.budget_factor
    utility = {
        block: float(by_block[block]["score"]) - args.z * float(by_block[block]["standard_error"])
        for block in blocks
    }
    best = None
    feasible = 0
    for combination in itertools.combinations(blocks, args.k):
        risk = sum(residual_by_block[block] for block in combination)
        if risk > budget:
            continue
        feasible += 1
        value = sum(utility[block] for block in combination)
        key = (value, -risk, tuple(-block for block in combination))
        if best is None or key > best[0]:
            best = (key, combination, value, risk)
    if best is None:
        raise RuntimeError("no feasible transport-constrained combination")
    _, combination, objective, risk = best
    result = {
        "method": "DCEP-TR transport-constrained lower-confidence-bound selection",
        "selected_blocks": list(combination),
        "k": args.k,
        "confidence_z": args.z,
        "budget_factor": args.budget_factor,
        "transport_risk_field": "residual_norm",
        "median_residual_norm": median_residual,
        "transport_budget": budget,
        "selected_transport_risk": risk,
        "selected_lcb_objective": objective,
        "feasible_combinations": feasible,
        "candidate_block_count": len(blocks),
        "source_probe": str(probe),
        "source_probe_sha256": sha256(probe),
        "selection_split": payload.get("input_audit", {}).get("selection_split", "unknown"),
        "heldout_or_test_read": False,
        "frozen_at_unix": time.time(),
        "utility_by_block": {str(block): utility[block] for block in blocks},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": list(combination), "transport_budget": budget, "selected_transport_risk": risk}, ensure_ascii=False))


if __name__ == "__main__":
    main()
