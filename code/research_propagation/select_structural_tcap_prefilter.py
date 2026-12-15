"""Freeze a train-only structural shortlist for exact TCAP-Synth.

The structural score is deliberately a *containment prior*, not a deployment
decision.  It is computed from the sampled source--anchor block displacement
and the train-fold linearized loss proxy.  Exact TCAP-Synth remains the only
component allowed to accept/reject a block.  This separation lets us charge
the cheap screening pass and the exact candidate pass independently while
avoiding the common proxy-as-quality-leakage failure mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _train_only_audit(probe: Mapping[str, Any]) -> None:
    input_audit = probe.get("input_audit", {})
    audit = probe.get("audit", {})
    if input_audit.get("heldout_or_test_read") is not False:
        raise ValueError("structural probe must be train-only")
    if audit.get("heldout_or_test_read") is not False:
        raise ValueError("structural probe audit must be train-only")
    if probe.get("quality_metrics_read", False) is not False:
        raise ValueError("structural probe consumed quality metrics")
    if probe.get("heldout_or_test_read", False) is not False:
        raise ValueError("structural probe consumed held-out data")
    cost = probe.get("cost", {})
    for key in (
        "heldout_reads",
        "candidate_checkpoint_written",
        "candidate_checkpoints_written",
        "full_code_tensors_materialized",
    ):
        if int(cost.get(key, 0)) != 0:
            raise ValueError(f"structural probe performed forbidden cost: {key}")


def select(
    probe: Mapping[str, Any],
    *,
    shortlist_size: int = 2,
    score_key: str = "block_linear_displacement_gain",
) -> dict[str, Any]:
    """Return a frozen structural containment shortlist.

    ``score_key`` is intentionally restricted to the train-only structural
    fields emitted by the DCEP probe.  The default ranks larger linearized
    displacement gains first.  The exact TCAP pass must still run on every
    returned block; this selector never reads quality metrics and never
    materializes a candidate checkpoint.
    """

    _train_only_audit(probe)
    if shortlist_size <= 0:
        raise ValueError("shortlist_size must be positive")
    allowed = {"block_linear_displacement_gain", "residual_norm", "cotangent_norm"}
    if score_key not in allowed:
        raise ValueError(f"score_key is not allowlisted: {score_key}")
    values = probe.get(score_key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"structural probe must contain {score_key}")
    if shortlist_size > len(values):
        raise ValueError("shortlist_size exceeds decoder depth")
    ranked = sorted(
        (
            {"block": index, "score": _finite(value, name=f"{score_key}[{index}]")}
            for index, value in enumerate(values)
        ),
        key=lambda row: (-row["score"], row["block"]),
    )
    selected = ranked[:shortlist_size]
    return {
        "method": "RAUBA-structural-containment-prefilter-TCAP-Synth",
        "selected_blocks": [int(row["block"]) for row in selected],
        "shortlist_size": int(shortlist_size),
        "score_key": score_key,
        "ranked_blocks": ranked,
        "rank_formula": f"descending train-only {score_key}; ties by block id",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "candidate_parent_models": 0,
        "exact_downstream_gate": "TCAP-Synth train-fold suffix NLL over every frozen block",
        "proxy_is_not_deployment_decision": True,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shortlist-size", type=int, default=2)
    parser.add_argument("--score-key", default="block_linear_displacement_gain")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(probe, shortlist_size=args.shortlist_size, score_key=args.score_key)
    result.update(
        {
            "probe": str(probe_path),
            "probe_sha256": sha256(probe_path),
            "screening_elapsed_seconds": float(probe.get("timing", {}).get("elapsed_seconds", 0.0)),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": result["selected_blocks"], "shortlist_size": result["shortlist_size"]}))


if __name__ == "__main__":
    main()
