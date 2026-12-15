"""Freeze an orthogonal, train-only rank-fusion shortlist for exact TCAP.

The two input views are deliberately complementary:

* ``block_linear_displacement_gain`` estimates first-order task response;
* ``residual_norm`` measures the magnitude of the source--anchor mismatch.

Their scales are not comparable across architectures, so the selector first
converts each view to a deterministic descending rank and then maximizes the
geometric mean of the two normalized ranks.  In log-rank space this is the
equal-weight minimax compromise between the two views: a block cannot obtain a
high fused score by being invisible to either view.  This is still only a
containment prior.  Exact TCAP remains the deployment gate for every frozen
block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping


_POSTHOC_KEY_MARKERS = (
    "historical",
    "quality_metrics",
    "validation_metric",
    "test_metric",
    "ppl",
    "accuracy",
    "lm_eval",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _empty_historical_provenance(value: Any) -> bool:
    """Recognize legacy diagnostics with no recalled positive/evaluation data.

    Older clean probes persist control rankings under a field named
    ``historical_positive_recall_posthoc``.  The rankings themselves are not
    consumed by this selector, but the field is useful provenance.  It is safe
    to retain only when it contains no positive block, hit, or recall value;
    any populated retrospective evidence remains forbidden.
    """

    if not isinstance(value, Mapping):
        return value in ({}, [], "", None, False)
    allowed = {"historical_positive_blocks", "dcep_lite", "signed_linear", "local_error", "riub_proxy"}
    if set(value) - allowed:
        return False
    if value.get("historical_positive_blocks") not in (None, []):
        return False
    for name, child in value.items():
        if isinstance(child, Mapping):
            if set(child) - {"topk", "hits", "recall"}:
                return False
            if child.get("hits") not in (None, []):
                return False
            if child.get("recall") is not None:
                return False
    return True


def _reject_posthoc_keys(value: Any, *, path: str = "probe") -> None:
    """Reject explicit post-selection/provenance fields recursively."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key).lower()
            if any(marker in key_text for marker in _POSTHOC_KEY_MARKERS):
                # A few legacy probes carry an explicitly empty provenance
                # placeholder (for example ``historical_positive_recall_posthoc``).
                # Empty placeholders cannot affect ranking; non-empty fields are
                # rejected so retrospective quality evidence cannot enter the
                # frozen policy.
                if not ("historical" in key_text and _empty_historical_provenance(child)):
                    raise ValueError(f"probe contains forbidden post-selection field: {path}.{key}")
            _reject_posthoc_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_posthoc_keys(child, path=f"{path}[{index}]")


def _train_only_audit(probe: Mapping[str, Any]) -> None:
    input_audit = probe.get("input_audit", {})
    audit = probe.get("audit", {})
    if input_audit.get("heldout_or_test_read") is not False:
        raise ValueError("rank-fusion probe must be train-only")
    if audit.get("heldout_or_test_read") is not False:
        raise ValueError("rank-fusion probe audit must be train-only")
    if probe.get("quality_metrics_read", False) is not False:
        raise ValueError("rank-fusion probe consumed quality metrics")
    if probe.get("heldout_or_test_read", False) is not False:
        raise ValueError("rank-fusion probe consumed held-out data")
    cost = probe.get("cost", {})
    for key in (
        "heldout_reads",
        "candidate_checkpoint_written",
        "candidate_checkpoints_written",
        "full_code_tensors_materialized",
    ):
        if int(cost.get(key, 0)) != 0:
            raise ValueError(f"rank-fusion probe performed forbidden cost: {key}")
    _reject_posthoc_keys(probe)


def _rank(values: list[float]) -> dict[int, float]:
    order = sorted(range(len(values)), key=lambda block: (-values[block], block))
    denominator = float(len(order))
    return {block: (len(order) - position) / denominator for position, block in enumerate(order)}


def select(probe: Mapping[str, Any], *, shortlist_size: int = 5) -> dict[str, Any]:
    """Select a fixed-budget geometric rank-fusion containment shortlist."""

    _train_only_audit(probe)
    if shortlist_size <= 0:
        raise ValueError("shortlist_size must be positive")
    linear = probe.get("block_linear_displacement_gain")
    residual = probe.get("residual_norm")
    if not isinstance(linear, list) or not isinstance(residual, list) or not linear:
        raise ValueError("probe must contain non-empty structural arrays")
    if len(linear) != len(residual):
        raise ValueError("structural arrays must have equal length")
    if shortlist_size > len(linear):
        raise ValueError("shortlist_size exceeds decoder depth")
    linear_abs = [_finite(value, name=f"block_linear_displacement_gain[{i}]") for i, value in enumerate(linear)]
    residual_abs = [_finite(value, name=f"residual_norm[{i}]") for i, value in enumerate(residual)]
    linear_abs = [abs(value) for value in linear_abs]
    residual_abs = [abs(value) for value in residual_abs]
    rank_linear = _rank(linear_abs)
    rank_residual = _rank(residual_abs)
    fused = {
        block: math.sqrt(max(rank_linear[block] * rank_residual[block], 0.0))
        for block in range(len(linear_abs))
    }
    ranked = sorted(
        (
            {
                "block": block,
                "fused_score": fused[block],
                "linear_rank": rank_linear[block],
                "residual_rank": rank_residual[block],
                "rank_disagreement": abs(rank_linear[block] - rank_residual[block]),
                "linear_abs": linear_abs[block],
                "residual_abs": residual_abs[block],
            }
            for block in range(len(linear_abs))
        ),
        key=lambda row: (-row["fused_score"], row["block"]),
    )
    selected = ranked[:shortlist_size]
    return {
        "method": "RAUBA-orthogonal-rank-fusion-containment-TCAP-Synth",
        "selector_audit_version": "orcf-train-only-v1",
        "forbidden_posthoc_key_scan": True,
        "selected_blocks": [int(row["block"]) for row in selected],
        "shortlist_size": int(shortlist_size),
        "rank_views": ["abs(block_linear_displacement_gain)", "abs(residual_norm)"],
        "formula": "sqrt(rank_abs_linear_gain * rank_abs_residual_norm)",
        "rank_formula": "descending geometric mean of equal-weight train-only ranks; ties by block id",
        "ranked_blocks": ranked,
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
    parser.add_argument("--shortlist-size", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(probe, shortlist_size=args.shortlist_size)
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
