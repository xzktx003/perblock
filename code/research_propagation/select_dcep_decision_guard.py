"""Train-only DCEP decision-guard block selector.

This selector is intentionally candidate-free: it reads only DCEP probe rows
and turns the lower-confidence-bound ranking into a guarded ranking that
penalizes uncertain, saturated, imbalanced, or module-fragile blocks.  The
guard is a deterministic pre-candidate decision rule, not a heldout/test gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping


FORBIDDEN_METRIC_KEYWORDS = (
    "historical",
    "history",
    "heldout_metric",
    "validation_metric",
    "test_metric",
    "ppl",
    "accuracy",
    "lm_eval",
    "c4_metric",
)
ALLOWED_AUDIT_KEYS = {"heldout_or_test_read", "heldout_reads", "test_metrics_used_for_selection"}
EPS = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _reject_metric_leakage(value: Any, *, path: str = "probe") -> None:
    """Reject posthoc quality fields while allowing explicit train-only audits."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            key_lower = key_text.lower()
            if key_text not in ALLOWED_AUDIT_KEYS and any(
                keyword in key_lower for keyword in FORBIDDEN_METRIC_KEYWORDS
            ):
                raise ValueError(f"forbidden post-selection metric field: {path}.{key_text}")
            _reject_metric_leakage(child, path=f"{path}.{key_text}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_metric_leakage(child, path=f"{path}[{index}]")


def _validate_train_only(probe: Mapping[str, Any]) -> None:
    if probe.get("input_audit", {}).get("heldout_or_test_read") is not False:
        raise ValueError("DCEP decision guard requires input_audit.heldout_or_test_read=false")
    audit = probe.get("audit", {})
    if audit and audit.get("heldout_or_test_read") is not False:
        raise ValueError("DCEP decision guard requires audit.heldout_or_test_read=false")
    for container in (probe.get("cost", {}), audit):
        if int(container.get("heldout_reads", 0)) != 0:
            raise ValueError("DCEP decision guard refuses probes with heldout reads")
        if int(container.get("candidate_checkpoints_written", 0)) != 0:
            raise ValueError("DCEP decision guard must run before candidate checkpoint generation")
    _reject_metric_leakage(probe)


def _normalize(values: Mapping[int, float], *, larger_is_better: bool) -> dict[int, float]:
    low = min(values.values())
    high = max(values.values())
    scale = max(high - low, EPS)
    normalized = {block: (value - low) / scale for block, value in values.items()}
    if larger_is_better:
        return normalized
    return {block: 1.0 - value for block, value in normalized.items()}


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / max(float(denominator), EPS)


def _module_event_balance_risk(modules: list[Mapping[str, Any]]) -> float:
    risks = []
    for module in modules:
        reachable = float(module.get("sampled_reachable_events", 0.0))
        positive = float(module.get("sampled_positive_reachable_events", 0.0))
        negative = float(module.get("sampled_negative_reachable_events", 0.0))
        if reachable <= 0:
            risks.append(1.0)
        else:
            risks.append(min(1.0, abs(positive - negative) / reachable))
    return sum(risks) / max(len(risks), 1)


def _module_saturation_risk(modules: list[Mapping[str, Any]]) -> float:
    blocked_weighted = 0.0
    potential = 0.0
    for module in modules:
        module_potential = float(module.get("sampled_potential_events", 0.0))
        blocked_weighted += float(module.get("sampled_blocked_events", 0.0))
        potential += module_potential
    return min(1.0, _ratio(blocked_weighted, potential))


def _module_stress_risk(row: Mapping[str, Any], modules: list[Mapping[str, Any]]) -> float:
    if not modules:
        return 1.0
    negative_mass = 0.0
    absolute_mass = 0.0
    negative_modules = 0
    for module in modules:
        lcb = _finite_float(module.get("lower_confidence_bound", 0.0), name="module LCB")
        negative_mass += max(0.0, -lcb)
        absolute_mass += abs(lcb)
        negative_modules += int(lcb < 0.0)
    block_scale = abs(_finite_float(row["lower_confidence_bound"], name="block LCB"))
    mass_risk = negative_mass / max(absolute_mass + block_scale, EPS)
    count_risk = negative_modules / len(modules)
    return min(1.0, 0.5 * mass_risk + 0.5 * count_risk)


def block_guard_features(row: Mapping[str, Any]) -> dict[str, float]:
    modules = list(row.get("modules", []))
    if not modules:
        raise ValueError(f"block {row.get('block')} lacks module-level DCEP statistics")
    score = _finite_float(row.get("score", 0.0), name="score")
    standard_error = _finite_float(row["standard_error"], name="standard_error")
    uncertainty = min(1.0, standard_error / (abs(score) + standard_error + EPS))
    return {
        "lower_confidence_bound": _finite_float(row["lower_confidence_bound"], name="LCB"),
        "uncertainty_risk": uncertainty,
        "saturation_risk": _module_saturation_risk(modules),
        "event_balance_risk": _module_event_balance_risk(modules),
        "module_stress_risk": _module_stress_risk(row, modules),
    }


def select(
    probe: Mapping[str, Any],
    *,
    k: int = 6,
    uncertainty_weight: float = 0.15,
    saturation_weight: float = 0.10,
    event_balance_weight: float = 0.10,
    module_stress_weight: float = 0.15,
) -> dict[str, Any]:
    _validate_train_only(probe)
    if k < 1:
        raise ValueError("k must be positive")
    weights = {
        "uncertainty_weight": uncertainty_weight,
        "saturation_weight": saturation_weight,
        "event_balance_weight": event_balance_weight,
        "module_stress_weight": module_stress_weight,
    }
    for name, value in weights.items():
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and non-negative")
    rows = probe.get("scores")
    if not isinstance(rows, list) or len(rows) < k:
        raise ValueError("probe must contain at least k DCEP score rows")

    features_by_block: dict[int, dict[str, float]] = {}
    for row in rows:
        block = int(row["block"])
        if block in features_by_block:
            raise ValueError(f"duplicate block {block}")
        features_by_block[block] = block_guard_features(row)

    quality = _normalize(
        {block: values["lower_confidence_bound"] for block, values in features_by_block.items()},
        larger_is_better=True,
    )
    guarded = {}
    for block, values in features_by_block.items():
        penalty = (
            uncertainty_weight * values["uncertainty_risk"]
            + saturation_weight * values["saturation_risk"]
            + event_balance_weight * values["event_balance_risk"]
            + module_stress_weight * values["module_stress_risk"]
        )
        guarded[block] = quality[block] - penalty

    dcep_lcb_topk = sorted(
        features_by_block,
        key=lambda block: (-features_by_block[block]["lower_confidence_bound"], block),
    )[:k]
    selected = sorted(
        features_by_block,
        key=lambda block: (-guarded[block], -features_by_block[block]["lower_confidence_bound"], block),
    )[:k]
    return {
        "method": "DCEP decision guard train-only risk-adjusted LCB selector",
        "selected_blocks": selected,
        "dcep_lcb_topk": dcep_lcb_topk,
        "returned_dcep_topk": selected == dcep_lcb_topk,
        "k": k,
        "selection_split": probe.get("input_audit", {}).get("selection_split", "train"),
        "heldout_or_test_read": False,
        "formula": (
            "guarded_score = minmax(LCB) - wu*uncertainty - ws*saturation "
            "- we*event_balance - wm*module_stress"
        ),
        **weights,
        "ranking": [
            {
                "block": block,
                "guarded_score": guarded[block],
                "quality_norm": quality[block],
                **features_by_block[block],
            }
            for block in sorted(
                features_by_block,
                key=lambda b: (-guarded[b], -features_by_block[b]["lower_confidence_bound"], b),
            )
        ],
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
        "probe_method": probe.get("method"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--uncertainty-weight", type=float, default=0.15)
    parser.add_argument("--saturation-weight", type=float, default=0.10)
    parser.add_argument("--event-balance-weight", type=float, default=0.10)
    parser.add_argument("--module-stress-weight", type=float, default=0.15)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        k=args.k,
        uncertainty_weight=args.uncertainty_weight,
        saturation_weight=args.saturation_weight,
        event_balance_weight=args.event_balance_weight,
        module_stress_weight=args.module_stress_weight,
    )
    result.update(
        {
            "source_probe": str(probe_path),
            "source_probe_sha256": sha256(probe_path),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "dcep_lcb_topk": result["dcep_lcb_topk"],
                "returned_dcep_topk": result["returned_dcep_topk"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
