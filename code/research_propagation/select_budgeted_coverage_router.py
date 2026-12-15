"""Train-only budgeted coverage selector for DCEP probes.

The router is a candidate-free preselector: it consumes clean DCEP probe
scores plus train-only control rankings and picks a fixed block budget by
covering disagreement, control views, event-signature/features, and depth
strata.  It never reads validation/test quality or historical positives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np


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
RANK_BUCKET_WEIGHTS = {
    "top1": 1.00,
    "top3": 0.80,
    "top6": 0.60,
    "top10": 0.40,
    "rest": 0.10,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _reject_metric_leakage(value: Any, *, path: str = "probe") -> None:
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
        raise ValueError("budgeted coverage selector requires input_audit.heldout_or_test_read=false")
    audit = probe.get("audit", {})
    if audit and audit.get("heldout_or_test_read") is not False:
        raise ValueError("budgeted coverage selector requires audit.heldout_or_test_read=false")
    for container in (probe.get("cost", {}), audit):
        if int(container.get("heldout_reads", 0)) != 0:
            raise ValueError("budgeted coverage selector refuses probes with heldout reads")
        if int(container.get("candidate_checkpoints_written", 0)) != 0:
            raise ValueError("budgeted coverage selector must run before candidate checkpoints")
    _reject_metric_leakage(probe)


def _normalize(values: Mapping[int, float], *, larger_is_better: bool = True) -> dict[int, float]:
    low = min(values.values())
    high = max(values.values())
    scale = max(high - low, EPS)
    out = {block: (value - low) / scale for block, value in values.items()}
    if larger_is_better:
        return out
    return {block: 1.0 - value for block, value in out.items()}


def _rank_score(rank_list: list[Any], blocks: list[int]) -> dict[int, float]:
    score = {block: 0.0 for block in blocks}
    if not rank_list:
        return score
    n = len(rank_list)
    for rank, value in enumerate(rank_list):
        block = int(value)
        if block in score:
            score[block] = (n - rank) / n
    return score


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "rest"
    if rank == 1:
        return "top1"
    if rank <= 3:
        return "top3"
    if rank <= 6:
        return "top6"
    if rank <= 10:
        return "top10"
    return "rest"


def _rank_buckets(
    values: Mapping[int, float],
    blocks: list[int],
    *,
    explicit_rank_list: list[Any] | None = None,
) -> dict[int, str]:
    if explicit_rank_list is not None:
        ranks = {
            int(block): rank
            for rank, block in enumerate(explicit_rank_list, start=1)
            if int(block) in values
        }
    else:
        ranks = {
            block: rank
            for rank, block in enumerate(
                sorted(blocks, key=lambda item: (-values[item], item)),
                start=1,
            )
        }
    return {block: _rank_bucket(ranks.get(block)) for block in blocks}


def _severity_view(probe: Mapping[str, Any], blocks: list[int]) -> tuple[dict[int, float], dict[str, Any]]:
    """Build a train-only perturbation severity view.

    Severity uses only arrays produced by the DCEP train probe:
    ``abs(block_linear_displacement_gain) * residual_norm * cotangent_norm``.
    Missing arrays fall back to a zero view so old clean probes remain usable.
    """

    keys = ("block_linear_displacement_gain", "residual_norm", "cotangent_norm")
    arrays = {key: probe.get(key) for key in keys}
    if any(not isinstance(arrays[key], list) for key in keys):
        return {block: 0.0 for block in blocks}, {
            "available": False,
            "fallback": "missing severity arrays -> zero view",
            "formula": "abs(block_linear_displacement_gain) * residual_norm * cotangent_norm",
        }
    raw = {}
    try:
        for block in blocks:
            raw[block] = (
                abs(_finite_float(arrays["block_linear_displacement_gain"][block], name="linear displacement"))
                * abs(_finite_float(arrays["residual_norm"][block], name="residual norm"))
                * abs(_finite_float(arrays["cotangent_norm"][block], name="cotangent norm"))
            )
    except IndexError:
        return {block: 0.0 for block in blocks}, {
            "available": False,
            "fallback": "short severity arrays -> zero view",
            "formula": "abs(block_linear_displacement_gain) * residual_norm * cotangent_norm",
        }
    return _normalize(raw), {
        "available": True,
        "fallback": None,
        "formula": "normalize(abs(block_linear_displacement_gain) * residual_norm * cotangent_norm)",
    }


def _row_estimate_view(
    rows: Mapping[int, Mapping[str, Any]],
    blocks: list[int],
    key: str,
    *,
    absolute: bool = False,
) -> tuple[dict[int, float], dict[str, Any]]:
    raw = {}
    missing = []
    for block in blocks:
        if key not in rows[block]:
            missing.append(block)
            raw[block] = 0.0
            continue
        value = _finite_float(rows[block][key], name=key)
        raw[block] = abs(value) if absolute else value
    if missing:
        return {block: 0.0 for block in blocks}, {
            "available": False,
            "fallback": f"missing row field {key} -> zero view",
            "formula": f"normalize({'abs(' if absolute else ''}{key}{')' if absolute else ''})",
        }
    return _normalize(raw), {
        "available": True,
        "fallback": None,
        "formula": f"normalize({'abs(' if absolute else ''}{key}{')' if absolute else ''})",
    }


def _top_level_abs_view(
    probe: Mapping[str, Any],
    blocks: list[int],
    key: str,
) -> tuple[dict[int, float], dict[str, Any]]:
    values = probe.get(key)
    if not isinstance(values, list):
        return {block: 0.0 for block in blocks}, {
            "available": False,
            "fallback": f"missing top-level {key} -> zero view",
            "formula": f"normalize(abs({key}))",
        }
    raw = {}
    try:
        for block in blocks:
            raw[block] = abs(_finite_float(values[block], name=key))
    except IndexError:
        return {block: 0.0 for block in blocks}, {
            "available": False,
            "fallback": f"short top-level {key} -> zero view",
            "formula": f"normalize(abs({key}))",
        }
    return _normalize(raw), {
        "available": True,
        "fallback": None,
        "formula": f"normalize(abs({key}))",
    }


def _module_risk(row: Mapping[str, Any]) -> tuple[float, float]:
    modules = list(row.get("modules", []))
    blocked = potential = 0.0
    imbalance = []
    for module in modules:
        blocked += float(module.get("sampled_blocked_events", 0.0))
        potential += float(module.get("sampled_potential_events", 0.0))
        reachable = float(module.get("sampled_reachable_events", 0.0))
        positive = float(module.get("sampled_positive_reachable_events", 0.0))
        negative = float(module.get("sampled_negative_reachable_events", 0.0))
        imbalance.append(abs(positive - negative) / max(reachable, EPS))
    saturation = min(1.0, blocked / max(potential, EPS))
    balance = sum(imbalance) / max(len(imbalance), 1)
    return saturation, min(1.0, balance)


def _row_feature_vector(
    *,
    block: int,
    depth: int,
    normalized_views: Mapping[str, Mapping[int, float]],
    signature: list[Any],
) -> np.ndarray:
    if signature:
        vector = np.asarray(signature, dtype=np.float64)
    else:
        vector = np.asarray(
            [
                normalized_views["dcep"][block],
                normalized_views["signed"][block],
                normalized_views["local"][block],
                normalized_views["riub"][block],
                block / max(depth - 1, 1),
                normalized_views["saturation"][block],
                normalized_views["event_balance"][block],
                normalized_views["severity"][block],
                normalized_views["positive_event"][block],
                normalized_views["absolute_event"][block],
                normalized_views["signed_abs"][block],
            ],
            dtype=np.float64,
        )
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"block {block} lacks a finite coverage feature vector")
    norm = float(np.linalg.norm(vector))
    if norm <= EPS:
        return np.zeros_like(vector)
    return vector / norm


def _depth_bin(block: int, depth: int, strata: int) -> int:
    return min(strata - 1, int(block * strata / max(depth, 1)))


def select(
    probe: Mapping[str, Any],
    *,
    budget: int,
    depth_strata: int = 4,
    disagreement_weight: float = 0.45,
    view_coverage_weight: float = 0.25,
    facility_weight: float = 0.20,
    depth_weight: float = 0.10,
) -> dict[str, Any]:
    _validate_train_only(probe)
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain full DCEP score rows")
    weights = {
        "disagreement_weight": disagreement_weight,
        "view_coverage_weight": view_coverage_weight,
        "facility_weight": facility_weight,
        "depth_weight": depth_weight,
    }
    for name, value in weights.items():
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and non-negative")
    if budget < 1 or budget > len(rows):
        raise ValueError("budget must be in [1, number of scored blocks]")
    if depth_strata < 1:
        raise ValueError("depth_strata must be positive")

    by_block: dict[int, Mapping[str, Any]] = {}
    saturation_raw: dict[int, float] = {}
    balance_raw: dict[int, float] = {}
    for row in rows:
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block {block}")
        by_block[block] = row
        saturation_raw[block], balance_raw[block] = _module_risk(row)
    blocks = sorted(by_block)
    depth = max(blocks) + 1
    if len(blocks) != depth:
        raise ValueError("budgeted coverage currently expects full contiguous block scores")

    controls = probe.get("controls", {})
    severity, severity_provenance = _severity_view(probe, blocks)
    positive_event, positive_event_provenance = _row_estimate_view(
        by_block,
        blocks,
        "positive_event_estimate",
    )
    absolute_event, absolute_event_provenance = _row_estimate_view(
        by_block,
        blocks,
        "absolute_event_estimate",
        absolute=True,
    )
    signed_abs, signed_abs_provenance = _top_level_abs_view(
        probe,
        blocks,
        "block_linear_displacement_gain",
    )
    control_ranks = {
        "signed": list(controls.get("signed_linear", [])),
        "local": list(controls.get("local_error", [])),
        "riub": list(controls.get("riub_proxy", [])),
    }
    normalized_views = {
        "dcep": _normalize(
            {block: _finite_float(by_block[block]["lower_confidence_bound"], name="LCB") for block in blocks}
        ),
        "signed": _rank_score(control_ranks["signed"], blocks),
        "local": _rank_score(control_ranks["local"], blocks),
        "riub": _rank_score(control_ranks["riub"], blocks),
        "severity": severity,
        "positive_event": positive_event,
        "absolute_event": absolute_event,
        "signed_abs": signed_abs,
        "saturation": _normalize(saturation_raw),
        "event_balance": _normalize(balance_raw),
    }
    views = (
        "dcep",
        "signed",
        "local",
        "riub",
        "severity",
        "positive_event",
        "absolute_event",
        "signed_abs",
    )
    rank_buckets = {
        "dcep": _rank_buckets(normalized_views["dcep"], blocks),
        "signed": _rank_buckets(normalized_views["signed"], blocks, explicit_rank_list=control_ranks["signed"]),
        "local": _rank_buckets(normalized_views["local"], blocks, explicit_rank_list=control_ranks["local"]),
        "riub": _rank_buckets(normalized_views["riub"], blocks, explicit_rank_list=control_ranks["riub"]),
        "severity": _rank_buckets(normalized_views["severity"], blocks),
        "positive_event": _rank_buckets(normalized_views["positive_event"], blocks),
        "absolute_event": _rank_buckets(normalized_views["absolute_event"], blocks),
        "signed_abs": _rank_buckets(normalized_views["signed_abs"], blocks),
    }
    disagreement = {}
    for block in blocks:
        view_values = np.asarray([normalized_views[view][block] for view in views], dtype=np.float64)
        disagreement[block] = float(view_values.std() + 0.5 * view_values.max())
    disagreement = _normalize(disagreement)

    features = {
        block: _row_feature_vector(
            block=block,
            depth=depth,
            normalized_views=normalized_views,
            signature=list(by_block[block].get("event_signature", [])),
        )
        for block in blocks
    }
    selected: list[int] = []
    selected_set: set[int] = set()
    covered_rank_buckets: set[tuple[str, str]] = set()
    covered_bins: set[int] = set()
    facility_best = {block: 0.0 for block in blocks}
    trace = []
    for _ in range(budget):
        best = None
        for block in blocks:
            if block in selected_set:
                continue
            candidate_buckets = {
                view: rank_buckets[view][block]
                for view in views
            }
            newly_covered = [
                (view, bucket)
                for view, bucket in candidate_buckets.items()
                if (view, bucket) not in covered_rank_buckets
            ]
            view_gain = sum(RANK_BUCKET_WEIGHTS[bucket] for _view, bucket in newly_covered) / len(views)
            facility_gain = 0.0
            for target in blocks:
                similarity = max(0.0, float(np.dot(features[block], features[target])))
                facility_gain += max(0.0, similarity - facility_best[target])
            facility_gain /= len(blocks)
            bin_id = _depth_bin(block, depth, depth_strata)
            depth_gain = 0.0 if bin_id in covered_bins else 1.0
            marginal = (
                disagreement_weight * disagreement[block]
                + view_coverage_weight * view_gain
                + facility_weight * facility_gain
                + depth_weight * depth_gain
            )
            key = (marginal, disagreement[block], view_gain, facility_gain, -block)
            if best is None or key > best[0]:
                best = (
                    key,
                    block,
                    view_gain,
                    facility_gain,
                    depth_gain,
                    bin_id,
                    marginal,
                    candidate_buckets,
                    newly_covered,
                )
        if best is None:
            raise RuntimeError("budgeted coverage selection stalled")
        (
            _,
            block,
            view_gain,
            facility_gain,
            depth_gain,
            bin_id,
            marginal,
            candidate_buckets,
            newly_covered,
        ) = best
        selected.append(block)
        selected_set.add(block)
        covered_rank_buckets.update(newly_covered)
        covered_bins.add(bin_id)
        for target in blocks:
            similarity = max(0.0, float(np.dot(features[block], features[target])))
            facility_best[target] = max(facility_best[target], similarity)
        trace.append(
            {
                "block": block,
                "marginal_gain": marginal,
                "disagreement": disagreement[block],
                "view_gain": view_gain,
                "facility_gain": facility_gain,
                "depth_gain": depth_gain,
                "depth_bin": bin_id,
                "rank_buckets": candidate_buckets,
                "new_rank_buckets": [f"{view}:{bucket}" for view, bucket in newly_covered],
                "view_scores": {view: normalized_views[view][block] for view in views},
            }
        )

    return {
        "method": "Budgeted train-only multi-view coverage router",
        "selected_blocks": selected,
        "budget": budget,
        "depth_strata": depth_strata,
        **weights,
        "formula": (
            "greedy marginal = wd*proxy_disagreement + wv*multi_view_rank_coverage "
            "+ wf*facility_feature_coverage + wz*new_depth_stratum; "
            "rank buckets are top1/rank2-3(top3)/rank4-6(top6)/rank7-10(top10)/rest "
            f"with weights {RANK_BUCKET_WEIGHTS}; "
            "severity = normalize(abs(block_linear_displacement_gain) * residual_norm * cotangent_norm); "
            "directional_events = normalize(positive_event_estimate), "
            "normalize(abs(absolute_event_estimate)), normalize(abs(block_linear_displacement_gain))"
        ),
        "rank_bucket_weights": RANK_BUCKET_WEIGHTS,
        "severity_view": severity_provenance,
        "directional_event_views": {
            "positive_event": positive_event_provenance,
            "absolute_event": absolute_event_provenance,
            "signed_abs": signed_abs_provenance,
        },
        "selection_split": probe.get("input_audit", {}).get("selection_split", "train"),
        "heldout_or_test_read": False,
        "trace": trace,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
        "probe_method": probe.get("method"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--depth-strata", type=int, default=4)
    parser.add_argument("--disagreement-weight", type=float, default=0.45)
    parser.add_argument("--view-coverage-weight", type=float, default=0.25)
    parser.add_argument("--facility-weight", type=float, default=0.20)
    parser.add_argument("--depth-weight", type=float, default=0.10)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        budget=args.budget,
        depth_strata=args.depth_strata,
        disagreement_weight=args.disagreement_weight,
        view_coverage_weight=args.view_coverage_weight,
        facility_weight=args.facility_weight,
        depth_weight=args.depth_weight,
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
    print(json.dumps({"selected_blocks": result["selected_blocks"], "budget": result["budget"]}))


if __name__ == "__main__":
    main()
