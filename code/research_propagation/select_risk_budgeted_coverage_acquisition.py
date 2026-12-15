"""Train-only risk-budgeted coverage acquisition for RAUBA-RC2A-ACE.

RC2A-ACE used a fixed exploitation plus reserve heuristic after a clean
train-only probe.  This selector replaces that hand split with a deterministic
greedy objective over repair-evidence coverage:

    F(S) = sum_u w_u * (1 - prod_{l in S} (1 - c_lu))

where atoms ``u`` describe fold/feature sign evidence, fold/feature quantile
evidence, and architecture-depth strata.  Candidate order is chosen by

    (coverage_weight * Delta F + benefit_weight * max(LCB, 0)) / cost^cost_penalty.

Negative or zero-LCB blocks can still enter as coverage reserves, but the JSON
explicitly marks that this is not a quality guarantee.  Inputs must be train
only; held-out/test/quality fields are rejected before any score is computed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import sys
from typing import Any, Mapping

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_rc2a_candidate_blocks import build_fold_rows  # noqa: E402


EPS = 1e-12
FEATURES = ("first_order_gain", "residual_alignment", "curvature_price")
FORBIDDEN_METRIC_KEYWORDS = (
    "ppl",
    "perplexity",
    "accuracy",
    "lm_eval",
    "heldout_metric",
    "validation_metric",
    "test_metric",
    "quality_result",
    "quality_metrics",
)
TRAIN_ONLY_FALSE_KEYS = {
    "heldout_or_test_read",
    "quality_metrics_read",
    "candidate_checkpoint_written",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _stable_json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_train_leakage(value: Any, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            key_lower = key_text.lower()
            child_path = f"{path}.{key_text}"
            if key_lower in TRAIN_ONLY_FALSE_KEYS:
                if child is not False:
                    raise ValueError(f"{child_path} must be false for train-only selection")
                continue
            if key_lower == "validation_or_test_input":
                if child not in (None, "", {}, [], False):
                    raise ValueError(f"{child_path} must be empty for train-only selection")
                continue
            if key_lower in {"test", "heldout", "held_out"}:
                raise ValueError(f"forbidden held-out/test field: {child_path}")
            if key_lower in {"quality", "metrics"} and child not in (None, {}, [], False):
                raise ValueError(f"forbidden quality field: {child_path}")
            if any(keyword in key_lower for keyword in FORBIDDEN_METRIC_KEYWORDS):
                if child not in (None, {}, [], False):
                    raise ValueError(f"forbidden quality/test metric field: {child_path}")
            _reject_train_leakage(child, path=child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_train_leakage(child, path=f"{path}[{index}]")


def _assert_train_only(payload: Mapping[str, Any]) -> None:
    if payload.get("selection_split", "train") != "train":
        raise ValueError("selection_split must be train")
    dataset = str(payload.get("dataset", "")).lower()
    if ":test" in dataset or " test" in dataset or "validation" in dataset:
        raise ValueError("input dataset is not train-only")
    audit = payload.get("audit", {})
    if isinstance(audit, Mapping):
        if audit.get("heldout_or_test_read") is True or audit.get("quality_metrics_read") is True:
            raise ValueError("audit reports held-out/test or quality access")
        if int(audit.get("heldout_reads", 0)) != 0:
            raise ValueError("audit reports heldout reads")
        if int(audit.get("candidate_checkpoints_written", 0)) != 0:
            raise ValueError("selector must run before candidate checkpoints")
    _reject_train_leakage(payload)


def _rows_from_selector(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], int, int]:
    all_blocks = payload.get("all_blocks")
    if not isinstance(all_blocks, list) or not all_blocks:
        raise ValueError("selector JSON lacks all_blocks/folds")
    fold_rows: list[dict[str, Any]] = []
    aggregates: dict[int, dict[str, Any]] = {}
    for block_row in all_blocks:
        if not isinstance(block_row, Mapping):
            raise ValueError("all_blocks rows must be objects")
        block = int(block_row["block"])
        if block in aggregates:
            raise ValueError(f"duplicate block {block}")
        folds = block_row.get("folds")
        if not isinstance(folds, list) or not folds:
            raise ValueError(f"block {block} lacks fold evidence")
        aggregates[block] = {
            "score_lcb": _finite(block_row.get("score_lcb", block_row.get("proxy_lcb", 0.0)), "score_lcb"),
            "score_mean": _finite(block_row.get("score_mean", block_row.get("proxy_mean", 0.0)), "score_mean"),
            "score_standard_error": _finite(
                block_row.get("score_standard_error", block_row.get("standard_error", 0.0)),
                "score_standard_error",
            ),
        }
        for fallback_fold, fold in enumerate(folds):
            if not isinstance(fold, Mapping):
                raise ValueError(f"fold evidence for block {block} must be an object")
            fold_rows.append(
                {
                    "block": block,
                    "fold": int(fold.get("fold", fallback_fold)),
                    "first_order_gain": _finite(fold["first_order_gain"], "first_order_gain"),
                    "residual_alignment": _finite(fold["residual_alignment"], "residual_alignment"),
                    "curvature_price": max(0.0, _finite(fold["curvature_price"], "curvature_price")),
                    "uncertainty": max(0.0, _finite(fold.get("uncertainty", 0.0), "uncertainty")),
                }
            )
    blocks = sorted(aggregates)
    depth = max(blocks) + 1
    fold_count = len({int(row["fold"]) for row in fold_rows})
    return fold_rows, aggregates, depth, fold_count


def _rows_from_probe(payload: Mapping[str, Any], confidence_z: float) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], int, int]:
    rows, _scales, depth, fold_count = build_fold_rows(dict(payload))
    by_block: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        block = int(row["block"])
        by_block.setdefault(block, []).append(row)
    aggregates: dict[int, dict[str, Any]] = {}
    for block, block_rows in sorted(by_block.items()):
        scores = [
            _finite(row["first_order_gain"], "first_order_gain")
            + _finite(row["residual_alignment"], "residual_alignment")
            - max(0.0, _finite(row["curvature_price"], "curvature_price"))
            for row in block_rows
        ]
        mean = sum(scores) / len(scores)
        if len(scores) > 1:
            variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
            se = math.sqrt(max(0.0, variance / len(scores)))
        else:
            se = 0.0
        aggregates[block] = {
            "score_lcb": mean - confidence_z * se,
            "score_mean": mean,
            "score_standard_error": se,
        }
    return rows, aggregates, depth, fold_count


def _extract_evidence(
    payload: Mapping[str, Any],
    *,
    confidence_z: float,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], int, int, str]:
    if isinstance(payload.get("all_blocks"), list):
        rows, aggregates, depth, fold_count = _rows_from_selector(payload)
        return rows, aggregates, depth, fold_count, "selector_all_blocks"
    rows, aggregates, depth, fold_count = _rows_from_probe(payload, confidence_z)
    return rows, aggregates, depth, fold_count, "probe_build_fold_rows"


def _quantile_bucket(value: float, values: list[float]) -> str:
    if not values:
        return "mid"
    ordered = sorted(values)
    lo = ordered[len(ordered) // 3]
    hi = ordered[(2 * len(ordered)) // 3]
    if value < lo:
        return "low"
    if value > hi:
        return "high"
    return "mid"


def _sign_bucket(value: float) -> str:
    if value > EPS:
        return "pos"
    if value < -EPS:
        return "neg"
    return "zero"


def _depth_bin(block: int, depth: int, strata: int) -> int:
    return min(strata - 1, int(block * strata / max(depth, 1)))


def _normalize_abs_values(rows: list[dict[str, Any]], feature: str) -> dict[tuple[int, int], float]:
    values = [abs(_finite(row[feature], feature)) for row in rows]
    positive = [value for value in values if value > EPS]
    scale = sorted(positive)[len(positive) // 2] if positive else 1.0
    out: dict[tuple[int, int], float] = {}
    for row in rows:
        key = (int(row["block"]), int(row["fold"]))
        out[key] = min(1.0, abs(_finite(row[feature], feature)) / max(scale, EPS))
    return out


def _build_atoms(
    rows: list[dict[str, Any]],
    *,
    depth: int,
    depth_strata: int,
) -> tuple[dict[int, dict[str, float]], dict[str, float], dict[str, Any]]:
    by_block = sorted({int(row["block"]) for row in rows})
    fold_feature_values: dict[tuple[int, str], list[float]] = {}
    for row in rows:
        for feature in FEATURES:
            fold_feature_values.setdefault((int(row["fold"]), feature), []).append(_finite(row[feature], feature))
    norm_abs = {feature: _normalize_abs_values(rows, feature) for feature in FEATURES}
    cover: dict[int, dict[str, float]] = {block: {} for block in by_block}
    weights: dict[str, float] = {}
    for row in rows:
        block = int(row["block"])
        fold = int(row["fold"])
        for feature in FEATURES:
            value = _finite(row[feature], feature)
            strength = 0.35 + 0.65 * norm_abs[feature][(block, fold)]
            sign_atom = f"fold={fold}|feature={feature}|sign={_sign_bucket(value)}"
            quantile = _quantile_bucket(value, fold_feature_values[(fold, feature)])
            quantile_atom = f"fold={fold}|feature={feature}|quantile={quantile}"
            cover[block][sign_atom] = max(cover[block].get(sign_atom, 0.0), min(1.0, strength))
            cover[block][quantile_atom] = max(cover[block].get(quantile_atom, 0.0), 0.70)
            weights.setdefault(sign_atom, 1.00)
            weights.setdefault(quantile_atom, 0.65)
    for block in by_block:
        depth_bin = _depth_bin(block, depth, depth_strata)
        depth_atom = f"depth_bin={depth_bin}"
        cover[block][depth_atom] = 1.0
        weights.setdefault(depth_atom, 0.50)
    diagnostics = {
        "atom_count": len(weights),
        "depth_strata": depth_strata,
        "feature_names": list(FEATURES),
        "atom_families": [
            "fold×feature sign",
            "fold×feature quantile tertile",
            "architecture depth stratum",
        ],
    }
    return cover, weights, diagnostics


def coverage_objective(selected: list[int], cover: Mapping[int, Mapping[str, float]], weights: Mapping[str, float]) -> float:
    residual = {atom: 1.0 for atom in weights}
    for block in selected:
        for atom, contribution in cover[block].items():
            residual[atom] *= 1.0 - min(1.0, max(0.0, contribution))
    return sum(weights[atom] * (1.0 - residual_value) for atom, residual_value in residual.items())


def marginal_coverage(
    block: int,
    selected: list[int],
    cover: Mapping[int, Mapping[str, float]],
    weights: Mapping[str, float],
) -> float:
    return coverage_objective([*selected, block], cover, weights) - coverage_objective(selected, cover, weights)


def _costs_from_payload(payload: Mapping[str, Any], blocks: list[int]) -> dict[int, float]:
    intervals = payload.get("intervals", {})
    costs: dict[int, float] = {}
    if isinstance(intervals, Mapping):
        for block in blocks:
            row = intervals.get(str(block), intervals.get(block, {}))
            if isinstance(row, Mapping) and "expected_candidate_cost_seconds" in row:
                costs[block] = max(EPS, _finite(row["expected_candidate_cost_seconds"], "expected_candidate_cost_seconds"))
    default_cost = 1.0
    cost = payload.get("cost", {})
    if isinstance(cost, Mapping) and "expected_candidate_cost_seconds" in cost:
        default_cost = max(EPS, _finite(cost["expected_candidate_cost_seconds"], "expected_candidate_cost_seconds"))
    return {block: costs.get(block, default_cost) for block in blocks}


def _validate_budgets(soft_budget: int, hard_budget: int, block_count: int) -> None:
    if soft_budget < 0:
        raise ValueError("soft_budget must be non-negative")
    if hard_budget < 1:
        raise ValueError("hard_budget must be positive")
    if soft_budget > hard_budget:
        raise ValueError("soft_budget must not exceed hard_budget")
    if hard_budget > block_count:
        raise ValueError("hard_budget must not exceed number of available blocks")


def select(
    payload: Mapping[str, Any],
    *,
    soft_budget: int,
    hard_budget: int,
    confidence_z: float = 1.0,
    coverage_weight: float = 1.0,
    benefit_weight: float = 1.0,
    cost_penalty: float = 1.0,
    depth_strata: int = 4,
) -> dict[str, Any]:
    """Return a deterministic train-only acquisition queue."""

    _assert_train_only(payload)
    for name, value in {
        "confidence_z": confidence_z,
        "coverage_weight": coverage_weight,
        "benefit_weight": benefit_weight,
        "cost_penalty": cost_penalty,
    }.items():
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if depth_strata < 1:
        raise ValueError("depth_strata must be positive")

    rows, aggregates, depth, fold_count, source_schema = _extract_evidence(payload, confidence_z=confidence_z)
    blocks = sorted(aggregates)
    _validate_budgets(soft_budget, hard_budget, len(blocks))
    cover, atom_weights, atom_diagnostics = _build_atoms(rows, depth=depth, depth_strata=depth_strata)
    costs = _costs_from_payload(payload, blocks)
    selected: list[int] = []
    selected_set: set[int] = set()
    trace: list[dict[str, Any]] = []
    coverage_before = 0.0
    for step in range(hard_budget):
        best_key: tuple[float, float, float, float, int] | None = None
        best_row: dict[str, Any] | None = None
        for block in blocks:
            if block in selected_set:
                continue
            delta = marginal_coverage(block, selected, cover, atom_weights)
            lcb = _finite(aggregates[block]["score_lcb"], "score_lcb")
            positive_lcb = max(0.0, lcb)
            cost = max(EPS, costs[block])
            numerator = coverage_weight * delta + benefit_weight * positive_lcb
            gain_per_cost = numerator / (cost**cost_penalty)
            key = (gain_per_cost, positive_lcb, delta, -cost, -block)
            row = {
                "step": step,
                "block": block,
                "marginal_coverage": delta,
                "positive_lcb_benefit": positive_lcb,
                "raw_lcb": lcb,
                "expected_candidate_cost_seconds": cost,
                "marginal_gain_per_cost": gain_per_cost,
                "selected_as": "positive_lcb" if positive_lcb > 0.0 else "coverage_reserve",
            }
            if best_key is None or key > best_key:
                best_key = key
                best_row = row
        if best_row is None:
            raise RuntimeError("risk-budgeted coverage selection stalled")
        block = int(best_row["block"])
        selected.append(block)
        selected_set.add(block)
        coverage_after = coverage_before + float(best_row["marginal_coverage"])
        best_row["coverage_objective_before"] = coverage_before
        best_row["coverage_objective_after"] = coverage_after
        best_row["soft_budget_phase"] = "soft" if step < soft_budget else "hard_reserve"
        trace.append(best_row)
        coverage_before = coverage_after

    initial_exploitation = [
        block
        for block in sorted(blocks, key=lambda item: (-max(0.0, float(aggregates[item]["score_lcb"])), item))
        if float(aggregates[block]["score_lcb"]) > 0.0
    ][:soft_budget]
    intervals = {
        str(block): {
            "proxy_mean": float(aggregates[block]["score_mean"]),
            "proxy_lcb": float(aggregates[block]["score_lcb"]),
            "proxy_ucb": float(
                aggregates[block]["score_mean"]
                + confidence_z * aggregates[block]["score_standard_error"]
            ),
            "expected_candidate_cost_seconds": float(costs[block]),
        }
        for block in blocks
    }
    result = {
        "method": "RAUBA-RC2A-ACE-risk-budgeted-coverage-acquisition-v0",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "post_selection_metrics_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": selected,
        "selected_blocks": sorted(selected),
        "candidate_budget": hard_budget,
        "soft_budget": soft_budget,
        "hard_budget": hard_budget,
        "soft_max_generate": soft_budget,
        "hard_max_generate": hard_budget,
        "initial_exploitation_blocks": initial_exploitation,
        "reserved_exploration_blocks": [block for block in selected if block not in initial_exploitation],
        "intervals": intervals,
        "depth": depth,
        "fold_count": fold_count,
        "source_schema": source_schema,
        "selection_parameters": {
            "confidence_z": confidence_z,
            "coverage_weight": coverage_weight,
            "benefit_weight": benefit_weight,
            "cost_penalty": cost_penalty,
            "depth_strata": depth_strata,
        },
        "provenance": {
            "train_only": True,
            "selection_split": "train",
            "post_selection_metric_fields_read": False,
            "heldout_or_test_fields_read": False,
            "source_payload_sha256": _stable_json_hash(payload),
            "cost_source": "intervals.expected_candidate_cost_seconds if present else 1.0",
        },
        "initial_diagnostics": {
            "initial_positive_lcb_exploitation_blocks": initial_exploitation,
            "positive_lcb_block_count": sum(1 for block in blocks if float(aggregates[block]["score_lcb"]) > 0.0),
            "coverage_atom_count": atom_diagnostics["atom_count"],
            "coverage_objective_empty": 0.0,
            "coverage_objective_final": coverage_before,
        },
        "coverage_diagnostics": atom_diagnostics,
        # Persist the train-only atom representation so downstream
        # constrained selectors can recompute Delta F after applying their
        # own admissibility frontier.  The historical trace alone is not
        # sufficient for a true constrained submodular marginal.
        "coverage_atoms": {
            str(block): {str(atom): float(value) for atom, value in atom_values.items()}
            for block, atom_values in cover.items()
        },
        "coverage_atom_weights": {
            str(atom): float(weight) for atom, weight in atom_weights.items()
        },
        "coverage_objective_trace": trace,
        "block_scores": {
            str(block): {
                "score_lcb": aggregates[block]["score_lcb"],
                "score_mean": aggregates[block]["score_mean"],
                "score_standard_error": aggregates[block]["score_standard_error"],
                "expected_candidate_cost_seconds": costs[block],
            }
            for block in blocks
        },
        "intervals": {
            str(block): {
                "proxy_mean": aggregates[block]["score_mean"],
                "proxy_lcb": aggregates[block]["score_lcb"],
                "proxy_ucb": aggregates[block]["score_mean"]
                + confidence_z * aggregates[block]["score_standard_error"],
                "score_lcb": aggregates[block]["score_lcb"],
                "score_mean": aggregates[block]["score_mean"],
                "score_standard_error": aggregates[block]["score_standard_error"],
                "expected_candidate_cost_seconds": costs[block],
            }
            for block in blocks
        },
        "formula": (
            "F(S)=sum_u w_u*(1-prod_{l in S}(1-c_lu)); "
            "greedy key=(coverage_weight*DeltaF + benefit_weight*max(score_lcb,0)) / "
            "expected_candidate_cost_seconds^cost_penalty"
        ),
        "theory_note": (
            "The coverage term is monotone submodular for fixed atom weights and c_lu in [0,1], "
            "so greedy gives the usual budgeted-coverage heuristic behavior. Positive LCB is only "
            "a train-proxy benefit; zero/negative-LCB selections are coverage reserves and do not "
            "certify held-out quality."
        ),
        "interpretation": (
            "Train-only acquisition queue. It freezes which candidate blocks to construct; "
            "it contains no quality, held-out, or test fields."
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--probe", "--selector", dest="input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-budget", type=int, required=True)
    parser.add_argument("--hard-budget", type=int, required=True)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--benefit-weight", type=float, default=1.0)
    parser.add_argument("--cost-penalty", type=float, default=1.0)
    parser.add_argument("--depth-strata", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    input_path = args.input.resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("input JSON must be an object")
    result = select(
        payload,
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
        confidence_z=args.confidence_z,
        coverage_weight=args.coverage_weight,
        benefit_weight=args.benefit_weight,
        cost_penalty=args.cost_penalty,
        depth_strata=args.depth_strata,
    )
    result["input_path"] = str(input_path)
    result["input_sha256"] = sha256(input_path)
    result["frozen_at_unix"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ordered_acquisition_queue": result["ordered_acquisition_queue"],
                "candidate_budget": result["candidate_budget"],
            }
        )
    )


if __name__ == "__main__":
    main()
