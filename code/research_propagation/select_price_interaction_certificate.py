"""Train-only Quantization Price--Interaction Certificate (PI-Cert).

PI-Cert is a candidate-acquisition rule, not a quality guarantee.  It uses
only a DCEP-style train probe to answer a narrower question than CIRS:
which blocks cannot yet be explained by already selected blocks?  A block is
explained when a selected witness has both a conservative utility advantage
and no worse quantization price, or when its optimistic singleton utility and
possible cross-layer complementarity are below a normalized threshold.

The price is deliberately a vector (reachability, blocked-event rate,
uncertainty, RIUB proxy, and population scale).  We retain a partial order
instead of collapsing it into a tuned scalar.  Interaction is an upper bound
from train-only error-mode signatures; old probes without explicit event
signatures use a documented module-statistics fallback.  Exact TCAP and CIRS
must still be run on the frozen shortlist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


EPS = 1e-12


def _finite(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _minmax(values: Mapping[int, float]) -> dict[int, float]:
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= EPS:
        return {key: 0.5 for key in values}
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


def _mean(values: Sequence[float], *, default: float = 0.0) -> float:
    return sum(values) / len(values) if values else default


def _module_aggregates(row: Mapping[str, Any]) -> tuple[dict[str, float], list[float] | None]:
    """Aggregate module-level train statistics without materializing weights."""

    modules = row.get("modules", [])
    if not isinstance(modules, list):
        modules = []
    reachable = blocked = potential = positive = negative = 0.0
    estimates: list[float] = []
    standard_errors: list[float] = []
    scales: list[float] = []
    populations: list[float] = []
    signatures: list[list[float]] = []
    for index, module in enumerate(modules):
        if not isinstance(module, Mapping):
            continue
        potential += max(0.0, _finite(module.get("sampled_potential_events", 0.0), name=f"module[{index}].potential"))
        reachable += max(0.0, _finite(module.get("sampled_reachable_events", 0.0), name=f"module[{index}].reachable"))
        blocked += max(0.0, _finite(module.get("sampled_blocked_events", 0.0), name=f"module[{index}].blocked"))
        positive += max(0.0, _finite(module.get("sampled_positive_reachable_events", 0.0), name=f"module[{index}].positive"))
        negative += max(0.0, _finite(module.get("sampled_negative_reachable_events", 0.0), name=f"module[{index}].negative"))
        estimates.append(abs(_finite(module.get("estimate", 0.0), name=f"module[{index}].estimate")))
        standard_errors.append(abs(_finite(module.get("standard_error", 0.0), name=f"module[{index}].standard_error")))
        scales.append(abs(_finite(module.get("scale_abs_mean_sample", 0.0), name=f"module[{index}].scale")))
        populations.append(max(0.0, _finite(module.get("population_size", 0.0), name=f"module[{index}].population")))
        signature = module.get("event_signature")
        if isinstance(signature, list) and signature:
            signatures.append([_finite(value, name=f"module[{index}].event_signature") for value in signature])
    denominator = max(potential, 1.0)
    signature_mean: list[float] | None = None
    if signatures:
        width = min(len(signature) for signature in signatures)
        if width:
            signature_mean = [_mean([signature[column] for signature in signatures]) for column in range(width)]
    aggregate = {
        "reachability": reachable / denominator,
        "blocked_rate": blocked / denominator,
        "positive_negative_balance": (positive - negative) / denominator,
        "mean_abs_estimate": _mean(estimates),
        "mean_standard_error": _mean(standard_errors),
        "mean_scale": _mean(scales),
        "log_population": math.log1p(_mean(populations)),
    }
    return aggregate, signature_mean


def _standardize(vectors: Mapping[int, Sequence[float]]) -> dict[int, list[float]]:
    width = max((len(vector) for vector in vectors.values()), default=0)
    columns: list[list[float]] = [[] for _ in range(width)]
    for vector in vectors.values():
        padded = list(vector) + [0.0] * (width - len(vector))
        for index, value in enumerate(padded):
            columns[index].append(float(value))
    means = [_mean(column) for column in columns]
    scales = []
    for column, mean in zip(columns, means):
        variance = _mean([(value - mean) ** 2 for value in column])
        scales.append(math.sqrt(variance) if variance > EPS else 1.0)
    return {
        block: [(float(value) - means[index]) / scales[index] for index, value in enumerate(list(vector) + [0.0] * (width - len(vector)))]
        for block, vector in vectors.items()
    }


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    denominator = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    if denominator <= EPS:
        return 0.0
    return max(-1.0, min(1.0, numerator / denominator))


def _price_dominates(left: Sequence[float], right: Sequence[float], tolerance: float) -> bool:
    """Return whether ``left`` is no more expensive than ``right``."""

    no_worse = all(a <= b + tolerance for a, b in zip(left, right))
    strictly_better = any(a < b - tolerance for a, b in zip(left, right))
    return no_worse and strictly_better


def _explain(
    block: int,
    selected: Sequence[int],
    *,
    lcb: Mapping[int, float],
    ucb: Mapping[int, float],
    price: Mapping[int, Sequence[float]],
    signatures: Mapping[int, Sequence[float]],
    depth: int,
    utility_scale: float,
    interaction_threshold: float,
    price_tolerance: float,
    utility_tolerance: float,
) -> dict[str, Any] | None:
    witnesses: list[int] = []
    for candidate in selected:
        if lcb[candidate] >= ucb[block] - utility_tolerance and _price_dominates(
            price[candidate], price[block], price_tolerance
        ):
            witnesses.append(candidate)
    if witnesses:
        return {
            "reason": "utility_and_price_dominance",
            "witness_blocks": witnesses,
            "utility_condition": "selected_lcb >= omitted_ucb - utility_tolerance",
            "price_condition": "componentwise_no_worse_partial_order",
        }
    optimistic = max(0.0, ucb[block])
    max_similarity = 0.0
    interaction_upper = 0.0
    for candidate in selected:
        similarity = max(0.0, _cosine(signatures[candidate], signatures[block]))
        max_similarity = max(max_similarity, similarity)
        distance = abs(candidate - block) / max(depth - 1, 1)
        interaction_upper = max(
            interaction_upper,
            math.sqrt(max(0.0, ucb[candidate]) * optimistic)
            * (1.0 - similarity)
            * (0.5 + 0.5 * distance),
        )
    novelty = optimistic * (1.0 - max_similarity)
    normalized_potential = (novelty + interaction_upper) / utility_scale
    if normalized_potential <= interaction_threshold:
        return {
            "reason": "bounded_novelty_plus_interaction",
            "witness_blocks": list(selected),
            "max_signature_similarity": max_similarity,
            "novelty_upper": novelty,
            "interaction_upper": interaction_upper,
            "normalized_potential_upper": normalized_potential,
            "threshold": interaction_threshold,
        }
    return None


def select(
    probe: Mapping[str, Any],
    *,
    exact_k: int = 1,
    confidence_z: float = 1.96,
    interaction_threshold: float = 0.10,
    price_tolerance: float = 0.05,
    utility_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Select an inclusion-minimal PI-Cert shortlist from a train probe."""

    if exact_k <= 0:
        raise ValueError("exact_k must be positive")
    if interaction_threshold < 0 or price_tolerance < 0 or utility_tolerance < 0:
        raise ValueError("certificate tolerances must be non-negative")
    if probe.get("quality_metrics_read", False) is not False:
        raise ValueError("PI-Cert consumed quality metrics")
    if probe.get("heldout_or_test_read", False) is not False:
        raise ValueError("PI-Cert is not train-only")
    if "historical_positive_recall_posthoc" in probe:
        raise ValueError("PI-Cert refuses post-hoc historical labels")
    input_audit = probe.get("input_audit", {})
    if input_audit.get("selection_split", "train") != "train":
        raise ValueError("PI-Cert requires a train selection split")
    if input_audit.get("heldout_or_test_read", False) is not False:
        raise ValueError("PI-Cert input audit is not train-only")
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty scores")
    by_block: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("every score row must be a mapping")
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block {block}")
        by_block[block] = row
    blocks = sorted(by_block)
    if blocks != list(range(max(blocks) + 1)):
        raise ValueError("PI-Cert expects contiguous decoder block scores")
    if exact_k > len(blocks):
        raise ValueError("exact_k exceeds block count")
    depth = len(blocks)

    score = {block: _finite(by_block[block]["score"], name=f"score[{block}]") for block in blocks}
    standard_error = {
        block: abs(_finite(by_block[block]["standard_error"], name=f"standard_error[{block}]"))
        for block in blocks
    }
    lcb = {block: score[block] - confidence_z * standard_error[block] for block in blocks}
    ucb = {block: score[block] + confidence_z * standard_error[block] for block in blocks}
    residual = {
        block: abs(_finite(probe.get("residual_norm", [0.0] * depth)[block], name=f"residual_norm[{block}]"))
        for block in blocks
    }
    cotangent = {
        block: abs(_finite(probe.get("cotangent_norm", [0.0] * depth)[block], name=f"cotangent_norm[{block}]"))
        for block in blocks
    }
    response = {
        block: abs(_finite(probe.get("block_linear_displacement_gain", [0.0] * depth)[block], name=f"response[{block}]"))
        for block in blocks
    }
    riub = {block: residual[block] * cotangent[block] for block in blocks}
    aggregates: dict[int, dict[str, float]] = {}
    raw_signatures: dict[int, list[float]] = {}
    signature_source: dict[int, str] = {}
    for block in blocks:
        aggregate, explicit_signature = _module_aggregates(by_block[block])
        aggregate.update(
            {
                "residual_norm": residual[block],
                "cotangent_norm": cotangent[block],
                "riub_proxy": riub[block],
                "response": response[block],
                "depth_fraction": block / max(depth - 1, 1),
            }
        )
        aggregates[block] = aggregate
        if explicit_signature is not None:
            raw_signatures[block] = explicit_signature + list(aggregate.values())
            signature_source[block] = "module_event_signature_plus_aggregates"
        else:
            raw_signatures[block] = list(aggregate.values())
            signature_source[block] = "module_statistics_fallback"
    signatures = _standardize(raw_signatures)

    reachability = _minmax({block: aggregates[block]["reachability"] for block in blocks})
    blocked_rate = _minmax({block: aggregates[block]["blocked_rate"] for block in blocks})
    se_norm = _minmax(standard_error)
    riub_norm = _minmax(riub)
    population_norm = _minmax({block: aggregates[block]["log_population"] for block in blocks})
    price = {
        block: [
            1.0 - reachability[block],
            blocked_rate[block],
            se_norm[block],
            riub_norm[block],
            population_norm[block],
        ]
        for block in blocks
    }
    utility_scale = max(max(0.0, ucb[block]) for block in blocks)
    utility_scale = utility_scale if utility_scale > EPS else 1.0

    def explanation(candidate: int, selected: Sequence[int]) -> dict[str, Any] | None:
        return _explain(
            candidate,
            selected,
            lcb=lcb,
            ucb=ucb,
            price=price,
            signatures=signatures,
            depth=depth,
            utility_scale=utility_scale,
            interaction_threshold=interaction_threshold,
            price_tolerance=price_tolerance,
            utility_tolerance=utility_tolerance,
        )

    selected: list[int] = []
    selection_trace: list[dict[str, Any]] = []
    while True:
        unexplained = [block for block in blocks if block not in selected and explanation(block, selected) is None]
        if not unexplained and len(selected) >= exact_k:
            break
        candidates = [block for block in blocks if block not in selected]
        if not candidates:
            raise RuntimeError("PI-Cert could not reach exact_k")
        # Before exact_k, use optimistic utility plus price feasibility.  Once
        # exact_k is met, add the block with the largest unresolved
        # novelty+interaction upper bound.
        scored: list[tuple[float, float, int]] = []
        for block in candidates:
            if selected:
                max_similarity = max(max(0.0, _cosine(signatures[a], signatures[block])) for a in selected)
                novelty = max(0.0, ucb[block]) * (1.0 - max_similarity)
                interaction = max(
                    math.sqrt(max(0.0, ucb[a]) * max(0.0, ucb[block]))
                    * (1.0 - max(0.0, _cosine(signatures[a], signatures[block])))
                    * (0.5 + 0.5 * abs(a - block) / max(depth - 1, 1))
                    for a in selected
                )
                potential = novelty + interaction
            else:
                potential = max(0.0, ucb[block])
            scored.append((potential, max(0.0, ucb[block]), -block))
        best_index = max(range(len(candidates)), key=lambda index: scored[index])
        chosen = candidates[best_index]
        selected.append(chosen)
        selection_trace.append(
            {
                "step": len(selected),
                "block": chosen,
                "reason": "exact_k_seed" if len(selected) <= exact_k else "unexplained_potential_max",
                "ucb": ucb[chosen],
                "lcb": lcb[chosen],
            }
        )

    # Remove redundant witnesses while retaining exact_k.  This is an
    # inclusion-minimality pass, not a claim of globally minimum cardinality.
    pruning_trace: list[dict[str, Any]] = []
    for candidate in list(reversed(selected)):
        if len(selected) <= exact_k:
            break
        trial = [block for block in selected if block != candidate]
        remaining = [block for block in blocks if block not in trial]
        removable = all(explanation(block, trial) is not None for block in remaining)
        pruning_trace.append({"block": candidate, "removable": removable})
        if removable:
            selected = trial

    exclusions = {
        str(block): explanation(block, selected)
        for block in blocks
        if block not in selected
    }
    if any(value is None for value in exclusions.values()):
        raise RuntimeError("PI-Cert final shortlist has unexplained blocks")
    return {
        "method": "RAUBA-PI-Cert-TCAP-Synth",
        "selector_audit_version": "quantization-price-interaction-certificate-train-only-v1",
        "selected_blocks": sorted(selected),
        "selected_order": list(selected),
        "exact_k": exact_k,
        "shortlist_budget": len(selected),
        "confidence_z": confidence_z,
        "interaction_threshold": interaction_threshold,
        "price_tolerance": price_tolerance,
        "utility_tolerance": utility_tolerance,
        "certificate_rule": {
            "price_vector": "[1-reachability, blocked_rate, normalized_standard_error, normalized_RIUB, normalized_log_population]",
            "price_order": "componentwise no-worse partial order; no scalar price fusion",
            "interaction_upper": "sqrt(max(ucb_a,0)*max(ucb_b,0))*(1-cosine(phi_a,phi_b))*(0.5+0.5*depth_distance)",
            "exclusion": "utility-and-price dominance OR normalized novelty-plus-interaction upper bound below threshold",
            "selection": "greedy unresolved-potential acquisition followed by inclusion-minimal pruning",
        },
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_exists_at_freeze": False,
        "proxy_is_not_deployment_decision": True,
        "certificate_is_not_cirs": True,
        "signature_source_by_block": signature_source,
        "price_vectors": {str(block): price[block] for block in blocks},
        "utility_intervals": {
            str(block): {
                "score": score[block],
                "standard_error": standard_error[block],
                "lcb": lcb[block],
                "ucb": ucb[block],
            }
            for block in blocks
        },
        "minimality_audit": pruning_trace,
        "selection_trace": selection_trace,
        "exclusion_audit": exclusions,
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=1)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--interaction-threshold", type=float, default=0.10)
    parser.add_argument("--price-tolerance", type=float, default=0.05)
    parser.add_argument("--utility-tolerance", type=float, default=0.0)
    # The shared CPC runner passes these legacy selector flags.  They are
    # accepted for command compatibility but intentionally do not influence
    # PI-Cert's partial-order certificate.
    parser.add_argument("--uncertainty-penalty", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--epsilon", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--coverage-threshold", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--depth-strata", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    result = select(
        json.loads(probe_path.read_text(encoding="utf-8")),
        exact_k=args.exact_k,
        confidence_z=args.confidence_z,
        interaction_threshold=args.interaction_threshold,
        price_tolerance=args.price_tolerance,
        utility_tolerance=args.utility_tolerance,
    )
    result.update(
        {
            "probe": str(probe_path),
            "probe_sha256": _sha256(probe_path),
            "screening_elapsed_seconds": float(json.loads(probe_path.read_text(encoding="utf-8")).get("timing", {}).get("elapsed_seconds", 0.0)),
            "frozen_at_unix": time.time(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_blocks": result["selected_blocks"], "shortlist_budget": result["shortlist_budget"]}))


if __name__ == "__main__":
    main()
