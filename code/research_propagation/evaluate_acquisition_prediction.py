#!/usr/bin/env python3
"""Evaluate whether frozen pre-generation acquisition scores predict oracle gains.

The inputs are intentionally offline JSON artifacts: a frozen probe summary
created before candidate training, and a full-pool per-block oracle-gain table
created after all candidate blocks are available.  This script never imports
GPU libraries and rejects accidental test-score leakage in the inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable


GAIN_KEYS = (
    "oracle_gain",
    "gain",
    "utility",
    "benefit",
    "improvement",
    "actual_gain",
    "delta",
)
ALLOWED_NULL_TEST_KEYS = {"validation_or_test_input"}


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def reject_test_fields(value: Any, *, path: str = "$") -> None:
    """Reject JSON fields that expose test measurements.

    Legacy frozen probe files contain ``validation_or_test_input: null`` to
    document that no such input was used.  That exact null sentinel is accepted;
    every other key containing "test" is rejected.
    """

    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if "test" in str(key).lower():
                if key in ALLOWED_NULL_TEST_KEYS and child is None:
                    continue
                raise ValueError(f"test field is not allowed: {child_path}")
            reject_test_fields(child, path=child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_test_fields(child, path=f"{path}[{index}]")


def finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def rows_by_block(rows: Iterable[dict[str, Any]], *, name: str) -> dict[int, dict[str, Any]]:
    by_block: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or "block" not in row:
            raise ValueError(f"{name} rows must be objects with a block field")
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"{name} has duplicate block {block}")
        by_block[block] = row
    if not by_block:
        raise ValueError(f"{name} must contain at least one block")
    return by_block


def extract_probe_rows(probe: Any) -> list[dict[str, Any]]:
    if isinstance(probe, dict):
        rows = probe.get("summary")
        if rows is None:
            rows = probe.get("blocks")
    else:
        rows = probe
    if not isinstance(rows, list):
        raise ValueError("probe summary must be a list or contain summary/blocks")
    return rows


def extract_oracle_rows(oracle: Any) -> list[dict[str, Any]]:
    if isinstance(oracle, dict):
        rows = oracle.get("blocks")
        if rows is None:
            rows = oracle.get("summary")
        if rows is None:
            rows = oracle.get("oracle")
    else:
        rows = oracle
    if not isinstance(rows, list):
        raise ValueError("oracle gains must be a list or contain blocks/summary/oracle")
    return rows


def infer_gain(row: dict[str, Any]) -> float:
    for key in GAIN_KEYS:
        if key in row:
            return finite_float(row[key], name=f"oracle {key}")
    raise ValueError(f"oracle row for block {row.get('block')} lacks a gain field")


def average_ranks(values: list[float]) -> list[float]:
    """Return ascending average ranks with ties, one-indexed."""

    ordered = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        average = (index + 1 + end) / 2.0
        for original, _ in ordered[index:end]:
            ranks[original] = average
        index = end
    return ranks


def pearson(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) != len(y_values):
        raise ValueError("paired values must have equal length")
    if len(x_values) < 2:
        return None
    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values))
    x_sq = sum((x - x_mean) ** 2 for x in x_values)
    y_sq = sum((y - y_mean) ** 2 for y in y_values)
    if x_sq == 0.0 or y_sq == 0.0:
        return None
    return numerator / math.sqrt(x_sq * y_sq)


def spearman(x_values: list[float], y_values: list[float]) -> float | None:
    return pearson(average_ranks(x_values), average_ranks(y_values))


def kendall_tau_b(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) != len(y_values):
        raise ValueError("paired values must have equal length")
    concordant = discordant = x_ties = y_ties = 0
    for i in range(len(x_values)):
        for j in range(i + 1, len(x_values)):
            x_cmp = (x_values[i] > x_values[j]) - (x_values[i] < x_values[j])
            y_cmp = (y_values[i] > y_values[j]) - (y_values[i] < y_values[j])
            if x_cmp == 0 and y_cmp == 0:
                continue
            if x_cmp == 0:
                x_ties += 1
            elif y_cmp == 0:
                y_ties += 1
            elif x_cmp == y_cmp:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + x_ties) * (concordant + discordant + y_ties)
    )
    if denominator == 0.0:
        return None
    return (concordant - discordant) / denominator


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def safe_gain_for_ndcg(gain: float, min_gain: float) -> float:
    return gain - min(0.0, min_gain)


def ranking_from_scores(
    blocks: list[int],
    score_for: Callable[[int], float],
) -> list[int]:
    return sorted(blocks, key=lambda block: (-score_for(block), block))


def metrics_for_ranking(
    ranking: list[int],
    scores: list[float] | None,
    gains_by_block: dict[int, float],
    *,
    k: int,
    block_order: list[int],
) -> dict[str, Any]:
    oracle_order = sorted(block_order, key=lambda block: (-gains_by_block[block], block))
    selected = ranking[:k]
    oracle_top = oracle_order[:k]
    selected_utility = sum(gains_by_block[block] for block in selected)
    oracle_utility = sum(gains_by_block[block] for block in oracle_top)
    min_gain = min(gains_by_block.values())
    selected_ndcg_gains = [safe_gain_for_ndcg(gains_by_block[block], min_gain) for block in selected]
    ideal_ndcg_gains = [safe_gain_for_ndcg(gains_by_block[block], min_gain) for block in oracle_top]
    ideal_dcg = dcg(ideal_ndcg_gains)
    result: dict[str, Any] = {
        "selected_blocks": selected,
        "oracle_top_k_blocks": oracle_top,
        "recall_at_k": len(set(selected) & set(oracle_top)) / k,
        "selected_utility": selected_utility,
        "oracle_top_k_utility": oracle_utility,
        "top_k_utility_regret": oracle_utility - selected_utility,
        "top_k_utility_regret_fraction": (
            None if oracle_utility == 0 else (oracle_utility - selected_utility) / abs(oracle_utility)
        ),
        "ndcg_at_k": None if ideal_dcg == 0.0 else dcg(selected_ndcg_gains) / ideal_dcg,
    }
    if scores is not None:
        oracle_gains = [gains_by_block[block] for block in block_order]
        result["spearman"] = spearman(scores, oracle_gains)
        result["kendall_tau_b"] = kendall_tau_b(scores, oracle_gains)
    else:
        result["spearman"] = None
        result["kendall_tau_b"] = None
    return result


def score_table(probe: dict[int, dict[str, Any]]) -> dict[str, dict[int, float]]:
    def first_available(row: dict[str, Any], keys: tuple[str, ...]) -> float:
        for key in keys:
            if key in row:
                return finite_float(row[key], name=key)
        raise ValueError(f"probe row for block {row.get('block')} lacks one of {keys}")

    return {
        "rauba": {
            block: first_available(row, ("acquisition_score", "aligned_descent_mean", "aligned_descent"))
            for block, row in probe.items()
        },
        "riub": {
            block: first_available(
                row,
                (
                    "repair_upper_bound_mean",
                    "repair_upper_bound",
                    "riub",
                    "repair_upper_bound_score",
                ),
            )
            for block, row in probe.items()
        },
        "local_error": {
            block: first_available(
                row,
                (
                    "local_error_mse",
                    "local_error",
                    "reconstruction_norm_mean",
                    "reconstruction_norm",
                ),
            )
            for block, row in probe.items()
        },
        "depth_prefix": {block: -float(block) for block in probe},
    }


def validate_universe(probe: dict[int, dict[str, Any]], gains: dict[int, float]) -> list[int]:
    probe_blocks = set(probe)
    gain_blocks = set(gains)
    if probe_blocks != gain_blocks:
        missing_oracle = sorted(probe_blocks - gain_blocks)
        missing_probe = sorted(gain_blocks - probe_blocks)
        raise ValueError(
            "block universe mismatch: "
            f"missing_oracle={missing_oracle}, missing_probe={missing_probe}"
        )
    blocks = sorted(probe_blocks)
    if blocks != list(range(len(blocks))):
        raise ValueError("block universe must be contiguous zero-based decoder blocks")
    return blocks


def validate_selected_blocks(probe_json: Any, blocks: list[int], budget: int) -> list[int] | None:
    if not isinstance(probe_json, dict) or "selected_blocks" not in probe_json:
        return None
    selected = sorted(int(block) for block in probe_json["selected_blocks"])
    if len(selected) != budget or len(set(selected)) != budget:
        raise ValueError("selected_blocks must have the requested non-duplicate budget")
    if not set(selected).issubset(set(blocks)):
        raise ValueError("selected_blocks contains blocks outside the universe")
    return selected


def evaluate(probe_json: Any, oracle_json: Any, *, budget: int) -> dict[str, Any]:
    reject_test_fields(probe_json)
    reject_test_fields(oracle_json)
    probe = rows_by_block(extract_probe_rows(probe_json), name="probe")
    oracle_rows = rows_by_block(extract_oracle_rows(oracle_json), name="oracle")
    gains = {block: infer_gain(row) for block, row in oracle_rows.items()}
    blocks = validate_universe(probe, gains)
    if budget <= 0 or budget > len(blocks):
        raise ValueError("budget must be between one and the number of blocks")

    scores_by_rule = score_table(probe)
    rules: dict[str, Any] = {}
    for rule, values_by_block in scores_by_rule.items():
        scores = [values_by_block[block] for block in blocks]
        ranking = ranking_from_scores(blocks, values_by_block.__getitem__)
        rules[rule] = metrics_for_ranking(
            ranking,
            scores,
            gains,
            k=budget,
            block_order=blocks,
        )

    frozen_selected = validate_selected_blocks(probe_json, blocks, budget)
    if frozen_selected is not None:
        # Set-level frozen RAUBA outcome.  Correlations are inherited from the
        # acquisition score above; the exact selected set may include RIUB core
        # blocks plus reachable exceptions and is therefore evaluated directly.
        rauba_scores = [scores_by_rule["rauba"][block] for block in blocks]
        frozen_ranking = sorted(
            frozen_selected + [block for block in blocks if block not in frozen_selected],
            key=lambda block: (0 if block in frozen_selected else 1, block),
        )
        rules["frozen_rauba_selection"] = metrics_for_ranking(
            frozen_ranking,
            rauba_scores,
            gains,
            k=budget,
            block_order=blocks,
        )

    best_rule = min(
        rules,
        key=lambda name: (
            rules[name]["top_k_utility_regret"],
            -rules[name]["recall_at_k"],
            name,
        ),
    )
    return {
        "budget": budget,
        "block_count": len(blocks),
        "blocks": blocks,
        "oracle_gains": {str(block): gains[block] for block in blocks},
        "rules": rules,
        "best_rule_by_top_k_regret": best_rule,
        "leakage_checks": {"no_test_fields": True},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-summary", type=Path, required=True)
    parser.add_argument("--oracle-gains", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = evaluate(load_json(args.probe_summary), load_json(args.oracle_gains), budget=args.budget)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
