"""Confidence-bounded, candidate-free shortlist selection for lazy TCAP.

The expensive part of the original TCAP route is not the final patch export;
it is constructing a one-step quantizer candidate for every screened block.
This selector keeps that construction behind a fixed materialisation budget.
It consumes only a train-fold DCEP-Sketch probe and produces a frozen shortlist
before any exact TCAP probe is started.

For block ``b`` the probe supplies a point estimate ``mu_b`` and a sampling
standard error ``se_b``.  We retain two views of the same estimator:

* an optimistic view ``U_b = mu_b + z*se_b`` for not discarding uncertain but
  potentially useful blocks;
* a conservative view ``L_b = mu_b - z*se_b`` for rewarding stable gains.

The third view is a train-only source-to-anchor response ``r_b``.  Rank fusion
of ``U``, ``L``, and ``r`` is scale-free and deterministic.  A bounded shortlist
``B = expansion * K`` is then frozen.  Exact TCAP is allowed to materialise
only blocks in that shortlist.  This is an acquisition policy, not a quality
claim: the caller must still run exact TCAP and held-out evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


FORBIDDEN_KEYWORDS = (
    "historical",
    "history",
    "ppl",
    "accuracy",
    "lm_eval",
    "validation_metric",
    "test_metric",
)
EPS = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _reject_leakage(value: Any, *, path: str = "probe") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            text = str(key).lower()
            if any(token in text for token in FORBIDDEN_KEYWORDS):
                raise ValueError(f"forbidden post-selection field: {path}.{key}")
            _reject_leakage(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_leakage(child, path=f"{path}[{index}]")


def _validate_train_probe(probe: Mapping[str, Any]) -> None:
    audit = probe.get("input_audit", {})
    if audit.get("heldout_or_test_read") is not False:
        raise ValueError("lazy selector requires a train-only input audit")
    probe_audit = probe.get("audit", {})
    if probe_audit and probe_audit.get("heldout_or_test_read") is not False:
        raise ValueError("lazy selector requires audit.heldout_or_test_read=false")
    for container in (probe.get("cost", {}), probe_audit):
        if int(container.get("heldout_reads", 0)) != 0:
            raise ValueError("lazy selector refuses held-out reads")
        if int(container.get("candidate_checkpoint_written", 0)) != 0:
            raise ValueError("lazy selector must run before candidate generation")
    _reject_leakage(probe)


def _rank(values: Mapping[int, float], *, descending: bool = True) -> dict[int, float]:
    ordered = sorted(values, key=lambda block: ((-values[block] if descending else values[block]), block))
    n = len(ordered)
    # The best item receives one and the worst receives 1/n.  Ties are resolved
    # by block id so the frozen manifest is reproducible.
    return {block: (n - index) / n for index, block in enumerate(ordered)}


def _depth_bin(block: int, depth: int, strata: int) -> int:
    return min(strata - 1, int(block * strata / max(depth, 1)))


def select(
    probe: Mapping[str, Any],
    *,
    exact_k: int = 4,
    expansion: int = 2,
    confidence_z: float = 1.96,
    optimistic_weight: float = 0.45,
    conservative_weight: float = 0.35,
    response_weight: float = 0.20,
    depth_strata: int = 4,
) -> dict[str, Any]:
    """Select a bounded train-only shortlist.

    ``exact_k`` is the number of blocks that exact TCAP will return.  The
    shortlist size is ``min(number_of_blocks, expansion * exact_k)``.  The
    default expansion of two makes the cost budget explicit rather than letting
    uncertainty silently expand into a full-pool search.
    """

    _validate_train_probe(probe)
    if exact_k <= 0 or expansion < 1 or confidence_z <= 0:
        raise ValueError("exact_k, expansion, and confidence_z must be positive")
    if depth_strata <= 0:
        raise ValueError("depth_strata must be positive")
    weights = (optimistic_weight, conservative_weight, response_weight)
    if any(value < 0 or not math.isfinite(float(value)) for value in weights):
        raise ValueError("fusion weights must be finite and non-negative")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("at least one fusion weight must be positive")

    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty full score rows")
    by_block: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block {block}")
        mu = _finite(row["score"], name=f"score[{block}]")
        se = _finite(row["standard_error"], name=f"standard_error[{block}]")
        if se < 0:
            raise ValueError(f"standard_error[{block}] must be non-negative")
        # Recompute the confidence endpoints rather than trusting serialized
        # fields; this binds the frozen manifest to the declared z value.
        row_copy = dict(row)
        row_copy["_mu"] = mu
        row_copy["_se"] = se
        row_copy["_ucb"] = mu + confidence_z * se
        row_copy["_lcb"] = mu - confidence_z * se
        by_block[block] = row_copy
    blocks = sorted(by_block)
    depth = max(blocks) + 1
    if blocks != list(range(depth)):
        raise ValueError("lazy selector expects a contiguous decoder block probe")
    if exact_k > len(blocks):
        raise ValueError("exact_k exceeds scored block count")

    # ``block_linear_displacement_gain`` is produced by the same train-only
    # anchor capture as the DCEP sketch.  Its absolute value is used as a
    # context response magnitude; no validation/test metric is involved.
    response_values = probe.get("block_linear_displacement_gain")
    if not isinstance(response_values, list) or len(response_values) < depth:
        raise ValueError("probe must contain block_linear_displacement_gain for every block")
    response = {
        block: abs(_finite(response_values[block], name=f"block_linear_displacement_gain[{block}]"))
        for block in blocks
    }
    optimistic = {block: by_block[block]["_ucb"] for block in blocks}
    conservative = {block: by_block[block]["_lcb"] for block in blocks}
    rank_views = {
        "optimistic_ucb": _rank(optimistic),
        "conservative_lcb": _rank(conservative),
        "context_response": _rank(response),
    }
    total = float(weight_sum)
    fused = {
        block: (
            optimistic_weight * rank_views["optimistic_ucb"][block]
            + conservative_weight * rank_views["conservative_lcb"][block]
            + response_weight * rank_views["context_response"][block]
        )
        / total
        for block in blocks
    }

    # Deterministic greedy fill with one light structural constraint: when the
    # budget permits, cover decoder depth strata.  The constraint prevents an
    # optimistic tail estimate from spending the entire small budget at one
    # end of the network; it does not inspect quality labels.
    shortlist_size = min(len(blocks), exact_k * expansion)
    selected: list[int] = []
    covered_bins: set[int] = set()
    trace: list[dict[str, Any]] = []
    remaining = set(blocks)
    for step in range(shortlist_size):
        candidates = sorted(remaining)
        if step < min(depth_strata, shortlist_size):
            uncovered = [
                block for block in candidates if _depth_bin(block, depth, depth_strata) not in covered_bins
            ]
            if uncovered:
                candidates = uncovered
        block = max(candidates, key=lambda item: (fused[item], optimistic[item], -item))
        remaining.remove(block)
        selected.append(block)
        bin_id = _depth_bin(block, depth, depth_strata)
        covered_bins.add(bin_id)
        trace.append(
            {
                "step": step + 1,
                "block": block,
                "depth_bin": bin_id,
                "fused_score": fused[block],
                "optimistic_ucb": optimistic[block],
                "conservative_lcb": conservative[block],
                "context_response_abs": response[block],
            }
        )

    selected_set = set(selected)
    if len(selected_set) != shortlist_size:
        raise RuntimeError("lazy shortlist contains duplicate blocks")
    return {
        "method": "Confidence-Bounded Lazy TCAP (CB-LazyTCAP)",
        "selected_blocks": selected,
        "exact_k": exact_k,
        "expansion": expansion,
        "shortlist_budget": shortlist_size,
        "confidence_z": confidence_z,
        "fusion_weights": {
            "optimistic_ucb": optimistic_weight / total,
            "conservative_lcb": conservative_weight / total,
            "context_response": response_weight / total,
        },
        "formula": (
            "rank-fuse UCB=mu+z*SE, LCB=mu-z*SE, and abs(train-only "
            "source-anchor block response); shortlist size=min(depth, expansion*K)"
        ),
        "rank_views": rank_views,
        "fused_scores": {str(block): fused[block] for block in blocks},
        "intervals": {
            str(block): {
                "score": by_block[block]["_mu"],
                "standard_error": by_block[block]["_se"],
                "ucb": optimistic[block],
                "lcb": conservative[block],
            }
            for block in blocks
        },
        "trace": trace,
        "selection_split": probe.get("input_audit", {}).get("selection_split", "train"),
        "heldout_or_test_read": False,
        "candidate_exists_at_freeze": False,
        "quality_metrics_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-k", type=int, default=4)
    parser.add_argument("--expansion", type=int, default=2)
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--optimistic-weight", type=float, default=0.45)
    parser.add_argument("--conservative-weight", type=float, default=0.35)
    parser.add_argument("--response-weight", type=float, default=0.20)
    parser.add_argument("--depth-strata", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe_path = args.probe.resolve()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        exact_k=args.exact_k,
        expansion=args.expansion,
        confidence_z=args.confidence_z,
        optimistic_weight=args.optimistic_weight,
        conservative_weight=args.conservative_weight,
        response_weight=args.response_weight,
        depth_strata=args.depth_strata,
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
    print(json.dumps({"selected_blocks": result["selected_blocks"], "shortlist_budget": result["shortlist_budget"]}))


if __name__ == "__main__":
    main()
