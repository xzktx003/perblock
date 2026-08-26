"""Select a quantized checkpoint under explicit validation non-regression gates.

The repository checkpoint is always a valid fallback.  A learned candidate can
replace it only when every configured gate passes on the validation split.  The
selector deliberately writes a decision manifest instead of copying model
weights, so a rejected experiment cannot silently become the deployment model.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PPL_FILE = "ppl_wikitext2_validation_2048.json"
ALIGNMENT_FILE = "teacher_alignment_validation_16x2048.json"


@dataclass(frozen=True)
class Gates:
    """Allowed candidate deltas relative to the repository anchor."""

    max_ppl_relative_regression: float = 0.0
    min_top1_delta: float = 0.0
    min_fragile_top1_delta: float = 0.0
    max_confident_flip_delta: float = 0.0
    max_margin_violation_delta: float = 0.0


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"missing required validation artifact: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON validation artifact: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"validation artifact must contain a JSON object: {path}")
    return payload


def _finite_number(payload: dict[str, Any], key: str, path: Path) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RuntimeError(f"missing numeric field {key!r} in {path}")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite field {key!r} in {path}")
    return result


def load_metrics(checkpoint: Path) -> dict[str, float]:
    ppl_path = checkpoint / PPL_FILE
    alignment_path = checkpoint / ALIGNMENT_FILE
    ppl = _read_json(ppl_path)
    alignment = _read_json(alignment_path)
    dataset = str(ppl.get("dataset", ""))
    if not dataset.endswith(":validation"):
        raise RuntimeError(f"selection requires a validation PPL artifact, got {dataset!r}")
    alignment_dataset = str(alignment.get("dataset", ""))
    if not alignment_dataset.endswith(":validation"):
        raise RuntimeError(
            "selection requires a validation alignment artifact, "
            f"got {alignment_dataset!r}"
        )
    if int(ppl.get("seqlen", -1)) != 2048 or int(alignment.get("seqlen", -1)) != 2048:
        raise RuntimeError(f"selection artifacts must use seqlen=2048: {checkpoint}")
    return {
        "perplexity": _finite_number(ppl, "perplexity", ppl_path),
        "top1_agreement": _finite_number(
            alignment, "top1_agreement", alignment_path
        ),
        "fragile_top1_agreement": _finite_number(
            alignment, "fragile_top1_agreement", alignment_path
        ),
        "confident_flip_rate": _finite_number(
            alignment, "confident_flip_rate", alignment_path
        ),
        "mean_margin_violation": _finite_number(
            alignment, "mean_margin_violation", alignment_path
        ),
    }


def evaluate_candidate(
    candidate: dict[str, float], anchor: dict[str, float], gates: Gates
) -> dict[str, Any]:
    ppl_relative_delta = candidate["perplexity"] / anchor["perplexity"] - 1.0
    deltas = {
        "ppl_relative": ppl_relative_delta,
        "top1_agreement": candidate["top1_agreement"] - anchor["top1_agreement"],
        "fragile_top1_agreement": candidate["fragile_top1_agreement"]
        - anchor["fragile_top1_agreement"],
        "confident_flip_rate": candidate["confident_flip_rate"]
        - anchor["confident_flip_rate"],
        "mean_margin_violation": candidate["mean_margin_violation"]
        - anchor["mean_margin_violation"],
    }
    checks = {
        "ppl": deltas["ppl_relative"] <= gates.max_ppl_relative_regression,
        "top1_agreement": deltas["top1_agreement"] >= gates.min_top1_delta,
        "fragile_top1_agreement": deltas["fragile_top1_agreement"]
        >= gates.min_fragile_top1_delta,
        "confident_flip_rate": deltas["confident_flip_rate"]
        <= gates.max_confident_flip_delta,
        "mean_margin_violation": deltas["mean_margin_violation"]
        <= gates.max_margin_violation_delta,
    }
    return {
        "eligible": all(checks.values()),
        "metrics": candidate,
        "deltas_vs_anchor": deltas,
        "checks": checks,
        "failed_checks": sorted(key for key, passed in checks.items() if not passed),
    }


def build_decision(
    anchor_path: Path,
    candidate_paths: Iterable[Path],
    gates: Gates,
    fallback_path: Path | None = None,
) -> dict[str, Any]:
    anchor_path = anchor_path.resolve()
    fallback_path = (fallback_path or anchor_path).resolve()
    if not fallback_path.is_dir():
        raise RuntimeError(f"fallback checkpoint is not a directory: {fallback_path}")
    anchor = load_metrics(anchor_path)
    candidates: dict[str, dict[str, Any]] = {}
    eligible: list[tuple[Path, dict[str, Any]]] = []
    for raw_path in candidate_paths:
        path = raw_path.resolve()
        if path == anchor_path:
            raise RuntimeError("candidate path must differ from the repository anchor")
        result = evaluate_candidate(load_metrics(path), anchor, gates)
        candidates[str(path)] = result
        if result["eligible"]:
            eligible.append((path, result))

    # Margin fidelity is the primary safety objective; PPL and the two agreement
    # metrics resolve ties.  This ordering is fixed before downstream test/task
    # evaluation and therefore cannot select on test performance.
    eligible.sort(
        key=lambda item: (
            item[1]["metrics"]["mean_margin_violation"],
            item[1]["metrics"]["confident_flip_rate"],
            item[1]["metrics"]["perplexity"],
            -item[1]["metrics"]["fragile_top1_agreement"],
            -item[1]["metrics"]["top1_agreement"],
            str(item[0]),
        )
    )
    if eligible:
        selected = eligible[0][0]
        selected_kind = "candidate"
        reason = "candidate_passed_all_validation_non_regression_gates"
    else:
        selected = fallback_path
        selected_kind = "repository_anchor"
        reason = "all_candidates_rejected;_safe_fallback_selected"

    return {
        "protocol": {
            "selection_split": "validation",
            "test_metrics_used_for_selection": False,
            "repository_anchor_is_unconditional_fallback": True,
            "fallback_path": str(fallback_path),
            "gates": gates.__dict__,
            "ranking": [
                "mean_margin_violation:ascending",
                "confident_flip_rate:ascending",
                "perplexity:ascending",
                "fragile_top1_agreement:descending",
                "top1_agreement:descending",
            ],
        },
        "anchor": {"path": str(anchor_path), "metrics": anchor},
        "candidates": candidates,
        "selected": {
            "path": str(selected),
            "kind": selected_kind,
            "reason": reason,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument(
        "--fallback",
        type=Path,
        help="repository checkpoint selected if all candidates fail; defaults to --anchor",
    )
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ppl-relative-regression", type=float, default=0.0)
    parser.add_argument("--min-top1-delta", type=float, default=0.0)
    parser.add_argument("--min-fragile-top1-delta", type=float, default=0.0)
    parser.add_argument("--max-confident-flip-delta", type=float, default=0.0)
    parser.add_argument("--max-margin-violation-delta", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gates = Gates(
        max_ppl_relative_regression=args.max_ppl_relative_regression,
        min_top1_delta=args.min_top1_delta,
        min_fragile_top1_delta=args.min_fragile_top1_delta,
        max_confident_flip_delta=args.max_confident_flip_delta,
        max_margin_violation_delta=args.max_margin_violation_delta,
    )
    decision = build_decision(args.anchor, args.candidate, gates, args.fallback)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision["selected"], indent=2))


if __name__ == "__main__":
    main()
