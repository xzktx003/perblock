"""CPU-only interaction-diverse batch selector for DCEP sketches.

The selector keeps a train-only quality shortlist and greedily maximizes a
quality-plus-log-determinant objective over low-rank event signatures.  It is
intended to replace independent top-K ranking without training candidate
checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logdet(matrix: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(matrix)
    if sign <= 0 or not math.isfinite(float(value)):
        raise ValueError("event signature Gram matrix is not positive definite")
    return float(value)


def select(
    probe: dict,
    *,
    k: int = 6,
    quality_multiplier: int = 2,
    diversity_lambda: float = 0.1,
    diversity_beta: float = 1.0,
) -> dict:
    audit = probe.get("input_audit", {})
    if audit.get("heldout_or_test_read") is not False:
        raise ValueError("interaction-diverse selector requires a train-only probe")
    rows = probe.get("scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("probe must contain non-empty scores")
    if k <= 0 or quality_multiplier < 1 or diversity_lambda < 0 or diversity_beta <= 0:
        raise ValueError("invalid selector configuration")
    by_block = {}
    for row in rows:
        block = int(row["block"])
        signature = np.asarray(row.get("event_signature", []), dtype=np.float64)
        if signature.ndim != 1 or signature.size == 0 or not np.isfinite(signature).all():
            raise ValueError(f"block {block} lacks a finite event signature")
        norm = float(np.linalg.norm(signature))
        if norm <= 0.0:
            raise ValueError(f"block {block} has a zero event signature")
        by_block[block] = {
            "lcb": float(row["lower_confidence_bound"]),
            "signature": signature / norm,
        }
    if k > len(by_block):
        raise ValueError("k exceeds scored blocks")
    shortlist_size = min(len(by_block), max(k, quality_multiplier * k))
    shortlist = sorted(by_block, key=lambda b: (-by_block[b]["lcb"], b))[:shortlist_size]
    lcb_values = np.asarray([by_block[b]["lcb"] for b in shortlist], dtype=np.float64)
    low = float(lcb_values.min())
    high = float(lcb_values.max())
    scale = max(high - low, np.finfo(np.float64).eps)
    quality = {b: max(0.0, (by_block[b]["lcb"] - low) / scale) for b in shortlist}
    dim = int(by_block[shortlist[0]]["signature"].size)
    gram_state = np.zeros((dim, dim), dtype=np.float64)
    identity = np.eye(dim, dtype=np.float64)
    selected: list[int] = []
    marginal_trace = []
    for _ in range(k):
        base_logdet = _logdet(identity + diversity_beta * gram_state)
        best = None
        for block in shortlist:
            if block in selected:
                continue
            vector = by_block[block]["signature"]
            if vector.size != dim:
                raise ValueError("event signature dimensions do not match")
            candidate_state = gram_state + quality[block] * np.outer(vector, vector)
            diversity_gain = _logdet(identity + diversity_beta * candidate_state) - base_logdet
            objective_gain = quality[block] + diversity_lambda * diversity_gain
            key = (objective_gain, quality[block], -block)
            if best is None or key > best[0]:
                best = (key, block, diversity_gain, objective_gain)
        if best is None:
            raise RuntimeError("greedy interaction-diverse selection stalled")
        _, block, diversity_gain, objective_gain = best
        selected.append(int(block))
        vector = by_block[block]["signature"]
        gram_state = gram_state + quality[block] * np.outer(vector, vector)
        marginal_trace.append(
            {
                "block": int(block),
                "quality": quality[block],
                "diversity_gain": diversity_gain,
                "objective_gain": objective_gain,
            }
        )
    dcep_topk = shortlist[:k]
    return {
        "method": "DCEP-IDS interaction-diverse event-signature selection",
        "selected_blocks": selected,
        "dcep_lcb_topk": dcep_topk,
        "quality_shortlist": shortlist,
        "quality_by_block": {str(block): quality[block] for block in shortlist},
        "marginal_trace": marginal_trace,
        "event_signature_dim": dim,
        "k": k,
        "quality_multiplier": quality_multiplier,
        "diversity_lambda": diversity_lambda,
        "diversity_beta": diversity_beta,
        "selection_split": audit.get("selection_split", "unknown"),
        "heldout_or_test_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--quality-multiplier", type=int, default=2)
    parser.add_argument("--diversity-lambda", type=float, default=0.1)
    parser.add_argument("--diversity-beta", type=float, default=1.0)
    args = parser.parse_args()
    probe_path = args.probe.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    result = select(
        probe,
        k=args.k,
        quality_multiplier=args.quality_multiplier,
        diversity_lambda=args.diversity_lambda,
        diversity_beta=args.diversity_beta,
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
    print(json.dumps({"selected_blocks": result["selected_blocks"], "dcep_lcb_topk": result["dcep_lcb_topk"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
