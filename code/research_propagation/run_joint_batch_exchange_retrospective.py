#!/usr/bin/env python3
"""Run CPU retrospective for aggregate-safe joint transport exchange."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

from research_propagation.joint_batch_transport_exchange import solve_scalarized_batch_exchange
from research_propagation.select_activation_quotient_code_transport import PackedTransport


PROTOCOL = "joint_batch_transport_exchange_retrospective_v1"


def _weights() -> tuple[tuple[float, float, float, float], ...]:
    values = [
        (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
        (1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (1, 0, 0, 1),
        (0, 1, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1),
        (1, 1, 3, 3), (3, 3, 1, 1), (1, 3, 1, 3), (3, 1, 3, 1),
    ]
    return tuple(tuple(float(item) for item in row) for row in values)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    source = json.loads(args.source_result.read_text(encoding="utf-8"))
    patch = json.loads(args.reference_patch.read_text(encoding="utf-8"))
    base_rows = [PackedTransport.from_dict(row) for row in patch["base_k0"]["transports"]]
    proposal_rows = [PackedTransport.from_dict(row) for row in source["synthesized_proposals"]]
    packed_by_id = {candidate.id: candidate for candidate in [*base_rows, *proposal_rows]}
    if len(packed_by_id) != 640:
        raise ValueError("retrospective requires exactly 128 base + 512 proposals")
    roots = [candidate.to_root_candidate() for candidate in packed_by_id.values()]
    score_bank = source["base_proposal_score_bank"]
    result = solve_scalarized_batch_exchange(
        roots,
        base_ids=source["selections"]["base_k0"]["transport_ids"],
        anchor_scores_by_id=score_bank["anchor_scores_by_id"],
        reached_scores_by_id=score_bank["base_scores_by_id"],
        weights=_weights(),
        max_additions=16,
    )
    payload = {
        "protocol": PROTOCOL,
        "source_result": str(args.source_result),
        "source_result_sha256": _sha256(args.source_result),
        "reference_patch": str(args.reference_patch),
        "reference_patch_sha256": _sha256(args.reference_patch),
        "weight_grid": _weights(),
        "candidate_count": len(roots),
        "base_count": len(base_rows),
        "proposal_count": len(proposal_rows),
        "result": None if result is None else asdict(result),
        "wall_seconds": time.perf_counter() - started,
        "gpu_calls": 0,
        "checkpoint_exports": 0,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "result.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-result", type=Path, required=True)
    p.add_argument("--reference-patch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    result = run(parser().parse_args(argv))
    print(json.dumps(result["result"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
