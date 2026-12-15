#!/usr/bin/env python3
"""Adapt a legacy train-only RAUBA probe to the current AFS-CBA selector contract.

This adapter is intentionally conservative: it only consumes the legacy probe's
train split summaries and emits proxy intervals.  It never reads a checkpoint,
held-out/test input, PPL, or task accuracy.  The output is a compatibility
queue for runner validation, not a replacement for the current risk-precert
selector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_selector(probe: dict[str, Any], *, probe_path: Path) -> dict[str, Any]:
    dataset = str(probe.get("dataset", "")).lower()
    if ":train" not in dataset or "validation" in dataset or "test" in dataset:
        raise ValueError("legacy adapter requires a train-only probe")
    if probe.get("quality_metrics_read") is True or probe.get("heldout_or_test_read") is True:
        raise ValueError("legacy probe is marked as reading quality/held-out data")
    summaries = probe.get("summary")
    if not isinstance(summaries, list) or not summaries:
        raise ValueError("legacy probe has no block summaries")

    rows: list[dict[str, Any]] = []
    for raw in summaries:
        block = int(raw["block"])
        mean = float(raw["selected_score_mean"])
        stderr = abs(float(raw.get("acquisition_score_standard_error", 0.0)))
        rows.append(
            {
                "block": block,
                "proxy_mean": mean,
                "proxy_lcb": mean - stderr,
                "proxy_ucb": mean + stderr,
                "proxy_standard_error": stderr,
                "legacy_acquisition_score": float(raw.get("acquisition_score", mean + stderr)),
            }
        )
    rows.sort(key=lambda row: (-row["proxy_ucb"], row["block"]))
    intervals = {str(row["block"]): row for row in rows}
    queue = [row["block"] for row in rows]
    return {
        "method": "RAUBA-legacy-train-probe-adapter-v1",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": queue,
        "intervals": intervals,
        "depth": max(queue) + 1,
        "soft_max_generate": min(2, len(queue)),
        "hard_max_generate": min(4, len(queue)),
        "candidate_budget": min(4, len(queue)),
        "input_probe": str(probe_path.resolve()),
        "input_probe_sha256": _sha256(probe_path),
        "legacy_probe_method": probe.get("method"),
        "interpretation": (
            "Compatibility queue derived from a legacy train-only probe. "
            "Not equivalent to the current RAUBA-RCCA risk-precertificate selector."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    selector = build_selector(probe, probe_path=args.probe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selector, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "queue": selector["ordered_acquisition_queue"]}))


if __name__ == "__main__":
    main()
