#!/usr/bin/env python3
"""Prospective sparse candidate generation from a frozen QRCA probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def validate_frozen_probe(probe: dict) -> list[int]:
    blocks = sorted(map(int, probe["selected_blocks"]))
    count = int(probe["configuration"]["selected_count"])
    if probe.get("method") not in {
        "QRCA-gradient-agreement-v1",
        "QRCA-exact-l2-reachable-agreement-v2",
        "QRCA-exact-signsgd-reachable-agreement-v3",
        "RAUBA-upper-bound-core-reachable-exception-v5",
        "RAUBA-transported-reachability-v6",
    }:
        raise ValueError("unsupported acquisition method")
    if probe.get("candidate_input") is not None or probe.get("validation_or_test_input") is not None:
        raise ValueError("probe accessed forbidden candidate or evaluation input")
    audit = probe.get("audit", {})
    if audit.get("optimizer_updates_executed") != 0 or audit.get("model_checkpoint_written"):
        raise ValueError("probe was not update/checkpoint free")
    if len(blocks) != count or len(set(blocks)) != count:
        raise ValueError("frozen QRCA scope is malformed")
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("exactly one visible physical GPU is required")
    probe_bytes = args.probe.read_bytes()
    probe = json.loads(probe_bytes)
    blocks = validate_frozen_probe(probe)
    source = probe.get("model", probe.get("source"))
    if not source:
        raise ValueError("probe does not identify its floating-point source")
    lane = output / "qrca"
    lane.mkdir(parents=True)
    scripts = [
        "reachable_candidate_acquisition.py",
        "probe_exact_reachable_candidates.py",
        "probe_reachable_candidates.py",
        "run_reachable_candidate_pilot.py",
        "quantize_consumer_projected.py",
        "sparse_candidate_config.py",
        "compose_gptq_blocks.py",
        "evaluate_ppl.py",
    ]
    hashes = {
        name: hashlib.sha256((root / "code/research_propagation" / name).read_bytes()).hexdigest()
        for name in scripts
    }
    manifest = {
        "purpose": "prospective QRCA sparse candidate generation pilot",
        "method": probe["method"],
        "probe": str(args.probe.resolve()),
        "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
        "probe_seconds": probe["elapsed_seconds"],
        "probe_optimizer_updates": probe["audit"]["optimizer_updates_executed"],
        "source": source,
        "anchor": str(Path(args.anchor).resolve()),
        "lanes": {"qrca": blocks},
        "training": {
            "samples": 32,
            "seqlen": 2048,
            "iterations": 50,
            "batch_size": 4,
            "calibration": "NeelNanda/pile-10k",
            "seed": 42,
            "bits": 3,
            "group_size": 128,
            "mode": "loq",
            "qdq_displacement_budget": 0.10,
        },
        "validation": {"split": "validation", "seqlen": 2048, "samples": 8},
        "physical_gpu": visible,
        "source_sha256": hashes,
        "frozen_at_unix": time.time(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    selection = {
        "accepted_blocks": blocks,
        "anchor": str(Path(args.anchor).resolve()),
        "candidate": str(lane / "candidate"),
        "purpose": "raw pre-frozen generated scope, not CIRS acceptance",
    }
    (lane / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "code")

    def run(command: list[str], log: Path) -> float:
        started = time.perf_counter()
        with log.open("x") as stream:
            subprocess.run(
                command,
                cwd=root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return time.perf_counter() - started

    candidate = lane / "candidate"
    combined = lane / "combined"
    generation = run(
        [
            sys.executable,
            "-m",
            "research_propagation.quantize_consumer_projected",
            "--model",
            source,
            "--output-dir",
            str(candidate),
            "--candidate-blocks",
            ",".join(map(str, blocks)),
            "--mode",
            "loq",
            "--bits",
            "3",
            "--group-size",
            "128",
            "--nsamples",
            "32",
            "--seqlen",
            "2048",
            "--iters",
            "50",
            "--batch-size",
            "4",
            "--device-map",
            "0",
            "--force-llm-mode",
            "--deterministic",
            "--enable-alg-ext",
            "--qdq-displacement-budget",
            "0.10",
            "--qdq-metric",
            "weight",
            "--qdq-samples-per-layer",
            "4096",
            "--qdq-grid-steps",
            "16",
            "--export-format",
            "auto_gptq",
        ],
        lane / "generation.log",
    )
    composition = run(
        [
            sys.executable,
            "-m",
            "research_propagation.compose_gptq_blocks",
            "--anchor",
            args.anchor,
            "--candidate",
            str(candidate),
            "--selection",
            str(lane / "selection.json"),
            "--output-dir",
            str(combined),
            "--manifest",
            str(lane / "composition.json"),
        ],
        lane / "composition.log",
    )
    validation = run(
        [
            sys.executable,
            "-m",
            "research_propagation.evaluate_ppl",
            "--model",
            str(combined),
            "--output",
            str(lane / "validation.json"),
            "--split",
            "validation",
            "--seqlen",
            "2048",
            "--max-samples",
            "8",
            "--dtype",
            "bfloat16",
        ],
        lane / "validation.log",
    )
    cost = {
        "probe_seconds": probe["elapsed_seconds"],
        "generation_seconds": generation,
        "composition_seconds": composition,
        "validation_seconds": validation,
        "candidate_block_steps": len(blocks) * 50,
        "completed_at_unix": time.time(),
    }
    (lane / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    result = {
        "blocks": blocks,
        "cost": cost,
        "validation": json.loads((lane / "validation.json").read_text()),
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
