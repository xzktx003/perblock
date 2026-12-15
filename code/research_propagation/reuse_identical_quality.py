#!/usr/bin/env python3
"""Reuse historical quality samples after proving checkpoint identity.

The program performs no model inference.  It hashes every inference-critical
checkpoint file, rejects any mismatch, hard-links the historical raw
evaluation artifacts, and recomputes paired intervals against a requested
baseline.  Method-specific composition metadata is deliberately excluded from
the identity claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from research_propagation.evaluate_identical_sparse_pair import (
    hardlink_tree,
    inference_checkpoint_hashes,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--full-baseline-evaluation", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    hashes = inference_checkpoint_hashes(args.model)
    reference_hashes = inference_checkpoint_hashes(args.reference_model)
    if hashes != reference_hashes:
        raise ValueError("checkpoint is not inference-identical to reference")
    required = ("wikitext2_ppl_full.json", "six_tasks_full.json", "samples")
    missing = [name for name in required if not (args.reference_evaluation / name).exists()]
    if missing:
        raise FileNotFoundError(f"incomplete reference evaluation: {missing}")

    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    lane = output / "lane"
    hardlink_tree(args.reference_evaluation.resolve(), lane)
    root = Path(__file__).resolve().parents[2]
    interval_path = output / "vs_full_intervals.json"
    started = time.perf_counter()
    with (output / "paired.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research_propagation.paired_quality_intervals",
                "--left",
                str(lane),
                "--right",
                str(args.full_baseline_evaluation.resolve()),
                "--output",
                str(interval_path),
            ],
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "code")},
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    intervals = json.loads(interval_path.read_text())
    ppl = json.loads((lane / "wikitext2_ppl_full.json").read_text())
    tasks = json.loads((lane / "six_tasks_full.json").read_text())
    manifest = {
        "model": str(args.model.resolve()),
        "reference_model": str(args.reference_model.resolve()),
        "inference_files_sha256": hashes,
        "reference_evaluation": str(args.reference_evaluation.resolve()),
        "reference_evaluation_sha256": {
            name: file_sha256(args.reference_evaluation / name)
            for name in ("wikitext2_ppl_full.json", "six_tasks_full.json")
        },
        "full_baseline_evaluation": str(args.full_baseline_evaluation.resolve()),
        "selection": str(args.selection.resolve()),
        "selection_sha256": file_sha256(args.selection),
        "evaluation_reused_due_to_bitwise_checkpoint_identity": True,
        "independent_evaluation_repeats": 1,
        "ppl": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048},
        "tasks": {
            "arc_challenge": "acc_norm",
            "arc_easy": "acc_norm",
            "hellaswag": "acc_norm",
            "lambada_openai": "acc",
            "piqa": "acc",
            "winogrande": "acc",
        },
        "created_at_unix": time.time(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "ppl": ppl["perplexity"],
        "macro": tasks["macro_average_accuracy"],
        "intervals": intervals,
        "cost": {
            "new_model_inference_seconds": 0.0,
            "paired_seconds": time.perf_counter() - started,
        },
        "interpretation": (
            "Raw quality samples were reused only after byte-identical hashes for "
            "all inference-critical checkpoint files; this is not an independent repeat."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
