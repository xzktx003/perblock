#!/usr/bin/env python3
"""Run one resumable, single-GPU RAUBA-V6 condition end to end."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--c4-arrow", type=Path, required=True)
    parser.add_argument("--selected-count", type=int, default=11)
    parser.add_argument("--riub-core-count", type=int, default=10)
    parser.add_argument("--c4-samples", type=int, default=128)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("exactly one visible physical GPU is required")
    if not args.c4_arrow.is_file():
        raise FileNotFoundError(args.c4_arrow)
    if not 0 < args.riub_core_count < args.selected_count:
        raise ValueError("RAUBA-V6 requires 0 < core count < selected count")
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = str(Path(args.source).resolve())
    anchor = str(Path(args.anchor).resolve())
    scripts = [
        "probe_exact_reachable_candidates.py",
        "reachable_candidate_acquisition.py",
        "run_reachable_candidate_pilot.py",
        "quantize_consumer_projected.py",
        "select_sparse_pilot.py",
        "compose_gptq_blocks.py",
        "evaluate_ppl.py",
        "evaluate_six_tasks.py",
        "run_rauba_v6_condition.py",
    ]
    frozen = {
        "method": "RAUBA-transported-reachability-v6",
        "source": source,
        "anchor": anchor,
        "model_key": args.model_key,
        "selected_count": args.selected_count,
        "riub_core_count": args.riub_core_count,
        "quantization": {"bits": 3, "group_size": 128, "weight_only": True},
        "probe": {"segments": 4, "seqlen": 2048, "split": "wikitext2:train"},
        "candidate_training": {
            "samples": 32,
            "seqlen": 2048,
            "iterations_per_block": 50,
            "batch_size": 4,
            "dataset": "NeelNanda/pile-10k",
            "mode": "loq",
            "qdq_displacement_budget": 0.10,
        },
        "selection": {"split": "wikitext2:validation", "screen": 8, "heldout": 24},
        "quality": {
            "wikitext2": {"split": "test", "seqlen": 2048},
            "c4": {
                "split": "validation",
                "seqlen": 2048,
                "samples": args.c4_samples,
                "arrow": str(args.c4_arrow.resolve()),
            },
            "six_tasks": True,
        },
        "single_gpu_serial": True,
        "physical_gpu": visible,
        "source_sha256": {
            name: sha256(root / "code/research_propagation" / name) for name in scripts
        },
        "frozen_at_unix": time.time(),
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        comparable = dict(existing)
        comparable.pop("frozen_at_unix", None)
        original_hashes = comparable.pop("source_sha256", {})
        expected = dict(frozen)
        expected.pop("frozen_at_unix", None)
        current_hashes = expected.pop("source_sha256", {})
        if comparable != expected:
            raise RuntimeError("resume protocol mismatch")
        if original_hashes != current_hashes:
            revisions = {
                "reason": "resume after an implementation/runtime failure; frozen probe and generated artifacts are retained",
                "original_source_sha256": original_hashes,
                "resume_source_sha256": current_hashes,
                "recorded_at_unix": time.time(),
            }
            (output / "resume_revisions.json").write_text(
                json.dumps(revisions, indent=2) + "\n"
            )
    else:
        protocol_path.write_text(json.dumps(frozen, indent=2) + "\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "code")
    timings: dict[str, float] = {}

    def run_once(name: str, command: list[str], sentinel: Path) -> None:
        if sentinel.exists():
            return
        started = time.perf_counter()
        with (output / f"{name}.log").open("a", encoding="utf-8") as stream:
            subprocess.run(
                command,
                cwd=root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        timings[name] = time.perf_counter() - started

    def finish_incomplete_candidate_pilot(candidate_dir: Path, probe_path: Path) -> None:
        """Recover when generation/composition succeeded but validation crashed."""

        summary_path = candidate_dir / "summary.json"
        if summary_path.exists() or not (candidate_dir / "manifest.json").is_file():
            return
        lane = candidate_dir / "qrca"
        combined = lane / "combined"
        exp_config = lane / "candidate" / "exp_config.json"
        if not combined.is_dir() or not exp_config.is_file():
            raise RuntimeError("incomplete candidate pilot cannot be resumed safely")
        validation_path = lane / "validation.json"
        started = time.perf_counter()
        if not validation_path.exists():
            with (lane / "validation.log").open("a", encoding="utf-8") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "research_propagation.evaluate_ppl",
                        "--model",
                        str(combined),
                        "--output",
                        str(validation_path),
                        "--split",
                        "validation",
                        "--seqlen",
                        "2048",
                        "--max-samples",
                        "8",
                        "--dtype",
                        "bfloat16",
                    ],
                    cwd=root,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        validation_seconds = time.perf_counter() - started
        probe_payload = json.loads(probe_path.read_text())
        manifest = json.loads((candidate_dir / "manifest.json").read_text())
        exp = json.loads(exp_config.read_text())
        blocks = sorted(map(int, manifest["lanes"]["qrca"]))
        cost = {
            "probe_seconds": probe_payload["elapsed_seconds"],
            "generation_seconds": exp["candidate_generation_cost"][
                "wall_seconds_including_load_cache_optimization_export"
            ],
            "composition_seconds": None,
            "composition_seconds_unavailable_due_to_resume": True,
            "validation_seconds": validation_seconds,
            "candidate_block_steps": len(blocks) * 50,
            "completed_at_unix": time.time(),
            "recovered_after_validation_runtime_failure": True,
        }
        (lane / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
        result = {
            "blocks": blocks,
            "cost": cost,
            "validation": json.loads(validation_path.read_text()),
        }
        summary_path.write_text(json.dumps(result, indent=2) + "\n")

    probe = output / "probe.json"
    probe_command = [
        sys.executable,
        "-m",
        "research_propagation.probe_exact_reachable_candidates",
        "--source",
        source,
        "--anchor",
        anchor,
        "--output",
        str(probe),
        "--segments",
        "4",
        "--seqlen",
        "2048",
        "--selected-count",
        str(args.selected_count),
        "--riub-core-count",
        str(args.riub_core_count),
        "--bits",
        "3",
        "--group-size",
        "128",
        "--rounding-radius",
        "0.10",
        "--scale-radius",
        "0.10",
        "--uncertainty-scale",
        "1.0",
        "--transported",
    ]
    if args.trust_remote_code:
        probe_command.append("--trust-remote-code")
    run_once("probe", probe_command, probe)

    candidate = output / "candidate"
    finish_incomplete_candidate_pilot(candidate, probe)
    run_once(
        "candidate",
        [
            sys.executable,
            "-m",
            "research_propagation.run_reachable_candidate_pilot",
            "--probe",
            str(probe),
            "--anchor",
            anchor,
            "--output-dir",
            str(candidate),
        ],
        candidate / "summary.json",
    )
    selection = output / "selection"
    run_once(
        "selection",
        [
            sys.executable,
            "-m",
            "research_propagation.select_sparse_pilot",
            "--pilot",
            str(candidate),
            "--output-dir",
            str(selection),
        ],
        selection / "qrca_selection.json",
    )
    selection_file = selection / "qrca_selection.json"
    final = output / "final"
    model = final / "model"
    final.mkdir(exist_ok=True)
    run_once(
        "compose",
        [
            sys.executable,
            "-m",
            "research_propagation.compose_gptq_blocks",
            "--anchor",
            anchor,
            "--candidate",
            str(candidate / "qrca" / "combined"),
            "--selection",
            str(selection_file),
            "--output-dir",
            str(model),
            "--manifest",
            str(final / "composition.json"),
        ],
        final / "composition.json",
    )
    wiki = final / "wikitext2_ppl_full.json"
    run_once(
        "wikitext2",
        [
            sys.executable,
            "-m",
            "research_propagation.evaluate_ppl",
            "--model",
            str(model),
            "--output",
            str(wiki),
            "--dataset",
            "wikitext2",
            "--split",
            "test",
            "--seqlen",
            "2048",
            "--dtype",
            "bfloat16",
        ],
        wiki,
    )
    c4 = final / "c4_ppl_128x2048.json"
    run_once(
        "c4",
        [
            sys.executable,
            "-m",
            "research_propagation.evaluate_ppl",
            "--model",
            str(model),
            "--output",
            str(c4),
            "--dataset",
            "c4",
            "--c4-arrow",
            str(args.c4_arrow.resolve()),
            "--split",
            "validation",
            "--seqlen",
            "2048",
            "--max-samples",
            str(args.c4_samples),
            "--dtype",
            "bfloat16",
        ],
        c4,
    )
    tasks = final / "six_tasks_full.json"
    run_once(
        "six_tasks",
        [
            sys.executable,
            "-m",
            "research_propagation.evaluate_six_tasks",
            "--model",
            str(model),
            "--model-key",
            args.model_key,
            "--output",
            str(tasks),
            "--samples-dir",
            str(final / "samples"),
            "--batch-size",
            "8",
            "--dtype",
            "bfloat16",
        ],
        tasks,
    )
    bits = final / "effective_bitwidth.json"
    run_once(
        "bitwidth",
        [
            sys.executable,
            "code/public_baselines/audit_effective_bitwidth.py",
            "--reference-model",
            source,
            "--packed-model",
            str(model),
            "--method",
            "RAUBA-V6-W3",
            "--bits",
            "3",
            "--group-size",
            "128",
            "--scale-bits",
            "16",
            "--zero-bits",
            "3",
            "--residual-bits",
            "16",
            "--output",
            str(bits),
        ],
        bits,
    )

    probe_payload = json.loads(probe.read_text())
    candidate_payload = json.loads((candidate / "summary.json").read_text())
    selection_payload = json.loads(selection_file.read_text())
    wiki_payload = json.loads(wiki.read_text())
    c4_payload = json.loads(c4.read_text())
    tasks_payload = json.loads(tasks.read_text())
    bits_payload = json.loads(bits.read_text())
    candidate_exp = json.loads(
        (candidate / "qrca" / "candidate" / "exp_config.json").read_text()
    )
    summary = {
        "model_key": args.model_key,
        "method": probe_payload["method"],
        "selected_blocks": probe_payload["selected_blocks"],
        "accepted_blocks": selection_payload["accepted_blocks"],
        "wikitext2_ppl": wiki_payload["perplexity"],
        "c4_ppl": c4_payload["perplexity"],
        "six_task_macro": tasks_payload["macro_average_accuracy"],
        "effective_average_bits": bits_payload["packed_checkpoint"]["effective_average_bits"],
        "cost": {
            "probe_seconds": probe_payload["elapsed_seconds"],
            "candidate_generation_seconds": candidate_payload["cost"]["generation_seconds"],
            "candidate_block_steps": candidate_payload["cost"]["candidate_block_steps"],
            "selection_seconds": selection_payload["lane_seconds_including_load"],
            "candidate_peak_cuda_allocated_bytes": candidate_exp["candidate_generation_cost"].get(
                "peak_cuda_allocated_bytes"
            ),
            "candidate_peak_cuda_reserved_bytes": candidate_exp["candidate_generation_cost"].get(
                "peak_cuda_reserved_bytes"
            ),
            "orchestrator_observed_seconds": timings,
        },
        "artifacts": {
            "protocol": str(protocol_path),
            "probe": str(probe),
            "candidate_manifest": str(candidate / "manifest.json"),
            "selection": str(selection_file),
            "composition": str(final / "composition.json"),
            "wikitext2": str(wiki),
            "c4": str(c4),
            "six_tasks": str(tasks),
            "bitwidth": str(bits),
        },
        "completed_at_unix": time.time(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
