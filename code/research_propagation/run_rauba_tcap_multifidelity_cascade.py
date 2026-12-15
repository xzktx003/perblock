#!/usr/bin/env python3
"""Run the RAUBA-TCAP low/high-fidelity cascade on one GPU, serially.

This runner intentionally avoids retrospective containment against historical
full-TCAP metrics.  Its only selection path is:

1. one-fold TCAP over all requested blocks, fixed top-M shortlist;
2. four-fold TCAP over that frozen shortlist, top-K one-step materialization;
3. CIRS finite-resolution gate on the high-fidelity materialized candidate;
4. optional composition of CIRS-accepted blocks into the anchor.

It writes cost/selection provenance and stops before full quality evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Sequence

from research_propagation.rauba_tcap_cascade_utils import (
    fixed_shortlist_from_probe,
    probe_command,
    sha256_file,
    write_cascade_pilot_manifest,
    write_summary_report,
)


def _parse_blocks(value: str, *, depth: int) -> list[int]:
    if value == "all":
        return list(range(depth))
    try:
        blocks = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("--blocks must be 'all' or comma-separated integers") from exc
    if not blocks or blocks != sorted(set(blocks)) or blocks[0] < 0 or blocks[-1] >= depth:
        raise ValueError("--blocks must be ascending, unique, non-negative, and within depth")
    return blocks


def _run(cmd: Sequence[str], *, log_path: Path, env: dict[str, str]) -> float:
    if log_path.exists():
        raise FileExistsError(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("x", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(cmd) + "\n")
        stream.flush()
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)
    return time.perf_counter() - started


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _preflight_single_gpu(gpu: str | None) -> str:
    visible = gpu if gpu is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("set exactly one physical GPU via --gpu or CUDA_VISIBLE_DEVICES")
    return visible


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gpu", default=None, help="single physical GPU id; overrides CUDA_VISIBLE_DEVICES")
    parser.add_argument("--depth", type=int, default=40)
    parser.add_argument("--blocks", default="all")
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--final-k", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--confidence-delta", type=float, default=0.05)
    parser.add_argument("--equivalent-model", type=Path, default=None)
    parser.add_argument("--no-trust-remote-code", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if args.depth <= 0 or args.top_m <= 0 or args.final_k <= 0:
        raise ValueError("depth/top-m/final-k must be positive")
    blocks = _parse_blocks(args.blocks, depth=args.depth)
    if args.top_m > len(blocks):
        raise ValueError("--top-m exceeds the number of low-fidelity blocks")
    if args.final_k > args.top_m:
        raise ValueError("--final-k must not exceed --top-m")

    visible_gpu = _preflight_single_gpu(args.gpu)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = visible_gpu
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    project_code = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = project_code + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    low_dir = run_dir / "low_fidelity"
    high_dir = run_dir / "high_fidelity"
    pilot_dir = run_dir / "pilot"
    final_dir = run_dir / "final"
    low_probe = low_dir / "probe.json"
    high_probe = high_dir / "probe.json"
    high_candidate = high_dir / "combined"
    run_dir.mkdir(parents=True)

    provenance = {
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "run_dir": str(run_dir),
        "physical_gpu": visible_gpu,
        "blocks": blocks,
        "top_m": args.top_m,
        "final_k": args.final_k,
        "zero_parent_models": True,
        "historical_metrics_used_for_selection": False,
        "started_unix": time.time(),
    }
    (run_dir / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    low_seconds = _run(
        probe_command(
            source=args.source,
            anchor=args.anchor,
            output=low_probe,
            segments=1,
            seqlen=args.seqlen,
            selected_count=args.top_m,
            bits=args.bits,
            group_size=args.group_size,
            blocks=blocks,
            allow_nonpositive_topk=True,
            trust_remote_code=not args.no_trust_remote_code,
        ),
        log_path=low_dir / "probe.log",
        env=env,
    )
    low_payload = _read_json(low_probe)
    shortlist = sorted(fixed_shortlist_from_probe(low_payload, top_m=args.top_m))

    high_seconds = _run(
        probe_command(
            source=args.source,
            anchor=args.anchor,
            output=high_probe,
            segments=4,
            seqlen=args.seqlen,
            selected_count=args.final_k,
            bits=args.bits,
            group_size=args.group_size,
            blocks=shortlist,
            materialize_root=high_candidate,
            trust_remote_code=not args.no_trust_remote_code,
        ),
        log_path=high_dir / "probe.log",
        env=env,
    )
    write_cascade_pilot_manifest(
        source=args.source,
        anchor=args.anchor,
        low_probe_path=low_probe,
        high_probe_path=high_probe,
        candidate=high_candidate,
        pilot_dir=pilot_dir,
        top_m=args.top_m,
        final_k=args.final_k,
        low_seconds=low_seconds,
        high_seconds=high_seconds,
    )

    cirs_dir = pilot_dir / "selection_finite_resolution"
    _run(
        [
            "python",
            "-u",
            "-m",
            "research_propagation.select_sparse_pilot",
            "--pilot",
            str(pilot_dir),
            "--output-dir",
            str(cirs_dir),
            "--gate-mode",
            "finite_resolution",
            "--confidence-delta",
            str(args.confidence_delta),
        ],
        log_path=run_dir / "cirs.log",
        env=env,
    )
    selection = _read_json(cirs_dir / "tcap_cascade_selection.json")
    accepted = [int(block) for block in selection.get("accepted_blocks", [])]
    final_model = None
    if accepted:
        final_model = final_dir / "model"
        _run(
            [
                "python",
                "-u",
                "-m",
                "research_propagation.compose_gptq_blocks",
                "--anchor",
                str(args.anchor),
                "--candidate",
                str(high_candidate),
                "--selection",
                str(cirs_dir / "tcap_cascade_selection.json"),
                "--output-dir",
                str(final_model),
                "--manifest",
                str(final_dir / "composition_manifest.json"),
            ],
            log_path=final_dir / "compose.log",
            env=env,
        )
    summary = write_summary_report(
        run_dir=run_dir,
        report_path=args.report,
        final_model=final_model,
        equivalent_model=args.equivalent_model,
    )
    provenance["finished_unix"] = time.time()
    provenance["summary"] = summary
    (run_dir / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
