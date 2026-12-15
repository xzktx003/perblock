#!/usr/bin/env python3
"""Zero-new-training CIRS replay for pre-frozen QRCA and matched controls.

An already generated full candidate pool is used only after QRCA identities are
frozen.  No candidate checkpoint is generated or saved by this program.  Every
lane has the same pre-generation block budget and the same screen/heldout risk
gate, allowing a cheap mechanism decision before a prospective sparse run.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from research_propagation.certify_finite_resolution_risk import resolution_gate
from research_propagation.select_counterfactual_blocks import (
    load_checkpoint,
    mean_nll_teacher_risk,
    precompute_teacher_targets,
    select_blocks_pareto,
)


def frozen_lanes(probe: dict) -> dict[str, list[int]]:
    selected = list(map(int, probe["selected_blocks"]))
    controls = probe["matched_controls"]
    riub = controls.get("riub")
    if riub is None:
        count = len(selected)
        summary = probe.get("summary", [])
        if len(summary) < count or any("repair_upper_bound_mean" not in row for row in summary):
            raise ValueError("probe lacks a materialized or derivable RIUB control")
        riub = [
            row["block"]
            for row in sorted(
                summary,
                key=lambda row: (-float(row["repair_upper_bound_mean"]), int(row["block"])),
            )[:count]
        ]
    lanes = {
        "qrca": selected,
        "riub": list(map(int, riub)),
        "local_error": list(map(int, controls["local_error"])),
        "depth_prefix": list(map(int, controls["depth_prefix"])),
    }
    count = len(selected)
    if count == 0 or any(len(set(blocks)) != count for blocks in lanes.values()):
        raise ValueError("all retrospective lanes must have one identical nonzero budget")
    return {name: sorted(blocks) for name, blocks in lanes.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--full-candidate", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise ValueError("exactly one visible physical GPU is required")
    probe_bytes = args.probe.read_bytes()
    probe = json.loads(probe_bytes)
    if probe.get("candidate_input") is not None or probe.get("validation_or_test_input") is not None:
        raise ValueError("QRCA probe is not candidate/test independent")
    if probe["audit"].get("optimizer_updates_executed") != 0:
        raise ValueError("QRCA identities were not frozen by an update-free probe")
    lanes = frozen_lanes(probe)
    args.output_dir.mkdir(parents=True)
    risk = {
        "temperature": 0.65,
        "margin_cap": 4.0,
        "fragile_threshold": 1.0,
        "clip_margin_violation": True,
    }
    manifest = {
        "purpose": "retrospective mechanism replay with zero new candidate training",
        "probe": str(args.probe.resolve()),
        "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
        "probe_frozen_at_unix": probe["frozen_at_unix"],
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "full_candidate": str(Path(args.full_candidate).resolve()),
        "lanes": lanes,
        "candidate_generation_performed": False,
        "model_checkpoint_written": False,
        "screen_segments": 8,
        "heldout_segments": 24,
        "risk": risk,
        "physical_gpu": visible,
        "started_at_unix": time.time(),
        "interpretation": (
            "Post-freeze reuse of a historical full pool for mechanism triage only; "
            "not prospective candidate-cost evidence."
        ),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    ids = tokenizer(
        "\n\n".join(corpus["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    segments = [ids[:, i * 2048 : (i + 1) * 2048] for i in range(32)]
    if any(segment.shape[1] != 2048 for segment in segments):
        raise ValueError("insufficient validation text for frozen CIRS split")
    teacher = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device).eval()
    targets = precompute_teacher_targets(teacher, segments, device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    candidate, _ = load_checkpoint(
        args.full_candidate,
        loader="transformers",
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        gptq_backend="torch",
    )
    results = {}
    for lane, blocks in lanes.items():
        lane_started = time.perf_counter()
        anchor, _ = load_checkpoint(
            args.anchor,
            loader="transformers",
            dtype=torch.bfloat16,
            device=device,
            gptq_backend="torch",
        )
        baseline = mean_nll_teacher_risk(anchor, segments[8:], targets[8:], device, **risk)
        screen = select_blocks_pareto(
            anchor,
            candidate,
            segments[:8],
            targets[:8],
            device=device,
            min_nll_improvement=1e-5,
            selection_mode="conditional_forward",
            max_margin_violation_regression=0.0,
            max_confident_flip_increase=0,
            candidate_block_indices=blocks,
            **risk,
        )
        proposal = mean_nll_teacher_risk(anchor, segments[8:], targets[8:], device, **risk)
        gate = resolution_gate(
            baseline,
            proposal,
            confidence_delta=0.05,
            margin_cap=4.0,
            min_nll_improvement=1e-5,
        )
        accepted = screen["accepted_blocks"] if gate["accepted"] else []
        result = {
            "lane": lane,
            "generated_scope": blocks,
            "screen_proposed_blocks": screen["accepted_blocks"],
            "accepted_blocks": accepted,
            "screen": screen,
            "heldout_anchor_risk": baseline,
            "heldout_proposal_risk": proposal,
            "heldout_gate": gate,
            "elapsed_seconds": time.perf_counter() - lane_started,
            "candidate_generation_performed": False,
        }
        (args.output_dir / f"{lane}.json").write_text(json.dumps(result, indent=2) + "\n")
        results[lane] = result
        del anchor
        gc.collect()
        torch.cuda.empty_cache()
    summary = {
        lane: {
            "generated_scope": row["generated_scope"],
            "screen_proposed_blocks": row["screen_proposed_blocks"],
            "accepted_blocks": row["accepted_blocks"],
            "heldout_accepted": row["heldout_gate"]["accepted"],
            "heldout_mean_nll_change": (
                row["heldout_proposal_risk"]["mean_nll"]
                - row["heldout_anchor_risk"]["mean_nll"]
            ),
            "elapsed_seconds": row["elapsed_seconds"],
        }
        for lane, row in results.items()
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
