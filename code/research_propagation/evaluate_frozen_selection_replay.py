"""Replay frozen block sets on held-out WikiText segments without re-selection."""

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
)
from research_propagation.select_interaction_risk_blocks import substituted_blocks


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_frozen_inputs(
    run_dir: Path,
    *,
    allow_retrospective: bool = False,
    expected_k: int = 6,
    model_depth: int = 36,
) -> tuple[dict, dict[str, Path], dict[str, str], dict[str, object]]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lanes = manifest.get("lanes")
    if not isinstance(lanes, dict) or not lanes:
        raise ValueError("matched manifest must contain non-empty lanes")
    selection_paths: dict[str, Path] = {}
    selection_hashes: dict[str, str] = {}
    candidate_paths: set[str] = set()
    audit: dict[str, object] = {
        "provenance_verified": False,
        "warnings": [],
    }
    frozen_manifest_path = run_dir / "frozen_selection_manifest.json"
    frozen_manifest = None
    if frozen_manifest_path.is_file():
        frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
        expected_parent_hash = _sha256(manifest_path)
        if frozen_manifest.get("parent_manifest_sha256") != expected_parent_hash:
            raise ValueError("frozen selection manifest does not match parent manifest")
        if frozen_manifest.get("selection_changes_allowed_after_freeze") is not False:
            raise ValueError("frozen selection manifest permits selection changes")
        audit["frozen_selection_manifest_sha256"] = _sha256(frozen_manifest_path)
    elif allow_retrospective:
        audit["warnings"].append(
            "missing frozen_selection_manifest.json; provenance is retrospective"
        )
    else:
        raise FileNotFoundError(
            "strict replay requires frozen_selection_manifest.json written before candidate training"
        )
    for lane, expected in lanes.items():
        selection = run_dir / lane / "selection.json"
        if not selection.is_file():
            raise FileNotFoundError(selection)
        payload = json.loads(selection.read_text(encoding="utf-8"))
        actual = [int(x) for x in payload.get("accepted_blocks", [])]
        expected_int = [int(x) for x in expected]
        if actual != expected_int:
            raise ValueError(f"frozen selection drift for {lane}: {actual} != {expected_int}")
        if (
            len(actual) != expected_k
            or len(set(actual)) != expected_k
            or any(x < 0 or x >= model_depth for x in actual)
        ):
            raise ValueError(f"invalid K={expected_k} block list for depth={model_depth} {lane}: {actual}")
        if payload.get("frozen_before_candidate_training") is not True:
            raise ValueError(f"selection is not marked frozen for {lane}")
        if Path(str(payload.get("anchor", ""))).resolve() != Path(
            str(manifest.get("anchor", ""))
        ).resolve():
            raise ValueError(f"selection anchor drift for {lane}")
        if Path(str(payload.get("source_manifest", ""))).resolve() != manifest_path.resolve():
            raise ValueError(f"selection source manifest drift for {lane}")
        if payload.get("test_metrics_used_for_selection") is not False:
            raise ValueError(f"selection test isolation missing for {lane}")
        candidate = str(Path(payload["candidate"]).resolve())
        candidate_paths.add(candidate)
        selection_paths[lane] = selection
        selection_hashes[lane] = _sha256(selection)
        if frozen_manifest is not None:
            frozen_lane = frozen_manifest.get("lanes", {}).get(lane)
            if not isinstance(frozen_lane, dict):
                raise ValueError(f"frozen selection manifest lacks lane {lane}")
            if frozen_lane.get("sha256") != selection_hashes[lane]:
                raise ValueError(f"selection hash drift for {lane}")
            if [int(x) for x in frozen_lane.get("accepted_blocks", [])] != actual:
                raise ValueError(f"frozen selection manifest block drift for {lane}")
    if len(candidate_paths) != 1:
        raise ValueError(f"lanes do not share one candidate checkpoint: {sorted(candidate_paths)}")
    if manifest.get("selection_frozen_before_candidate_training") is not True:
        raise ValueError("parent manifest does not certify frozen selection")
    if manifest.get("test_metrics_used_for_selection") is not False:
        raise ValueError("parent manifest does not certify test isolation")
    if frozen_manifest is not None:
        expected_candidate = str(Path(frozen_manifest.get("candidate_path", "")).resolve())
        if expected_candidate not in candidate_paths:
            raise ValueError("candidate path drift from frozen selection manifest")
        freeze_time = float(frozen_manifest.get("frozen_at_unix", 0.0))
        candidate_mtime = Path(expected_candidate).stat().st_mtime
        if candidate_mtime <= freeze_time:
            raise ValueError("candidate checkpoint predates frozen selection timestamp")
        audit.update(
            {
                "provenance_verified": True,
                "frozen_at_unix": freeze_time,
                "candidate_mtime": candidate_mtime,
            }
        )
    return manifest, selection_paths, selection_hashes, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence-delta", type=float, default=0.05)
    parser.add_argument("--expected-k", type=int, default=6)
    parser.add_argument("--model-depth", type=int, default=36)
    parser.add_argument(
        "--allow-retrospective",
        action="store_true",
        help="allow old runs without a pre-training freeze manifest; output is marked retrospective",
    )
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU is required")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.expected_k <= 0 or args.model_depth <= 0:
        raise ValueError("expected-k and model-depth must be positive")

    run_dir = args.run_dir.resolve()
    manifest, selection_paths, selection_hashes, provenance = _validate_frozen_inputs(
        run_dir,
        allow_retrospective=args.allow_retrospective,
        expected_k=args.expected_k,
        model_depth=args.model_depth,
    )
    if not 0.0 < args.confidence_delta < 1.0:
        raise ValueError("confidence delta must lie in (0, 1)")
    source = Path(manifest["source"]).resolve()
    anchor_path = Path(manifest["anchor"]).resolve()
    selection_payload = json.loads(next(iter(selection_paths.values())).read_text(encoding="utf-8"))
    candidate_path = Path(selection_payload["candidate"]).resolve()
    if not source.is_dir() or not anchor_path.is_dir() or not candidate_path.is_dir():
        raise FileNotFoundError("source, anchor, and candidate directories must exist")

    started = time.perf_counter()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(source))
    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    encoded = tokenizer(
        "\n\n".join(corpus["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    segments = [encoded[:, i * 2048 : (i + 1) * 2048] for i in range(8, 32)]
    if len(segments) != 24 or any(int(segment.shape[1]) != 2048 for segment in segments):
        raise ValueError("held-out replay must contain exactly 24 full 2048-token segments")

    teacher = AutoModelForCausalLM.from_pretrained(
        str(source), dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device).eval()
    teacher.config.use_cache = False
    targets = precompute_teacher_targets(teacher, segments, device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    anchor, _ = load_checkpoint(
        str(anchor_path), loader="transformers", dtype=torch.bfloat16,
        device=device, gptq_backend="torch"
    )
    candidate, _ = load_checkpoint(
        str(candidate_path), loader="transformers", dtype=torch.bfloat16,
        device=torch.device("cpu"), gptq_backend="torch"
    )
    risk_config = {
        "temperature": 0.65,
        "margin_cap": 4.0,
        "fragile_threshold": 1.0,
        "clip_margin_violation": True,
    }
    anchor_risk = mean_nll_teacher_risk(anchor, segments, targets, device, **risk_config)
    per_lane_delta = args.confidence_delta / len(selection_paths)
    measurements = {}
    for lane, selection_path in selection_paths.items():
        blocks = [int(x) for x in manifest["lanes"][lane]]
        before = time.perf_counter()
        with substituted_blocks(anchor, candidate, blocks, device):
            proposal = mean_nll_teacher_risk(anchor, segments, targets, device, **risk_config)
        gate = resolution_gate(
            anchor_risk, proposal, confidence_delta=per_lane_delta,
            margin_cap=4.0, min_nll_improvement=0.0,
        )
        measurements[lane] = {
            "frozen_blocks": blocks,
            "selection_path": str(selection_path),
            "selection_sha256": selection_hashes[lane],
            "anchor_risk": anchor_risk,
            "proposal_risk": proposal,
            "risk_delta": {
                "mean_nll": float(proposal["mean_nll"]) - float(anchor_risk["mean_nll"]),
                "mean_margin_violation": float(proposal["mean_margin_violation"]) - float(anchor_risk["mean_margin_violation"]),
                "confident_flip_rate": float(proposal["confident_flip_rate"]) - float(anchor_risk["confident_flip_rate"]),
            },
            "descriptive_resolution_gate": gate,
            "selection_changes_allowed": False,
            "elapsed_seconds": time.perf_counter() - before,
        }

    payload = {
        "method": "frozen_selection_heldout_replay",
        "run_dir": str(run_dir),
        "parent_manifest_sha256": _sha256(run_dir / "manifest.json"),
        "source": str(source),
        "anchor": str(anchor_path),
        "candidate": str(candidate_path),
        "heldout_dataset": "wikitext-2-raw-v1:validation",
        "heldout_segment_indices": list(range(8, 32)),
        "seqlen": 2048,
        "expected_k": args.expected_k,
        "model_depth": args.model_depth,
        "risk_config": risk_config,
        "family_confidence_delta": args.confidence_delta,
        "per_lane_confidence_delta": per_lane_delta,
        "selection_changes_allowed": False,
        "test_metrics_used": False,
        "provenance": provenance,
        "heldout_token_sha256": hashlib.sha256(
            torch.cat(segments, dim=1).contiguous().numpy().tobytes()
        ).hexdigest(),
        "anchor_risk": anchor_risk,
        "lanes": measurements,
        "elapsed_seconds": time.perf_counter() - started,
        "physical_gpu": visible,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({lane: value["risk_delta"] for lane, value in measurements.items()}, indent=2))


if __name__ == "__main__":
    main()
