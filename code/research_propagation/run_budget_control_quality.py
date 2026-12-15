"""Evaluate one frozen budget-control candidate with the common CIRS/quality path."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


_TIMINGS: list[dict] = []
_TIMING_PATH: Path | None = None


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(command: list[str]) -> None:
    print("command=", " ".join(command), flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, check=False)
    _TIMINGS.append({"command": command, "wall_seconds": time.perf_counter() - started,
                     "exit_code": completed.returncode,
                     "scope": "sequential subprocess, includes model loading and export performed by this stage"})
    if _TIMING_PATH is not None:
        _TIMING_PATH.parent.mkdir(parents=True, exist_ok=True)
        _TIMING_PATH.write_text(json.dumps(_TIMINGS, indent=2) + "\n", encoding="utf-8")
    completed.check_returncode()


def _resolve_lane_frozen_blocks(freeze: dict, lane: str) -> list[int]:
    """Return the frozen block set that the lane's exact probe actually used.

    Budget-matched control runs keep the full registered control order for
    provenance, but the exact probe is intentionally run only on the frozen
    budget prefix.  Quality replay must therefore prefer the budget-matched
    lane set when it is present; older non-budget manifests continue to read
    ``control_sets`` or the flat ``frozen_candidate_blocks`` fallback.
    """

    budget_matched = freeze.get("budget_matched_control_sets")
    if isinstance(budget_matched, dict) and lane in budget_matched:
        return sorted(int(block) for block in budget_matched[lane])

    control_sets = freeze.get("control_sets")
    if isinstance(control_sets, dict) and lane in control_sets:
        return sorted(int(block) for block in control_sets[lane])

    return sorted(int(block) for block in freeze.get("frozen_candidate_blocks", []))


def main() -> None:
    global _TIMING_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--c4-arrow", type=Path, required=True)
    parser.add_argument("--data-role-manifest", type=Path,
                        help="Document-disjoint construction/screen/final token manifest.")
    parser.add_argument("--device-map", default=None,
                        help="Transformers device map forwarded to quality evaluators.")
    parser.add_argument("--max-memory-per-gpu", default=None,
                        help="Per-GPU Transformers placement limit forwarded to quality evaluators.")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="lm-eval batch size for the six-task evaluation.")
    parser.add_argument("--anchor-representation", choices=("packed", "dense_qdq"), default="packed")
    parser.add_argument("--candidate-symmetric", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--composition-mode", choices=("sequential", "independent"), default="sequential")
    parser.add_argument("--final-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--model-key",
        default=None,
        help="lm_eval model key; defaults to the historical Qwen3-14B label.",
    )
    parser.add_argument(
        "--bitwidth-method",
        default=None,
        help="effective-bitwidth method label; defaults to the historical Qwen3-14B label.",
    )
    args = parser.parse_args()
    _TIMING_PATH = args.run_dir / "stage_timings.json"

    if args.run_dir.exists():
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    exact_path = args.source_run_dir / "exact" / args.lane / "probe.json"
    candidate_path = args.source_run_dir / "exact" / args.lane / "combined"
    freeze_path = args.source_run_dir / "frozen" / "freeze_manifest.json"
    source_summary_path = args.source_run_dir / "exact" / args.lane / "result_summary.json"
    for path in (exact_path, freeze_path, source_summary_path):
        if not path.is_file():
            raise SystemExit(f"missing source artifact: {path}")
    exact = _load(exact_path)
    source_summary = _load(source_summary_path)
    freeze = _load(freeze_path)
    frozen_role_path = freeze.get("data_role_manifest")
    role_path = args.data_role_manifest or (Path(frozen_role_path) if frozen_role_path else None)
    if role_path is not None:
        from research_propagation.data_role_manifest import load_manifest
        load_manifest(role_path)
        if frozen_role_path and Path(frozen_role_path).resolve() != role_path.resolve():
            raise SystemExit("quality data role manifest differs from construction manifest")
        expected_hash = freeze.get("data_role_manifest_sha256")
        if expected_hash and _sha256(role_path) != expected_hash:
            raise SystemExit("frozen data role manifest content changed")
    selected = sorted(int(block) for block in source_summary["exact_selected_blocks"])
    materialized = sorted(int(block) for block in source_summary["materialized_blocks"])
    # A strict-positive exact probe may legitimately reject every block.  In
    # that case there is no candidate directory to evaluate; retain the
    # negative result as an auditable quality-stage stop instead of treating
    # the absence of a checkpoint as a runner error.
    if not selected:
        result = {
            "method": "RAUBA-budget-control-quality",
            "pipeline_method": "RAUBA-budget-control-quality",
            "selector_method": source_summary.get("selector_method", source_summary.get("method")),
            "lane": args.lane,
            "status": "no_positive_candidate",
            "accepted_blocks": [],
            "cirs_formal_accepted_blocks": [],
            "source_run_dir": str(args.source_run_dir.resolve()),
            "source_exact_probe": str(exact_path.resolve()),
            "source_freeze_manifest": str(freeze_path.resolve()),
            "exact_selected_blocks": [],
            "materialized_blocks": materialized,
            "quality_metrics_run": False,
            "historical_quality_reuse": False,
            "quality_metrics_used_for_selection": False,
            "recorded_at_unix": time.time(),
        }
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "result_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return
    if not candidate_path.is_dir():
        raise SystemExit(f"missing candidate directory: {candidate_path}")

    frozen = _resolve_lane_frozen_blocks(freeze, args.lane)
    if not frozen:
        raise SystemExit("source freeze manifest does not contain frozen candidate blocks")
    if selected != materialized or not set(selected).issubset(frozen):
        raise SystemExit("source selected/materialized/frozen audit mismatch")
    probed_blocks = [int(block) for block in exact["configuration"]["probed_blocks"]]
    adaptive_meta = exact.get("configuration", {}).get("adaptive_acquisition", {})
    if adaptive_meta.get("enabled"):
        # AC-CPC freezes an ordered queue but may stop at a prefix; preserve the
        # observed order while checking that no un-frozen block entered quality.
        observed = [int(block) for block in adaptive_meta.get("observed_blocks", probed_blocks)]
        if probed_blocks != observed or not set(probed_blocks).issubset(set(frozen)):
            raise SystemExit("source adaptive probe does not match frozen queue prefix")
    elif probed_blocks != frozen:
        # FS-CBA may cache a superset of validation-observed blocks in one
        # probe.  The certificate's budget-matched lane set is the logical
        # candidate set passed to CIRS; extra cached blocks are not silently
        # admitted to quality evaluation.
        is_fs_cba_cache = (
            str(source_summary.get("method", "")).startswith("RAUBA-FS-CBA-")
            and set(frozen).issubset(set(probed_blocks))
        )
        if not is_fs_cba_cache:
            raise SystemExit("source exact probe does not match frozen control set")

    quality_dir = args.run_dir / "quality"
    pilot_dir = quality_dir / "pilot"
    cirs_dir = quality_dir / "cirs_selection"
    final_dir = quality_dir / "final"
    (pilot_dir / args.lane).mkdir(parents=True)
    link_path = pilot_dir / args.lane / "combined"
    os.symlink(os.path.relpath(candidate_path.resolve(), link_path.parent), link_path)
    pilot_manifest = {
        "source": str(args.source.resolve()),
        "anchor": str(args.anchor.resolve()),
        "lanes": {args.lane: selected},
        "candidate_source": str(candidate_path.resolve()),
        "source_exact_probe": str(exact_path.resolve()),
        "source_exact_probe_sha256": _sha256(exact_path),
        "source_freeze_manifest": str(freeze_path.resolve()),
        "source_freeze_manifest_sha256": _sha256(freeze_path),
        "candidate_exists_at_source_freeze": False,
        "selection_frozen_before_quality": True,
        "quality_metrics_used_for_selection": False,
        "heldout_or_test_read_during_selection": False,
        "historical_quality_reuse": False,
        "frozen_candidate_blocks": frozen,
        "exact_selected_blocks": selected,
        "lane": args.lane,
        "created_at_unix": time.time(),
    }
    (pilot_dir / "manifest.json").write_text(
        json.dumps(pilot_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    _run(
        [
            sys.executable,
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
            "0.05",
            *( ["--device-map", args.device_map] if args.device_map else [] ),
            *( ["--max-memory-per-gpu", args.max_memory_per_gpu] if args.max_memory_per_gpu else [] ),
            *(["--data-role-manifest", str(role_path)] if role_path else []),
            "--composition-mode", args.composition_mode,
            *( [] if args.final_gate else ["--no-final-gate"] ),
        ]
    )
    selection_path = cirs_dir / f"{args.lane}_selection.json"
    selection = _load(selection_path)
    accepted = sorted(int(block) for block in selection.get("accepted_blocks", []))
    if not accepted:
        result = {
            "method": "RAUBA-budget-control-quality",
            "pipeline_method": "RAUBA-budget-control-quality",
            "selector_method": source_summary.get("selector_method", source_summary.get("method")),
            "lane": args.lane,
            "status": "stopped_after_cirs_rejection",
            "accepted_blocks": [],
            "cirs_formal_accepted_blocks": [],
            "source_run_dir": str(args.source_run_dir.resolve()),
            "source_exact_probe": str(exact_path.resolve()),
            "source_freeze_manifest": str(freeze_path.resolve()),
            "frozen_candidate_blocks": frozen,
            "exact_selected_blocks": selected,
            "quality_metrics_run": False,
            "historical_quality_reuse": False,
            "quality_metrics_used_for_selection": False,
            "recorded_at_unix": time.time(),
        }
        (args.run_dir / "result_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return

    final_dir.mkdir(parents=True)
    final_model = final_dir / "model"
    _run(
        [
            sys.executable,
            "-m",
            ("research_propagation.spcr_dense_anchor" if args.anchor_representation == "dense_qdq"
             else "research_propagation.compose_gptq_blocks"),
            "--anchor",
            str(args.anchor),
            "--candidate",
            str(candidate_path),
            "--selection",
            str(selection_path),
            "--output-dir",
            str(final_model),
            "--manifest",
            str(final_dir / "composition_manifest.json"),
        ]
    )
    composition = _load(final_dir / "composition_manifest.json")
    if Path(composition.get("anchor", "")).resolve() != args.anchor.resolve():
        raise SystemExit("composition manifest anchor differs from the registered quality anchor")
    if sorted(int(block) for block in composition.get("accepted_blocks", [])) != accepted:
        raise SystemExit("composition manifest accepted blocks differ from the CIRS selection")
    replaced_tensors = int(composition.get("replaced_tensors", 0))
    replaced_payload_bytes = int(composition.get("replaced_payload_bytes", 0))
    if replaced_tensors <= 0 or replaced_payload_bytes <= 0:
        raise SystemExit("composition did not replace any checkpoint tensor; refusing quality evaluation")

    index_path = final_model / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit("composed checkpoint has no safetensors index; refusing quality evaluation")
    weight_map = _load(index_path).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise SystemExit("composed checkpoint has an invalid safetensors index")
    accepted_key_count = sum(
        1 for key in weight_map
        if any(f"layers.{block}." in key for block in accepted)
    )
    if accepted_key_count < replaced_tensors:
        raise SystemExit("composed index does not expose all accepted-block tensors")
    if args.anchor_representation == "dense_qdq":
        patch_shard = composition.get("patch_shard")
        indexed_patch_count = sum(1 for shard in weight_map.values() if shard == patch_shard)
        if not patch_shard or indexed_patch_count != replaced_tensors:
            raise SystemExit("dense QDQ patch is not fully registered in the HF safetensors index")

    _run(
        [
            sys.executable,
            "-u",
            "code/research_propagation/evaluate_ppl.py",
            "--model",
            str(final_model),
            "--output",
            str(final_dir / "wikitext2_ppl_full.json"),
            "--dataset",
            "wikitext2",
            "--split",
            "test",
            "--seqlen",
            "2048",
            "--device",
            "cuda:0",
            *( ["--device-map", args.device_map] if args.device_map else [] ),
            *( ["--max-memory-per-gpu", args.max_memory_per_gpu] if args.max_memory_per_gpu else [] ),
            "--dtype",
            "bfloat16",
        ]
    )
    _run(
        [
            sys.executable,
            "-u",
            "code/research_propagation/evaluate_ppl.py",
            "--model",
            str(final_model),
            "--output",
            str(final_dir / "c4_ppl_128x2048.json"),
            "--dataset",
            "c4",
            "--c4-arrow",
            str(args.c4_arrow),
            "--split",
            "validation",
            "--max-samples",
            "128",
            "--seqlen",
            "2048",
            "--device",
            "cuda:0",
            *( ["--device-map", args.device_map] if args.device_map else [] ),
            *( ["--max-memory-per-gpu", args.max_memory_per_gpu] if args.max_memory_per_gpu else [] ),
            "--dtype",
            "bfloat16",
        ]
    )
    model_key = args.model_key or f"rauba_{args.lane}_qwen3_14b"
    _run(
        [
            sys.executable,
            "-u",
            "code/research_propagation/evaluate_six_tasks.py",
            "--model",
            str(final_model),
            "--model-key",
            model_key,
            "--output",
            str(final_dir / "six_tasks_full.json"),
            "--samples-dir",
            str(final_dir / "samples"),
            "--device",
            "cuda:0",
            *( ["--device-map", args.device_map] if args.device_map else [] ),
            *( ["--max-memory-per-gpu", args.max_memory_per_gpu] if args.max_memory_per_gpu else [] ),
            "--batch-size",
            str(args.batch_size),
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
        ]
    )
    _run(
        [
            sys.executable,
            "code/public_baselines/audit_effective_bitwidth.py",
            "--reference-model",
            str(args.source),
            *(["--packed-model", str(final_model)] if args.anchor_representation == "packed" else []),
            "--method",
            args.bitwidth_method or f"RAUBA-{args.lane}-Qwen3-14B-W3",
            "--bits",
            str(args.bits),
            "--group-size",
            str(args.group_size),
            "--scale-bits",
            "16",
            "--zero-bits",
            (str(args.bits) if args.anchor_representation == "packed" or not args.candidate_symmetric else "0"),
            "--residual-bits",
            "16",
            "--output",
            str(final_dir / "effective_bitwidth.json"),
        ]
    )

    wiki = _load(final_dir / "wikitext2_ppl_full.json")
    c4 = _load(final_dir / "c4_ppl_128x2048.json")
    six = _load(final_dir / "six_tasks_full.json")
    bits = _load(final_dir / "effective_bitwidth.json")
    # Never summarize a partial lm_eval run as the required six-task score.
    # Some interrupted runs still emit a macro_average_accuracy field, so the
    # completion marker and task count are both mandatory.
    if six.get("complete") is not True or int(six.get("completed_tasks", 0)) != 6:
        raise SystemExit(
            "six-task quality artifact is incomplete: "
            f"complete={six.get('complete')!r}, completed_tasks={six.get('completed_tasks')!r}"
        )
    if six.get("lm_eval_version") != "0.4.4":
        raise SystemExit(
            "six-task quality artifact uses the wrong lm-eval protocol: "
            f"lm_eval_version={six.get('lm_eval_version')!r}, required='0.4.4'"
        )
    result = {
        "method": "RAUBA-budget-control-quality",
        "pipeline_method": "RAUBA-budget-control-quality",
        "selector_method": source_summary.get("selector_method", source_summary.get("method")),
        "lane": args.lane,
        "status": "complete",
        "accepted_blocks": accepted,
        "cirs_formal_accepted_blocks": accepted,
        "source_run_dir": str(args.source_run_dir.resolve()),
        "source_exact_probe": str(exact_path.resolve()),
        "source_freeze_manifest": str(freeze_path.resolve()),
        "frozen_candidate_blocks": frozen,
        "exact_selected_blocks": selected,
        "quality_metrics_run": True,
        "historical_quality_reuse": False,
        "quality_metrics_used_for_selection": False,
        "wikitext2_ppl": wiki["perplexity"],
        "c4_ppl_128x2048": c4["perplexity"],
        "six_task_macro": six["macro_average_accuracy"],
        "lm_eval_version": six["lm_eval_version"],
        "effective_average_bits": (bits["packed_checkpoint"] or bits["algorithmic"])["effective_average_bits"],
        "effective_bitwidth_basis": ("measured_packed_payload" if args.anchor_representation == "packed"
                                    else "algorithmic_protocol_estimate_not_dense_file_bits"),
        "anchor_representation": args.anchor_representation,
        "composition_audit": {
            "replaced_tensors": replaced_tensors,
            "replaced_payload_bytes": replaced_payload_bytes,
            "accepted_block_index_entries": accepted_key_count,
            "indexed_patch_tensors": indexed_patch_count if args.anchor_representation == "dense_qdq" else None,
            "patch_shard": composition.get("patch_shard"),
        },
        "composition_mode": args.composition_mode,
        "final_gate_applied": args.final_gate,
        "final_dir": str(final_dir.resolve()),
        "recorded_at_unix": time.time(),
    }
    (args.run_dir / "result_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
