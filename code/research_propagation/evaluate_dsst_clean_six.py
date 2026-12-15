"""Replay-only six-task evaluator for clean DSST confirmations."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import torch

from research_propagation import evaluate_dsst_clean_ppl as ppl
from research_propagation import evaluate_six_tasks
from research_propagation import select_base_conditioned_rse_aqct as bcrse


PROTOCOL = "dsst_clean_six_replay"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_BATCH_SIZE = 8


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def source_hashes() -> dict[str, str]:
    return {
        **ppl.source_hashes(),
        "six_evaluator_source_sha256": bcrse.sha256_file(Path(__file__)),
        "evaluate_six_tasks_source_sha256": bcrse.sha256_file(Path(evaluate_six_tasks.__file__)),
    }


def safe_source_hashes() -> dict[str, Any]:
    try:
        return source_hashes()
    except Exception as exc:
        return {"source_hash_error": repr(exc)}


def failure_path(output: Path, phase: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return output / f"{phase}.failure.{stamp}.json"


def write_failure(output: Path, phase: str, exc: BaseException, *, started_at: float | None = None, restore: Mapping[str, Any] | None = None) -> None:
    write_json(
        failure_path(output, phase),
        {
            "protocol": PROTOCOL,
            "phase": phase,
            "created_at": utc_now(),
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "wall_time_seconds": None if started_at is None else time.perf_counter() - started_at,
            "restore_receipt": dict(restore or {}),
            "checkpoint_exports": 0,
            **safe_source_hashes(),
        },
    )


def macro_average(payload: Mapping[str, Any]) -> float:
    if payload.get("macro_average_accuracy") is not None:
        return float(payload["macro_average_accuracy"])
    metrics = payload.get("task_metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("six-task payload lacks task_metrics")
    return sum(float(row["primary_score"]) for row in metrics.values()) / len(metrics)


def make_six_args(args: argparse.Namespace, *, anchor: str, output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        model=anchor,
        model_key=f"dsst_clean_{ppl.sha256_file(args.selection_dir / 'dsst_clean_result.json')[:12]}",
        output=str(output / "six_tasks_full.json"),
        device="cuda:0",
        dtype=args.dtype,
        batch_size=args.batch_size,
        loader=args.loader,
        gptq_backend=args.gptq_backend,
        trust_remote_code=bool(args.trust_remote_code),
        samples_dir=output / "samples",
    )


def validate_fixed_runtime_args(args: argparse.Namespace) -> None:
    if args.dtype != DEFAULT_DTYPE:
        raise ValueError("DSST clean six replay requires dtype=bfloat16")
    if int(args.batch_size) != DEFAULT_BATCH_SIZE:
        raise ValueError("DSST clean six replay requires batch_size=8")


def evaluate_dsst_six(
    args: argparse.Namespace,
    *,
    load_model_fn: Callable[[argparse.Namespace], tuple[Any, torch.nn.Module, Any]] = evaluate_six_tasks._load_model,
    six_main_fn: Callable[..., None] = evaluate_six_tasks.main,
) -> dict[str, Any]:
    started = time.perf_counter()
    restore_receipt: dict[str, Any] = {}
    result_file = args.output / "six_evaluation.json"
    inner_output = args.output / "six_tasks_full.json"
    try:
        validate_fixed_runtime_args(args)
        if args.output.exists() and not args.output.is_dir():
            raise FileExistsError(args.output)
        if result_file.exists():
            raise FileExistsError(result_file)
        if inner_output.exists():
            raise FileExistsError(inner_output)
        checked = ppl.validate_clean_artifacts(
            selection_dir=args.selection_dir,
            audit=args.audit,
            audit_receipt=args.audit_receipt,
            peer_gate=args.peer_gate,
            source_manifest=args.source_manifest,
        )
        anchor_control_path = args.anchor_six_control or ppl.MODEL_ARTIFACTS[checked["model_key"]]["anchor_six_control"]
        if anchor_control_path.resolve() != ppl.MODEL_ARTIFACTS[checked["model_key"]]["anchor_six_control"].resolve():
            raise ValueError("anchor six control path mismatch")
        anchor_control_sha = ppl.sha256_file(anchor_control_path)
        if anchor_control_sha != ppl.MODEL_ARTIFACTS[checked["model_key"]]["anchor_six_control_sha256"]:
            raise ValueError("anchor six control SHA mismatch")
        anchor_control = read_json(anchor_control_path)
        if list(anchor_control.get("tasks", [])) != list(evaluate_six_tasks.TASKS):
            raise ValueError("anchor six control tasks mismatch")
        if anchor_control.get("dtype") not in (DEFAULT_DTYPE, None):
            raise ValueError("anchor six control dtype mismatch")
        if anchor_control.get("batch_size") not in (DEFAULT_BATCH_SIZE, None):
            raise ValueError("anchor six control batch size mismatch")
        control_path = args.asre_six_control or ppl.MODEL_ARTIFACTS[checked["model_key"]]["asre_six_control"]
        old_asre_control = ppl.validate_asre_control(
            control_path,
            expected_default=ppl.MODEL_ARTIFACTS[checked["model_key"]]["asre_six_control"],
            model_key=checked["model_key"],
            kind="six",
        )
        old_payload = old_asre_control["payload"]
        if list(old_payload.get("tasks", [])) != list(evaluate_six_tasks.TASKS):
            raise ValueError("old ASRE six control tasks mismatch")
        old_metrics = old_payload.get("metrics_selection", evaluate_six_tasks.PRIMARY_METRICS)
        if set(old_metrics) != set(evaluate_six_tasks.PRIMARY_METRICS):
            raise ValueError("old ASRE six primary metrics mismatch")
        args.output.mkdir(parents=True, exist_ok=True)
        device = ppl.require_physical_gpu2(args.max_cuda_memory_gib)
        if device.type == "cuda" and hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats(device)
        six_args = make_six_args(args, anchor=checked["result"]["anchor"], output=args.output)
        model_started = time.perf_counter()
        tokenizer, model, wrapper = load_model_fn(six_args)
        model_load_seconds = time.perf_counter() - model_started
        model.eval()
        modules = bcrse.runtime_modules(model)
        structure_started = time.perf_counter()
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections={"dsst_k16": {"transport_ids": checked["transport_ids"]}},
            labels=("dsst_k16",),
            candidates_by_id=checked["candidates_by_id"],
        )
        if not structure_ok:
            raise RuntimeError("clean DSST six structure replay failed")
        structure_seconds = time.perf_counter() - structure_started
        originals = {}
        apply_receipts: list[dict[str, Any]] = []
        six_started = time.perf_counter()
        try:
            originals, apply_receipts = bcrse.apply_transport_selection(
                modules,
                checked["transports"],
                module_infeatures=bcrse.module_infeatures(modules),
            )
            six_main_fn(six_args, model_bundle=(tokenizer, model, wrapper))
        finally:
            restore_receipt = bcrse.restore_transport_selection(modules, originals)
        if restore_receipt.get("verified_equal") is not True:
            raise RuntimeError("clean DSST six restore verification failed")
        six_seconds = time.perf_counter() - six_started
        six_payload = read_json(Path(six_args.output))
        macro = macro_average(six_payload)
        anchor_macro = macro_average(anchor_control)
        old_asre_macro = macro_average(old_asre_control["payload"])
        gate = {
            "primary_passed": macro >= anchor_macro - 0.005 and macro >= old_asre_macro - 0.005,
            "checks": {
                "macro_within_anchor_minus_0p5pp": macro >= anchor_macro - 0.005,
                "macro_within_old_asre_minus_0p5pp": macro >= old_asre_macro - 0.005,
                "all_tasks_complete": six_payload.get("complete") is True and six_payload.get("completed_tasks") == len(evaluate_six_tasks.TASKS),
                "tasks_match": list(six_payload.get("tasks", [])) == list(evaluate_six_tasks.TASKS),
                "audit_primary_passed": True,
                "restore_verified": True,
                "selection_inside_evaluation_false": True,
                "checkpoint_exports_zero": True,
                "dtype_bfloat16": args.dtype == DEFAULT_DTYPE,
                "batch_size_8": int(args.batch_size) == DEFAULT_BATCH_SIZE,
            },
            "macro_average_accuracy": macro,
            "anchor_control_macro_average_accuracy": anchor_macro,
            "old_asre_control_macro_average_accuracy": old_asre_macro,
        }
        result = {
            "protocol": PROTOCOL,
            "created_at": utc_now(),
            "selection_inside_evaluation": False,
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
            "evaluated_label": "dsst_k16",
            "dtype": args.dtype,
            "batch_size": int(args.batch_size),
            "selection_dir": str(args.selection_dir),
            "audit": str(args.audit),
            "peer_gate": str(args.peer_gate),
            "source_manifest": str(args.source_manifest),
            "model_key": checked["model_key"],
            "anchor": checked["result"]["anchor"],
            "result_sha256": checked["result_sha256"],
            "freeze_receipt_sha256": checked["freeze_receipt_sha256"],
            "audit_sha256": checked["audit_sha256"],
            "audit_receipt_sha256": checked["audit_receipt_sha256"],
            "peer_gate_sha256": checked["peer_gate_sha256"],
            "anchor_control_six": {"path": str(anchor_control_path), "sha256": anchor_control_sha},
            "asre_control_six": {"path": old_asre_control["path"], "sha256": old_asre_control["sha256"]},
            "historical_six_macro": ppl.MODEL_ARTIFACTS[checked["model_key"]]["historical_six_macro"],
            "transport_count": len(checked["transport_ids"]),
            "transport_ids": checked["transport_ids"],
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "apply_receipts": apply_receipts,
            "restore_receipt": restore_receipt,
            "lm_eval_output": six_payload,
            "primary_metrics": six_payload.get("task_metrics", {}),
            "macro_average_accuracy": macro,
            "tasks": list(evaluate_six_tasks.TASKS),
            "metrics_selection": evaluate_six_tasks.PRIMARY_METRICS,
            "gate": gate,
            "timing_seconds": {
                "model_load": model_load_seconds,
                "structure": structure_seconds,
                "six_tasks": six_seconds,
                "total": time.perf_counter() - started,
            },
            "counts": {
                "candidate_materializations": 0,
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            },
            **source_hashes(),
        }
        write_json(result_file, result)
        return result
    except Exception as exc:
        write_failure(args.output, "six", exc, started_at=started, restore=restore_receipt)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--peer-gate", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--anchor-six-control", type=Path)
    parser.add_argument("--asre-six-control", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=DEFAULT_DTYPE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    parser.set_defaults(func=evaluate_dsst_six)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
