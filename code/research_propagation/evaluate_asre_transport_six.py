"""Run six-task lm_eval for a frozen ASRE confirmation transport selection.

This is a replay-only evaluator.  It verifies the clean confirmation audit and
artifact hashes, applies the frozen chosen ASRE transports in memory, delegates
the actual six-task run to :mod:`research_propagation.evaluate_six_tasks`, and
restores qweights in ``finally``.  It never exports a patched checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import torch

from research_propagation import evaluate_six_tasks
from research_propagation import select_anchor_safe_reached_confirmation_aqct as confirmation
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.select_risk_calibrated_code_transport import load_v1_candidates


PROTOCOL = "asre_transport_six_evaluation"
PROTOCOL_REPORT = "report/asre_full_evaluation_protocol_20260915-102030.md"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_BATCH_SIZE = 8


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def json_sha256(value: Any) -> str:
    return bcrse.json_sha256(value)


def source_hashes() -> dict[str, str]:
    return {
        "protocol_report_sha256": bcrse.sha256_file(Path(PROTOCOL_REPORT)),
        "evaluator_source_sha256": bcrse.sha256_file(Path(__file__)),
        "confirmation_selector_source_sha256": bcrse.sha256_file(Path(confirmation.__file__)),
        "bc_rse_orchestrator_source_sha256": bcrse.sha256_file(Path(bcrse.__file__)),
        "evaluate_six_tasks_source_sha256": bcrse.sha256_file(Path(evaluate_six_tasks.__file__)),
    }


def failure_path(output: Path) -> Path:
    if output.suffix:
        return output.with_name(output.stem + ".failure.json")
    if output.exists():
        return output.with_name(output.name + ".failure.json")
    return output / "failure.json"


def write_failure(output: Path, phase: str, exc: BaseException, *, restore_receipt: Mapping[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {
        "protocol": PROTOCOL,
        "phase": phase,
        "created_at": utc_now(),
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "output_target": str(output),
        "restore_receipt": dict(restore_receipt or {}),
        **source_hashes(),
    }
    write_json(failure_path(output), payload)


def macro_average(six_payload: Mapping[str, Any]) -> float | None:
    if six_payload.get("macro_average_accuracy") is not None:
        return float(six_payload["macro_average_accuracy"])
    metrics = six_payload.get("task_metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        return None
    scores = [float(row["primary_score"]) for row in metrics.values()]
    return sum(scores) / len(scores)


def make_six_args(args: argparse.Namespace, *, anchor: str, rule: str, frozen_sha: str, output: Path, device: torch.device | str) -> argparse.Namespace:
    return argparse.Namespace(
        model=anchor,
        model_key=f"asre_{rule}_{frozen_sha[:12]}",
        output=str(output / "six_tasks_full.json"),
        device=str(device),
        dtype=args.dtype,
        batch_size=args.batch_size,
        loader=args.loader,
        gptq_backend=args.gptq_backend,
        trust_remote_code=bool(args.trust_remote_code),
        samples_dir=output / "samples",
    )


def chosen_asre_label(frozen: Mapping[str, Any]) -> str:
    label = frozen.get("chosen", {}).get("asre", {}).get("label")
    if not isinstance(label, str) or not label:
        raise ValueError("frozen selection lacks chosen ASRE label")
    if label not in frozen.get("selections", {}):
        raise ValueError("chosen ASRE label missing from frozen selections")
    return label


def validate_rule(frozen: Mapping[str, Any], requested: str | None) -> str:
    chosen = chosen_asre_label(frozen)
    rule = chosen if requested in (None, "", "chosen", "chosen_asre") else str(requested)
    if rule != chosen:
        raise ValueError("rule must equal frozen chosen ASRE; control rules are not selectable in this evaluator")
    if rule not in frozen.get("selections", {}):
        raise ValueError(f"unknown frozen selection rule {rule!r}")
    return rule


def expected_audit_replay_labels(frozen: Mapping[str, Any]) -> list[str]:
    chosen = frozen.get("chosen", {})
    return [
        "anchor",
        "base_k0",
        str(chosen["asre"]["label"]),
        str(chosen["fresh_bc"]["label"]),
        str(chosen["fresh_stale"]["label"]),
        str(chosen["fresh_shre"]["label"]),
        "legacy_bc_rse_frozen",
        "legacy_rse_frozen",
        "singleton",
    ]


def validate_clean_audit(audit_path: Path, *, frozen: Mapping[str, Any], frozen_sha: str, pair_gate: Path) -> dict[str, Any]:
    audit = read_json(audit_path)
    if audit.get("protocol") != confirmation.PROTOCOL:
        raise ValueError("confirmation audit protocol mismatch")
    if audit.get("audit_accessed") is not True:
        raise ValueError("confirmation audit must have accessed audit")
    if audit.get("audit_reselection_performed") is not False:
        raise ValueError("confirmation audit must not have reselected")
    if audit.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("confirmation audit frozen hash mismatch")
    if audit.get("pair_gate_sha256") != bcrse.sha256_file(pair_gate):
        raise ValueError("confirmation audit pair gate hash mismatch")
    gate = audit.get("primary_gate")
    if not isinstance(gate, Mapping) or gate.get("primary_passed") is not True:
        raise ValueError("confirmation audit primary gate did not PASS")
    checks = gate.get("checks")
    if not isinstance(checks, Mapping) or checks.get("structure_hash_restore_output_checks") is not True:
        raise ValueError("confirmation audit primary structure check did not PASS")
    expected_labels = expected_audit_replay_labels(frozen)
    if audit.get("audit_replayed_labels") != expected_labels:
        raise ValueError("confirmation audit replay labels mismatch")
    if audit.get("structure_ok") is not True:
        raise ValueError("confirmation audit structure_ok is not true")
    receipts = audit.get("structure_receipts")
    if not isinstance(receipts, Mapping):
        raise ValueError("confirmation audit missing structure receipts")
    expected_receipts = [label for label in expected_labels if label not in {"anchor", "singleton"}]
    missing_receipts = [label for label in expected_receipts if label not in receipts]
    if missing_receipts:
        raise ValueError(f"confirmation audit structure receipts incomplete: {missing_receipts[:3]}")
    for key, value in confirmation.source_hashes().items():
        if audit.get(key) != value:
            raise ValueError(f"confirmation audit {key} mismatch")
    return audit


def validate_pair_gate(path: Path, *, frozen_sha: str, frozen_path: Path, input_manifest: Path) -> dict[str, Any]:
    gate = confirmation.preparer.validate_crossmodel_peer_gate(path, manifest_path=input_manifest)
    if gate.get("protocol") != confirmation.preparer.PEER_GATE_PROTOCOL or gate.get("passed") is not True:
        raise ValueError("pair gate protocol/PASS mismatch")
    if gate.get("selector_source_sha256") != bcrse.sha256_file(Path(confirmation.__file__)):
        raise ValueError("pair gate selector source hash mismatch")
    if gate.get("preparer_source_sha256") != bcrse.sha256_file(Path(confirmation.preparer.__file__)):
        raise ValueError("pair gate preparer source hash mismatch")
    if gate.get("protocol_report_sha256") != bcrse.sha256_file(Path(confirmation.PROTOCOL_REPORT)):
        raise ValueError("pair gate protocol report hash mismatch")
    models = gate.get("models")
    if not isinstance(models, Mapping):
        raise ValueError("pair gate missing models")
    matches = 0
    for entry in models.values():
        if Path(str(entry.get("frozen_selection", ""))).resolve() == frozen_path.resolve():
            matches += 1
            if entry.get("frozen_selection_sha256") != frozen_sha:
                raise ValueError("pair gate current frozen hash mismatch")
            if Path(str(entry.get("input_manifest", ""))).resolve() != input_manifest.resolve():
                raise ValueError("pair gate current input manifest path mismatch")
            if entry.get("input_manifest_sha256") != bcrse.sha256_file(input_manifest):
                raise ValueError("pair gate current input manifest hash mismatch")
            if entry.get("local_gate_passed") is not True:
                raise ValueError("pair gate current local gate mismatch")
    if matches != 1:
        raise ValueError("pair gate must bind current frozen selection exactly once")
    return gate


def validate_sealed_audit_receipt(
    *,
    input_manifest: Path,
    audit: Mapping[str, Any],
    pair_gate: Path,
    anchor: str,
) -> dict[str, Any]:
    manifest = confirmation.preparer.validate_freeze_manifest(input_manifest, anchor=anchor, verify_non_audit_files=False)
    sealed = manifest["sealed_audit"]
    audit_inputs = Path(str(sealed["path"]))
    audit_receipt = Path(str(sealed["receipt_path"]))
    checked = confirmation.validate_audit_manifest_and_receipt(
        input_manifest,
        anchor=anchor,
        audit_inputs=audit_inputs,
        audit_receipt=audit_receipt,
        peer_gate=pair_gate,
    )
    recorded = audit.get("audit_input_receipt")
    if isinstance(recorded, Mapping):
        if recorded.get("audit_inputs_sha256") != checked["audit_inputs_sha256"]:
            raise ValueError("confirmation audit recorded audit input file hash mismatch")
        if recorded.get("audit_input_ids_tensor_sha256") != checked["audit_input_ids_tensor_sha256"]:
            raise ValueError("confirmation audit recorded audit tensor hash mismatch")
        receipt = recorded.get("receipt", {})
        if isinstance(receipt, Mapping):
            for key in ("manifest_sha256", "peer_gate_sha256", "file_sha256", "input_ids_tensor_sha256"):
                if key in receipt and receipt[key] != checked["receipt"].get(key):
                    raise ValueError(f"confirmation audit recorded receipt {key} mismatch")
    return {
        "audit_inputs": str(audit_inputs),
        "audit_receipt": str(audit_receipt),
        "audit_inputs_sha256": checked["audit_inputs_sha256"],
        "audit_input_ids_tensor_sha256": checked["audit_input_ids_tensor_sha256"],
        "audit_receipt_sha256": bcrse.sha256_file(audit_receipt),
        "sealed_audit_spec_sha256": confirmation.preparer.json_sha256(manifest["sealed_audit"]),
    }


def load_legacy_candidates(path: Path) -> list[PackedTransport]:
    if path.is_dir():
        return bcrse.load_prior_rse_candidates(path)
    payload = read_json(path)
    rows = payload.get("fresh_candidates", payload.get("candidates"))
    if not isinstance(rows, list):
        raise ValueError("legacy RSE candidate artifact missing candidates")
    return [PackedTransport.from_dict(row) for row in rows]


def legacy_candidate_file(path: Path) -> Path:
    return path / "candidates.json" if path.is_dir() else path


def validate_legacy_candidate_binding(frozen: Mapping[str, Any], supplied: Path) -> Path:
    candidate_file = legacy_candidate_file(supplied)
    if not candidate_file.is_file():
        raise FileNotFoundError("legacy RSE candidates.json is required")
    frozen_candidate_path = frozen.get("legacy_rse_candidates")
    frozen_candidate_sha = frozen.get("legacy_rse_candidates_sha256")
    if not isinstance(frozen_candidate_path, str) or not isinstance(frozen_candidate_sha, str):
        raise ValueError("frozen selection lacks legacy RSE candidate binding")
    if candidate_file.resolve() != Path(frozen_candidate_path).resolve():
        raise ValueError("legacy RSE candidate path mismatch")
    frozen_selection = frozen.get("legacy_rse_selection")
    if isinstance(frozen_selection, str):
        supplied_selection = supplied if supplied.is_dir() else supplied.parent
        if supplied_selection.resolve() != Path(frozen_selection).resolve():
            raise ValueError("legacy RSE selection path mismatch")
    if bcrse.sha256_file(candidate_file) != frozen_candidate_sha:
        raise ValueError("legacy RSE candidate hash mismatch")
    return candidate_file


def load_candidate_union(base_candidates_path: Path, legacy_candidates_path: Path) -> tuple[dict[str, PackedTransport], dict[str, Any]]:
    base_candidates = load_v1_candidates(base_candidates_path)
    legacy_candidates = load_legacy_candidates(legacy_candidates_path)
    merged = bcrse.merge_candidate_banks(base_candidates, legacy_candidates)
    return merged, {
        "base_candidates_sha256": bcrse.sha256_file(base_candidates_path),
        "legacy_rse_candidates": str(legacy_candidates_path),
        "legacy_rse_candidates_sha256": bcrse.sha256_file(legacy_candidates_path) if legacy_candidates_path.is_file() else bcrse.sha256_file(legacy_candidates_path / "candidates.json"),
        "candidate_count": len(merged),
        "base_candidate_count": len(base_candidates),
        "legacy_candidate_count": len(legacy_candidates),
    }


def path_matches(left: Any, right: Path) -> bool:
    try:
        return Path(str(left)).resolve() == right.resolve()
    except OSError:
        return False


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    frozen, frozen_sha, receipt = confirmation.load_confirmation_frozen(args.selection_dir)
    frozen_path = args.selection_dir / "frozen_selection.json"
    input_manifest = Path(str(frozen.get("input_manifest", "")))
    if not path_matches(frozen.get("source_manifest"), args.source_manifest):
        raise ValueError("source manifest path mismatch")
    if bcrse.sha256_file(args.source_manifest) != frozen.get("source_manifest_sha256"):
        raise ValueError("source manifest hash mismatch")
    if not path_matches(frozen.get("base_candidates"), args.base_candidates):
        raise ValueError("base candidate path mismatch")
    if bcrse.sha256_file(args.base_candidates) != frozen.get("base_candidates_sha256"):
        raise ValueError("base candidate hash mismatch")
    if not input_manifest.is_file() or not path_matches(frozen.get("input_manifest"), input_manifest) or bcrse.sha256_file(input_manifest) != frozen.get("input_manifest_sha256"):
        raise ValueError("frozen input manifest hash mismatch")
    pair_gate = validate_pair_gate(args.pair_gate, frozen_sha=frozen_sha, frozen_path=frozen_path, input_manifest=input_manifest)
    legacy_candidate_path = validate_legacy_candidate_binding(frozen, args.legacy_rse_candidates)
    audit = validate_clean_audit(args.audit, frozen=frozen, frozen_sha=frozen_sha, pair_gate=args.pair_gate)
    audit_receipt = validate_sealed_audit_receipt(
        input_manifest=input_manifest,
        audit=audit,
        pair_gate=args.pair_gate,
        anchor=str(frozen["anchor"]),
    )
    rule = validate_rule(frozen, args.rule)
    candidates_by_id, candidate_receipt = load_candidate_union(args.base_candidates, legacy_candidate_path)
    ids = bcrse.transport_ids_from_selection(frozen["selections"][rule])
    if len(ids) != bcrse.DEFAULT_BUDGET_TRANSPORTS or len(set(ids)) != bcrse.DEFAULT_BUDGET_TRANSPORTS:
        raise ValueError("ASRE six-task rule must contain 128 unique transports")
    missing = [candidate_id for candidate_id in ids if candidate_id not in candidates_by_id]
    if missing:
        raise ValueError(f"candidate bank missing selected transports: {missing[:3]}")
    return {
        "frozen": frozen,
        "frozen_sha256": frozen_sha,
        "freeze_receipt": receipt,
        "audit": audit,
        "pair_gate": pair_gate,
        "audit_receipt": audit_receipt,
        "rule": rule,
        "transport_ids": ids,
        "candidates_by_id": candidates_by_id,
        "candidate_receipt": candidate_receipt,
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": bcrse.sha256_file(input_manifest),
    }


def binding_payload(args: argparse.Namespace, checked: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "selection_dir": str(args.selection_dir),
        "audit": str(args.audit),
        "pair_gate": str(args.pair_gate),
        "source_manifest": str(args.source_manifest),
        "base_candidates": str(args.base_candidates),
        "legacy_rse_candidates": str(args.legacy_rse_candidates),
        "rule": checked["rule"],
        "loader": args.loader,
        "gptq_backend": args.gptq_backend,
        "dtype": args.dtype,
        "batch_size": int(args.batch_size),
        "trust_remote_code": bool(args.trust_remote_code),
        "frozen_selection_sha256": checked["frozen_sha256"],
        "freeze_receipt_sha256": bcrse.sha256_file(args.selection_dir / "freeze_receipt.json"),
        "audit_sha256": bcrse.sha256_file(args.audit),
        "pair_gate_sha256": bcrse.sha256_file(args.pair_gate),
        "source_manifest_sha256": bcrse.sha256_file(args.source_manifest),
        "base_candidates_sha256": checked["candidate_receipt"]["base_candidates_sha256"],
        "legacy_rse_candidates_sha256": checked["candidate_receipt"]["legacy_rse_candidates_sha256"],
        "input_manifest": checked["input_manifest"],
        "input_manifest_sha256": checked["input_manifest_sha256"],
        **checked["audit_receipt"],
        **source_hashes(),
    }


def bind_or_resume(output: Path, binding: Mapping[str, Any]) -> dict[str, Any]:
    binding_path = output / "protocol_binding.json"
    final_path = output / "six_evaluation.json"
    if final_path.exists():
        raise FileExistsError(final_path)
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(output)
        if not binding_path.is_file():
            raise ValueError("existing output directory lacks immutable protocol_binding.json")
        existing = read_json(binding_path)
        if existing.get("binding_sha256") != json_sha256(existing.get("binding", {})):
            raise ValueError("existing protocol binding self-hash mismatch")
        if existing.get("binding") != dict(binding):
            raise ValueError("existing incomplete output binding differs from requested inputs")
        return existing
    output.mkdir(parents=True, exist_ok=False)
    payload = {
        "created_at": utc_now(),
        "binding": dict(binding),
        "binding_sha256": json_sha256(binding),
        "complete": False,
    }
    tmp_path = output / ".protocol_binding.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, binding_path)
    return payload


def mark_binding_complete(output: Path) -> None:
    binding_path = output / "protocol_binding.json"
    payload = read_json(binding_path)
    payload["complete"] = True
    payload["completed_at"] = utc_now()
    tmp_path = output / ".protocol_binding.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, binding_path)


def run_evaluation(
    args: argparse.Namespace,
    *,
    load_model_fn: Callable[[argparse.Namespace], tuple[Any, torch.nn.Module, Any]] = evaluate_six_tasks._load_model,
    six_main_fn: Callable[..., None] = evaluate_six_tasks.main,
) -> dict[str, Any]:
    started = time.perf_counter()
    restore_receipt: dict[str, Any] | None = None
    try:
        checked = preflight(args)
        binding = binding_payload(args, checked)
        bind_or_resume(args.output, binding)
        device = bcrse.require_single_cuda(args.max_cuda_memory_gib)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        frozen = checked["frozen"]
        rule = checked["rule"]
        six_args = make_six_args(args, anchor=str(frozen["anchor"]), rule=rule, frozen_sha=checked["frozen_sha256"], output=args.output, device=device)
        model_started = time.perf_counter()
        tokenizer, model, wrapper = load_model_fn(six_args)
        model_load_seconds = time.perf_counter() - model_started
        if hasattr(model, "eval"):
            model.eval()
        modules = bcrse.runtime_modules(model)
        structure_started = time.perf_counter()
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections=frozen["selections"],
            labels=[rule],
            candidates_by_id=checked["candidates_by_id"],
        )
        if not structure_ok:
            raise RuntimeError(f"ASRE six-task structure validation failed: {structure_receipts}")
        structure_seconds = time.perf_counter() - structure_started
        transports = [checked["candidates_by_id"][candidate_id] for candidate_id in checked["transport_ids"]]
        module_infeatures = {name: int(module.infeatures) for name, module in modules.items() if hasattr(module, "infeatures")}
        originals: dict[str, torch.Tensor] = {}
        apply_receipts: list[dict[str, Any]] = []
        six_started = time.perf_counter()
        try:
            originals, apply_receipts = bcrse.apply_transport_selection(modules, transports, module_infeatures=module_infeatures)
            six_main_fn(six_args, model_bundle=(tokenizer, model, wrapper))
        finally:
            restore_receipt = bcrse.restore_transport_selection(modules, originals)
            write_json(
                args.output / "restoration.json",
                {"rule": rule, "restore_receipt": restore_receipt, "recorded_at": utc_now()},
            )
        six_seconds = time.perf_counter() - six_started
        six_payload = read_json(Path(six_args.output))
        result = {
            "protocol": PROTOCOL,
            "protocol_report": PROTOCOL_REPORT,
            "created_at": utc_now(),
            "selection_dir": str(args.selection_dir),
            "audit": str(args.audit),
            "pair_gate": str(args.pair_gate),
            "source_manifest": str(args.source_manifest),
            "base_candidates": str(args.base_candidates),
            "legacy_rse_candidates": str(args.legacy_rse_candidates),
            "rule": rule,
            "chosen_asre_label": chosen_asre_label(frozen),
            "selection_inside_evaluation": False,
            "clean_audit_primary_passed": True,
            "frozen_selection_sha256": checked["frozen_sha256"],
            "freeze_receipt_sha256": bcrse.sha256_file(args.selection_dir / "freeze_receipt.json"),
            "audit_sha256": bcrse.sha256_file(args.audit),
            "pair_gate_sha256": bcrse.sha256_file(args.pair_gate),
            "source_manifest_sha256": bcrse.sha256_file(args.source_manifest),
            **checked["candidate_receipt"],
            "audit_receipt": checked["audit_receipt"],
            "protocol_binding_sha256": json_sha256(binding),
            "input_manifest": checked["input_manifest"],
            "input_manifest_sha256": checked["input_manifest_sha256"],
            "transport_count": len(checked["transport_ids"]),
            "integer_code_edits": 2 * len(checked["transport_ids"]),
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "apply_receipts": apply_receipts,
            "restore_receipt": restore_receipt,
            "lm_eval_output": six_payload,
            "primary_metrics": six_payload.get("task_metrics", {}),
            "macro_average_accuracy": macro_average(six_payload),
            "tasks": list(evaluate_six_tasks.TASKS),
            "metrics_selection": evaluate_six_tasks.PRIMARY_METRICS,
            "timing_seconds": {
                "model_load": model_load_seconds,
                "structure": structure_seconds,
                "six_tasks": six_seconds,
                "total": time.perf_counter() - started,
            },
            "counts": {
                "candidate_materializations": 0,
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
            },
            **source_hashes(),
        }
        write_json(args.output / "six_evaluation.json", result)
        mark_binding_complete(args.output)
        return result
    except Exception as exc:
        write_failure(args.output, "six-evaluation", exc, restore_receipt=restore_receipt)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True, help="confirmation audit.json proving clean primary PASS")
    parser.add_argument("--pair-gate", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--legacy-rse-candidates", type=Path, required=True)
    parser.add_argument("--rule", help="defaults to frozen chosen ASRE; other rules are rejected")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=DEFAULT_DTYPE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_evaluation(args)
    print(json.dumps({"output": str(args.output / "six_evaluation.json"), "macro_average_accuracy": result["macro_average_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
