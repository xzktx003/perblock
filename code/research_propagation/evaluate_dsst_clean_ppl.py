"""Replay-only full-PPL evaluator for clean DSST confirmations.

The runner verifies the frozen clean DSST artifact closure, applies the frozen
``dsst_k16`` transports in memory, evaluates WikiText/C4 full-PPL inputs, and
restores weights in ``finally``.  It performs no selection and exports no
checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from research_propagation import evaluate_code_atom_ppl
from research_propagation import prepare_dsst_clean_confirmation_segments as preparer
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation import select_dsst_clean_confirmation as selector
from research_propagation.select_activation_quotient_code_transport import PackedTransport


PROTOCOL = "dsst_clean_full_ppl_replay"
PROTOCOL_REPORT = "report/dsst_clean_full_evaluation_protocol_20260915-165648.md"
EXPECTED_PROTOCOL_REPORT_SHA256 = "badac17783cd0a9fa9a3780d8eb6e022e49e9e12ddbc10e55542423f2322511e"
EXPECTED_SELECTOR_SHA256 = "437f19fe92c078049bd985f2d50d1b50284b6d7d1767c6ce4265a7e97dd91699"
EXPECTED_PREPARER_SHA256 = "0af350dc999675581fa9f5da556c3fe26dad26b144aa4ddf9d808efd15355333"
EXPECTED_PEER_GATE_SHA256 = "467c082586abf35287afb9e3ea2efc56b364d1e52eb5a5b58a451dcb438f13b6"
EXPECTED_FULL_INPUTS = Path("code/research_propagation/results/code_atom_ppl_inputs_20260914-005200.safetensors")
EXPECTED_FULL_INPUTS_SHA256 = "97e7e71f7028ab177dd056537867b67d12ac142905ecc230f1133e9f1cf87ba4"
FULL_INPUT_SHAPES = {"wiki": [146, 2048], "c4": [128, 2048]}
DEFAULT_DTYPE = "bfloat16"
DEFAULT_BATCH_SIZE = 8
MODEL_ARTIFACTS = {
    "4b": {
        "result_sha256": "858cbe7fb4ad9b9f44c19ea7d15e7047dbb574ac6f78127e84efaca008b6d100",
        "freeze_receipt_sha256": "6936fa41ca06f2050179dba5470641f12bcf382628d85e90e99807d56015d692",
        "audit_sha256": "a428f794a7fc216e361acbb47e577dcc91c25261608d61ec22f9d0892509eda9",
        "audit_receipt_sha256": "5a4f0a8a5c6dcbbf5ccf554e51566ab5db4c1307fa6bf018d9f97f33d5b7b39a",
        "asre_ppl_control": Path("code/research_propagation/results/asre_full_ppl_qwen3_4b_20260915-102030/ppl_evaluation.json"),
        "asre_ppl_control_sha256": "cd7f229768aa5f907c472662e48b164607852b7b40e106807a54dc8e59d53759",
        "anchor_six_control": Path("code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/six_tasks_full.json"),
        "anchor_six_control_sha256": "afdb4e288139dcbde5c871af26d699b4505532afb8f4ff3746f3929db112b9ae",
        "asre_six_control": Path("code/research_propagation/results/asre_six_qwen3_4b_20260915-102030/six_evaluation.json"),
        "asre_six_control_sha256": "43f7d0b4930bbee2f74f28ad2b997d230dc09dff3daa70c6236a3224e08b7f45",
        "historical_ppl_controls": {
            "anchor": {"wiki": 12.097689, "c4": 18.773557},
            "inherited_base": {"wiki": 10.432183, "c4": 17.183338},
            "old_asre": {"wiki": 10.362914, "c4": 17.131350},
        },
        "historical_six_macro": {"anchor": 0.651302, "old_asre": 0.670323},
    },
    "8b": {
        "result_sha256": "8d43199fb4f8832aed3e176b729757cd89c42d6334b0ef8706e19dbbe99f406b",
        "freeze_receipt_sha256": "0f2e73544c682b1c3756c2ff5de0e304e2e7413f2c572a83b22197523c19b5db",
        "audit_sha256": "159adb2e5c13555c4d5c832571ede5f925c68bc4550351e0cd1c34096b75b494",
        "audit_receipt_sha256": "66bc9db6fb85c2f0eef5ed97954da81eb4038d666d6072fe2d195408d8899fd6",
        "asre_ppl_control": Path("code/research_propagation/results/asre_full_ppl_qwen3_8b_20260915-102030/ppl_evaluation.json"),
        "asre_ppl_control_sha256": "d8984b86c9bcc1e64cde38ef89ace3eeb698acedf3e6c50afdf050b37ed06382",
        "anchor_six_control": Path("code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/six_tasks_full.json"),
        "anchor_six_control_sha256": "fc97f7cb9dbb16524a211f654b87231c9504d0b8a82857ba31d3661a22e2f72c",
        "asre_six_control": Path("code/research_propagation/results/asre_six_qwen3_8b_20260915-102030/six_evaluation.json"),
        "asre_six_control_sha256": "d2a5fd1ca475b6d2dda6b1b5cbedc4029f4291958b3a9f2182012f89cb3985d1",
        "historical_ppl_controls": {
            "anchor": {"wiki": 11.184046, "c4": 16.779006},
            "inherited_base": {"wiki": 10.059765, "c4": 15.648211},
            "old_asre": {"wiki": 9.987048, "c4": 15.562460},
        },
        "historical_six_macro": {"anchor": 0.689843, "old_asre": 0.694911},
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return bcrse.sha256_file(path)


def source_hashes() -> dict[str, str]:
    protocol_sha = sha256_file(Path(PROTOCOL_REPORT))
    selector_sha = sha256_file(Path(selector.__file__))
    preparer_sha = sha256_file(Path(preparer.__file__))
    if protocol_sha != EXPECTED_PROTOCOL_REPORT_SHA256:
        raise ValueError("clean protocol report hash mismatch")
    if selector_sha != EXPECTED_SELECTOR_SHA256:
        raise ValueError("clean selector source hash mismatch")
    if preparer_sha != EXPECTED_PREPARER_SHA256:
        raise ValueError("clean preparer source hash mismatch")
    return {
        "protocol_report_sha256": protocol_sha,
        "evaluator_source_sha256": sha256_file(Path(__file__)),
        "selector_source_sha256": selector_sha,
        "preparer_source_sha256": preparer_sha,
        "bc_rse_orchestrator_source_sha256": sha256_file(Path(bcrse.__file__)),
        "evaluate_code_atom_ppl_source_sha256": sha256_file(Path(evaluate_code_atom_ppl.__file__)),
    }


def safe_source_hashes() -> dict[str, Any]:
    try:
        return source_hashes()
    except Exception as exc:
        return {"source_hash_error": repr(exc)}


def failure_path(output: Path, phase: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if output.suffix:
        return output.parent / f"{output.stem}.{phase}.failure.{stamp}.json"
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


def require_physical_gpu2(max_gib: float) -> torch.device:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise ValueError("DSST clean full replay requires physical GPU 2 via CUDA_VISIBLE_DEVICES=2")
    device = bcrse.require_single_cuda(max_gib)
    if str(device) not in {"cuda:0", "cuda"}:
        raise ValueError("DSST clean full replay requires logical cuda:0")
    return device


def validate_fixed_runtime_args(args: argparse.Namespace) -> None:
    if getattr(args, "dtype", DEFAULT_DTYPE) != DEFAULT_DTYPE:
        raise ValueError("DSST clean PPL replay requires dtype=bfloat16")
    if int(getattr(args, "batch_size", DEFAULT_BATCH_SIZE)) != DEFAULT_BATCH_SIZE:
        raise ValueError("DSST clean PPL replay requires batch_size=8")


def model_key_from_result_sha(result_sha: str) -> str:
    for key, expected in MODEL_ARTIFACTS.items():
        if result_sha == expected["result_sha256"]:
            return key
    raise ValueError("clean DSST result SHA does not match preregistered 4B/8B artifact")


def validate_clean_artifacts(
    *,
    selection_dir: Path,
    audit: Path,
    audit_receipt: Path,
    peer_gate: Path,
    source_manifest: Path,
    full_inputs: Path | None = None,
) -> dict[str, Any]:
    result_path = selection_dir / "dsst_clean_result.json"
    receipt_path = selection_dir / "freeze_receipt.json"
    result = read_json(result_path)
    receipt = read_json(receipt_path)
    result_sha = sha256_file(result_path)
    model_key = model_key_from_result_sha(result_sha)
    expected = MODEL_ARTIFACTS[model_key]
    hashes = source_hashes()
    if sha256_file(receipt_path) != expected["freeze_receipt_sha256"]:
        raise ValueError("freeze receipt SHA mismatch")
    if sha256_file(audit) != expected["audit_sha256"]:
        raise ValueError("audit SHA mismatch")
    if sha256_file(audit_receipt) != expected["audit_receipt_sha256"]:
        raise ValueError("audit receipt SHA mismatch")
    if sha256_file(peer_gate) != EXPECTED_PEER_GATE_SHA256:
        raise ValueError("peer gate SHA mismatch")
    if receipt.get("dsst_clean_result_sha256") != result_sha:
        raise ValueError("freeze receipt does not bind clean result")
    audit_payload = read_json(audit)
    audit_receipt_payload = read_json(audit_receipt)
    peer = read_json(peer_gate)
    artifact_hashes = selector.source_hashes()
    if audit_payload.get("audit_gate", {}).get("primary_passed") is not True:
        raise ValueError("clean DSST audit primary did not PASS")
    if audit_payload.get("audit_reselection_performed") is not False:
        raise ValueError("clean DSST audit must prove no reselection")
    if audit_payload.get("structure_ok") is not True:
        raise ValueError("clean DSST audit structure_ok mismatch")
    if audit_receipt_payload.get("audit_result_sha256") != expected["audit_sha256"]:
        raise ValueError("audit receipt does not bind audit result")
    if audit_receipt_payload.get("freeze_receipt_sha256") != expected["freeze_receipt_sha256"]:
        raise ValueError("audit receipt freeze receipt hash mismatch")
    if audit_receipt_payload.get("primary_passed") is not True or audit_receipt_payload.get("all_restore_verified") is not True:
        raise ValueError("audit receipt must record PASS and restore")
    if peer.get("protocol") != preparer.PEER_GATE_PROTOCOL or peer.get("passed") is not True:
        raise ValueError("peer gate protocol/PASS mismatch")
    for key, value in artifact_hashes.items():
        if key in result and result[key] != value:
            raise ValueError(f"clean result {key} mismatch")
        if key in receipt and receipt[key] != value:
            raise ValueError(f"freeze receipt {key} mismatch")
        if key in audit_payload and audit_payload[key] != value:
            raise ValueError(f"audit {key} mismatch")
        if key in audit_receipt_payload and audit_receipt_payload[key] != value:
            raise ValueError(f"audit receipt {key} mismatch")
        if key in peer and peer[key] != value:
            raise ValueError(f"peer gate {key} mismatch")
    if Path(str(result["source_manifest"])).resolve() != source_manifest.resolve():
        raise ValueError("source manifest path mismatch")
    if result.get("source_manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("source manifest hash mismatch")
    if full_inputs is not None:
        if full_inputs.resolve() != EXPECTED_FULL_INPUTS.resolve():
            raise ValueError("full inputs path mismatch")
        if sha256_file(full_inputs) != EXPECTED_FULL_INPUTS_SHA256:
            raise ValueError("full inputs SHA mismatch")
    models = peer.get("models")
    if not isinstance(models, Mapping) or set(models) != {"qwen3_4b", "qwen3_8b"}:
        raise ValueError("peer gate must bind qwen3_4b/qwen3_8b")
    matches = [entry for entry in models.values() if isinstance(entry, Mapping) and entry.get("result_sha256") == result_sha]
    if len(matches) != 1:
        raise ValueError("peer gate must bind this clean result exactly once")
    entry = matches[0]
    expected_paths = {
        "selection_dir": selection_dir,
        "result_path": result_path,
        "freeze_receipt": receipt_path,
        "source_manifest": source_manifest,
        "audit_result_target": audit,
    }
    for key, path in expected_paths.items():
        if Path(str(entry.get(key, ""))).resolve() != path.resolve():
            raise ValueError(f"peer gate {key} mismatch")
    if entry.get("result_sha256") != result_sha or entry.get("freeze_receipt_sha256") != expected["freeze_receipt_sha256"]:
        raise ValueError("peer gate result/freeze hash mismatch")
    if entry.get("source_manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("peer gate source manifest hash mismatch")
    ids = list(result.get("selections", {}).get("dsst_k16", {}).get("transport_ids", []))
    if len(ids) != 128 or len(set(ids)) != 128:
        raise ValueError("clean DSST dsst_k16 must contain 128 unique transports")
    transports = [PackedTransport.from_dict(row) for row in result.get("frozen_dsst_transports", [])]
    if len(transports) != 128 or [item.id for item in transports] != ids:
        raise ValueError("frozen_dsst_transports must exactly match dsst_k16 ids")
    return {
        "model_key": model_key,
        "result": result,
        "result_sha256": result_sha,
        "freeze_receipt": receipt,
        "freeze_receipt_sha256": expected["freeze_receipt_sha256"],
        "audit": audit_payload,
        "audit_sha256": expected["audit_sha256"],
        "audit_receipt": audit_receipt_payload,
        "audit_receipt_sha256": expected["audit_receipt_sha256"],
        "peer_gate": peer,
        "peer_gate_sha256": EXPECTED_PEER_GATE_SHA256,
        "peer_gate_entry": dict(entry),
        "transport_ids": ids,
        "transports": transports,
        "candidates_by_id": {item.id: item for item in transports},
        **hashes,
    }


def validate_asre_control(path: Path, *, expected_default: Path, model_key: str, kind: str) -> dict[str, Any]:
    if path.resolve() != expected_default.resolve():
        raise ValueError(f"ASRE {kind} control path mismatch")
    payload = read_json(path)
    expected_key = f"asre_{kind}_control_sha256"
    expected_sha = MODEL_ARTIFACTS[model_key].get(expected_key)
    actual_sha = sha256_file(path)
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"ASRE {kind} control SHA mismatch")
    if kind == "ppl":
        if payload.get("full_inputs_sha256") != EXPECTED_FULL_INPUTS_SHA256:
            raise ValueError("ASRE PPL control full_inputs hash mismatch")
        required_states = {"anchor", "base_k0", "legacy_rse"}
        state_results = payload.get("state_results")
        if not isinstance(state_results, Mapping) or not required_states.issubset(state_results):
            raise ValueError("ASRE PPL control state labels mismatch")
    return {"path": str(path), "sha256": actual_sha, "payload": payload, "model_key": model_key, "kind": kind}


def ppl_gate(*, model_key: str, ppl_result: Mapping[str, Any], restore_ok: bool, structure_ok: bool) -> dict[str, Any]:
    controls = MODEL_ARTIFACTS[model_key]["historical_ppl_controls"]
    dsst = {name: float(row["perplexity"]) for name, row in ppl_result.items()}
    checks = {
        "wiki_dsst_ppl_within_1p01_anchor": dsst["wiki"] <= controls["anchor"]["wiki"] * 1.01,
        "wiki_dsst_ppl_lte_inherited_base": dsst["wiki"] <= controls["inherited_base"]["wiki"],
        "c4_dsst_ppl_lte_inherited_base": dsst["c4"] <= controls["inherited_base"]["c4"],
        "wiki_dsst_ppl_lte_old_asre_1p005": dsst["wiki"] <= controls["old_asre"]["wiki"] * 1.005,
        "c4_dsst_ppl_lte_old_asre_1p005": dsst["c4"] <= controls["old_asre"]["c4"] * 1.005,
        "structure_ok": structure_ok is True,
        "restore_verified": restore_ok is True,
        "candidate_materializations_zero": True,
        "checkpoint_exports_zero": True,
        "reselection_performed_false": True,
        "dtype_bfloat16": True,
        "batch_size_8": True,
    }
    return {"passed": all(checks.values()), "checks": checks, "dsst_ppl": dsst, "historical_controls": controls}


def evaluate_dsst_ppl(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    restore_receipt: dict[str, Any] = {}
    output_file = args.output / "ppl_evaluation.json"
    try:
        validate_fixed_runtime_args(args)
        if args.output.exists() and not args.output.is_dir():
            raise FileExistsError(args.output)
        if output_file.exists():
            raise FileExistsError(output_file)
        checked = validate_clean_artifacts(
            selection_dir=args.selection_dir,
            audit=args.audit,
            audit_receipt=args.audit_receipt,
            peer_gate=args.peer_gate,
            source_manifest=args.source_manifest,
            full_inputs=args.full_inputs,
        )
        control_path = args.control_ppl or MODEL_ARTIFACTS[checked["model_key"]]["asre_ppl_control"]
        control = validate_asre_control(control_path, expected_default=MODEL_ARTIFACTS[checked["model_key"]]["asre_ppl_control"], model_key=checked["model_key"], kind="ppl")
        inputs = evaluate_code_atom_ppl.load_ppl_inputs(args.full_inputs)
        shapes = {name: list(tensor.shape) for name, tensor in inputs.items()}
        if shapes != FULL_INPUT_SHAPES:
            raise ValueError("full PPL input tensor shapes mismatch")
        device = require_physical_gpu2(args.max_cuda_memory_gib)
        if device.type == "cuda" and hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats(device)
        model = bcrse.load_runtime_model(checked["result"]["anchor"], loader=args.loader, device=device, gptq_backend=args.gptq_backend)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        modules = bcrse.runtime_modules(model)
        structure_ok, structure_receipts = bcrse.validate_replay_structure(
            model=model,
            selections={"dsst_k16": {"transport_ids": checked["transport_ids"]}},
            labels=("dsst_k16",),
            candidates_by_id=checked["candidates_by_id"],
        )
        if not structure_ok:
            raise RuntimeError("clean DSST PPL structure replay failed")
        originals = {}
        apply_receipts: list[dict[str, Any]] = []
        replay_started = time.perf_counter()
        try:
            originals, apply_receipts = bcrse.apply_transport_selection(
                modules,
                checked["transports"],
                module_infeatures=bcrse.module_infeatures(modules),
            )
            ppl = evaluate_code_atom_ppl.evaluate_state(model, dict(inputs), device)
        finally:
            restore_receipt = bcrse.restore_transport_selection(modules, originals)
        if restore_receipt.get("verified_equal") is not True:
            raise RuntimeError("clean DSST PPL restore verification failed")
        replay_seconds = time.perf_counter() - replay_started
        gate = ppl_gate(model_key=checked["model_key"], ppl_result=ppl, restore_ok=True, structure_ok=structure_ok)
        args.output.mkdir(parents=True, exist_ok=True)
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
            "full_inputs": str(args.full_inputs),
            "full_inputs_sha256": EXPECTED_FULL_INPUTS_SHA256,
            "input_shapes": shapes,
            "model_key": checked["model_key"],
            "anchor": checked["result"]["anchor"],
            "result_sha256": checked["result_sha256"],
            "freeze_receipt_sha256": checked["freeze_receipt_sha256"],
            "audit_sha256": checked["audit_sha256"],
            "audit_receipt_sha256": checked["audit_receipt_sha256"],
            "peer_gate_sha256": checked["peer_gate_sha256"],
            "asre_control_ppl": {"path": control["path"], "sha256": control["sha256"]},
            "historical_ppl_controls": MODEL_ARTIFACTS[checked["model_key"]]["historical_ppl_controls"],
            "ppl": ppl,
            "gate": gate,
            "transport_ids": checked["transport_ids"],
            "transport_count": len(checked["transport_ids"]),
            "structure_ok": structure_ok,
            "structure_receipts": structure_receipts,
            "apply_receipts": apply_receipts,
            "restore_receipt": restore_receipt,
            "timing_seconds": {"ppl_replay": replay_seconds, "total": time.perf_counter() - started},
            "counts": {
                "logical_states": 1,
                "physical_states": 1,
                "physical_model_forwards": sum(t.shape[0] for t in inputs.values()),
                "predicted_tokens": sum((int(t.shape[1]) - 1) * int(t.shape[0]) for t in inputs.values()),
                "candidate_materializations": 0,
                "checkpoint_exports": 0,
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            },
            **source_hashes(),
        }
        write_json(output_file, result)
        return result
    except Exception as exc:
        write_failure(args.output, "ppl", exc, started_at=started, restore=restore_receipt)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--peer-gate", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--full-inputs", type=Path, default=EXPECTED_FULL_INPUTS)
    parser.add_argument("--control-ppl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=DEFAULT_DTYPE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=bcrse.MAX_CUDA_MEMORY_GIB)
    parser.set_defaults(func=evaluate_dsst_ppl)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
