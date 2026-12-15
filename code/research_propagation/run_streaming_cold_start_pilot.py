"""Runner for the Streaming Cold-Start Transport (SCST) development pilot.

The runner owns orchestration, hashing, phase ordering, result receipts, and
primary gates.  GPU/model-specific operations are injected through
``PilotHooks`` so CPU tests can verify the safety contract without loading a
model or touching CUDA tensors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from safetensors.torch import load_file

from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.root_lattice_code_transport import validate_transport_candidate
from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.streaming_cold_start_transport import (
    DEFAULT_BUDGET,
    DEFAULT_MAX_CANDIDATE_COUNT,
    build_cold_start_base,
    json_sha256,
    run_cold_start_asre,
)
from research_propagation.streaming_dual_state_transport_synthesis import (
    DEFAULT_ALLOWED_SUFFIXES,
    collect_bounded_reached_proposals,
)


PROTOCOL = "streaming_cold_start_pilot"
PROTOCOL_REPORT = Path("report/streaming_cold_start_pilot_protocol_20260915-155750.md")
EXPECTED_PROTOCOL_REPORT_SHA256 = "4e0c0305f198118e7245cd7308e836c997cb8815bab30c431e97638e740b5bb5"
EXPECTED_COLD_CORE_SHA256 = "bd4d89e176aa7ec67f2c1ccdf05716436ca30206d4e647d7c19cad88e501afc4"
EXPECTED_STREAMING_CORE_SHA256 = "b708fb5dad34e62d0c585a6a08858f11486db9cb78d6c8a6b45a02073c9eda8f"
EXPECTED_ASRE_CORE_SHA256 = "de0ce5977732c89932d9e985f17ddab8794debf5444f1a0e5ae935347086edcc"
EXPECTED_BCRSE_ORCHESTRATOR_SHA256 = "08e27f321ce87e4ab2348bfaaa0d3e7223e07d34e8f6921457217861986e487e"

ENDPOINTS_PER_SIGN = 4
PER_MODULE_CAP = 16
GLOBAL_CAP = 512
ASRE_MAX_EXCHANGES = 16
TOLERANCE = 1e-12
ALLOWED_MODULE_SUFFIXES = DEFAULT_ALLOWED_SUFFIXES
EXPECTED_CALIBRATION_LABELS = (
    "anchor",
    "proposal_score_greedy_safe",
    "cold_base",
    "cold_asre",
    "inherited_pex",
    "old_asre",
)

MODEL_BINDINGS = {
    "4b": {
        "anchor": "code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model",
        "input_manifest_sha256": "9c3b4e41213297022ac20d1b57bdd8c4f2e77791b5aed2002ab899d15dab2fbf",
        "construction_sha256": "e4a482c65dedc41dbd6886ce41f1332a71f6c842fb5ee4e0fbacce6d86d5bd90",
        "calibration_sha256": "52778085151d45b88889ce769acadc5764c4751f367100a86b2eca00b497c199",
        "reference_patch_sha256": "9ab30a5cc1b71c58e62656809723f56324710dbdb18df3e69e31aab94d86cc50",
        "reference_patch_receipt_sha256": "28055bd04097b7ca0608ed08dd2a6946592a9296e230c7c7c1118361d5c7409c",
        "reference_patch_path": "code/research_propagation/results/dsst_reference_patch_qwen3_4b_20260915-143824/reference_patch.json",
        "reference_patch_receipt_path": "code/research_propagation/results/dsst_reference_patch_qwen3_4b_20260915-143824/reference_patch_receipt.json",
        "historical_build_seconds": 238.126,
    },
    "8b": {
        "anchor": "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model",
        "input_manifest_sha256": "0e1e48a632f3b4e31e6c8073b8c955bba3f9bb0702a7ea87a7b70535a2bfcf38",
        "construction_sha256": "e4a482c65dedc41dbd6886ce41f1332a71f6c842fb5ee4e0fbacce6d86d5bd90",
        "calibration_sha256": "52778085151d45b88889ce769acadc5764c4751f367100a86b2eca00b497c199",
        "reference_patch_sha256": "ab405a91ab7df0273aab0c6d6d223bdb5113ea44c8ce86fb5f7a1b7f5b79032f",
        "reference_patch_receipt_sha256": "2a146967bc52d2e5796ebc390a67becd91d574daf0bd5446cb57a798cf990838",
        "reference_patch_path": "code/research_propagation/results/dsst_reference_patch_qwen3_8b_20260915-143824/reference_patch.json",
        "reference_patch_receipt_path": "code/research_propagation/results/dsst_reference_patch_qwen3_8b_20260915-143824/reference_patch_receipt.json",
        "historical_build_seconds": 285.679,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _source_path(name: str) -> Path:
    return Path(__file__).with_name(name)


def source_hashes() -> dict[str, str]:
    return {
        "protocol_report_sha256": sha256_file(PROTOCOL_REPORT),
        "runner_source_sha256": sha256_file(Path(__file__)),
        "bcrse_orchestrator_sha256": sha256_file(Path(bcrse.__file__)),
        "cold_core_sha256": sha256_file(_source_path("streaming_cold_start_transport.py")),
        "streaming_core_sha256": sha256_file(_source_path("streaming_dual_state_transport_synthesis.py")),
        "asre_core_sha256": sha256_file(_source_path("anchor_safe_reached_exchange.py")),
    }


def verify_protocol_and_core_hashes() -> dict[str, str]:
    hashes = source_hashes()
    expected = {
        "protocol_report_sha256": EXPECTED_PROTOCOL_REPORT_SHA256,
        "cold_core_sha256": EXPECTED_COLD_CORE_SHA256,
        "streaming_core_sha256": EXPECTED_STREAMING_CORE_SHA256,
        "asre_core_sha256": EXPECTED_ASRE_CORE_SHA256,
        "bcrse_orchestrator_sha256": EXPECTED_BCRSE_ORCHESTRATOR_SHA256,
    }
    for key, value in expected.items():
        if hashes[key] != value:
            raise ValueError(f"{key} mismatch: expected {value}, got {hashes[key]}")
    return hashes


def require_single_cuda_device(max_cuda_memory_gib: float | None = None) -> str:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("SCST pilot requires CUDA_VISIBLE_DEVICES=2")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("SCST pilot requires exactly one visible logical CUDA device")
    if torch.cuda.is_available():
        return str(bcrse.require_single_cuda(max_cuda_memory_gib))
    return "cuda:0"


def verify_file_hash(path: Path, expected_sha256: str, *, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"{label} sha256 mismatch: expected {expected_sha256}, got {actual}")
    return actual


def verify_static_inputs(config: "PilotConfig") -> dict[str, Any]:
    binding = MODEL_BINDINGS[config.model_key]
    expected_anchor = str(binding.get("anchor", ""))
    if expected_anchor:
        actual = Path(config.anchor)
        expected = Path(expected_anchor)
        if actual.exists() and expected.exists():
            matches = actual.resolve() == expected.resolve()
        else:
            matches = str(config.anchor).rstrip("/") == expected_anchor.rstrip("/")
        if not matches:
            raise ValueError("anchor path does not match model-key binding")
    source_sha = sha256_file(config.source_manifest)
    input_manifest = validate_development_manifest(config, source_manifest_sha256=source_sha)
    hashes = {
        "source_manifest_sha256": source_sha,
        "input_manifest_sha256": verify_file_hash(
            config.input_manifest,
            binding["input_manifest_sha256"],
            label="input manifest",
        ),
        "construction_sha256": verify_file_hash(
            config.construction_inputs,
            binding["construction_sha256"],
            label="construction inputs",
        ),
        "calibration_sha256": verify_file_hash(
            config.calibration_inputs,
            binding["calibration_sha256"],
            label="calibration inputs",
        ),
        "input_manifest_checks": input_manifest,
    }
    return hashes


def _section_segments(section: Mapping[str, Any]) -> list[int] | None:
    for key in ("logical_segments", "segment_ids", "segments"):
        if key in section:
            return [int(item) for item in section[key]]
    return None


def _section_path(section: Mapping[str, Any]) -> Path | None:
    if "path" not in section:
        return None
    return Path(str(section["path"]))


def _tensor_sha256(path: Path) -> str:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        tensor = tensors["input_ids"]
    elif len(tensors) == 1:
        tensor = next(iter(tensors.values()))
    else:
        raise ValueError(f"{path} must contain input_ids or exactly one tensor")
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def _validate_manifest_section(
    manifest: Mapping[str, Any],
    name: str,
    expected_segments: Sequence[int],
    supplied_path: Path,
) -> dict[str, Any]:
    section = manifest.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"input manifest missing {name} section")
    segments = _section_segments(section)
    if segments != list(expected_segments):
        raise ValueError(f"input manifest {name} segments must be {list(expected_segments)}")
    if "shape" not in section:
        raise ValueError(f"input manifest {name} shape is required")
    shape = section.get("shape")
    if [int(item) for item in shape] != [2, 2048]:
        raise ValueError(f"input manifest {name} shape must be [2, 2048]")
    manifest_path = _section_path(section)
    if manifest_path is not None and manifest_path.resolve() != supplied_path.resolve():
        raise ValueError(f"input manifest {name} path mismatch")
    file_sha = section.get("file_sha256")
    if not isinstance(file_sha, str):
        raise ValueError(f"input manifest {name} file_sha256 is required")
    if file_sha != sha256_file(supplied_path):
        raise ValueError(f"input manifest {name} file_sha256 mismatch")
    tensor_sha = section.get("input_ids_tensor_sha256")
    if not isinstance(tensor_sha, str):
        raise ValueError(f"input manifest {name} input_ids_tensor_sha256 is required")
    if tensor_sha != _tensor_sha256(supplied_path):
        raise ValueError(f"input manifest {name} tensor_sha256 mismatch")
    tensors = load_file(str(supplied_path), device="cpu")
    ids = tensors["input_ids"] if "input_ids" in tensors else next(iter(tensors.values()))
    if list(ids.shape) != [2, 2048]:
        raise ValueError(f"input manifest {name} tensor shape must be [2, 2048]")
    return {
        "segments": segments,
        "path": str(supplied_path),
        "file_sha256": sha256_file(supplied_path),
        "input_ids_tensor_sha256_verified": True,
        "shape": [int(item) for item in shape],
    }


def validate_development_manifest(config: "PilotConfig", *, source_manifest_sha256: str) -> dict[str, Any]:
    manifest = read_json(config.input_manifest)
    if "source_manifest_sha256" in manifest and manifest["source_manifest_sha256"] != source_manifest_sha256:
        raise ValueError("input manifest source_manifest_sha256 mismatch")
    dataset = manifest.get("dataset")
    if dataset != "wikitext/wikitext-2-raw-v1 test":
        raise ValueError("input manifest dataset mismatch")
    tokenizer = manifest.get("anchor_tokenizer")
    if tokenizer is None:
        raise ValueError("input manifest anchor tokenizer is required")
    if str(tokenizer).rstrip("/") != str(config.anchor).rstrip("/"):
        raise ValueError("input manifest anchor tokenizer mismatch")
    tokenization = {
        key: manifest[key]
        for key in ("join", "add_special_tokens", "offset_rule", "freeze_source_rows", "audit_source_rows")
        if key in manifest
    }
    return {
        "construction": _validate_manifest_section(manifest, "construction", (26, 27), config.construction_inputs),
        "calibration": _validate_manifest_section(manifest, "calibration", (28, 29), config.calibration_inputs),
        "source_manifest_sha256": source_manifest_sha256,
        "dataset": dataset,
        "anchor_tokenizer": tokenizer,
        "tokenization": tokenization,
        "audit_not_opened": True,
    }


def verify_reference_patch_inputs(config: "PilotConfig") -> dict[str, str]:
    binding = MODEL_BINDINGS[config.model_key]
    expected_patch_path = binding.get("reference_patch_path")
    if expected_patch_path is not None and config.reference_patch.resolve() != Path(str(expected_patch_path)).resolve():
        raise ValueError("reference patch path does not match protocol binding")
    expected_receipt_path = binding.get("reference_patch_receipt_path")
    if (
        expected_receipt_path is not None
        and config.reference_patch_receipt.resolve() != Path(str(expected_receipt_path)).resolve()
    ):
        raise ValueError("reference patch receipt path does not match protocol binding")
    return {
        "reference_patch_sha256": verify_file_hash(
            config.reference_patch,
            binding["reference_patch_sha256"],
            label="reference patch",
        ),
        "reference_patch_receipt_sha256": verify_file_hash(
            config.reference_patch_receipt,
            binding["reference_patch_receipt_sha256"],
            label="reference patch receipt",
        ),
    }


def _default_missing_hook(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("GPU runtime hook is not configured")


def production_load_model(config: "PilotConfig") -> Any:
    return bcrse.load_runtime_model(
        config.anchor,
        loader=config.loader,
        device=torch.device("cuda:0"),
        gptq_backend=config.backend,
    )


def production_runtime_modules(model: Any) -> Mapping[str, Any]:
    return bcrse.runtime_modules(model)


def production_load_two_segment_inputs(path: Path) -> torch.Tensor:
    return bcrse.load_two_segment_inputs(path)


def production_collect_signed_scores(
    state: str,
    *,
    model: Any,
    candidates: Sequence[PackedTransport],
    input_path: Path,
    base_ids: Sequence[str] | None = None,
    **_kwargs: Any,
) -> Mapping[str, Any]:
    return bcrse.collect_signed_scores(
        state,
        candidates=candidates,
        construction_inputs=input_path,
        model=model,
        device=torch.device("cuda:0"),
        base_ids=base_ids,
    )


def production_apply_selection(*_args: Any, **_kwargs: Any) -> Mapping[str, Any]:
    raise RuntimeError("production runner does not pre-apply cold base; bcrse.collect_signed_scores applies/restores once")


def production_restore_selection(*_args: Any, **_kwargs: Any) -> Mapping[str, Any]:
    raise RuntimeError("production runner does not use an external restore hook for reached scoring")


def _candidate_rows_from_section(section: Mapping[str, Any]) -> list[PackedTransport]:
    rows = section.get("transports")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("reference patch section must include transports")
    candidates = [PackedTransport.from_dict(row) for row in rows]
    ids = [str(item) for item in section.get("transport_ids", [])]
    if ids != [candidate.id for candidate in candidates]:
        raise ValueError("reference patch transport_ids/transports mismatch")
    return candidates


def _merge_candidate_maps(*groups: Sequence[PackedTransport]) -> dict[str, PackedTransport]:
    merged: dict[str, PackedTransport] = {}
    for group in groups:
        for candidate in group:
            existing = merged.get(candidate.id)
            if existing is None:
                merged[candidate.id] = candidate
                continue
            signature = (
                candidate.module,
                candidate.row,
                candidate.group,
                candidate.receiver_col,
                candidate.supplier_col,
                candidate.receiver_direction,
                candidate.supplier_direction,
                candidate.receiver_delta_bf16,
                candidate.supplier_delta_bf16,
            )
            existing_signature = (
                existing.module,
                existing.row,
                existing.group,
                existing.receiver_col,
                existing.supplier_col,
                existing.receiver_direction,
                existing.supplier_direction,
                existing.receiver_delta_bf16,
                existing.supplier_delta_bf16,
            )
            if signature != existing_signature:
                raise ValueError(f"conflicting geometry for transport id {candidate.id}")
    return merged


def production_validate_replay_structure(
    *,
    model: Any,
    labels: Mapping[str, Sequence[str]],
    candidates_by_id: Mapping[str, PackedTransport],
    **_kwargs: Any,
) -> Mapping[str, Any]:
    ok, receipt = bcrse.validate_replay_structure(
        model=model,
        selections={label: {"transport_ids": list(ids)} for label, ids in labels.items()},
        labels=list(labels),
        candidates_by_id=candidates_by_id,
    )
    if not ok:
        raise ValueError(f"bcrse structure validation failed: {receipt}")
    return {"ok": True, "receipt": receipt}


def production_evaluate_calibration(
    *,
    model: Any,
    calibration_inputs: Path,
    labels: Mapping[str, Sequence[str]],
    candidates_by_id: Mapping[str, PackedTransport],
    **_kwargs: Any,
) -> Mapping[str, Any]:
    modules = bcrse.runtime_modules(model)
    infeatures = bcrse.module_infeatures(modules)
    segments = list(bcrse.audit_batches(bcrse.load_two_segment_inputs(calibration_inputs)))
    rows: dict[str, Any] = {}
    replay_receipts: dict[str, Any] = {}
    cache: dict[tuple[str, ...], list[float]] = {}
    physical_forwards = 0
    for label, ids_raw in labels.items():
        ids = tuple(str(item) for item in ids_raw)
        if label == "anchor":
            cache_key = ("anchor",)
        else:
            cache_key = ids
        if cache_key in cache:
            values = cache[cache_key]
            replay_receipts[label] = {"deduped_from": list(cache_key), "restore_receipt": {"verified_equal": True}}
        elif label == "anchor":
            values = [float(bcrse.mean_nll_segments(model, [segment], torch.device("cuda:0"))) for segment in segments]
            physical_forwards += len(segments)
            replay_receipts[label] = {"apply_receipts": [], "restore_receipt": {"verified_equal": True}}
            cache[cache_key] = values
        else:
            transports = [candidates_by_id[item] for item in ids]
            originals: dict[str, torch.Tensor] = {}
            apply_receipts: Any = []
            restore_receipt: Mapping[str, Any] = {"verified_equal": False}
            try:
                originals, apply_receipts = bcrse.apply_transport_selection(
                    modules,
                    transports,
                    module_infeatures=infeatures,
                )
                values = [float(bcrse.mean_nll_segments(model, [segment], torch.device("cuda:0"))) for segment in segments]
                physical_forwards += len(segments)
            finally:
                restore_receipt = bcrse.restore_transport_selection(modules, originals)
            if restore_receipt.get("verified_equal") is not True:
                raise RuntimeError(f"{label} calibration restore failed")
            replay_receipts[label] = {"apply_receipts": apply_receipts, "restore_receipt": dict(restore_receipt)}
            cache[cache_key] = values
        rows[label] = {"segment_nll": list(values), "average_nll": sum(values) / len(values)}
    rows["_replay_receipts"] = replay_receipts
    rows["_forward_counts"] = {
        "segments_per_eval": len(segments),
        "logical_model_forwards": len(labels) * len(segments),
        "physical_model_forwards": physical_forwards,
    }
    return rows


def _default_load_reference_patch(path: Path, receipt_path: Path) -> dict[str, Any]:
    expected_receipt = path.with_name("reference_patch_receipt.json")
    if receipt_path.resolve() != expected_receipt.resolve():
        raise ValueError("reference patch receipt must be the exact sibling reference_patch_receipt.json")
    patch = read_json(path)
    receipt = read_json(receipt_path)
    patch_hash = sha256_file(path)
    receipt_hash = sha256_file(receipt_path)
    if receipt.get("reference_patch_sha256") not in (None, patch_hash):
        raise ValueError("reference patch receipt hash mismatch")
    for section in ("base_k0", "old_asre_k16"):
        if section not in patch:
            raise ValueError(f"reference patch missing {section}")
        candidates = _candidate_rows_from_section(patch[section])
        if len(candidates) != DEFAULT_BUDGET or len({candidate.id for candidate in candidates}) != DEFAULT_BUDGET:
            raise ValueError(f"reference patch {section} must contain 128 unique transports")
    for key in ("source_manifest_sha256", "input_manifest_sha256"):
        if key in patch and key in receipt and patch[key] != receipt[key]:
            raise ValueError(f"reference patch/receipt {key} mismatch")
    return {"patch": patch, "receipt": receipt, "patch_sha256": patch_hash, "receipt_sha256": receipt_hash}


@dataclass(frozen=True)
class PilotHooks:
    load_model: Callable[["PilotConfig"], Any] = production_load_model
    runtime_modules: Callable[[Any], Mapping[str, Any]] = production_runtime_modules
    load_construction_inputs: Callable[[Path], Any] = production_load_two_segment_inputs
    collect_proposals: Callable[..., Mapping[str, Any]] = collect_bounded_reached_proposals
    collect_signed_scores: Callable[..., Mapping[str, Any]] = production_collect_signed_scores
    apply_selection: Callable[..., Mapping[str, Any]] = production_apply_selection
    restore_selection: Callable[..., Mapping[str, Any]] = production_restore_selection
    validate_replay_structure: Callable[..., Mapping[str, Any]] = production_validate_replay_structure
    evaluate_calibration: Callable[..., Mapping[str, Any]] = production_evaluate_calibration
    load_reference_patch: Callable[[Path, Path], Mapping[str, Any]] = _default_load_reference_patch
    max_memory_allocated: Callable[[], int] = lambda: int(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)


@dataclass(frozen=True)
class PilotConfig:
    model_key: str
    anchor: str
    source_manifest: Path
    input_manifest: Path
    construction_inputs: Path
    calibration_inputs: Path
    reference_patch: Path
    reference_patch_receipt: Path
    output: Path
    loader: str = "transformers"
    backend: str = "torch"
    max_cuda_memory_gib: float | None = None
    budget: int = DEFAULT_BUDGET
    max_candidate_count: int = DEFAULT_MAX_CANDIDATE_COUNT


def normalize_streaming_payload(payload: Mapping[str, Any]) -> tuple[list[PackedTransport], dict[str, Any]]:
    rows = payload.get("proposals")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("streaming payload missing proposals")
    proposals = [row if isinstance(row, PackedTransport) else PackedTransport.from_dict(row) for row in rows]
    proposal_ids = [candidate.id for candidate in proposals]
    if [str(item) for item in payload.get("proposal_ids", [])] != proposal_ids:
        raise ValueError("streaming payload proposal_ids mismatch")
    if len(proposals) > GLOBAL_CAP:
        raise ValueError("streaming payload exceeds global cap")
    if len({candidate.id for candidate in proposals}) != len(proposals):
        raise ValueError("streaming payload contains duplicate proposal ids")
    for proposal in proposals:
        values = [float(proposal.proposal_score), float(proposal.response_energy)]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("streaming proposal scores/energy must be finite")
    required_ints = {
        "candidate_generated",
        "base_coordinate_conflict_rejected",
        "heap_offered",
        "candidate_examined",
        "heap_peak",
        "local_peak",
        "combined_peak",
        "combined_peak_bound",
        "global_cap",
        "per_module_cap",
        "forward_passes",
        "backward_passes",
    }
    missing = sorted(key for key in required_ints if key not in payload)
    if missing:
        raise ValueError(f"streaming payload missing fields: {missing}")
    receipt = {key: payload[key] for key in payload if key != "proposals"}
    if int(receipt["global_cap"]) != GLOBAL_CAP or int(receipt["per_module_cap"]) != PER_MODULE_CAP:
        raise ValueError("streaming payload cap mismatch")
    if int(receipt["forward_passes"]) != 1 or int(receipt["backward_passes"]) != 1:
        raise ValueError("streaming raw-anchor proposal must be exactly 1F1B")
    if int(receipt["combined_peak_bound"]) != GLOBAL_CAP + PER_MODULE_CAP:
        raise ValueError("streaming combined bound mismatch")
    if int(receipt["candidate_generated"]) != int(receipt["base_coordinate_conflict_rejected"]) + int(receipt["heap_offered"]):
        raise ValueError("streaming generated must equal conflicts plus heap_offered")
    if int(receipt["candidate_examined"]) != int(receipt["heap_offered"]):
        raise ValueError("streaming candidate_examined must equal heap_offered")
    if int(receipt["heap_peak"]) > GLOBAL_CAP or int(receipt["local_peak"]) > PER_MODULE_CAP:
        raise ValueError("streaming heap/local peak exceeds cap")
    if int(receipt["combined_peak"]) != int(receipt["heap_peak"]) + int(receipt["local_peak"]):
        raise ValueError("streaming combined_peak must equal heap_peak + local_peak")
    if not bool(receipt.get("combined_peak_bound_satisfied")):
        raise ValueError("streaming combined peak bound not satisfied")
    if "candidate_emitted" in receipt and int(receipt["candidate_emitted"]) != len(proposals):
        raise ValueError("streaming candidate_emitted must equal proposals length")
    if "candidate_emitted_count" in receipt and int(receipt["candidate_emitted_count"]) != len(proposals):
        raise ValueError("streaming candidate_emitted_count must equal proposals length")
    eligible = [str(item) for item in receipt.get("eligible_modules", [])]
    visited = [str(item) for item in receipt.get("visited_modules", [])]
    if not eligible:
        raise ValueError("streaming eligible_modules must be non-empty")
    if len(visited) != len(set(visited)):
        raise ValueError("streaming visited_modules must not contain duplicates")
    if len(visited) != len(eligible) or sorted(visited) != sorted(eligible):
        raise ValueError("streaming visited_modules must match eligible_modules exactly once")
    receipt["candidate_emitted"] = len(proposals)
    receipt["eligible_once_verified"] = True
    receipt["proposals_sha256"] = json_sha256([proposal.to_dict() for proposal in proposals])
    return proposals, receipt


def _with_anchor_scores(candidate: PackedTransport, scores: Sequence[float]) -> PackedTransport:
    if len(scores) != 2:
        raise ValueError("signed scores must have two folds")
    return replace(
        candidate,
        fold_linear=(float(scores[0]), float(scores[1])),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def root_candidates_with_scores(
    proposals: Sequence[PackedTransport],
    scores_by_id: Mapping[str, Sequence[float]],
) -> list[TransportCandidate]:
    result = []
    for proposal in proposals:
        if proposal.id not in scores_by_id:
            raise ValueError(f"signed score missing proposal id {proposal.id}")
        result.append(_with_anchor_scores(proposal, scores_by_id[proposal.id]).to_root_candidate())
    return result


def _finite_score_maps(scores_by_id: Mapping[str, Sequence[float]], ids: Sequence[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for candidate_id in ids:
        if candidate_id not in scores_by_id:
            raise ValueError(f"score map missing id {candidate_id}")
        row = [float(value) for value in scores_by_id[candidate_id]]
        if len(row) != 2 or any(not math.isfinite(value) for value in row):
            raise ValueError("score maps must contain finite two-fold scores")
        out[candidate_id] = row
    return out


def _selection_upper_bound(ids: Sequence[str], scores_by_id: Mapping[str, Sequence[float]]) -> float:
    return sum(max(float(scores_by_id[candidate_id][0]), float(scores_by_id[candidate_id][1])) for candidate_id in ids)


def _avg_nll(row: Mapping[str, Any]) -> float:
    if "average_nll" in row:
        return float(row["average_nll"])
    values = [float(item) for item in row["segment_nll"]]
    return sum(values) / len(values)


def _ppl(row: Mapping[str, Any]) -> float:
    return math.exp(_avg_nll(row))


def _validate_restore(label: str, receipt: Mapping[str, Any]) -> None:
    if receipt.get("verified_equal") is not True:
        raise RuntimeError(f"{label} restore was not verified_equal")


def _validate_score_receipt(label: str, receipt: Mapping[str, Any]) -> None:
    if int(receipt.get("forward_passes", -1)) != 2 or int(receipt.get("backward_passes", -1)) != 2:
        raise ValueError(f"{label} signed score receipt must be exactly 2F2B")


def _coord_pair(candidate: PackedTransport) -> tuple[tuple[str, int, int, int], tuple[str, int, int, int]]:
    return (
        (candidate.module, candidate.row, candidate.group, candidate.receiver_col),
        (candidate.module, candidate.row, candidate.group, candidate.supplier_col),
    )


def validate_selection_structure(
    labels: Mapping[str, Sequence[str]],
    *,
    candidates_by_id: Mapping[str, PackedTransport],
) -> dict[str, Any]:
    receipts: dict[str, Any] = {}
    for label, ids_raw in labels.items():
        if label == "anchor":
            continue
        ids = [str(item) for item in ids_raw]
        if len(ids) != DEFAULT_BUDGET or len(set(ids)) != DEFAULT_BUDGET:
            raise ValueError(f"{label} must contain exactly 128 unique transports")
        coords: list[tuple[str, int, int, int]] = []
        rows: set[tuple[str, int]] = set()
        for candidate_id in ids:
            if candidate_id not in candidates_by_id:
                raise ValueError(f"{label} candidate id not present in replay bank: {candidate_id}")
            candidate = candidates_by_id[candidate_id]
            root = candidate.to_root_candidate()
            if not root.fold_linear:
                root = replace(root, fold_linear=(0.0,), fold_lowrank_features=((0.0,),))
            validate_transport_candidate(root)
            rows.add((candidate.module, candidate.row))
            coords.extend(_coord_pair(candidate))
        if len(coords) != 2 * DEFAULT_BUDGET or len(set(coords)) != 2 * DEFAULT_BUDGET:
            raise ValueError(f"{label} must replay 256 unique code edits")
        receipts[label] = {
            "transport_count": len(ids),
            "integer_codes": len(coords),
            "unique_code_edits": len(set(coords)),
            "module_rows": len(rows),
            "geometry_valid": True,
        }
    return receipts


def aggregate_restore_verified(
    *,
    reached_restore: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> dict[str, Any]:
    receipts = calibration.get("_replay_receipts")
    if not isinstance(receipts, Mapping):
        return {"passed": False, "reason": "missing calibration replay receipts"}
    if set(receipts) != set(EXPECTED_CALIBRATION_LABELS):
        return {
            "passed": False,
            "reason": "calibration replay labels mismatch",
            "expected_labels": list(EXPECTED_CALIBRATION_LABELS),
            "actual_labels": sorted(str(label) for label in receipts),
        }
    details: dict[str, bool] = {"reached_base": reached_restore.get("verified_equal") is True}
    for label in EXPECTED_CALIBRATION_LABELS:
        payload = receipts[label]
        if not isinstance(payload, Mapping):
            details[str(label)] = False
            continue
        restore = payload.get("restore_receipt")
        details[str(label)] = isinstance(restore, Mapping) and restore.get("verified_equal") is True
    return {"passed": all(details.values()), "details": details}


def _strict_safe(ids: Sequence[str], scores_by_id: Mapping[str, Sequence[float]]) -> bool:
    return all(float(scores_by_id[item][0]) < -TOLERANCE and float(scores_by_id[item][1]) < -TOLERANCE for item in ids)


def _asre_four_endpoint_safe(asre_path: Mapping[str, Any]) -> bool:
    for row in asre_path.get("exchange_history", []):
        delta = row.get("four_delta", {}).get("flat")
        if delta is None:
            return False
        if not all(float(value) < -TOLERANCE for value in delta):
            return False
    return True


def _external_ids(patch_bundle: Mapping[str, Any], section: str) -> list[str]:
    patch = patch_bundle["patch"] if "patch" in patch_bundle else patch_bundle
    data = patch.get(section)
    if not isinstance(data, Mapping):
        raise ValueError(f"reference patch missing {section}")
    ids = [str(item) for item in data.get("transport_ids", [])]
    if len(ids) != DEFAULT_BUDGET or len(set(ids)) != DEFAULT_BUDGET:
        raise ValueError(f"reference patch {section} must contain 128 unique ids")
    return ids


def _external_candidates(patch_bundle: Mapping[str, Any], section: str) -> list[PackedTransport]:
    patch = patch_bundle["patch"] if "patch" in patch_bundle else patch_bundle
    data = patch.get(section)
    if not isinstance(data, Mapping):
        raise ValueError(f"reference patch missing {section}")
    return _candidate_rows_from_section(data)


def evaluate_gate(
    *,
    cold_result: Mapping[str, Any],
    asre_result: Mapping[str, Any],
    calibration: Mapping[str, Any],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    candidate_count: int,
    online_wall_seconds: float,
    historical_build_seconds: float,
    streaming_receipt: Mapping[str, Any],
    restore_status: Mapping[str, Any],
    structure_receipt: Mapping[str, Any],
    bcrse_structure_ok: bool,
    counts: Mapping[str, Any],
) -> dict[str, Any]:
    safe_ids = cold_result["controls"]["proposal_score_greedy_safe"]["transport_ids"]
    cold_ids = cold_result["selected_ids"]
    asre_path = asre_result["asre_path"]
    asre_ids = asre_path["final_transport_ids"]
    public_calibration = {label: row for label, row in calibration.items() if not str(label).startswith("_")}
    calibration_labels_exact = set(public_calibration) == set(EXPECTED_CALIBRATION_LABELS)
    averages = {label: _avg_nll(row) for label, row in public_calibration.items()}
    ppls = {label: _ppl(row) for label, row in public_calibration.items()}
    for label in EXPECTED_CALIBRATION_LABELS:
        averages.setdefault(label, math.inf)
        ppls.setdefault(label, math.inf)
    cold_u = _selection_upper_bound(cold_ids, anchor_scores_by_id)
    safe_u = _selection_upper_bound(safe_ids, anchor_scores_by_id)
    checks = {
        "streaming_caps_and_identities": bool(streaming_receipt.get("combined_peak_bound_satisfied"))
        and bool(streaming_receipt.get("eligible_once_verified"))
        and int(streaming_receipt.get("global_cap", -1)) == GLOBAL_CAP
        and int(streaming_receipt.get("per_module_cap", -1)) == PER_MODULE_CAP
        and int(streaming_receipt.get("candidate_emitted", -1)) == int(candidate_count),
        "calibration_labels_exact": calibration_labels_exact,
        "bcrse_structure_ok": bool(bcrse_structure_ok),
        "strict_safe_cold_base": _strict_safe(cold_ids, anchor_scores_by_id),
        "strict_safe_proposal_control": _strict_safe(safe_ids, anchor_scores_by_id),
        "cold_budget_conflict_bound": len(cold_ids) == DEFAULT_BUDGET
        and len(set(cold_ids)) == DEFAULT_BUDGET
        and cold_result.get("diagnostics", {}).get("exact_budget_satisfied") is True
        and cold_result.get("diagnostics", {}).get("row_coordinate_conflict_free") is True
        and cold_result.get("diagnostics", {}).get("bound_verified") is True,
        "safe_control_budget": len(safe_ids) == DEFAULT_BUDGET and len(set(safe_ids)) == DEFAULT_BUDGET,
        "exchange_count_positive": len(asre_path["exchange_history"]) > 0,
        "exchange_count_within_cap": 1 <= len(asre_path["exchange_history"]) <= ASRE_MAX_EXCHANGES,
        "asre_four_endpoint_safe": _asre_four_endpoint_safe(asre_path),
        "cold_u_le_safe_control_u": cold_u <= safe_u + 1e-15,
        "cold_base_not_worse_safe_control": averages["cold_base"] <= averages["proposal_score_greedy_safe"] + 1e-15,
        "cold_asre_strictly_better_cold": averages["cold_asre"] < averages["cold_base"],
        "cold_asre_not_worse_safe_control": averages["cold_asre"] <= averages["proposal_score_greedy_safe"] + 1e-15,
        "cold_asre_strictly_better_anchor": averages["cold_asre"] < averages["anchor"],
        "cold_asre_within_inherited_pex": ppls["cold_asre"] <= ppls["inherited_pex"] * 1.01,
        "cold_asre_within_old_asre": ppls["cold_asre"] <= ppls["old_asre"] * 1.02,
        "final_budget_unique": len(asre_ids) == DEFAULT_BUDGET and len(set(asre_ids)) == DEFAULT_BUDGET,
        "final_256_edits_structure": all(
            receipt.get("integer_codes") == 2 * DEFAULT_BUDGET and receipt.get("unique_code_edits") == 2 * DEFAULT_BUDGET
            for label, receipt in structure_receipt.items()
            if label != "anchor"
        ),
        "same_bank_closure": all(candidate_id in anchor_scores_by_id for candidate_id in asre_ids),
        "restore_verified": bool(restore_status.get("passed")),
        "no_fallback_16k_checkpoint_audit": int(counts.get("candidate_bank_16k_reads", -1)) == 0
        and int(counts.get("checkpoint_exports", -1)) == 0
        and counts.get("fallback_used") is False
        and counts.get("audit_accessed") is False,
        "candidate_count_in_range": DEFAULT_BUDGET <= int(candidate_count) <= DEFAULT_MAX_CANDIDATE_COUNT,
        "online_wall_under_historical": float(online_wall_seconds) < float(historical_build_seconds),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "averages_nll": averages,
        "ppl": ppls,
        "cold_u": cold_u,
        "proposal_score_greedy_safe_u": safe_u,
        "online_wall_seconds": float(online_wall_seconds),
        "historical_build_seconds": float(historical_build_seconds),
        "restore_status": dict(restore_status),
    }


def run_pilot(config: PilotConfig, hooks: PilotHooks, state: dict[str, Any] | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    state = state if state is not None else {}
    state["phase"] = "start"
    state["restore_status"] = "not_started"
    timing: dict[str, float] = {}
    phase_started = started

    def set_phase(name: str) -> None:
        nonlocal phase_started
        now = time.perf_counter()
        if state.get("phase"):
            timing[str(state["phase"])] = timing.get(str(state["phase"]), 0.0) + (now - phase_started)
        state["phase"] = name
        phase_started = now

    if config.output.exists():
        raise FileExistsError(config.output)
    if config.budget != DEFAULT_BUDGET or config.max_candidate_count != DEFAULT_MAX_CANDIDATE_COUNT:
        raise ValueError("SCST runner budget/cap must match frozen protocol constants")
    phase_order: list[str] = []
    set_phase("source_hash_preflight")
    hashes = verify_protocol_and_core_hashes()
    phase_order.append("source_hash_preflight")
    set_phase("input_hash_preflight")
    static_hashes = verify_static_inputs(config)
    phase_order.append("input_hash_preflight")
    set_phase("cuda_gate")
    device = require_single_cuda_device(config.max_cuda_memory_gib)
    phase_order.append("cuda_gate")

    set_phase("model_load")
    model = hooks.load_model(config)
    modules = hooks.runtime_modules(model)
    construction_inputs = hooks.load_construction_inputs(config.construction_inputs)
    phase_order.append("model_loaded")

    set_phase("streaming")
    streaming_payload = hooks.collect_proposals(
        model,
        modules,
        construction_inputs,
        torch.device(device),
        endpoints=ENDPOINTS_PER_SIGN,
        per_module_cap=PER_MODULE_CAP,
        global_cap=GLOBAL_CAP,
        allowed_suffixes=ALLOWED_MODULE_SUFFIXES,
        base_candidates=None,
    )
    phase_order.append("raw_anchor_streaming_1f1b")
    proposals, streaming_receipt = normalize_streaming_payload(streaming_payload)
    proposal_ids = [proposal.id for proposal in proposals]
    if len(proposals) < DEFAULT_BUDGET:
        raise RuntimeError("streaming bank emitted fewer than 128 proposals")

    set_phase("anchor_score")
    anchor_score_receipt = hooks.collect_signed_scores(
        "anchor",
        model=model,
        modules=modules,
        candidates=proposals,
        input_path=config.construction_inputs,
        expected_forward_passes=2,
        expected_backward_passes=2,
    )
    phase_order.append("anchor_scores_2f2b")
    _validate_score_receipt("anchor", anchor_score_receipt)
    anchor_scores_by_id = _finite_score_maps(anchor_score_receipt["scores_by_id"], proposal_ids)
    root_bank = root_candidates_with_scores(proposals, anchor_scores_by_id)
    proposal_scores_by_id = {proposal.id: float(proposal.proposal_score) for proposal in proposals}

    set_phase("cold_cpu")
    cold_result = build_cold_start_base(
        root_bank,
        anchor_scores_by_id=anchor_scores_by_id,
        proposal_scores_by_id=proposal_scores_by_id,
        budget=DEFAULT_BUDGET,
        max_candidate_count=DEFAULT_MAX_CANDIDATE_COUNT,
        tolerance=TOLERANCE,
    )
    cold_ids = [str(item) for item in cold_result["selected_ids"]]
    phase_order.append("cold_base_frozen")

    set_phase("reached_score")
    base_score_receipt: Mapping[str, Any] | None = None
    base_score_receipt = hooks.collect_signed_scores(
        "reached_base",
        model=model,
        modules=modules,
        candidates=proposals,
        base_ids=cold_ids,
        input_path=config.construction_inputs,
        expected_forward_passes=2,
        expected_backward_passes=2,
    )
    phase_order.append("reached_scores_2f2b")
    _validate_restore("cold_base_reached_score", base_score_receipt.get("restore_receipt", {}))
    state["restore_status"] = {"reached_base": base_score_receipt.get("restore_receipt", {})}
    _validate_score_receipt("reached_base", base_score_receipt)
    base_scores_by_id = _finite_score_maps(base_score_receipt["scores_by_id"], proposal_ids)

    set_phase("asre_cpu")
    asre_result = run_cold_start_asre(
        root_bank,
        cold_base_ids=cold_ids,
        anchor_scores_by_id=anchor_scores_by_id,
        base_scores_by_id=base_scores_by_id,
        exact_budget=DEFAULT_BUDGET,
        max_candidate_count=DEFAULT_MAX_CANDIDATE_COUNT,
        max_exchanges=ASRE_MAX_EXCHANGES,
        tolerance=TOLERANCE,
    )
    phase_order.append("same_bank_asre_frozen")
    cold_hash = json_sha256(cold_result)
    asre_hash = json_sha256(asre_result)
    frozen_before_reference = {
        "cold_core_receipt_sha256": cold_hash,
        "asre_path_sha256": asre_hash,
        "phase_order_before_reference": list(phase_order),
        "reference_patch_loaded_after_cold_selection": True,
    }

    set_phase("patch_verify_read")
    reference_hashes = verify_reference_patch_inputs(config)
    static_hashes.update(reference_hashes)
    patch_bundle = hooks.load_reference_patch(config.reference_patch, config.reference_patch_receipt)
    phase_order.append("reference_patch_loaded")
    patch_payload = patch_bundle["patch"] if "patch" in patch_bundle else patch_bundle
    patch_receipt = patch_bundle.get("receipt", {}) if isinstance(patch_bundle, Mapping) else {}
    for key in ("source_manifest_sha256", "input_manifest_sha256"):
        if key in patch_payload and patch_payload[key] != static_hashes[key]:
            raise ValueError(f"reference patch {key} mismatch")
        if key in patch_receipt and patch_receipt[key] != static_hashes[key]:
            raise ValueError(f"reference patch receipt {key} mismatch")
    inherited_ids = _external_ids(patch_bundle, "base_k0")
    old_asre_ids = _external_ids(patch_bundle, "old_asre_k16")
    inherited_candidates = _external_candidates(patch_bundle, "base_k0")
    old_asre_candidates = _external_candidates(patch_bundle, "old_asre_k16")
    candidates_by_id = _merge_candidate_maps(proposals, inherited_candidates, old_asre_candidates)

    labels = {
        "anchor": [],
        "proposal_score_greedy_safe": cold_result["controls"]["proposal_score_greedy_safe"]["transport_ids"],
        "cold_base": cold_ids,
        "cold_asre": asre_result["asre_path"]["final_transport_ids"],
        "inherited_pex": inherited_ids,
        "old_asre": old_asre_ids,
    }
    set_phase("structure")
    structure_receipt = validate_selection_structure(labels, candidates_by_id=candidates_by_id)
    bcrse_structure = hooks.validate_replay_structure(
        model=model,
        labels=labels,
        candidates_by_id=candidates_by_id,
    )
    if bcrse_structure.get("ok") is not True:
        raise ValueError(f"bcrse structure validation failed: {bcrse_structure}")
    phase_order.append("structure_verified")

    set_phase("calibration")
    calibration = hooks.evaluate_calibration(
        model=model,
        modules=modules,
        calibration_inputs=config.calibration_inputs,
        labels=labels,
        candidates_by_id=candidates_by_id,
        restore_required=True,
    )
    phase_order.append("calibration_replay")
    restore_status = aggregate_restore_verified(
        reached_restore=base_score_receipt.get("restore_receipt", {}),
        calibration=calibration,
    )
    state["restore_status"] = restore_status
    online_wall = time.perf_counter() - started
    construction_selection_wall = sum(
        timing.get(name, 0.0)
        for name in ("streaming", "anchor_score", "cold_cpu", "reached_score", "asre_cpu")
    )
    counts = {
        "streaming_forward_passes": int(streaming_receipt["forward_passes"]),
        "streaming_backward_passes": int(streaming_receipt["backward_passes"]),
        "anchor_score_forward_passes": int(anchor_score_receipt.get("forward_passes", 2)),
        "anchor_score_backward_passes": int(anchor_score_receipt.get("backward_passes", 2)),
        "reached_score_forward_passes": int(base_score_receipt.get("forward_passes", 2)),
        "reached_score_backward_passes": int(base_score_receipt.get("backward_passes", 2)),
        "calibration_forward_passes": int(calibration.get("_forward_counts", {}).get("physical_model_forwards", 0))
        if isinstance(calibration, dict)
        else 0,
        "candidate_count": len(proposals),
        "candidate_bank_16k_reads": 0,
        "checkpoint_exports": 0,
        "fallback_used": False,
        "audit_accessed": False,
    }
    gate = evaluate_gate(
        cold_result=cold_result,
        asre_result=asre_result,
        calibration=calibration,
        anchor_scores_by_id=anchor_scores_by_id,
        candidate_count=len(proposals),
        online_wall_seconds=construction_selection_wall,
        historical_build_seconds=float(MODEL_BINDINGS[config.model_key]["historical_build_seconds"]),
        streaming_receipt=streaming_receipt,
        restore_status=restore_status,
        structure_receipt=structure_receipt,
        bcrse_structure_ok=bcrse_structure.get("ok") is True,
        counts=counts,
    )
    set_phase("write_outputs")
    timing[str(state["phase"])] = timing.get(str(state["phase"]), 0.0) + (time.perf_counter() - phase_started)
    result = {
        "protocol": PROTOCOL,
        "protocol_report": str(PROTOCOL_REPORT),
        "model_key": config.model_key,
        "anchor": config.anchor,
        "source_hashes": hashes,
        "static_hashes": static_hashes,
        "device": {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "logical_device": device},
        "streaming_candidates": [proposal.to_dict() for proposal in proposals],
        "streaming_receipt": streaming_receipt,
        "anchor_scores_by_id": anchor_scores_by_id,
        "reached_scores_by_id": base_scores_by_id,
        "cold_core_result": cold_result,
        "cold_core_receipt": cold_result["receipt"],
        "asre_result": asre_result,
        "asre_path": asre_result["asre_path"],
        "external_binding": {
            "reference_patch_sha256": static_hashes["reference_patch_sha256"],
            "reference_patch_receipt_sha256": static_hashes["reference_patch_receipt_sha256"],
            "inherited_pex_ids_sha256": json_sha256(inherited_ids),
            "old_asre_ids_sha256": json_sha256(old_asre_ids),
        },
        "structure_apply_restore": {
            "reached_apply_receipts": base_score_receipt.get("apply_receipts", []),
            "reached_restore_receipt": base_score_receipt.get("restore_receipt", {}),
            "calibration_replay_receipts": calibration.get("_replay_receipts", {}),
            "restore_verified": bool(restore_status.get("passed")),
            "restore_status": restore_status,
            "structure_receipt": structure_receipt,
            "bcrse_structure_ok": bcrse_structure.get("ok") is True,
            "bcrse_structure_receipt": bcrse_structure,
        },
        "calibration": calibration,
        "gate": gate,
        "counts": counts,
        "timing_seconds": {
            "online_wall": online_wall,
            "online_construction_selection": construction_selection_wall,
            **timing,
            "main_construction_fixed_fb": "5F5B",
        },
        "peak_memory": {
            "cuda_max_memory_allocated_bytes": int(hooks.max_memory_allocated()),
        },
        "phase_order": phase_order,
        "phase_order_evidence": frozen_before_reference,
        "audit_accessed": False,
        "candidate_bank_16k_reads": 0,
        "checkpoint_exports": 0,
        "inherited_fallback": False,
    }
    write_outputs(config.output, result)
    return result


def write_outputs(output: Path, result: Mapping[str, Any]) -> None:
    output.mkdir(parents=False, exist_ok=False)
    result_path = output / "result.json"
    receipt_path = output / "receipt.json"
    summary_path = output / "summary.json"
    write_json(result_path, result)
    receipt = {
        "protocol": PROTOCOL,
        "result_sha256": sha256_file(result_path),
        "audit_accessed": False,
        "candidate_bank_16k_reads": 0,
        "checkpoint_exports": 0,
        "written_at": utc_now(),
    }
    write_json(receipt_path, receipt)
    summary = {
        "protocol": PROTOCOL,
        "passed": bool(result["gate"]["passed"]),
        "result_sha256": sha256_file(result_path),
        "receipt_sha256": sha256_file(receipt_path),
        "result": str(result_path),
        "receipt": str(receipt_path),
    }
    write_json(summary_path, summary)


def write_failure_sibling(
    output: Path,
    phase: str,
    exc: BaseException,
    *,
    hashes: Mapping[str, Any] | None = None,
    wall_seconds: float | None = None,
    restore_status: Any = "unknown",
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_name(f"{output.name}_failure_{timestamp()}.json")
    suffix = 0
    while path.exists():
        suffix += 1
        path = output.with_name(f"{output.name}_failure_{timestamp()}_{suffix}.json")
    write_json(
        path,
        {
            "protocol": PROTOCOL,
            "phase": phase,
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "wall_seconds": wall_seconds,
            "hashes": dict(hashes or {}),
            "audit_accessed": False,
            "candidate_bank_16k_reads": 0,
            "checkpoint_exports": 0,
            "restore_status": restore_status,
            "written_at": utc_now(),
        },
    )
    return path


def command_run(args: argparse.Namespace, hooks: PilotHooks | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config = PilotConfig(
        model_key=str(args.model_key),
        anchor=str(args.anchor),
        source_manifest=Path(args.source_manifest),
        input_manifest=Path(args.input_manifest),
        construction_inputs=Path(args.construction_inputs),
        calibration_inputs=Path(args.calibration_inputs),
        reference_patch=Path(args.reference_patch),
        reference_patch_receipt=Path(args.reference_patch_receipt),
        output=Path(args.output),
        loader=str(getattr(args, "loader", "transformers")),
        backend=str(getattr(args, "backend", "torch")),
        max_cuda_memory_gib=getattr(args, "max_cuda_memory_gib", None),
    )
    hashes: dict[str, Any] = {}
    state: dict[str, Any] = {"phase": "init", "restore_status": "not_started"}
    try:
        hashes = source_hashes()
        return run_pilot(config, hooks or PilotHooks(), state=state)
    except BaseException as exc:
        write_failure_sibling(
            config.output,
            str(state.get("phase", "run")),
            exc,
            hashes=hashes,
            wall_seconds=time.perf_counter() - started,
            restore_status=state.get("restore_status"),
        )
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model-key", choices=sorted(MODEL_BINDINGS), required=True)
    run.add_argument("--anchor", required=True)
    run.add_argument("--source-manifest", required=True)
    run.add_argument("--input-manifest", required=True)
    run.add_argument("--construction-inputs", required=True)
    run.add_argument("--calibration-inputs", required=True)
    run.add_argument("--reference-patch", required=True)
    run.add_argument("--reference-patch-receipt", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--loader", default="transformers")
    run.add_argument("--backend", default="torch")
    run.add_argument("--max-cuda-memory-gib", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "run":
        command_run(args)
    else:  # pragma: no cover
        raise ValueError(args.cmd)


if __name__ == "__main__":  # pragma: no cover
    main()
