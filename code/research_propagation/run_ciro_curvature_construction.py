"""Construction-only full-model beta calibration runner for CIRO curvature roots.

This runner currently supports the CIRO-V3 curvature streaming collector.  V4/V5
collector integrations are intentionally out of scope for this runner.

The runner never writes candidate checkpoints or patched model checkpoints.
Each round validates a selected128 packed-code root set against the deployed
packed integer tensors, freezes that selection to disk, replays it once on the
same construction batch, restores qweights in ``finally``, and updates the two
global CIRO betas from construction data only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.certified_implicit_root_oracle import _legacy_transport_id, _stable_pair_id
from research_propagation.ciro_curvature_calibration import calibration_iteration
from research_propagation.collect_ciro_curvature_rmq import batched_curvature_w3_g128_row_chunk_oracle_rmq
from research_propagation.collect_ciro_curvature_twofold_streaming import (
    collect_ciro_curvature_twofold_streaming_roots,
)
from research_propagation.collect_ciro_twofold_streaming import per_lane_causal_mean_nll
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.select_activation_quotient_code_transport import (
    bf16_code_value,
    unpack_module_quant_state,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


PROTOCOL = "ciro_curvature_construction_only_runner_v2"
EXACT_INPUT_SHAPE = (2, 2048)
EXACT_BUDGET = 128
DEFAULT_GROUP_SIZE = 128
PRODUCTION_PACKED_MODULE_COUNT = 252
DEFAULT_MAX_CUDA_GIB = 70.0


ModelLoader = Callable[[], torch.nn.Module]
ModuleResolver = Callable[[torch.nn.Module], Mapping[str, torch.nn.Module]]
Collector = Callable[..., Mapping[str, Any]]
QuantStateLoader = Callable[..., Mapping[str, torch.Tensor]]
PeakMemoryReader = Callable[[torch.device], int | None]


@dataclass(frozen=True)
class ConstructionRunConfig:
    """Runtime config without any audit/test-set interface."""

    output_dir: Path
    device: torch.device | str = "cpu"
    row_chunk: int = 64
    expected_group_size: int = DEFAULT_GROUP_SIZE
    expected_module_names: tuple[str, ...] | None = None
    expected_module_count: int | None = None
    preflight_only: bool = False
    max_cuda_gib: float | None = None


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    payload = cpu.numpy().tobytes()
    header = json.dumps(
        {"shape": list(cpu.shape), "dtype": str(cpu.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(header + payload).hexdigest()


def json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash_closure() -> dict[str, Any]:
    """Bind protocol plus all source files that define construction semantics."""

    paths = {
        "runner": Path(__file__),
        "collector": Path(collect_ciro_curvature_twofold_streaming_roots.__code__.co_filename),
        "streaming_selector": Path(StreamingCurvatureTopB.__init__.__code__.co_filename),
        "calibration": Path(calibration_iteration.__code__.co_filename),
        "v3_oracle": Path(batched_curvature_w3_g128_row_chunk_oracle_rmq.__code__.co_filename),
        "packer": Path(pack_weight_codes.__code__.co_filename),
        "canonical_quant_state": Path(unpack_module_quant_state.__code__.co_filename),
        "qzero_helper": Path(_unpack_zero_codes.__code__.co_filename),
        "loader": Path(load_checkpoint.__code__.co_filename),
    }
    test_path = Path(__file__).parent / "tests" / "test_run_ciro_curvature_construction.py"
    if test_path.exists():
        paths["test"] = test_path
    return {
        "protocol": PROTOCOL,
        "files": {name: file_sha256(path) for name, path in paths.items()},
    }


def source_hashes() -> dict[str, str]:
    return dict(source_hash_closure()["files"])


def validate_expected_hashes(expected_hashes: Mapping[str, Any] | None) -> dict[str, Any]:
    closure = source_hash_closure()
    if not expected_hashes:
        return closure
    allowed_top_keys = {"protocol", "files", "model_identity"}
    actual_top_keys = set(expected_hashes)
    if not {"protocol", "files"}.issubset(actual_top_keys) or not actual_top_keys.issubset(allowed_top_keys):
        raise ValueError(
            "expected hash closure must contain exact protocol/files keys plus optional model_identity; "
            f"missing={sorted({'protocol', 'files'} - actual_top_keys)}, "
            f"extra={sorted(actual_top_keys - allowed_top_keys)}"
        )
    if expected_hashes["protocol"] != PROTOCOL:
        raise ValueError("expected protocol hash closure mismatch")
    expected_files = expected_hashes["files"]
    expected_keys = set(str(key) for key in expected_files)
    actual_keys = set(closure["files"])
    if expected_keys != actual_keys:
        raise ValueError(
            "source hash key set mismatch before model load: "
            f"missing={sorted(actual_keys - expected_keys)}, extra={sorted(expected_keys - actual_keys)}"
        )
    mismatches = {}
    for name, expected in expected_files.items():
        actual = closure["files"].get(str(name))
        if actual != expected:
            mismatches[str(name)] = {"expected": expected, "actual": actual}
    if mismatches:
        raise ValueError(f"source hash mismatch before model load: {mismatches}")
    return closure


def validate_construction_input(input_ids: torch.Tensor) -> None:
    if tuple(input_ids.shape) != EXACT_INPUT_SHAPE:
        raise ValueError("CIRO construction runner requires exact input_ids shape [2, 2048]")
    if input_ids.dtype not in (torch.int32, torch.int64, torch.long):
        raise ValueError("input_ids must be integer typed")


def preflight_construction_identity(
    input_ids: torch.Tensor,
    *,
    expected_hashes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Static preflight that does not load a model or touch CUDA."""

    validate_construction_input(input_ids)
    closure = validate_expected_hashes(expected_hashes)
    return {
        "protocol": PROTOCOL,
        "preflight_only": True,
        "input": {
            "shape": list(input_ids.shape),
            "dtype": str(input_ids.dtype),
            "sha256": tensor_sha256(input_ids),
        },
        "source_hash_closure": closure,
        "source_hashes": closure["files"],
    }


def freeze_model_parameters(model: torch.nn.Module) -> int:
    count = 0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        count += 1
    return count


def resolve_packed_universe(
    model: torch.nn.Module,
    module_resolver: ModuleResolver | None,
    expected_module_names: Sequence[str] | None,
) -> dict[str, torch.nn.Module]:
    modules = dict(module_resolver(model) if module_resolver is not None else _default_packed_modules(model))
    if not modules:
        raise ValueError("packed module universe is empty")
    duplicate_ids: dict[int, str] = {}
    for name, module in modules.items():
        if not hasattr(module, "qweight"):
            raise ValueError(f"module {name} is not a packed qweight module")
        module_id = id(module)
        if module_id in duplicate_ids:
            raise ValueError(
                f"packed module universe aliases one physical module: {duplicate_ids[module_id]}, {name}"
            )
        duplicate_ids[module_id] = name
    if expected_module_names is not None:
        expected = {str(name) for name in expected_module_names}
        actual = set(modules)
        if actual != expected:
            raise ValueError(
                "packed module universe mismatch: "
                f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
            )
    return modules


def validate_runtime_quant_modules(
    modules: Mapping[str, torch.nn.Module],
    *,
    exact_count: int = PRODUCTION_PACKED_MODULE_COUNT,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    quant_state_loader: QuantStateLoader = unpack_module_quant_state,
) -> dict[str, Any]:
    if len(modules) != exact_count:
        raise ValueError(f"runtime packed module universe must contain exact{exact_count} modules")
    for name, module in sorted(modules.items()):
        state = quant_state_loader(module, expected_group_size=expected_group_size)
        for key in ("codes", "zeros", "scales"):
            if key not in state:
                raise ValueError(f"canonical quant state for {name} missing {key}")
        if state["codes"].dtype not in (torch.int32, torch.int64, torch.long):
            raise ValueError(f"canonical quant state for {name} has non-integer codes")
    return {"exact_count": exact_count, "validated": True, "module_count": len(modules)}


def _default_packed_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}


def model_dir_identity(model_dir: Path) -> dict[str, Any]:
    """Lightweight checkpoint identity without reading large weight payloads."""

    small_names = {
        "config.json",
        "generation_config.json",
        "quant_config.json",
        "quantize_config.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    }
    small_files = {}
    for name in sorted(small_names):
        path = model_dir / name
        if path.exists() and path.is_file():
            small_files[name] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    safetensors = []
    for path in sorted(model_dir.glob("*.safetensors")):
        stat = path.stat()
        safetensors.append({"path": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    payload = {"model_dir": str(model_dir), "small_files": small_files, "safetensors": safetensors}
    return {**payload, "identity_sha256": json_sha256(payload)}


def validate_expected_model_identity(model_dir: Path, expected_hashes: Mapping[str, Any] | None) -> dict[str, Any]:
    identity = model_dir_identity(model_dir)
    if expected_hashes and "model_identity" in expected_hashes:
        expected = expected_hashes["model_identity"]
        if expected != identity:
            raise ValueError("model identity mismatch before model load")
    return identity


def runtime_model_identity(model: torch.nn.Module, modules: Mapping[str, torch.nn.Module]) -> dict[str, Any]:
    config = getattr(model, "config", None)
    config_payload = {}
    if config is not None:
        for key in ("model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size"):
            if hasattr(config, key):
                value = getattr(config, key)
                if isinstance(value, (str, int, float, bool, list, tuple, type(None))):
                    config_payload[key] = value
    payload = {
        "model_class": type(model).__qualname__,
        "config": config_payload,
        "packed_module_names": sorted(modules),
    }
    return {**payload, "identity_sha256": json_sha256(payload)}


def selected_to_serializable(selected: Sequence[Any]) -> list[dict[str, Any]]:
    return [root.to_dict() for root in selected]


def _finite_pair(values: Sequence[float], *, label: str) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError(f"{label} must contain two construction folds")
    parsed = (float(values[0]), float(values[1]))
    if any(not math.isfinite(value) for value in parsed):
        raise ValueError(f"{label} must be finite")
    return parsed


def _validate_root_scores(root: Any, betas: tuple[float, float]) -> None:
    linear = _finite_pair(root.fold_linear, label="fold_linear")
    raw_d = _finite_pair(root.fold_quadratic_energy, label="fold_quadratic_energy")
    penalty = _finite_pair(root.fold_penalty, label="fold_penalty")
    majorized = _finite_pair(root.fold_majorized, label="fold_majorized")
    if any(value < 0.0 for value in raw_d):
        raise ValueError("root rawD/quadratic energy must be nonnegative")
    for fold in range(2):
        if not math.isclose(penalty[fold], betas[fold] * raw_d[fold], rel_tol=2e-6, abs_tol=1e-9):
            raise ValueError("root penalty is inconsistent with current beta and rawD")
        if not math.isclose(majorized[fold], linear[fold] + penalty[fold], rel_tol=2e-6, abs_tol=1e-9):
            raise ValueError("root majorized score is not strict-safe linear+penalty")
    if not (majorized[0] < 0.0 and majorized[1] < 0.0):
        raise ValueError("root strict-safe gate requires both majorized folds to be negative")
    robust = float(root.robust_cost)
    mean = float(root.mean_cost)
    if not math.isfinite(robust) or not math.isfinite(mean):
        raise ValueError("root costs must be finite")
    if not math.isclose(robust, max(majorized), rel_tol=2e-6, abs_tol=1e-9):
        raise ValueError("root robust_cost must equal max majorized fold")
    if not math.isclose(mean, sum(majorized) / 2.0, rel_tol=2e-6, abs_tol=1e-9):
        raise ValueError("root mean_cost must equal average majorized fold")


def _validate_roots_for_replay(
    modules: Mapping[str, torch.nn.Module],
    selected: Sequence[Any],
    *,
    betas: tuple[float, float],
    expected_group_size: int,
    quant_state_loader: QuantStateLoader,
) -> dict[str, dict[str, torch.Tensor]]:
    if len(selected) != EXACT_BUDGET:
        raise ValueError("CIRO construction replay requires exact selected128 budget")
    rows: set[tuple[str, int]] = set()
    ids: set[str] = set()
    states: dict[str, dict[str, torch.Tensor]] = {}
    for root in selected:
        if root.module not in modules:
            raise ValueError(f"selected root references missing packed module {root.module}")
        expected_id = _legacy_transport_id(
            root.module,
            int(root.row),
            int(root.group),
            int(root.receiver_col),
            int(root.supplier_col),
        )
        expected_stable_id = _stable_pair_id(
            root.module,
            int(root.row),
            int(root.group),
            float(root.delta),
            int(root.receiver_col),
            int(root.supplier_col),
        )
        if str(root.id) != expected_id or str(root.stable_pair_id) != expected_stable_id:
            raise ValueError("root canonical legacy/stable id mismatch")
        if str(root.id) in ids:
            raise ValueError("selection contains duplicate root id")
        ids.add(str(root.id))
        if (root.module, int(root.row)) in rows:
            raise ValueError("selection contains more than one root for one module row")
        rows.add((root.module, int(root.row)))
        _validate_root_scores(root, betas)
        if root.module not in states:
            states[root.module] = dict(
                quant_state_loader(modules[root.module], expected_group_size=expected_group_size)
            )
        state = states[root.module]
        codes, scales, zeros = state["codes"], state["scales"], state["zeros"]
        for col_name in ("receiver_col", "supplier_col"):
            col = int(getattr(root, col_name))
            if col // expected_group_size != int(root.group):
                raise ValueError(f"{col_name} is outside frozen root group")
        if int(root.receiver_col) == int(root.supplier_col):
            raise ValueError("root receiver and supplier endpoints must be distinct")
        inside = (
            0 <= int(root.row) < codes.shape[0]
            and 0 <= int(root.receiver_col) < codes.shape[1]
            and 0 <= int(root.supplier_col) < codes.shape[1]
        )
        if not inside:
            raise ValueError("root coordinate is outside qweight code tensor")
        recv_code = int(codes[root.row, root.receiver_col])
        send_code = int(codes[root.row, root.supplier_col])
        recv_new = recv_code + 1
        send_new = send_code - 1
        if not (0 <= recv_new <= 7 and 0 <= send_new <= 7):
            raise ValueError("root replay violates W3 code box")
        scale = scales[root.row, root.group]
        zero = zeros[root.row, root.group]
        recv_delta = bf16_code_value(scale, zero, recv_new) - bf16_code_value(scale, zero, recv_code)
        send_delta = bf16_code_value(scale, zero, send_new) - bf16_code_value(scale, zero, send_code)
        if recv_delta != float(root.delta) or send_delta != -float(root.delta):
            raise ValueError("root actual BF16 code delta differs from frozen delta")
    return states


def validate_selected_roots_for_replay(
    modules: Mapping[str, torch.nn.Module],
    selected: Sequence[Any],
    *,
    betas: tuple[float, float],
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    quant_state_loader: QuantStateLoader = unpack_module_quant_state,
) -> dict[str, dict[str, torch.Tensor]]:
    return _validate_roots_for_replay(
        modules,
        selected,
        betas=betas,
        expected_group_size=expected_group_size,
        quant_state_loader=quant_state_loader,
    )


def apply_selected_roots(
    modules: Mapping[str, torch.nn.Module],
    selected: Sequence[Any],
    *,
    betas: tuple[float, float] = (0.0, 0.0),
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    quant_state_loader: QuantStateLoader = unpack_module_quant_state,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Apply selected roots directly to qweight tensors with all-or-nothing restore."""

    states = validate_selected_roots_for_replay(
        modules,
        selected,
        betas=betas,
        expected_group_size=expected_group_size,
        quant_state_loader=quant_state_loader,
    )
    originals: dict[str, torch.Tensor] = {}
    try:
        by_module: dict[str, list[Any]] = {}
        for root in selected:
            by_module.setdefault(root.module, []).append(root)
        with torch.no_grad():
            for module_name, roots in by_module.items():
                module = modules[module_name]
                codes = states[module_name]["codes"].clone()
                originals[module_name] = module.qweight.detach().cpu().clone()
                for root in roots:
                    codes[root.row, root.receiver_col] += 1
                    codes[root.row, root.supplier_col] -= 1
                if int(codes.min()) < 0 or int(codes.max()) > 7:
                    raise ValueError("root replay violates W3 code box")
                module.qweight.copy_(pack_weight_codes(codes).to(module.qweight.device))
        return originals, {
            "applied": True,
            "selected_roots": len(selected),
            "qweight_tensors_touched": len(originals),
            "integer_codes_touched": 2 * len(selected),
        }
    except Exception:
        restore_selected_roots(modules, originals)
        raise


def restore_selected_roots(
    modules: Mapping[str, torch.nn.Module],
    originals: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    with torch.no_grad():
        for name, tensor in originals.items():
            modules[name].qweight.copy_(tensor.to(modules[name].qweight.device))
            if not torch.equal(modules[name].qweight.detach().cpu(), tensor):
                raise RuntimeError(f"qweight restore failed for {name}")
    return {"qweight_tensors_restored": len(originals), "verified_equal": True}


def forward_twofold_nll(model: torch.nn.Module, input_ids: torch.Tensor, device: torch.device) -> tuple[list[float], float]:
    started = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids.to(device), use_cache=False).logits
        nll = per_lane_causal_mean_nll(logits, input_ids.to(device))
    return [float(value) for value in nll.detach().cpu().tolist()], time.perf_counter() - started


def _exclusive_write_json(path: Path, payload: Any) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(encoded)
        handle.write(b"\n")


def _write_failure_receipt(
    output_path: Path,
    *,
    phase: str,
    error: BaseException,
    primary_error: BaseException | None,
    apply_started: bool,
    restore_receipt: Mapping[str, Any] | None,
    round_selection_written: bool,
    official_freeze_written: bool,
) -> None:
    if not output_path.exists():
        return
    payload = {
        "protocol": PROTOCOL,
        "status": "failure",
        "phase": phase,
        "exception_type": type(error).__name__,
        "exception": str(error),
        "primary_exception_type": None if primary_error is None else type(primary_error).__name__,
        "primary_exception": None if primary_error is None else str(primary_error),
        "apply_started": apply_started,
        "restore_receipt": dict(restore_receipt or {}),
        "restore_failed": bool((restore_receipt or {}).get("restore_failed", False)),
        "restore_exception_type": (restore_receipt or {}).get("restore_exception_type"),
        "restore_exception": (restore_receipt or {}).get("restore_exception"),
        "round_selection_written": round_selection_written,
        "official_freeze_written": official_freeze_written,
        "freeze_success": official_freeze_written,
        "audit_interface_present": False,
        "audit": False,
    }
    _exclusive_write_json(output_path / "failure_receipt.json", payload)


def _restore_failure_receipt(
    modules: Mapping[str, torch.nn.Module],
    originals: Mapping[str, torch.Tensor],
    error: BaseException,
) -> dict[str, Any]:
    restored = 0
    for name, tensor in originals.items():
        module = modules.get(name)
        if module is not None and torch.equal(module.qweight.detach().cpu(), tensor):
            restored += 1
    return {
        "qweight_tensors_restored": restored,
        "qweight_tensors_expected": len(originals),
        "verified_equal": False,
        "restore_failed": True,
        "restore_exception_type": type(error).__name__,
        "restore_exception": str(error),
    }


def restore_selected_roots_with_receipt(
    modules: Mapping[str, torch.nn.Module],
    originals: Mapping[str, torch.Tensor],
) -> tuple[dict[str, Any], BaseException | None]:
    try:
        return restore_selected_roots(modules, originals), None
    except Exception as error:
        return _restore_failure_receipt(modules, originals, error), error


def _collector_counts(iterations: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "collector_forward_passes": sum(int(row.get("collector_forward_passes", 0)) for row in iterations),
        "collector_backward_passes": sum(int(row.get("collector_backward_passes", 0)) for row in iterations),
        "replay_forward_passes": sum(1 for row in iterations if row.get("replay_nll") is not None),
    }


def _required_int(value: Any, *, label: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"collector {label} must be an explicit integer") from error
    if isinstance(value, bool) or parsed != value:
        raise ValueError(f"collector {label} must be an explicit integer")
    return parsed


def validate_collector_schema(collected: Mapping[str, Any], *, budget: int = EXACT_BUDGET) -> dict[str, Any]:
    if "receipt" not in collected or not isinstance(collected["receipt"], Mapping):
        raise ValueError("collector receipt is required")
    receipt = collected["receipt"]
    if "forward_passes" not in receipt or "backward_passes" not in receipt:
        raise ValueError("collector receipt must contain forward_passes/backward_passes")
    forward_passes = _required_int(receipt["forward_passes"], label="forward_passes")
    backward_passes = _required_int(receipt["backward_passes"], label="backward_passes")
    if forward_passes != 1 or backward_passes != 1:
        raise ValueError("collector must prove exactly one forward and one backward pass")
    if "combined_stats" not in receipt or not isinstance(receipt["combined_stats"], Mapping):
        raise ValueError("collector receipt combined_stats is required")
    combined_stats = receipt["combined_stats"]
    if "materialized_pairs" not in combined_stats:
        raise ValueError("collector combined_stats.materialized_pairs is required")
    materialized_pairs = _required_int(combined_stats["materialized_pairs"], label="materialized_pairs")
    if materialized_pairs != 0:
        raise ValueError("collector materialized_pairs must be exactly 0")
    if "materialized_pairs0" in receipt and receipt["materialized_pairs0"] is not True:
        raise ValueError("collector materialized_pairs0 must be explicit True and consistent")
    if "selection_receipt" not in collected or not isinstance(collected["selection_receipt"], Mapping):
        raise ValueError("collector selection_receipt is required")
    selection_receipt = collected["selection_receipt"]
    if "total_row_roots" not in selection_receipt or "max_retained" not in selection_receipt:
        raise ValueError("collector selection_receipt requires total_row_roots/max_retained")
    total_row_roots = _required_int(selection_receipt["total_row_roots"], label="total_row_roots")
    max_retained = _required_int(selection_receipt["max_retained"], label="max_retained")
    if total_row_roots < budget:
        raise ValueError("collector total_row_roots must cover selected128")
    if max_retained < budget or max_retained > budget + 1:
        raise ValueError("collector max_retained must be within [B, B+1]")
    return {
        "collector_forward_passes": forward_passes,
        "collector_backward_passes": backward_passes,
        "materialized_pairs0": True,
        "total_row_roots": total_row_roots,
        "max_retained_b_plus_1": max_retained,
    }


def _check_peak_memory(peak_memory: int | None, max_cuda_gib: float | None) -> None:
    if peak_memory is None or max_cuda_gib is None:
        return
    limit = float(max_cuda_gib) * (1024**3)
    if peak_memory > limit:
        raise RuntimeError(f"CUDA peak memory {peak_memory / 1024**3:.3f} GiB exceeds {max_cuda_gib:.3f} GiB")


def read_peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


def run_ciro_curvature_construction(
    *,
    input_ids: torch.Tensor,
    model_loader: ModelLoader,
    output_dir: Path | str,
    module_resolver: ModuleResolver | None = None,
    collector: Collector = collect_ciro_curvature_twofold_streaming_roots,
    quant_state_loader: QuantStateLoader = unpack_module_quant_state,
    device: torch.device | str = "cpu",
    row_chunk: int = 64,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    expected_module_names: Sequence[str] | None = None,
    expected_module_count: int | None = None,
    expected_hashes: Mapping[str, Any] | None = None,
    max_cuda_gib: float | None = None,
    peak_memory_reader: PeakMemoryReader = read_peak_memory,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Run construction-only CIRO beta calibration with exact selected128 replay."""

    started = time.perf_counter()
    output_path = Path(output_dir)
    preflight = preflight_construction_identity(input_ids, expected_hashes=expected_hashes)
    if preflight_only:
        return preflight

    phase = "create_output"
    apply_started = False
    restore_receipt: dict[str, Any] = {"qweight_tensors_restored": 0, "verified_equal": True}
    primary_exception: BaseException | None = None
    round_selection_written = False
    official_freeze_written = False
    output_created = False
    try:
        output_path.mkdir(parents=True, exist_ok=False)
        output_created = True
        phase = "load_model"
        device_obj = torch.device(device)
        model = model_loader()
        frozen_parameters = freeze_model_parameters(model)
        model.to(device_obj)
        model.eval()
        phase = "resolve_packed_modules"
        modules = resolve_packed_universe(model, module_resolver, expected_module_names)
        runtime_quant_modules = None
        if expected_module_count is not None:
            runtime_quant_modules = validate_runtime_quant_modules(
                modules,
                exact_count=expected_module_count,
                expected_group_size=expected_group_size,
                quant_state_loader=quant_state_loader,
            )
        if device_obj.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device_obj)
        phase = "anchor_forward"
        anchor_nll, anchor_forward_seconds = forward_twofold_nll(model, input_ids, device_obj)

        betas = (0.0, 0.0)
        completed_updates = 0
        iterations: list[dict[str, Any]] = []
        final_restore: dict[str, Any] = restore_receipt
        official_frozen_selection: dict[str, Any] | None = None
        provisional_frozen_selection: dict[str, Any] | None = None
        status = "running"

        while True:
            iteration_index = len(iterations)
            phase = f"collect_round_{iteration_index:02d}"
            collect_started = time.perf_counter()
            collected = collector(
                model=model,
                modules=modules,
                input_ids=input_ids,
                device=device_obj,
                budget=EXACT_BUDGET,
                betas=betas,
                row_chunk=row_chunk,
            )
            collect_seconds = time.perf_counter() - collect_started
            phase = f"validate_collector_round_{iteration_index:02d}"
            collector_schema = validate_collector_schema(collected, budget=EXACT_BUDGET)
            selected = list(collected["selected"])
            if len(selected) != EXACT_BUDGET:
                status = "underfill_failure"
                raise ValueError(f"collector underfilled selected128: {len(selected)} != {EXACT_BUDGET}")

            phase = f"validate_round_{iteration_index:02d}"
            validate_selected_roots_for_replay(
                modules,
                selected,
                betas=betas,
                expected_group_size=expected_group_size,
                quant_state_loader=quant_state_loader,
            )
            selected_rows = selected_to_serializable(selected)
            selected_hash = json_sha256(selected_rows)
            selected_payload = {
                "protocol": PROTOCOL,
                "iteration": iteration_index,
                "betas": list(betas),
                "selected128": selected_rows,
                "selected128_sha256": selected_hash,
            }
            phase = f"freeze_round_{iteration_index:02d}"
            _exclusive_write_json(output_path / f"round_{iteration_index:02d}_selected128.json", selected_payload)
            round_selection_written = True

            originals: dict[str, torch.Tensor] = {}
            apply_receipt: dict[str, Any] = {}
            replay_nll: list[float] | None = None
            replay_forward_seconds = 0.0
            primary_exception = None
            try:
                try:
                    phase = f"apply_round_{iteration_index:02d}"
                    apply_started = True
                    originals, apply_receipt = apply_selected_roots(
                        modules,
                        selected,
                        betas=betas,
                        expected_group_size=expected_group_size,
                        quant_state_loader=quant_state_loader,
                    )
                    phase = f"replay_round_{iteration_index:02d}"
                    replay_nll, replay_forward_seconds = forward_twofold_nll(model, input_ids, device_obj)
                except Exception as error:
                    primary_exception = error
                    raise
            finally:
                restore_receipt, restore_error = restore_selected_roots_with_receipt(modules, originals)
                final_restore = restore_receipt
                if restore_error is not None:
                    raise restore_error

            phase = f"calibrate_round_{iteration_index:02d}"
            calibration = calibration_iteration(
                selected=selected,
                budget=EXACT_BUDGET,
                current_betas=betas,
                anchor_nll=anchor_nll,
                replay_nll=replay_nll if replay_nll is not None else anchor_nll,
                completed_updates=completed_updates,
            )
            iteration_receipt = {
                "protocol": PROTOCOL,
                "iteration": iteration_index,
                "current_betas": list(betas),
                "anchor_nll": anchor_nll,
                "replay_nll": replay_nll,
                "collector_seconds": collect_seconds,
                "collector_forward_passes": collector_schema["collector_forward_passes"],
                "collector_backward_passes": collector_schema["collector_backward_passes"],
                "replay_forward_seconds": replay_forward_seconds,
                "total_row_roots": collector_schema["total_row_roots"],
                "max_retained_b_plus_1": collector_schema["max_retained_b_plus_1"],
                "materialized_pairs0": collector_schema["materialized_pairs0"],
                "selected128_sha256": selected_hash,
                "apply_receipt": apply_receipt,
                "restore_receipt": restore_receipt,
                "calibration": calibration,
            }
            phase = f"write_receipt_round_{iteration_index:02d}"
            _exclusive_write_json(output_path / f"round_{iteration_index:02d}_receipt.json", iteration_receipt)
            iterations.append(iteration_receipt)

            if calibration["accepted"]:
                status = "accepted"
                provisional_frozen_selection = {
                    "protocol": PROTOCOL,
                    "accepted_round": iteration_index,
                    "selected128_sha256": selected_hash,
                    "selected128_path": f"round_{iteration_index:02d}_selected128.json",
                    "freeze_success": False,
                    "provisional": True,
                }
                break
            if calibration["can_update"]:
                betas = tuple(float(value) for value in calibration["proposed_betas"])  # type: ignore[assignment]
                completed_updates += 1
                continue
            status = "exhausted"
            break

        phase = "peak_memory_gate"
        peak_memory = peak_memory_reader(device_obj)
        _check_peak_memory(peak_memory, max_cuda_gib)
        if status == "accepted":
            phase = "write_official_freeze"
            official_frozen_selection = {
                **(provisional_frozen_selection or {}),
                "freeze_success": True,
                "provisional": False,
            }
            _exclusive_write_json(output_path / "frozen_selection.json", official_frozen_selection)
            official_freeze_written = True
        totals = _collector_counts(iterations)
        runtime_identity = runtime_model_identity(model, modules)
        final = {
            "protocol": PROTOCOL,
            "status": status,
            "accepted": status == "accepted",
            "construction_only": True,
            "audit_interface_present": False,
            "audit": False,
            "budget": EXACT_BUDGET,
            "input": preflight["input"],
            "source_hash_closure": preflight["source_hash_closure"],
            "source_hashes": preflight["source_hashes"],
            "runtime_model_identity": runtime_identity,
            "packed_module_names_sha256": json_sha256(sorted(modules)),
            "packed_module_count": len(modules),
            "runtime_quant_modules": runtime_quant_modules,
            "frozen_parameters": frozen_parameters,
            "anchor_nll": anchor_nll,
            "anchor_forward_seconds": anchor_forward_seconds,
            "iterations": iterations,
            "totals": totals,
            "completed_beta_updates": completed_updates,
            "final_betas": list(betas),
            "freeze_hash": official_frozen_selection["selected128_sha256"] if official_frozen_selection else None,
            "frozen_selection": official_frozen_selection,
            "provisional_frozen_selection": provisional_frozen_selection,
            "final_restore_receipt": final_restore,
            "wall_seconds": time.perf_counter() - started,
            "cuda_peak_memory_bytes": peak_memory,
        }
        final["outputs"] = sorted([*{path.name for path in output_path.iterdir()}, "final_receipt.json"])
        _exclusive_write_json(output_path / "final_receipt.json", final)
        return final
    except Exception as error:
        if output_created:
            try:
                _write_failure_receipt(
                    output_path,
                    phase=phase,
                    error=error,
                    primary_error=primary_exception,
                    apply_started=apply_started,
                    restore_receipt=restore_receipt,
                    round_selection_written=round_selection_written,
                    official_freeze_written=official_freeze_written,
                )
            except Exception:
                pass
        raise


def load_input_safetensors(path: Path) -> torch.Tensor:
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    if "input_ids" in tensors:
        input_ids = tensors["input_ids"]
    elif len(tensors) == 1:
        input_ids = next(iter(tensors.values()))
    else:
        raise ValueError("input safetensors must contain input_ids or exactly one tensor")
    validate_construction_input(input_ids)
    return input_ids


def make_checkpoint_loader(
    *,
    model_dir: Path,
    loader: str,
    gptq_backend: str,
    device: torch.device,
) -> ModelLoader:
    def _load() -> torch.nn.Module:
        model, _wrapper = load_checkpoint(
            str(model_dir),
            loader=loader,
            dtype=torch.bfloat16,
            device=device,
            gptq_backend=gptq_backend,
        )
        return model

    return _load


def validate_single_cuda_runtime() -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        raise RuntimeError("production CLI requires CUDA_VISIBLE_DEVICES to select exactly one physical GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("production CLI requires exactly one logical CUDA device")
    logical = torch.device("cuda:0")
    return {"CUDA_VISIBLE_DEVICES": visible, "logical_device": str(logical), "device_count": 1}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="safetensors file with exact [2,2048] input_ids")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-hashes", required=True, type=Path, help="JSON source/protocol/model hash closure")
    parser.add_argument("--loader", choices=("gptqmodel", "transformers"), default="gptqmodel")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--max-cuda-gib", type=float, default=DEFAULT_MAX_CUDA_GIB)
    parser.add_argument("--row-chunk", type=int, default=64)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    expected_hashes = json.loads(args.expected_hashes.read_text())
    if "model_identity" not in expected_hashes:
        raise ValueError("production CLI expected-hashes must contain model_identity")
    input_ids = load_input_safetensors(args.input)
    preflight = preflight_construction_identity(input_ids, expected_hashes=expected_hashes)
    model_identity = validate_expected_model_identity(args.model_dir, expected_hashes)
    if args.preflight_only:
        print(json.dumps({**preflight, "model_identity": model_identity}, indent=2, sort_keys=True))
        return 0
    validate_single_cuda_runtime()
    device = torch.device("cuda:0")
    receipt = run_ciro_curvature_construction(
        input_ids=input_ids,
        model_loader=make_checkpoint_loader(
            model_dir=args.model_dir,
            loader=args.loader,
            gptq_backend=args.gptq_backend,
            device=device,
        ),
        output_dir=args.output,
        device=device,
        row_chunk=args.row_chunk,
        expected_module_count=PRODUCTION_PACKED_MODULE_COUNT,
        expected_hashes=expected_hashes,
        max_cuda_gib=args.max_cuda_gib,
    )
    print(json.dumps({"status": receipt["status"], "output": str(args.output)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
