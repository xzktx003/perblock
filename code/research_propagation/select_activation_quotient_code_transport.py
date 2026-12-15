"""Construct, freeze, and audit AQCT W3/G128 code transports.

This module implements the protocol in
``report/activation_quotient_code_transport_protocol_20260914-190558.md``:
proposal uses segment 4, selection uses segments 5/6, frozen selections are
hashed before any audit segment (7/8) is loaded, and audit never changes the
selection.  The code is intentionally split into small CPU-testable helpers and
thin GPU-facing orchestration.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    restore_selection_actions,
    validate_sources,
)
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.probe_option_action_response import sha256_file, validate_manifest, validate_quant_module
from research_propagation.root_lattice_code_transport import (
    TransportCandidate,
    fold_objectives,
    greedy_transport_selection,
    validate_transport_candidate,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_nll_code_atoms import causal_shift_mean_nll
from research_propagation.standalone_code_selection import canonical_layout_sha256
from research_propagation.terminal_fisher_sketch import fisher_cotangent


PROPOSAL_SEGMENT = 4
SELECTION_SEGMENTS = (5, 6)
AUDIT_SEGMENTS = (7, 8)
PREFIX_TRANSPORTS = (16, 32, 64, 96, 128)
DEFAULT_BUDGET_TRANSPORTS = 128
DEFAULT_GROUP_SIZE = 128
DEFAULT_ENDPOINTS_PER_SIGN = 4
DEFAULT_MAX_MODULE_CANDIDATES = 64
PAIR_JOIN_ROW_GROUP_CHUNK_SIZE = 65_536
DEFAULT_PROJECTIONS = 8
DEFAULT_FISHER_SEED = 20260914
SUPPORTED_MODES = ("interaction", "diagonal", "linear")


@dataclass(frozen=True)
class PackedTransport:
    """Executable same-row/same-group zero-sum code transport."""

    id: str
    module: str
    row: int
    group: int
    receiver_col: int
    supplier_col: int
    receiver_direction: int
    supplier_direction: int
    receiver_delta_bf16: float
    supplier_delta_bf16: float
    proposal_score: float
    response_energy: float
    fold_linear: tuple[float, ...]
    fold_lowrank_features: tuple[tuple[float, ...], ...]

    def flat_indices(self, infeatures: int) -> tuple[int, int]:
        return (self.row * infeatures + self.receiver_col, self.row * infeatures + self.supplier_col)

    def to_root_candidate(self) -> TransportCandidate:
        coord_a = (self.module, self.row, self.group, self.receiver_col)
        coord_b = (self.module, self.row, self.group, self.supplier_col)
        return TransportCandidate(
            id=self.id,
            coord_a=coord_a,
            coord_b=coord_b,
            direction_a=self.receiver_direction,
            direction_b=self.supplier_direction,
            conflict_keys=(
                coordinate_key(self.module, self.row, self.group, self.receiver_col),
                coordinate_key(self.module, self.row, self.group, self.supplier_col),
                row_key(self.module, self.row),
            ),
            fold_linear=self.fold_linear,
            fold_lowrank_features=self.fold_lowrank_features,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "module": self.module,
            "row": self.row,
            "group": self.group,
            "receiver_col": self.receiver_col,
            "supplier_col": self.supplier_col,
            "receiver_direction": self.receiver_direction,
            "supplier_direction": self.supplier_direction,
            "receiver_delta_bf16": self.receiver_delta_bf16,
            "supplier_delta_bf16": self.supplier_delta_bf16,
            "proposal_score": self.proposal_score,
            "response_energy": self.response_energy,
            "fold_linear": list(self.fold_linear),
            "fold_lowrank_features": [list(row) for row in self.fold_lowrank_features],
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "PackedTransport":
        return cls(
            id=str(row["id"]),
            module=str(row["module"]),
            row=int(row["row"]),
            group=int(row["group"]),
            receiver_col=int(row["receiver_col"]),
            supplier_col=int(row["supplier_col"]),
            receiver_direction=int(row["receiver_direction"]),
            supplier_direction=int(row["supplier_direction"]),
            receiver_delta_bf16=float(row["receiver_delta_bf16"]),
            supplier_delta_bf16=float(row["supplier_delta_bf16"]),
            proposal_score=float(row.get("proposal_score", 0.0)),
            response_energy=float(row.get("response_energy", 0.0)),
            fold_linear=tuple(float(value) for value in row["fold_linear"]),
            fold_lowrank_features=tuple(tuple(float(value) for value in fold) for fold in row["fold_lowrank_features"]),
        )


def coordinate_key(module: str, row: int, group: int, col: int) -> str:
    return f"coord:{module}:{int(row)}:{int(group)}:{int(col)}"


def row_key(module: str, row: int) -> str:
    return f"row:{module}:{int(row)}"


def stable_candidate_id(module: str, row: int, group: int, receiver_col: int, supplier_col: int) -> str:
    return f"{module}|r{row:05d}|g{group:04d}|recv{receiver_col:06d}|send{supplier_col:06d}"


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_identifier_equal(left: str, right: str) -> bool:
    left_path = Path(left)
    right_path = Path(right)
    if left_path.exists() and right_path.exists():
        return left_path.resolve() == right_path.resolve()
    return left.rstrip("/") == right.rstrip("/")


def validate_aqct_input_manifest(
    path: Path,
    *,
    anchor: str,
    construction_inputs: Path | None = None,
    audit_inputs: Path | None = None,
    verify_file_hash: bool = True,
) -> dict[str, Any]:
    """Validate the AQCT-only data split manifest without loading tensors."""

    manifest = json.loads(path.read_text())
    if manifest.get("dataset") != "wikitext/wikitext-2-raw-v1 train" or int(manifest.get("seqlen", -1)) != 2048:
        raise ValueError("invalid AQCT dataset or sequence length in input manifest")
    if not model_identifier_equal(str(manifest.get("anchor_tokenizer", "")), anchor):
        raise ValueError("AQCT input manifest tokenizer does not match anchor")
    expected = {
        "construction": ([4, 5, 6], [3, 2048], construction_inputs),
        "audit": ([7, 8], [2, 2048], audit_inputs),
    }
    for name, (segments, shape, supplied_path) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"AQCT input manifest missing {name} section")
        if section.get("logical_segments") != segments or section.get("shape") != shape:
            raise ValueError(f"AQCT input manifest has invalid {name} split")
        expected_hash = section.get("file_sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"AQCT input manifest missing {name} file hash")
        if supplied_path is not None:
            if Path(str(section.get("path", ""))).resolve() != supplied_path.resolve():
                raise ValueError(f"AQCT {name} path does not match input manifest")
            if verify_file_hash and sha256_file(supplied_path) != expected_hash:
                raise ValueError(f"AQCT {name} file hash does not match input manifest")
    return manifest


def validate_and_commit_singleton_baseline(
    *,
    responses_dir: Path,
    selection_dir: Path,
    source_manifest: Path,
) -> dict[str, Any]:
    """Bind the already-frozen NLL-gradient-256 control before AQCT audit."""

    metadata_path = responses_dir / "summary.json"
    response_path = responses_dir / "responses.safetensors"
    frozen_path = selection_dir / "frozen_selection.json"
    audit_path = selection_dir / "audit.json"
    metadata = json.loads(metadata_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    validate_sources(
        responses_dir,
        selection_dir,
        source_manifest,
        metadata,
        frozen,
        expected_budget=256,
    )
    selection = frozen.get("selections", {}).get("nll_gradient")
    if not isinstance(selection, dict) or len(selection.get("global_ids", [])) != 256:
        raise ValueError("committed singleton control must be nll_gradient with 256 codes")
    return {
        "method": "nll_gradient_single_coordinate_256",
        "responses_dir": str(responses_dir),
        "selection_dir": str(selection_dir),
        "metadata_sha256": sha256_file(metadata_path),
        "responses_sha256": sha256_file(response_path),
        "frozen_selection_sha256": sha256_file(frozen_path),
        "audit_receipt_sha256": sha256_file(audit_path),
        "selected_global_ids_sha256": json_sha256(selection["global_ids"]),
        "code_budget": 256,
    }


def _load_input_ids(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("input safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.int64, torch.int32, torch.long):
        raise ValueError("input_ids must be integer typed")
    return ids.long().cpu().contiguous()


def load_construction_inputs(path: Path) -> torch.Tensor:
    """Load only construction rows: local 0/1/2 map to logical 4/5/6."""

    ids = _load_input_ids(path)
    if tuple(ids.shape) != (3, 2048):
        raise ValueError("construction input_ids must have exact shape [3, 2048] for logical segments 4/5/6")
    return ids


def load_audit_inputs(path: Path) -> torch.Tensor:
    """Load only held-out audit rows: local 0/1 map to logical 7/8."""

    ids = _load_input_ids(path)
    if tuple(ids.shape) != (2, 2048):
        raise ValueError("audit input_ids must have exact shape [2, 2048] for logical segments 7/8")
    return ids


def construction_batch(input_ids: torch.Tensor, logical_segment: int) -> torch.Tensor:
    mapping = {PROPOSAL_SEGMENT: 0, SELECTION_SEGMENTS[0]: 1, SELECTION_SEGMENTS[1]: 2}
    if tuple(input_ids.shape) != (3, 2048) or logical_segment not in mapping:
        raise ValueError("construction batch requires [3, 2048] inputs and logical segment 4/5/6")
    local = mapping[logical_segment]
    return input_ids[local : local + 1].contiguous()


def audit_batches(input_ids: torch.Tensor) -> list[torch.Tensor]:
    if tuple(input_ids.shape) != (2, 2048):
        raise ValueError("audit batches require exact [2, 2048] inputs")
    return [input_ids[index : index + 1].contiguous() for index in range(2)]


def bf16_code_value(scale: torch.Tensor | float, zero: torch.Tensor | float, code: int) -> float:
    """Mirror the torch QLinear path: native scale multiply, then BF16 cast."""

    scale_tensor = torch.as_tensor(scale).detach().cpu().reshape(())
    if not scale_tensor.is_floating_point():
        scale_tensor = scale_tensor.float()
    zero_tensor = torch.as_tensor(zero).detach().cpu().reshape(()).to(scale_tensor.dtype)
    code_tensor = torch.tensor(int(code), dtype=scale_tensor.dtype)
    return float((scale_tensor * (code_tensor - zero_tensor)).to(torch.bfloat16).float())


def bf16_code_delta(scale: torch.Tensor | float, zero: torch.Tensor | float, code: int, direction: int) -> float:
    if direction not in (-1, 1):
        raise ValueError("direction must be +/-1")
    moved = int(code) + int(direction)
    if moved < 0 or moved > 7:
        raise ValueError("post-move code violates W3 box")
    return bf16_code_value(scale, zero, moved) - bf16_code_value(scale, zero, code)


def transport_bf16_zero_sum(
    *,
    scale: float,
    zero: float,
    receiver_code: int,
    supplier_code: int,
    receiver_direction: int = 1,
    supplier_direction: int = -1,
) -> dict[str, Any]:
    """Strict actual-BF16 conservation gate for one transport pair."""

    delta_receiver = bf16_code_delta(scale, zero, receiver_code, receiver_direction)
    delta_supplier = bf16_code_delta(scale, zero, supplier_code, supplier_direction)
    return {
        "exact_zero": (delta_receiver + delta_supplier) == 0.0,
        "receiver_delta_bf16": delta_receiver,
        "supplier_delta_bf16": delta_supplier,
        "sum_delta_bf16": delta_receiver + delta_supplier,
    }


def unpack_module_quant_state(module: torch.nn.Module, *, expected_group_size: int = DEFAULT_GROUP_SIZE) -> dict[str, torch.Tensor]:
    validate_quant_module(module, expected_group_size=expected_group_size)
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (int(module.outfeatures), int(module.infeatures)):
        raise ValueError("unpacked qweight shape does not match module features")
    zeros = _unpack_zero_codes(module.qzeros.detach().cpu(), bits=3, out_features=module.outfeatures).t().long() + 1
    scales = module.scales.detach().cpu().t().contiguous()
    expected_groups = math.ceil(int(module.infeatures) / expected_group_size)
    if tuple(zeros.shape) != (int(module.outfeatures), expected_groups) or tuple(scales.shape) != tuple(zeros.shape):
        raise ValueError("qzeros/scales shape does not match W3/G128 groups")
    return {"codes": codes, "zeros": zeros, "scales": scales}


def module_metadata_hash(module: torch.nn.Module) -> str:
    payload = {
        "bits": int(getattr(module, "bits", -1)),
        "group_size": int(getattr(module, "group_size", -1)),
        "infeatures": int(getattr(module, "infeatures", -1)),
        "outfeatures": int(getattr(module, "outfeatures", -1)),
        "qweight_shape": list(module.qweight.shape),
        "qzeros_shape": list(module.qzeros.shape),
        "scales_shape": list(module.scales.shape),
        "g_idx_sha256": None
        if not hasattr(module, "g_idx")
        else hashlib.sha256(module.g_idx.detach().cpu().numpy().tobytes()).hexdigest(),
        "qzeros_sha256": hashlib.sha256(module.qzeros.detach().cpu().numpy().tobytes()).hexdigest(),
        "scales_dtype": str(module.scales.dtype),
        "scales_sha256": hashlib.sha256(module.scales.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
    }
    return json_sha256(payload)


def estimate_incremental_memory_plan(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    *,
    seqlen: int = 2048,
    candidates_per_module: int = DEFAULT_MAX_MODULE_CANDIDATES,
) -> dict[str, int]:
    """Conservative accounting for AQCT-owned tensors, excluding autograd internals."""

    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 0))
    proposal_activation_refs = seqlen * sum(int(module.infeatures) for module in modules.values()) * 2
    largest_dense_terms = max(int(module.infeatures) * int(module.outfeatures) * 4 for module in modules.values())
    largest_proposal_workspace = 8 * largest_dense_terms
    candidate_upper_bound = len(modules) * candidates_per_module
    selection_response_bank = seqlen * candidate_upper_bound * 4
    terminal_fisher_workspace = seqlen * vocab * (2 + 4 + 4 + 4)
    estimated_incremental = (
        proposal_activation_refs
        + largest_dense_terms
        + largest_proposal_workspace
        + selection_response_bank
        + terminal_fisher_workspace
    )
    return {
        "proposal_activation_reference_bytes_upper_bound": proposal_activation_refs,
        "largest_dense_terms_bytes": largest_dense_terms,
        "largest_proposal_workspace_bytes_upper_bound": largest_proposal_workspace,
        "selection_response_bank_bytes_upper_bound": selection_response_bank,
        "terminal_fisher_workspace_bytes_upper_bound": terminal_fisher_workspace,
        "estimated_aqct_incremental_bytes_upper_bound": estimated_incremental,
        "note_excludes_model_and_pytorch_autograd_internal_bytes": 1,
    }


def module_response_terms_from_tensors(activations: torch.Tensor, grad_output: torch.Tensor) -> torch.Tensor:
    """Dense grad^T x for one module only; never store this repo-wide."""

    x = activations.reshape(-1, activations.shape[-1]).float()
    grad = grad_output.reshape(-1, grad_output.shape[-1]).float()
    n = min(x.shape[0], grad.shape[0])
    return grad[:n].t().matmul(x[:n])


def score_transport_from_terms(terms: torch.Tensor, transport: PackedTransport) -> float:
    return float(
        terms[transport.row, transport.receiver_col] * transport.receiver_delta_bf16
        + terms[transport.row, transport.supplier_col] * transport.supplier_delta_bf16
    )


def exact_opposite_delta_pairs(
    positive_deltas: torch.Tensor,
    negative_deltas: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enumerate exact ``positive + negative == 0`` endpoint pairs by join.

    Finite floating-point inputs have shape ``[row_group, endpoint]``. The returned arrays contain
    ``row_group``, positive-endpoint position, and negative-endpoint position
    for every exact match. Unlike a dense Cartesian mask, the work is
    proportional to sorting plus the number of matching pairs.
    """

    if positive_deltas.ndim != 2 or negative_deltas.shape != positive_deltas.shape:
        raise ValueError("endpoint deltas must have matching [row_group, endpoint] shapes")
    if not positive_deltas.is_floating_point() or not negative_deltas.is_floating_point():
        raise ValueError("endpoint deltas must use floating-point tensors")
    if positive_deltas.device != negative_deltas.device:
        raise ValueError("endpoint deltas must be on the same device")
    row_group_count, endpoint_count = positive_deltas.shape
    if endpoint_count == 0 or row_group_count == 0:
        empty = torch.empty(0, dtype=torch.long, device=positive_deltas.device)
        return empty, empty, empty

    sorted_negative, negative_order = torch.sort(negative_deltas.contiguous(), dim=-1)
    queries = -positive_deltas.contiguous()
    left = torch.searchsorted(sorted_negative.contiguous(), queries, right=False)
    right = torch.searchsorted(sorted_negative.contiguous(), queries, right=True)
    counts = (right - left).reshape(-1)
    pair_count = int(counts.sum().item())
    if pair_count == 0:
        empty = torch.empty(0, dtype=torch.long, device=positive_deltas.device)
        return empty, empty, empty

    cumulative = counts.cumsum(dim=0)
    pair_ordinals = torch.arange(pair_count, dtype=torch.long, device=positive_deltas.device)
    row_group_indices = torch.searchsorted(cumulative, pair_ordinals, right=True)
    previous = cumulative.index_select(0, row_group_indices) - counts.index_select(0, row_group_indices)
    offsets = pair_ordinals - previous
    positive_positions = row_group_indices.remainder(endpoint_count)
    sorted_negative_positions = left.reshape(-1).index_select(0, row_group_indices) + offsets
    negative_positions = negative_order[
        row_group_indices // endpoint_count,
        sorted_negative_positions,
    ]
    return row_group_indices // endpoint_count, positive_positions, negative_positions


def build_proposal_candidates_for_module(
    *,
    module_name: str,
    module: torch.nn.Module,
    terms: torch.Tensor,
    activations: torch.Tensor,
    endpoints_per_sign: int = DEFAULT_ENDPOINTS_PER_SIGN,
    max_module_candidates: int = DEFAULT_MAX_MODULE_CANDIDATES,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    pair_search: str = "dense",
) -> tuple[list[PackedTransport], dict[str, int]]:
    """Generate row-unique transport candidates from proposal-segment terms.

    The implementation is vectorized over ``[out_row, group, 128]`` for legal
    endpoints and top-k screening.  Pair response energies use per-group
    activation Grams ``X_g^T X_g`` and advanced indexing; no candidate model or
    dense per-candidate activation tensor is materialized.
    """

    if pair_search not in {"dense", "bucketed"}:
        raise ValueError("pair_search must be 'dense' or 'bucketed'")
    state = unpack_module_quant_state(module, expected_group_size=expected_group_size)
    device = terms.device
    codes = state["codes"].to(device)
    zeros = state["zeros"].to(device)
    scales = state["scales"].to(device)
    if terms.shape != codes.shape:
        raise ValueError(f"terms shape mismatch for {module_name}")
    reject = defaultdict(int)
    out_features, in_features = codes.shape
    groups = in_features // expected_group_size
    codes_g = codes.reshape(out_features, groups, expected_group_size)
    terms_g = terms.float().reshape(out_features, groups, expected_group_size)
    scales_g = scales.unsqueeze(-1)
    zeros_g = zeros.to(scales_g.dtype).unsqueeze(-1)
    codes_native = codes_g.to(scales_g.dtype)
    old = (scales_g * (codes_native - zeros_g)).to(torch.bfloat16).float()
    plus_new = (scales_g * (codes_native + 1.0 - zeros_g)).to(torch.bfloat16).float()
    minus_new = (scales_g * (codes_native - 1.0 - zeros_g)).to(torch.bfloat16).float()
    plus_delta = plus_new - old
    minus_delta = minus_new - old
    plus_score = terms_g * plus_delta
    minus_score = terms_g * minus_delta
    plus_valid = (codes_g < 7) & (plus_score < 0)
    minus_valid = (codes_g > 0) & (minus_score < 0)
    inf = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    plus_rank = torch.where(plus_valid, plus_score, inf)
    minus_rank = torch.where(minus_valid, minus_score, inf)
    k = min(endpoints_per_sign, expected_group_size)
    plus_vals, plus_idx = torch.topk(plus_rank, k=k, dim=-1, largest=False, sorted=True)
    minus_vals, minus_idx = torch.topk(minus_rank, k=k, dim=-1, largest=False, sorted=True)
    plus_deltas = torch.gather(plus_delta, 2, plus_idx)
    minus_deltas = torch.gather(minus_delta, 2, minus_idx)
    x = activations.reshape(-1, activations.shape[-1]).float()
    xg = x[:, : groups * expected_group_size].reshape(x.shape[0], groups, expected_group_size)
    grams = torch.einsum("tgi,tgj->gij", xg, xg)
    group_best_scores = []
    group_best_plus_positions = []
    group_best_minus_positions = []
    group_best_energies = []
    energy_reject_count = torch.zeros((), dtype=torch.long, device=device)
    reject["missing_legal_endpoint"] += int(
        (~torch.isfinite(plus_vals[..., 0]) | ~torch.isfinite(minus_vals[..., 0])).sum()
    )
    bf16_reject_count = torch.zeros((), dtype=torch.long, device=device)
    exact_pair_count = torch.zeros((), dtype=torch.long, device=device)
    if pair_search == "bucketed":
        # Process complete row/group keys in bounded chunks. This preserves the
        # exact join while preventing temporary storage from scaling with every
        # matching endpoint pair in a whole module.
        flat_plus_deltas = plus_deltas.reshape(out_features * groups, k)
        flat_minus_deltas = minus_deltas.reshape(out_features * groups, k)
        flat_plus_vals = plus_vals.reshape(out_features * groups, k)
        flat_minus_vals = minus_vals.reshape(out_features * groups, k)
        flat_plus_idx = plus_idx.reshape(out_features * groups, k)
        flat_minus_idx = minus_idx.reshape(out_features * groups, k)
        group_score = torch.full(
            (out_features * groups,),
            float("inf"),
            dtype=torch.float32,
            device=device,
        )
        first_pair = torch.full(
            (out_features * groups,),
            torch.iinfo(torch.long).max,
            dtype=torch.long,
            device=device,
        )
        finite_endpoint_pair_count = torch.zeros((), dtype=torch.long, device=device)
        gram_flat = grams.reshape(-1)
        row_group_count = out_features * groups
        for chunk_start in range(0, row_group_count, PAIR_JOIN_ROW_GROUP_CHUNK_SIZE):
            chunk_stop = min(chunk_start + PAIR_JOIN_ROW_GROUP_CHUNK_SIZE, row_group_count)
            plus_delta_chunk = flat_plus_deltas[chunk_start:chunk_stop]
            minus_delta_chunk = flat_minus_deltas[chunk_start:chunk_stop]
            plus_vals_chunk = flat_plus_vals[chunk_start:chunk_stop]
            minus_vals_chunk = flat_minus_vals[chunk_start:chunk_stop]
            row_group_ids, plus_positions, minus_positions = exact_opposite_delta_pairs(
                plus_delta_chunk,
                minus_delta_chunk,
            )
            matched_is_valid = torch.isfinite(plus_vals_chunk[row_group_ids, plus_positions]) & torch.isfinite(
                minus_vals_chunk[row_group_ids, minus_positions]
            )
            finite_endpoint_pair_count += (
                torch.isfinite(plus_vals_chunk).sum(dim=-1)
                * torch.isfinite(minus_vals_chunk).sum(dim=-1)
            ).sum()
            row_group_ids = row_group_ids[matched_is_valid]
            plus_positions = plus_positions[matched_is_valid]
            minus_positions = minus_positions[matched_is_valid]
            matched_count = row_group_ids.numel()
            exact_pair_count += matched_count
            flat_group_indices = row_group_ids + chunk_start
            pair_linear = plus_vals_chunk[row_group_ids, plus_positions] + minus_vals_chunk[
                row_group_ids,
                minus_positions,
            ]
            group_ids = flat_group_indices.remainder(groups)
            receiver_local = flat_plus_idx[flat_group_indices, plus_positions]
            supplier_local = flat_minus_idx[flat_group_indices, minus_positions]
            receiver_delta = flat_plus_deltas[flat_group_indices, plus_positions]
            supplier_delta = flat_minus_deltas[flat_group_indices, minus_positions]
            gram_offsets = group_ids * (expected_group_size * expected_group_size)
            c_rr = gram_flat[gram_offsets + receiver_local * expected_group_size + receiver_local]
            c_ss = gram_flat[gram_offsets + supplier_local * expected_group_size + supplier_local]
            c_rs = gram_flat[gram_offsets + receiver_local * expected_group_size + supplier_local]
            pair_energy = (
                receiver_delta.square() * c_rr
                + supplier_delta.square() * c_ss
                + 2.0 * receiver_delta * supplier_delta * c_rs
            )
            finite_pair = torch.isfinite(pair_linear) & torch.isfinite(pair_energy) & (pair_energy > 0)
            energy_reject_count += (
                torch.isfinite(pair_linear) & torch.isfinite(pair_energy) & (pair_energy <= 0)
            ).sum()
            score = pair_linear / pair_energy.clamp_min(1e-300).sqrt()
            score = torch.where(finite_pair, score, inf)
            group_score.scatter_reduce_(0, flat_group_indices, score, reduce="amin", include_self=True)
            flat_pair_indices = plus_positions * k + minus_positions
            is_best_score = finite_pair & (score == group_score.index_select(0, flat_group_indices))
            first_pair.scatter_reduce_(
                0,
                flat_group_indices[is_best_score],
                flat_pair_indices[is_best_score],
                reduce="amin",
                include_self=True,
            )
            del (
                plus_delta_chunk,
                minus_delta_chunk,
                plus_vals_chunk,
                minus_vals_chunk,
                row_group_ids,
                plus_positions,
                minus_positions,
                matched_is_valid,
                flat_group_indices,
                pair_linear,
                group_ids,
                receiver_local,
                supplier_local,
                receiver_delta,
                supplier_delta,
                gram_offsets,
                c_rr,
                c_ss,
                c_rs,
                pair_energy,
                finite_pair,
                score,
                flat_pair_indices,
                is_best_score,
            )
        bf16_reject_count += (finite_endpoint_pair_count - exact_pair_count).clamp_min(0)
        pair_score_by_group = group_score.reshape(out_features, groups)
        row_ids = torch.arange(out_features, device=device)
        first_pair_by_group = first_pair.reshape(out_features, groups)
        group_best_scores = []
        group_best_plus_positions = []
        group_best_minus_positions = []
        group_best_energies = []
        for group in range(groups):
            best_pair = first_pair_by_group[:, group]
            ppos = torch.div(best_pair, k, rounding_mode="floor")
            mpos = best_pair.remainder(k)
            valid = torch.isfinite(pair_score_by_group[:, group])
            ppos = torch.where(valid, ppos, torch.zeros_like(ppos))
            mpos = torch.where(valid, mpos, torch.zeros_like(mpos))
            receiver_local = plus_idx[row_ids, group, ppos]
            supplier_local = minus_idx[row_ids, group, mpos]
            rr = grams[group, receiver_local, receiver_local]
            ss = grams[group, supplier_local, supplier_local]
            rs = grams[group, receiver_local, supplier_local]
            rd = plus_deltas[row_ids, group, ppos]
            sd = minus_deltas[row_ids, group, mpos]
            group_best_scores.append(pair_score_by_group[:, group])
            group_best_plus_positions.append(ppos)
            group_best_minus_positions.append(mpos)
            group_best_energies.append(rd.square() * rr + sd.square() * ss + 2.0 * rd * sd * rs)
    else:
        for group in range(groups):
            gram = grams[group]
            row_ids = torch.arange(out_features, device=device)
            c_rr = gram[plus_idx[:, group, :], plus_idx[:, group, :]]
            c_ss = gram[minus_idx[:, group, :], minus_idx[:, group, :]]
            c_rs = gram[plus_idx[:, group, :].unsqueeze(2), minus_idx[:, group, :].unsqueeze(1)]
            pair_energy = (
                plus_deltas[:, group, :].unsqueeze(2).square() * c_rr.unsqueeze(2)
                + minus_deltas[:, group, :].unsqueeze(1).square() * c_ss.unsqueeze(1)
                + 2.0
                * plus_deltas[:, group, :].unsqueeze(2)
                * minus_deltas[:, group, :].unsqueeze(1)
                * c_rs
            )
            pair_linear = plus_vals[:, group, :].unsqueeze(2) + minus_vals[:, group, :].unsqueeze(1)
            exact_zero = plus_deltas[:, group, :].unsqueeze(2) + minus_deltas[:, group, :].unsqueeze(1) == 0.0
            finite = torch.isfinite(pair_linear) & exact_zero & torch.isfinite(pair_energy) & (pair_energy > 0)
            bf16_reject_count += (torch.isfinite(pair_linear) & ~exact_zero).sum()
            exact_pair_count += (torch.isfinite(pair_linear) & exact_zero).sum()
            energy_reject_count += (torch.isfinite(pair_linear) & exact_zero & (pair_energy <= 0)).sum()
            score = pair_linear / pair_energy.clamp_min(1e-300).sqrt()
            score = torch.where(finite, score, inf)
            flat_best = score.reshape(out_features, -1).argmin(dim=1)
            flat_score = score.reshape(out_features, -1)[row_ids, flat_best]
            group_best_scores.append(flat_score)
            group_best_plus_positions.append(torch.div(flat_best, k, rounding_mode="floor"))
            group_best_minus_positions.append(flat_best.remainder(k))
            group_best_energies.append(pair_energy.reshape(out_features, -1)[row_ids, flat_best])
    reject["bf16_nonzero_sum"] += int(bf16_reject_count)
    reject["bf16_exact_zero_sum_pairs"] += int(exact_pair_count)
    reject["nonpositive_response_energy"] += int(energy_reject_count)
    scores_by_group = torch.stack(group_best_scores, dim=1)
    plus_position_by_group = torch.stack(group_best_plus_positions, dim=1)
    minus_position_by_group = torch.stack(group_best_minus_positions, dim=1)
    energy_by_group = torch.stack(group_best_energies, dim=1)
    best_group = scores_by_group.argmin(dim=1)
    row_ids = torch.arange(out_features, device=device)
    best_score = scores_by_group[row_ids, best_group]
    best_score_cpu = best_score.detach().cpu()
    finite_rows = torch.nonzero(torch.isfinite(best_score_cpu), as_tuple=False).flatten()
    ranked_rows = sorted(
        finite_rows.tolist(),
        key=lambda row: (float(best_score_cpu[row]), row),
    )[:max_module_candidates]
    ranked_rows_device = torch.tensor(ranked_rows, device=device, dtype=torch.long)
    chosen_group = best_group.index_select(0, ranked_rows_device)
    chosen_plus_position = plus_position_by_group[ranked_rows_device, chosen_group]
    chosen_minus_position = minus_position_by_group[ranked_rows_device, chosen_group]
    chosen_receiver_local = plus_idx[ranked_rows_device, chosen_group, chosen_plus_position].detach().cpu().tolist()
    chosen_supplier_local = minus_idx[ranked_rows_device, chosen_group, chosen_minus_position].detach().cpu().tolist()
    chosen_receiver_delta = plus_deltas[ranked_rows_device, chosen_group, chosen_plus_position].detach().cpu().tolist()
    chosen_supplier_delta = minus_deltas[ranked_rows_device, chosen_group, chosen_minus_position].detach().cpu().tolist()
    chosen_energy = energy_by_group[ranked_rows_device, chosen_group].detach().cpu().tolist()
    chosen_group = chosen_group.detach().cpu().tolist()
    selected = []
    for position, row in enumerate(ranked_rows):
        group = int(chosen_group[position])
        recv_local = int(chosen_receiver_local[position])
        send_local = int(chosen_supplier_local[position])
        if recv_local == send_local:
            reject["same_coordinate"] += 1
            continue
        recv_col = group * expected_group_size + recv_local
        send_col = group * expected_group_size + send_local
        selected.append(
            PackedTransport(
                id=stable_candidate_id(module_name, row, group, recv_col, send_col),
                module=module_name,
                row=row,
                group=group,
                receiver_col=recv_col,
                supplier_col=send_col,
                receiver_direction=1,
                supplier_direction=-1,
                receiver_delta_bf16=float(chosen_receiver_delta[position]),
                supplier_delta_bf16=float(chosen_supplier_delta[position]),
                proposal_score=float(best_score_cpu[row]),
                response_energy=float(chosen_energy[position]),
                fold_linear=(),
                fold_lowrank_features=(),
            )
        )
    return selected, dict(reject)


def attach_selection_fold_scores(
    proposals: Sequence[PackedTransport],
    *,
    fold_terms: Sequence[Mapping[str, torch.Tensor]],
    fold_projection_terms: Sequence[Sequence[Mapping[str, torch.Tensor]]],
    projection_count: int = DEFAULT_PROJECTIONS,
) -> list[PackedTransport]:
    """Attach g_i and raw shared-Fisher features for segments 5/6.

    ``root_lattice_code_transport`` applies the protocol normalization
    ``||sum raw_v||^2 / (2R)`` internally, so the selector must not pre-scale
    features.
    """

    if len(fold_terms) != len(fold_projection_terms):
        raise ValueError("fold terms/projection terms length mismatch")
    result = []
    for proposal in proposals:
        linears = []
        features = []
        for fold_index, terms_by_module in enumerate(fold_terms):
            if proposal.module not in terms_by_module:
                raise ValueError(f"missing fold terms for module {proposal.module}")
            linears.append(score_transport_from_terms(terms_by_module[proposal.module], proposal))
            projection_features = []
            if len(fold_projection_terms[fold_index]) != projection_count:
                raise ValueError("unexpected projection count")
            for projection_terms_by_module in fold_projection_terms[fold_index]:
                projection_features.append(
                    score_transport_from_terms(projection_terms_by_module[proposal.module], proposal)
                )
            features.append(tuple(projection_features))
        result.append(
            PackedTransport.from_dict(
                {
                    **proposal.to_dict(),
                    "fold_linear": list(linears),
                    "fold_lowrank_features": [list(row) for row in features],
                }
            )
        )
    return result


def collect_proposals_streaming(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    endpoints_per_sign: int,
    max_module_candidates: int,
    pair_search: str = "dense",
) -> tuple[float, list[PackedTransport], dict[str, int], int, int]:
    """One proposal pass; each module emits candidates in its backward hook."""

    proposals: list[PackedTransport] = []
    reject_counts: dict[str, int] = defaultdict(int)
    handles = []

    def hook_for(name: str, module: torch.nn.Module):
        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            activation_holder = [inputs[0].detach()]

            # The packed anchor is intentionally frozen.  Its first quantized
            # projection therefore receives an activation with no autograd
            # history, so its output would not require gradients either.  Make
            # that output the leaf at which the response graph starts; this is
            # value preserving and avoids allocating parameter gradients.
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor):
                activations = activation_holder.pop()
                terms = module_response_terms_from_tensors(activations, gradient.detach())
                module_proposals, rejects = build_proposal_candidates_for_module(
                    module_name=name,
                    module=module,
                    terms=terms,
                    activations=activations,
                    endpoints_per_sign=endpoints_per_sign,
                    max_module_candidates=max_module_candidates,
                    pair_search=pair_search,
                )
                proposals.extend(module_proposals)
                for key, value in rejects.items():
                    reject_counts[key] += value
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook_for(name, module)))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        loss = causal_shift_mean_nll(logits, ids)
        loss.backward()
        return float(loss.detach().cpu()), proposals, dict(reject_counts), 1, 1
    finally:
        for handle in handles:
            handle.remove()


def _module_candidate_response_matrix(
    activations: torch.Tensor,
    candidates: Sequence[PackedTransport],
) -> torch.Tensor:
    x = activations.reshape(-1, activations.shape[-1]).float()
    recv_cols = torch.tensor([candidate.receiver_col for candidate in candidates], device=x.device, dtype=torch.long)
    send_cols = torch.tensor([candidate.supplier_col for candidate in candidates], device=x.device, dtype=torch.long)
    recv_delta = torch.tensor([candidate.receiver_delta_bf16 for candidate in candidates], device=x.device, dtype=x.dtype)
    send_delta = torch.tensor([candidate.supplier_delta_bf16 for candidate in candidates], device=x.device, dtype=x.dtype)
    return x.index_select(1, recv_cols) * recv_delta + x.index_select(1, send_cols) * send_delta


def collect_selection_fold_scores_streaming(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    candidates: Sequence[PackedTransport],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    projection_count: int,
    fisher_seed: int,
) -> tuple[float, torch.Tensor, int, int]:
    """Score fixed candidates for one fold using one graph and small response banks."""

    if projection_count != DEFAULT_PROJECTIONS:
        raise ValueError(f"AQCT requires exactly {DEFAULT_PROJECTIONS} Fisher projections")
    candidate_list = list(candidates)
    by_module: dict[str, list[tuple[int, PackedTransport]]] = defaultdict(list)
    for index, candidate in enumerate(candidate_list):
        by_module[candidate.module].append((index, candidate))
    scores = torch.zeros((1 + projection_count, len(candidate_list)), dtype=torch.float64)
    response_by_module: dict[str, torch.Tensor] = {}
    active = {"row": 0}
    handles = []

    def hook_for(name: str):
        local = by_module.get(name, [])
        local_indices = torch.tensor([index for index, _candidate in local], dtype=torch.long)
        local_candidates = [candidate for _index, candidate in local]

        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not local_candidates:
                return
            response_by_module[name] = _module_candidate_response_matrix(inputs[0].detach(), local_candidates)

            # See collect_proposals_streaming: the frozen packed model has no
            # gradient source until the first observed quantized projection.
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor):
                response = response_by_module[name]
                grad = gradient.reshape(-1, gradient.shape[-1]).float()
                n = min(response.shape[0], grad.shape[0])
                rows = torch.tensor([candidate.row for candidate in local_candidates], device=grad.device, dtype=torch.long)
                grad_rows = grad[:n].index_select(1, rows)
                values = (response[:n].to(grad_rows.device) * grad_rows).sum(dim=0).detach().cpu().double()
                scores[active["row"], local_indices] += values
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in modules.items():
            if name in by_module:
                handles.append(module.register_forward_hook(hook_for(name)))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        loss = causal_shift_mean_nll(logits, ids)
        active["row"] = 0
        loss.backward(retain_graph=True)
        with torch.no_grad():
            probabilities = torch.softmax(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), dim=-1)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(fisher_seed))
        for projection in range(projection_count):
            active["row"] = 1 + projection
            noise = torch.randn(probabilities.shape, device=device, generator=generator, dtype=probabilities.dtype)
            cotangent = fisher_cotangent(probabilities, noise).reshape(ids.shape[0], ids.shape[1] - 1, -1)
            objective = (logits[:, :-1, :].float() * cotangent).sum()
            objective.backward(retain_graph=projection + 1 < projection_count)
            del noise, cotangent, objective
        return float(loss.detach().cpu()), scores, 1, 1 + projection_count
    finally:
        response_by_module.clear()
        for handle in handles:
            handle.remove()


def attach_streamed_selection_scores(candidates: Sequence[PackedTransport], fold_scores: Sequence[torch.Tensor]) -> list[PackedTransport]:
    result = []
    for index, candidate in enumerate(candidates):
        linears = []
        features = []
        for scores in fold_scores:
            linears.append(float(scores[0, index]))
            features.append(tuple(float(value) for value in scores[1:, index].tolist()))
        result.append(
            PackedTransport.from_dict(
                {
                    **candidate.to_dict(),
                    "fold_linear": linears,
                    "fold_lowrank_features": [list(row) for row in features],
                }
            )
        )
    return result


def select_transport_variants(
    candidates: Sequence[PackedTransport],
    *,
    budget_transports: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    roots = [candidate.to_root_candidate() for candidate in candidates]
    for candidate in roots:
        validate_transport_candidate(candidate)
    return {
        mode: greedy_transport_selection(
            roots,
            budget=budget_transports,
            mode=mode,
            row_conflict=True,
            enforce_coordinate_conflict=True,
        )
        for mode in SUPPORTED_MODES
    }


def training_p0_gate(selected: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    objectives = {mode: float(selected[mode]["robust_objective"]) for mode in SUPPORTED_MODES}
    interaction = objectives["interaction"]
    passed = interaction < objectives["diagonal"] and interaction < objectives["linear"]
    return {
        "interaction_worst_fold_objective": interaction,
        "diagonal_worst_fold_objective": objectives["diagonal"],
        "linear_worst_fold_objective": objectives["linear"],
        "interaction_strictly_better_than_diagonal_and_linear": passed,
        "passed": passed,
    }


def build_frozen_layout(
    selected: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, PackedTransport],
    module_infeatures: Mapping[str, int],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    """Build standalone-compatible layout where each actual code endpoint is an atom."""

    atom_by_key: dict[tuple[str, int, int], int] = {}
    rows_by_module: dict[str, list[tuple[int, int, int, str]]] = defaultdict(list)
    expanded: dict[str, dict[str, Any]] = {}
    for mode in SUPPORTED_MODES:
        ids = [str(value) for value in selected[mode]["selected_ids"]]
        global_ids = []
        transports = []
        for transport_id in ids:
            transport = candidate_by_id[transport_id]
            infeatures = int(module_infeatures[transport.module])
            for flat, direction in zip(transport.flat_indices(infeatures), (1, -1)):
                key = (transport.module, flat, direction)
                if key not in atom_by_key:
                    atom_by_key[key] = len(atom_by_key)
                    rows_by_module[transport.module].append((atom_by_key[key], flat, direction, transport_id))
                global_ids.append(atom_by_key[key])
            transports.append(transport_id)
        expanded[mode] = {
            "global_ids": global_ids,
            "transport_ids": transports,
            "rule": f"AQCT-{mode}",
        }
    layout = []
    cursor = 0
    remap: dict[int, int] = {}
    for module in sorted(rows_by_module):
        rows = sorted(rows_by_module[module], key=lambda row: (row[1], row[2], row[3]))
        indices = []
        directions = []
        transport_ids = []
        start = cursor
        for old_id, flat, direction, transport_id in rows:
            remap[old_id] = cursor
            indices.append(flat)
            directions.append(direction)
            transport_ids.append(transport_id)
            cursor += 1
        layout.append(
            {
                "module": module,
                "start": start,
                "stop": cursor,
                "indices": indices,
                "directions": directions,
                "transport_ids": transport_ids,
            }
        )
    for value in expanded.values():
        value["global_ids"] = [remap[int(global_id)] for global_id in value["global_ids"]]
    return layout, expanded, {mode: len(value["global_ids"]) for mode, value in expanded.items()}


def validate_selection_structure(
    *,
    selections: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, PackedTransport],
    module_infeatures: Mapping[str, int],
    budget_transports: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    receipts = {}
    for mode, selection in selections.items():
        transport_ids = [str(value) for value in selection["transport_ids"]]
        if len(transport_ids) != budget_transports or len(set(transport_ids)) != len(transport_ids):
            raise ValueError(f"{mode} must contain exactly {budget_transports} unique transports")
        coords: set[tuple[str, int]] = set()
        rows: set[tuple[str, int]] = set()
        code_count = 0
        for transport_id in transport_ids:
            transport = candidate_by_id[transport_id]
            if transport.receiver_direction != 1 or transport.supplier_direction != -1:
                raise ValueError("AQCT transport directions must be receiver +1 and supplier -1")
            if transport.receiver_delta_bf16 + transport.supplier_delta_bf16 != 0.0:
                raise ValueError("transport does not conserve actual BF16 weight sum")
            if transport.receiver_col // DEFAULT_GROUP_SIZE != transport.group or transport.supplier_col // DEFAULT_GROUP_SIZE != transport.group:
                raise ValueError("transport endpoint does not belong to frozen G128 group")
            if (transport.module, transport.row) in rows:
                raise ValueError(f"{mode} selects more than one transport for module row")
            rows.add((transport.module, transport.row))
            for flat in transport.flat_indices(module_infeatures[transport.module]):
                key = (transport.module, flat)
                if key in coords:
                    raise ValueError(f"{mode} has repeated code coordinate")
                coords.add(key)
                code_count += 1
        if code_count != budget_transports * 2:
            raise ValueError(f"{mode} must edit exactly {budget_transports * 2} integer codes")
        receipts[mode] = {"transports": len(transport_ids), "integer_codes": code_count, "rows": len(rows)}
    return receipts


def write_frozen_selection(
    *,
    output: Path,
    anchor: str,
    construction_inputs: Path,
    source_manifest: Path,
    input_manifest: Path,
    checked_input_manifest: Mapping[str, Any],
    singleton_baseline_commitment: Mapping[str, Any],
    candidates_path: Path,
    candidates: Sequence[PackedTransport],
    selected: Mapping[str, Mapping[str, Any]],
    module_infeatures: Mapping[str, int],
    module_metadata_hashes: Mapping[str, str],
    timings: Mapping[str, float],
    counts: Mapping[str, Any],
    budget_transports: int = DEFAULT_BUDGET_TRANSPORTS,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    candidate_by_id = {candidate.id: candidate for candidate in candidates}
    layout, selections, code_counts = build_frozen_layout(selected, candidate_by_id, module_infeatures)
    structure = validate_selection_structure(
        selections=selections,
        candidate_by_id=candidate_by_id,
        module_infeatures=module_infeatures,
        budget_transports=budget_transports,
    )
    frozen = {
        "protocol": "activation_quotient_code_transport",
        "protocol_report": "report/activation_quotient_code_transport_protocol_20260914-190558.md",
        "anchor": anchor,
        "source_manifest": str(source_manifest),
        "manifest_sha256": sha256_file(source_manifest),
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": sha256_file(input_manifest),
        "construction_inputs": str(construction_inputs),
        "construction_inputs_sha256": sha256_file(construction_inputs),
        "candidates_sha256": sha256_file(candidates_path),
        "source_sha256": sha256_file(Path(__file__)),
        "core_source_sha256": sha256_file(Path(__file__).with_name("root_lattice_code_transport.py")),
        "segments": {"proposal": PROPOSAL_SEGMENT, "selection": list(SELECTION_SEGMENTS), "audit": list(AUDIT_SEGMENTS)},
        "expected_audit_inputs_sha256": str(checked_input_manifest["audit"]["file_sha256"]),
        "singleton_baseline_commitment": dict(singleton_baseline_commitment),
        "fisher_projection_count_per_fold": int(counts.get("fisher_projection_count_per_fold", DEFAULT_PROJECTIONS)),
        "fisher_feature_storage": "raw terminal Fisher responses",
        "quadratic_normalization": "applied in root_lattice_code_transport core with factor 1/(2R): ||sum raw_v||^2/(2R)",
        "budget": budget_transports * 2,
        "transport_budget": budget_transports,
        "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
        "actual_code_counts": code_counts,
        "layout": layout,
        "layout_sha256": canonical_layout_sha256(layout),
        "selections": selections,
        "selection_predictions": {
            mode: {
                "fold_objectives": selected[mode]["fold_objectives"],
                "robust_objective": selected[mode]["robust_objective"],
                "steps": selected[mode]["steps"],
            }
            for mode in SUPPORTED_MODES
        },
        "training_p0_gate": training_p0_gate(selected),
        "structure_receipts": structure,
        "module_metadata_hashes": dict(sorted(module_metadata_hashes.items())),
        "timing_seconds": dict(timings),
        "counts": dict(counts),
        "audit_data_accessed_before_freeze_sha": False,
        "selection_frozen_at_unix": time.time(),
    }
    frozen_path = output / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    receipt = {
        "scope": "freeze receipt only; audit segments not loaded",
        "frozen_selection_sha256": sha256_file(frozen_path),
        "freeze_completed_before_audit": True,
        "audit_segments_loaded": False,
        "freeze_receipt_created_at_unix": time.time(),
    }
    (output / "freeze_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return frozen


def apply_transport_selection(
    modules: Mapping[str, torch.nn.Module],
    transports: Sequence[PackedTransport],
    *,
    module_infeatures: Mapping[str, int],
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    originals: dict[str, torch.Tensor] = {}
    receipts = []
    try:
        by_module: dict[str, list[PackedTransport]] = defaultdict(list)
        for transport in transports:
            by_module[transport.module].append(transport)
        for module_name, rows in by_module.items():
            module = modules[module_name]
            codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
            flat = codes.flatten().clone()
            for transport in rows:
                if transport.receiver_direction != 1 or transport.supplier_direction != -1:
                    raise ValueError("AQCT replay requires receiver +1 and supplier -1")
                recv, send = transport.flat_indices(module_infeatures[module_name])
                flat[recv] += transport.receiver_direction
                flat[send] += transport.supplier_direction
            if int(flat.min()) < 0 or int(flat.max()) > 7:
                raise ValueError("selection replay would violate W3 code box")
            originals[module_name] = module.qweight.detach().cpu().clone()
            with torch.no_grad():
                module.qweight.copy_(pack_weight_codes(flat.reshape(codes.shape)).to(module.qweight.device))
            receipts.append({"module": module_name, "transports": len(rows), "codes": 2 * len(rows), "applied": True})
        return originals, receipts
    except Exception:
        restore_transport_selection(modules, originals)
        raise


def restore_transport_selection(modules: Mapping[str, torch.nn.Module], originals: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    with torch.no_grad():
        for name, tensor in originals.items():
            modules[name].qweight.copy_(tensor.to(modules[name].qweight.device))
            if not torch.equal(modules[name].qweight.detach().cpu(), tensor):
                raise RuntimeError(f"qweight restore failed for {name}")
    return {"qweight_tensors_restored": len(originals), "verified_equal": True}


def audit_packed_replay_structure(
    modules: Mapping[str, torch.nn.Module],
    transports: Sequence[PackedTransport],
    *,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
) -> dict[str, Any]:
    """Verify packed-code replay invariants before running audit forwards."""

    receipts = []
    seen: set[tuple[str, int, int]] = set()
    rows: set[tuple[str, int]] = set()
    for transport in transports:
        if transport.module not in modules:
            raise ValueError(f"missing module for transport {transport.id}")
        module = modules[transport.module]
        state = unpack_module_quant_state(module, expected_group_size=expected_group_size)
        codes = state["codes"]
        zeros = state["zeros"]
        scales = state["scales"]
        if transport.receiver_col // expected_group_size != transport.group:
            raise ValueError("receiver column/group mismatch")
        if transport.supplier_col // expected_group_size != transport.group:
            raise ValueError("supplier column/group mismatch")
        if transport.receiver_col == transport.supplier_col:
            raise ValueError("transport endpoints must be distinct")
        if (transport.module, transport.row) in rows:
            raise ValueError("selection contains more than one transport for one module row")
        rows.add((transport.module, transport.row))
        coords = (
            (transport.module, transport.row, transport.receiver_col),
            (transport.module, transport.row, transport.supplier_col),
        )
        if seen.intersection(coords):
            raise ValueError("selection repeats a packed code coordinate")
        seen.update(coords)
        recv_code = int(codes[transport.row, transport.receiver_col])
        send_code = int(codes[transport.row, transport.supplier_col])
        recv_new = recv_code + transport.receiver_direction
        send_new = send_code + transport.supplier_direction
        if not (0 <= recv_new <= 7 and 0 <= send_new <= 7):
            raise ValueError("transport replay violates W3 code box")
        if recv_code + send_code != recv_new + send_new:
            raise ValueError("transport replay changes integer code sum")
        scale = scales[transport.row, transport.group]
        zero = zeros[transport.row, transport.group]
        old = torch.tensor(
            [bf16_code_value(scale, zero, recv_code), bf16_code_value(scale, zero, send_code)],
            dtype=torch.float32,
        )
        new = torch.tensor(
            [bf16_code_value(scale, zero, recv_new), bf16_code_value(scale, zero, send_new)],
            dtype=torch.float32,
        )
        actual_recv_delta = float(new[0] - old[0])
        actual_send_delta = float(new[1] - old[1])
        if actual_recv_delta != transport.receiver_delta_bf16 or actual_send_delta != transport.supplier_delta_bf16:
            raise ValueError("transport replay actual BF16 deltas differ from frozen candidate deltas")
        if float(old.sum()) != float(new.sum()):
            raise ValueError("transport replay changes actual BF16 dequantized weight sum")
        receipts.append(
            {
                "id": transport.id,
                "module": transport.module,
                "row": transport.row,
                "group": transport.group,
                "integer_sum_preserved": True,
                "bf16_weight_sum_preserved": True,
                "receiver_delta_bf16": actual_recv_delta,
                "supplier_delta_bf16": actual_send_delta,
            }
        )
    return {"transports": len(receipts), "integer_codes": 2 * len(receipts), "receipts": receipts}


@torch.inference_mode()
def mean_nll_segments(model: torch.nn.Module, segments: Sequence[torch.Tensor], device: torch.device) -> float:
    total = 0.0
    tokens = 0
    for segment in segments:
        ids = segment.to(device)
        logits = model(input_ids=ids, use_cache=False).logits.float()
        labels = ids[:, 1:].contiguous()
        total += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"))
        tokens += int(labels.numel())
    return total / tokens


def load_committed_singleton_bank(
    frozen: Mapping[str, Any],
    *,
    source_manifest: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    commitment = frozen.get("singleton_baseline_commitment")
    if not isinstance(commitment, dict):
        raise ValueError("frozen selection lacks singleton baseline commitment")
    responses_dir = Path(str(commitment["responses_dir"]))
    selection_dir = Path(str(commitment["selection_dir"]))
    metadata_path = responses_dir / "summary.json"
    response_path = responses_dir / "responses.safetensors"
    baseline_frozen_path = selection_dir / "frozen_selection.json"
    baseline_audit_path = selection_dir / "audit.json"
    expected_hashes = {
        metadata_path: commitment["metadata_sha256"],
        response_path: commitment["responses_sha256"],
        baseline_frozen_path: commitment["frozen_selection_sha256"],
        baseline_audit_path: commitment["audit_receipt_sha256"],
    }
    for path, expected in expected_hashes.items():
        if sha256_file(path) != expected:
            raise ValueError(f"committed singleton artifact hash changed: {path}")
    metadata = json.loads(metadata_path.read_text())
    baseline_frozen = json.loads(baseline_frozen_path.read_text())
    validate_sources(
        responses_dir,
        selection_dir,
        source_manifest,
        metadata,
        baseline_frozen,
        expected_budget=256,
    )
    selected_ids = baseline_frozen.get("selections", {}).get("nll_gradient", {}).get("global_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != 256:
        raise ValueError("committed singleton selection is not a 256-code nll_gradient control")
    if json_sha256(selected_ids) != commitment["selected_global_ids_sha256"]:
        raise ValueError("committed singleton selected ids changed")
    bank = build_selected_bank(metadata["layout"], [int(value) for value in selected_ids])
    receipt = {
        "method": commitment["method"],
        "code_budget": 256,
        "responses_sha256": commitment["responses_sha256"],
        "frozen_selection_sha256": commitment["frozen_selection_sha256"],
        "selected_global_ids_sha256": commitment["selected_global_ids_sha256"],
    }
    return bank, receipt


def prefix_prediction(selection: Mapping[str, Any], candidates: Mapping[str, PackedTransport], prefix: int) -> list[float]:
    roots = [candidates[item].to_root_candidate() for item in selection["transport_ids"][:prefix]]
    if not roots:
        return []
    return fold_objectives(roots)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    if len(set(xs)) == 1 or len(set(ys)) == 1:
        return None
    def average_ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: (values[index], index))
        ranks = [0.0] * len(values)
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and values[order[stop]] == values[order[start]]:
                stop += 1
            average = 0.5 * (start + stop - 1)
            for position in range(start, stop):
                ranks[order[position]] = average
            start = stop
        return ranks

    xv = torch.tensor(average_ranks(xs), dtype=torch.float64)
    yv = torch.tensor(average_ranks(ys), dtype=torch.float64)
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    denom = xv.square().sum().sqrt() * yv.square().sum().sqrt()
    return None if float(denom) == 0.0 else float((xv * yv).sum() / denom)


def audit_p0_gate(
    anchor_nll: float,
    variants: Mapping[str, Mapping[str, Any]],
    *,
    frozen_before_audit_data_access: bool = True,
    singleton_same_fold_nll: float | None = None,
    training_p0_passed: bool = True,
) -> dict[str, Any]:
    interaction_nll = float(variants["interaction"]["audit_nll"])
    control_nlls = {mode: float(variants[mode]["audit_nll"]) for mode in ("diagonal", "linear")}
    best_nll = min([interaction_nll, *control_nlls.values()])
    spearman_value = variants["interaction"].get("prefix_spearman")
    direction = float(variants["interaction"].get("prefix_direction_agreement", 0.0))
    structure = all(int(variants[mode]["packed_replay_structure"]["transports"]) == DEFAULT_BUDGET_TRANSPORTS for mode in SUPPORTED_MODES)
    singleton_check: bool | str = (
        "unverified"
        if singleton_same_fold_nll is None
        else interaction_nll <= float(singleton_same_fold_nll) * 1.005
    )
    checks = {
        "training_interaction_predicted_dominance": training_p0_passed,
        "interaction_improves_anchor": interaction_nll < anchor_nll,
        "interaction_strictly_beats_at_least_one_transport_control": any(interaction_nll < value for value in control_nlls.values()),
        "interaction_within_0p1_percent_of_best_aqct": interaction_nll <= best_nll * 1.001,
        "prefix_spearman_at_least_0p5": spearman_value is not None and float(spearman_value) >= 0.5,
        "prefix_direction_at_least_0p6": direction >= 0.6,
        "structure_gate": structure,
        "frozen_before_audit_data_access": frozen_before_audit_data_access,
        "single_coordinate_baseline_same_fold_within_0p5_percent": singleton_check,
    }
    passed_without_singleton = all(
        value is True
        for key, value in checks.items()
        if key != "single_coordinate_baseline_same_fold_within_0p5_percent"
    )
    full_allowed = passed_without_singleton and singleton_check is True
    return {
        "checks": checks,
        "passed_without_single_coordinate_baseline": passed_without_singleton,
        "full_evaluation_allowed": full_allowed,
        "note": (
            "single-coordinate same-fold comparison is unverified; do not claim superiority"
            if singleton_same_fold_nll is None
            else "single-coordinate NLL-gradient-256 was replayed on the same frozen audit segments"
        ),
    }


def audit_frozen_selection(
    *,
    selection_dir: Path,
    candidates_path: Path,
    anchor: str,
    audit_inputs: Path,
    input_manifest: Path,
    output: Path | None = None,
    loader: str = "transformers",
    gptq_backend: str = "torch",
    device: torch.device | None = None,
) -> dict[str, Any]:
    frozen_path = selection_dir / "frozen_selection.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(frozen_path)
    frozen_sha = sha256_file(frozen_path)
    receipt_path = selection_dir / "freeze_receipt.json"
    if not receipt_path.is_file():
        raise FileNotFoundError("immutable freeze_receipt.json is required before audit")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("frozen_selection_sha256") != frozen_sha:
        raise ValueError("freeze receipt hash does not match frozen_selection.json")
    if receipt.get("audit_segments_loaded") is not False or receipt.get("freeze_completed_before_audit") is not True:
        raise ValueError("invalid freeze receipt state")
    frozen = json.loads(frozen_path.read_text())
    if frozen.get("anchor") != anchor:
        raise ValueError("audit anchor does not match frozen selection")
    if frozen.get("candidates_sha256") != sha256_file(candidates_path):
        raise ValueError("audit candidate file hash does not match frozen selection")
    if frozen.get("input_manifest_sha256") != sha256_file(input_manifest):
        raise ValueError("audit input manifest hash does not match frozen selection")
    source_manifest = Path(str(frozen.get("source_manifest", "")))
    if frozen.get("manifest_sha256") != sha256_file(source_manifest):
        raise ValueError("source evaluation manifest hash changed after freeze")
    checked_input_manifest = validate_aqct_input_manifest(
        input_manifest,
        anchor=anchor,
        audit_inputs=audit_inputs,
        verify_file_hash=False,
    )
    candidates_payload = json.loads(candidates_path.read_text())
    if candidates_payload.get("anchor") != anchor:
        raise ValueError("candidate artifact anchor does not match audit anchor")
    candidates = {row["id"]: PackedTransport.from_dict(row) for row in candidates_payload["candidates"]}
    singleton_bank, singleton_receipt = load_committed_singleton_bank(
        frozen,
        source_manifest=source_manifest,
    )
    device = torch.device("cuda:0" if device is None else device)
    model, _ = load_checkpoint(anchor, loader=loader, dtype=torch.bfloat16, device=device, gptq_backend=gptq_backend)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}
    module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
    expected_metadata = frozen.get("module_metadata_hashes", {})
    if expected_metadata:
        current_metadata = {name: module_metadata_hash(modules[name]) for name in expected_metadata}
        if current_metadata != expected_metadata:
            raise ValueError("loaded model quantization metadata hash differs from frozen selection")
    audit_data_access_started_at_unix = time.time()
    audit_inputs_sha256 = sha256_file(audit_inputs)
    if audit_inputs_sha256 != checked_input_manifest["audit"]["file_sha256"]:
        raise ValueError("audit input file hash does not match AQCT input manifest")
    if audit_inputs_sha256 != frozen.get("expected_audit_inputs_sha256"):
        raise ValueError("audit input file hash does not match precommitted frozen hash")
    input_ids = load_audit_inputs(audit_inputs)
    audit_segments = audit_batches(input_ids)
    candidate_by_id = candidates
    structure_receipts = validate_selection_structure(
        selections=frozen["selections"],
        candidate_by_id=candidate_by_id,
        module_infeatures=module_infeatures,
        budget_transports=int(frozen.get("transport_budget", DEFAULT_BUDGET_TRANSPORTS)),
    )
    anchor_started = time.perf_counter()
    anchor_nll = mean_nll_segments(model, audit_segments, device)
    anchor_seconds = time.perf_counter() - anchor_started
    variants: dict[str, Any] = {}
    intervention_forward_passes = 0
    for mode in SUPPORTED_MODES:
        selection = frozen["selections"][mode]
        transport_ids = [str(item) for item in selection["transport_ids"]]
        actual_prefix = []
        predicted_prefix = []
        full_transports = [candidate_by_id[item] for item in transport_ids]
        replay_structure = audit_packed_replay_structure(modules, full_transports)
        originals: dict[str, torch.Tensor] = {}
        try:
            originals, apply_receipts = apply_transport_selection(modules, full_transports, module_infeatures=module_infeatures)
            actual_nll = mean_nll_segments(model, audit_segments, device)
            intervention_forward_passes += len(audit_segments)
        finally:
            restore_receipt = restore_transport_selection(modules, originals)
        # Prefix audits are fixed by protocol; they do not affect selection.
        for prefix in PREFIX_TRANSPORTS:
            originals = {}
            try:
                originals, _ = apply_transport_selection(
                    modules, full_transports[:prefix], module_infeatures=module_infeatures
                )
                prefix_nll = mean_nll_segments(model, audit_segments, device)
                intervention_forward_passes += len(audit_segments)
            finally:
                restore_transport_selection(modules, originals)
            pred = prefix_prediction(selection, candidate_by_id, prefix)
            predicted_prefix.append(max(pred) if pred else 0.0)
            actual_prefix.append(prefix_nll - anchor_nll)
        signs = [
            (pred == 0 and act == 0) or ((pred < 0) == (act < 0))
            for pred, act in zip(predicted_prefix, actual_prefix)
        ]
        variants[mode] = {
            "audit_nll": actual_nll,
            "audit_delta_vs_anchor": actual_nll - anchor_nll,
            "packed_replay_structure": replay_structure,
            "apply_receipts": apply_receipts,
            "restore_receipt": restore_receipt,
            "prefixes": [
                {"transports": p, "predicted": pred, "actual_delta_nll": act}
                for p, pred, act in zip(PREFIX_TRANSPORTS, predicted_prefix, actual_prefix)
            ],
            "prefix_spearman": spearman(predicted_prefix, actual_prefix),
            "prefix_direction_agreement": float(sum(signs) / len(signs)),
        }
    singleton_originals: dict[str, torch.Tensor] = {}
    try:
        singleton_originals, singleton_apply_receipts = apply_selection_actions(
            modules,
            singleton_bank,
            expected_group_size=DEFAULT_GROUP_SIZE,
        )
        singleton_nll = mean_nll_segments(model, audit_segments, device)
        intervention_forward_passes += len(audit_segments)
    finally:
        singleton_restore_receipt = restore_selection_actions(modules, singleton_originals)
    singleton_control = {
        **singleton_receipt,
        "audit_nll": singleton_nll,
        "audit_delta_vs_anchor": singleton_nll - anchor_nll,
        "apply_receipts": singleton_apply_receipts,
        "restore_receipt": singleton_restore_receipt,
    }
    audit = {
        "scope": "post-freeze audit; no reselection performed",
        "frozen_selection_sha256": frozen_sha,
        "candidates_sha256": sha256_file(candidates_path),
        "audit_inputs_sha256": audit_inputs_sha256,
        "input_manifest_sha256": sha256_file(input_manifest),
        "freeze_receipt_sha256": sha256_file(receipt_path),
        "audit_segments": list(AUDIT_SEGMENTS),
        "selection_frozen_at_unix": frozen.get("selection_frozen_at_unix"),
        "audit_data_access_started_at_unix": audit_data_access_started_at_unix,
        "frozen_before_audit_data_access": bool(
            float(frozen.get("selection_frozen_at_unix", float("inf"))) <= audit_data_access_started_at_unix
        ),
        "anchor_nll": anchor_nll,
        "variants": variants,
        "single_coordinate_baseline": singleton_control,
        "structure_receipts": structure_receipts,
        "counts": {
            "anchor_forward_passes": len(audit_segments),
            "intervention_forward_passes": intervention_forward_passes,
            "selection_inside_audit": False,
            "checkpoint_exports": 0,
        },
        "timing_seconds": {"anchor_audit": anchor_seconds},
    }
    audit["p0_gates"] = audit_p0_gate(
        anchor_nll,
        variants,
        frozen_before_audit_data_access=audit["frozen_before_audit_data_access"],
        singleton_same_fold_nll=singleton_nll,
        training_p0_passed=bool(frozen.get("training_p0_gate", {}).get("passed", False)),
    )
    if expected_metadata:
        final_metadata = {name: module_metadata_hash(modules[name]) for name in expected_metadata}
        if final_metadata != expected_metadata:
            raise RuntimeError("quantization metadata hash changed during audit")
        audit["module_metadata_hashes_verified"] = True
    target = selection_dir if output is None else output
    target.mkdir(parents=True, exist_ok=True)
    audit_path = target / "audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return audit


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("AQCT construction requires exactly one visible GPU")
    if int(args.projections) != DEFAULT_PROJECTIONS:
        raise ValueError(f"AQCT protocol requires exactly {DEFAULT_PROJECTIONS} Fisher projections per fold")
    if not args.memory_plan_only and (
        args.budget_transports != DEFAULT_BUDGET_TRANSPORTS
        or args.min_candidates != 4096
        or args.endpoints_per_sign != DEFAULT_ENDPOINTS_PER_SIGN
        or args.max_module_candidates != DEFAULT_MAX_MODULE_CANDIDATES
        or args.fisher_seed != DEFAULT_FISHER_SEED
        or args.modules
    ):
        raise ValueError("AQCT preregistered freeze parameters cannot be overridden")
    started = time.perf_counter()
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    if checked["anchor"] != args.anchor:
        raise ValueError("source manifest anchor does not match --anchor")
    checked_input_manifest = validate_aqct_input_manifest(
        args.input_manifest,
        anchor=args.anchor,
        construction_inputs=args.construction_inputs,
    )
    singleton_baseline_commitment = validate_and_commit_singleton_baseline(
        responses_dir=args.singleton_responses,
        selection_dir=args.singleton_selection,
        source_manifest=args.source_manifest,
    )
    input_ids = load_construction_inputs(args.construction_inputs)
    device = torch.device("cuda:0")
    if args.max_cuda_memory_gib is not None:
        total_memory = torch.cuda.get_device_properties(device).total_memory
        fraction = args.max_cuda_memory_gib * 1024**3 / total_memory
        if not 0 < fraction <= 1:
            raise ValueError("--max-cuda-memory-gib must fit on the visible GPU")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(args.anchor, loader=args.loader, dtype=torch.bfloat16, device=device, gptq_backend=args.gptq_backend)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "qweight") and hasattr(module, "qzeros") and getattr(module, "bits", None) == 3
    }
    if args.modules:
        wanted = set(args.modules)
        modules = {name: module for name, module in modules.items() if name in wanted}
    if not modules:
        raise ValueError("no W3 qweight modules found")
    module_infeatures = {name: int(module.infeatures) for name, module in modules.items()}
    metadata_hashes = {name: module_metadata_hash(module) for name, module in modules.items()}
    memory_plan = estimate_incremental_memory_plan(
        model,
        modules,
        candidates_per_module=args.max_module_candidates,
    )
    memory_plan["model_loaded_cuda_allocated_bytes"] = torch.cuda.memory_allocated()
    memory_plan["visible_gpu_total_bytes"] = torch.cuda.get_device_properties(device).total_memory
    prep_seconds = time.perf_counter() - started
    if args.memory_plan_only:
        args.output.mkdir(parents=True)
        result = {
            "protocol": "activation_quotient_code_transport",
            "status": "memory_plan_only_no_candidate_or_audit_execution",
            "memory_plan": memory_plan,
            "full_evaluation_allowed": False,
        }
        (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        return result

    proposal_started = time.perf_counter()
    proposal_nll, proposals, reject_counts, proposal_fw, proposal_bw = collect_proposals_streaming(
        model,
        modules,
        construction_batch(input_ids, PROPOSAL_SEGMENT),
        device,
        endpoints_per_sign=args.endpoints_per_sign,
        max_module_candidates=args.max_module_candidates,
    )
    proposal_seconds = time.perf_counter() - proposal_started
    proposal_peak_cuda_bytes = torch.cuda.max_memory_allocated()
    if len(proposals) < args.min_candidates:
        args.output.mkdir(parents=True)
        failure = {
            "protocol": "activation_quotient_code_transport",
            "status": "failed_candidate_coverage_gate",
            "anchor": args.anchor,
            "source_manifest": str(args.source_manifest),
            "manifest_sha256": sha256_file(args.source_manifest),
            "construction_inputs": str(args.construction_inputs),
            "construction_inputs_sha256": sha256_file(args.construction_inputs),
            "candidate_count": len(proposals),
            "minimum_candidate_count": args.min_candidates,
            "proposal_nll": proposal_nll,
            "reject_counts": dict(sorted(reject_counts.items())),
            "proposal_seconds": proposal_seconds,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "audit_inputs_accessed": False,
            "full_evaluation_allowed": False,
        }
        (args.output / "summary.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(json.dumps(failure, indent=2, sort_keys=True))
        return failure

    selection_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fold_scores = []
    forwards = proposal_fw
    backwards = proposal_bw
    selection_nll = []
    for fold_index, segment in enumerate(SELECTION_SEGMENTS):
        nll, scores, fw, bw = collect_selection_fold_scores_streaming(
            model,
            modules,
            proposals,
            construction_batch(input_ids, segment),
            device,
            projection_count=args.projections,
            fisher_seed=args.fisher_seed + fold_index,
        )
        selection_nll.append(nll)
        forwards += fw
        backwards += bw
        fold_scores.append(scores)
    candidates = sorted(
        attach_streamed_selection_scores(proposals, fold_scores),
        key=lambda item: item.id,
    )
    selected = select_transport_variants(candidates, budget_transports=args.budget_transports)
    train_gate = training_p0_gate(selected)
    selection_seconds = time.perf_counter() - selection_started
    selection_peak_cuda_bytes = torch.cuda.max_memory_allocated()

    args.output.mkdir(parents=True)
    candidates_path = args.output / "candidates.json"
    candidates_payload = {
        "protocol": "activation_quotient_code_transport",
        "anchor": args.anchor,
        "source_manifest": str(args.source_manifest),
        "manifest_sha256": sha256_file(args.source_manifest),
        "construction_inputs_sha256": sha256_file(args.construction_inputs),
        "segments": {"proposal": PROPOSAL_SEGMENT, "selection": list(SELECTION_SEGMENTS)},
        "candidate_order": {candidate.id: index for index, candidate in enumerate(candidates)},
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    candidates_path.write_text(json.dumps(candidates_payload, indent=2, sort_keys=True), encoding="utf-8")
    metrics = {
        "fold_linear": torch.tensor([candidate.fold_linear for candidate in candidates], dtype=torch.float32),
        "fold_lowrank_features": torch.tensor([candidate.fold_lowrank_features for candidate in candidates], dtype=torch.float32),
        "proposal_score": torch.tensor([candidate.proposal_score for candidate in candidates], dtype=torch.float32),
        "response_energy": torch.tensor([candidate.response_energy for candidate in candidates], dtype=torch.float32),
    }
    save_file(metrics, str(args.output / "metrics.safetensors"))
    timings = {
        "preparation": prep_seconds,
        "proposal": proposal_seconds,
        "selection_scoring_and_greedy": selection_seconds,
        "total_to_freeze": time.perf_counter() - started,
    }
    counts = {
        "candidate_count": len(candidates),
        "fisher_projection_count_per_fold": args.projections,
        "fisher_feature_storage": "raw terminal Fisher responses",
        "quadratic_normalization": "core 1/(2R)",
        "fisher_seed_base": args.fisher_seed,
        "proposal_nll": proposal_nll,
        "selection_nll": selection_nll,
        "forward_passes": forwards,
        "backward_passes": backwards,
        "reject_counts": dict(sorted(reject_counts.items())),
        "candidate_materializations": 0,
        "checkpoint_exports": 0,
        "peak_cuda_allocated_bytes": max(proposal_peak_cuda_bytes, selection_peak_cuda_bytes),
        "proposal_peak_cuda_allocated_bytes": proposal_peak_cuda_bytes,
        "selection_peak_cuda_allocated_bytes": selection_peak_cuda_bytes,
        "memory_plan": memory_plan,
    }
    frozen = write_frozen_selection(
        output=args.output / "selection",
        anchor=args.anchor,
        construction_inputs=args.construction_inputs,
        source_manifest=args.source_manifest,
        input_manifest=args.input_manifest,
        checked_input_manifest=checked_input_manifest,
        singleton_baseline_commitment=singleton_baseline_commitment,
        candidates_path=candidates_path,
        candidates=candidates,
        selected=selected,
        module_infeatures=module_infeatures,
        module_metadata_hashes=metadata_hashes,
        timings=timings,
        counts=counts,
        budget_transports=args.budget_transports,
    )
    summary = {
        "protocol": frozen["protocol"],
        "anchor": args.anchor,
        "output": str(args.output),
        "selection_dir": str(args.output / "selection"),
        "frozen_selection_sha256": sha256_file(args.output / "selection" / "frozen_selection.json"),
        "candidates_sha256": sha256_file(candidates_path),
        "candidate_count": len(candidates),
        "selected": {mode: selected[mode]["selected_ids"] for mode in SUPPORTED_MODES},
        "counts": counts,
        "timing_seconds": timings,
        "gates": {
            "min_candidates": len(candidates) >= args.min_candidates,
            "budget_exhausted": {mode: bool(selected[mode]["exhausted_budget"]) for mode in SUPPORTED_MODES},
            "frozen_before_audit": True,
            "training_p0": train_gate,
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "selected"}, indent=2, sort_keys=True))
    return summary


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("AQCT audit requires exactly one visible GPU")
    if args.max_cuda_memory_gib is not None:
        device = torch.device("cuda:0")
        total_memory = torch.cuda.get_device_properties(device).total_memory
        fraction = args.max_cuda_memory_gib * 1024**3 / total_memory
        if not 0 < fraction <= 1:
            raise ValueError("--max-cuda-memory-gib must fit on the visible GPU")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    audit = audit_frozen_selection(
        selection_dir=args.selection,
        candidates_path=args.candidates,
        anchor=args.anchor,
        audit_inputs=args.audit_inputs,
        input_manifest=args.input_manifest,
        output=args.output,
        loader=args.loader,
        gptq_backend=args.gptq_backend,
    )
    print(json.dumps({key: value for key, value in audit.items() if key != "variants"}, indent=2, sort_keys=True))
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="construct candidates, score selection folds, and freeze selections")
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--input-manifest", type=Path, required=True)
    freeze.add_argument("--singleton-responses", type=Path, required=True)
    freeze.add_argument("--singleton-selection", type=Path, required=True)
    freeze.add_argument("--construction-inputs", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    freeze.add_argument("--gptq-backend", default="torch")
    freeze.add_argument("--modules", nargs="*", default=())
    freeze.add_argument("--budget-transports", type=int, default=DEFAULT_BUDGET_TRANSPORTS)
    freeze.add_argument("--min-candidates", type=int, default=4096)
    freeze.add_argument("--endpoints-per-sign", type=int, default=DEFAULT_ENDPOINTS_PER_SIGN)
    freeze.add_argument("--max-module-candidates", type=int, default=DEFAULT_MAX_MODULE_CANDIDATES)
    freeze.add_argument("--projections", type=int, default=DEFAULT_PROJECTIONS, choices=(DEFAULT_PROJECTIONS,))
    freeze.add_argument("--fisher-seed", type=int, default=DEFAULT_FISHER_SEED)
    freeze.add_argument("--max-cuda-memory-gib", type=float)
    freeze.add_argument("--memory-plan-only", action="store_true")
    freeze.set_defaults(func=command_freeze)

    audit = sub.add_parser("audit", help="post-freeze audit segments 7/8 without reselection")
    audit.add_argument("--anchor", required=True)
    audit.add_argument("--audit-inputs", type=Path, required=True)
    audit.add_argument("--input-manifest", type=Path, required=True)
    audit.add_argument("--selection", type=Path, required=True)
    audit.add_argument("--candidates", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    audit.add_argument("--gptq-backend", default="torch")
    audit.add_argument("--max-cuda-memory-gib", type=float)
    audit.set_defaults(func=command_audit)
    return parser


def write_failure_artifact(args: argparse.Namespace, error: Exception, *, output_existed_before: bool) -> Path | None:
    """Persist an exception receipt without reading any experiment input."""

    if args.command == "freeze":
        target = args.output
        if output_existed_before:
            return None
    else:
        target = args.output if args.output is not None else args.selection
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"failure_{args.command}_{int(time.time() * 1_000_000)}.json"
    payload = {
        "protocol": "activation_quotient_code_transport",
        "command": args.command,
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "input_paths_only": {
            key: str(getattr(args, key))
            for key in (
                "construction_inputs",
                "audit_inputs",
                "input_manifest",
                "source_manifest",
                "singleton_responses",
                "singleton_selection",
            )
            if hasattr(args, key)
        },
        "full_evaluation_allowed": False,
        "created_at_unix": time.time(),
        "source_sha256": sha256_file(Path(__file__)),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main() -> None:
    args = build_parser().parse_args()
    output_existed_before = bool(args.output is not None and args.output.exists())
    try:
        args.func(args)
    except Exception as error:
        write_failure_artifact(args, error, output_existed_before=output_existed_before)
        raise


if __name__ == "__main__":
    main()
