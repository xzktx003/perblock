"""Causal low-rank certified repair (CLCR) diagnostic.

This probe reuses the existing sparse W3 action layout and three calibration
segments from the NLL-gradient selector, but does not form dense output-by-input
gradient matrices.  It streams a small causal token basis, constructs Cauchy
score intervals for every legal atom, and only uses the previous exact
NLL-gradient scores after the fact to audit coverage and top-B support replay.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from research_propagation.probe_option_action_response import build_layer_displacements, load_checkpoint, sha256_file, validate_manifest
from research_propagation.select_nll_code_atoms import (
    causal_shift_mean_nll,
    load_calibration_inputs,
    verify_layout_matches_bank_displacements,
)


RANKS = (1, 2, 4, 8)
BUDGET = 256
MAX_RESIDUAL_MODES = 7


def stable_topk_smallest(values: torch.Tensor, budget: int, candidate_mask: torch.Tensor | None = None) -> list[int]:
    values = torch.as_tensor(values, dtype=torch.float64, device="cpu").flatten()
    if budget < 0 or budget > values.numel():
        raise ValueError("budget must be between zero and value count")
    if not torch.isfinite(values).all():
        raise ValueError("finite values required")
    if candidate_mask is None:
        candidates = range(values.numel())
    else:
        mask = torch.as_tensor(candidate_mask, dtype=torch.bool, device="cpu").flatten()
        if mask.numel() != values.numel():
            raise ValueError("candidate mask shape mismatch")
        candidates = [index for index in range(values.numel()) if bool(mask[index])]
        if len(candidates) < budget:
            raise ValueError("candidate set is smaller than budget")
    return sorted(candidates, key=lambda index: (float(values[index]), index))[:budget]


def kth_smallest_stable(values: torch.Tensor, budget: int) -> float:
    if budget <= 0 or budget > values.numel():
        raise ValueError("budget must be in [1, n]")
    return float(values[stable_topk_smallest(values, budget)[-1]])


def safe_candidate_mask(lower: torch.Tensor, upper: torch.Tensor, budget: int) -> tuple[torch.Tensor, float]:
    lower = torch.as_tensor(lower, dtype=torch.float64, device="cpu").flatten()
    upper = torch.as_tensor(upper, dtype=torch.float64, device="cpu").flatten()
    if lower.shape != upper.shape or not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError("finite aligned interval bounds required")
    if bool((lower > upper).any()):
        raise ValueError("invalid interval bounds: lower must be <= upper")
    threshold = kth_smallest_stable(upper, budget)
    return lower <= threshold, threshold


def exact_fallback_topb(reference_scores: torch.Tensor, candidate_mask: torch.Tensor, budget: int) -> list[int]:
    """Stable exact replay over certified candidates only."""

    return stable_topk_smallest(reference_scores, budget, candidate_mask)


def interval_audit(reference_scores: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, *, atol: float = 1e-10) -> dict[str, Any]:
    reference_scores = torch.as_tensor(reference_scores, dtype=torch.float64, device="cpu").flatten()
    lower = torch.as_tensor(lower, dtype=torch.float64, device="cpu").flatten()
    upper = torch.as_tensor(upper, dtype=torch.float64, device="cpu").flatten()
    if reference_scores.shape != lower.shape or lower.shape != upper.shape:
        raise ValueError("interval audit tensors must align")
    below = reference_scores < lower - atol
    above = reference_scores > upper + atol
    return {
        "covered": bool(not (below.any() or above.any())),
        "below_count": int(below.sum()),
        "above_count": int(above.sum()),
        "max_lower_violation": float((lower - reference_scores).clamp_min(0).max()),
        "max_upper_violation": float((reference_scores - upper).clamp_min(0).max()),
    }


def rank_token_indices(mode_indices: torch.Tensor, rank: int) -> torch.Tensor:
    if rank not in RANKS:
        raise ValueError("unsupported rank")
    mode_indices = torch.as_tensor(mode_indices, dtype=torch.long, device="cpu").flatten()
    need = min(rank, mode_indices.numel())
    return mode_indices[:need]


def token_energy_order(inputs: torch.Tensor, output_gradient: torch.Tensor, *, max_residual_modes: int = MAX_RESIDUAL_MODES) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [sink, top residual tokens] and their ||d_t|| ||x_t|| energies."""

    x = inputs.detach().reshape(-1, inputs.shape[-1]).float()
    g = output_gradient.detach().reshape(-1, output_gradient.shape[-1]).float()
    if x.shape[0] != g.shape[0] or x.shape[0] < 1:
        raise ValueError("input/gradient token dimensions must align")
    energy = x.norm(dim=1).double() * g.norm(dim=1).double()
    residual_count = min(max_residual_modes, max(x.shape[0] - 1, 0))
    if residual_count:
        # Stable device-side sorting avoids one CUDA synchronization per token.
        residual = torch.argsort(energy[1:], descending=True, stable=True)[:residual_count] + 1
        indices = torch.cat((torch.zeros(1, dtype=torch.long, device=x.device), residual))
    else:
        indices = torch.zeros(1, dtype=torch.long, device=x.device)
    return indices.cpu(), energy.index_select(0, indices).cpu()


def residual_squared_norms(inputs: torch.Tensor, output_gradient: torch.Tensor, kept_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = inputs.detach().reshape(-1, inputs.shape[-1]).double().cpu()
    g = output_gradient.detach().reshape(-1, output_gradient.shape[-1]).double().cpu()
    keep = torch.as_tensor(kept_indices, dtype=torch.long, device="cpu").flatten()
    if keep.numel() and (int(keep.min()) < 0 or int(keep.max()) >= x.shape[0]):
        raise ValueError("kept token index out of range")
    row = g.square().sum(0)
    col = x.square().sum(0)
    if keep.numel():
        row -= g.index_select(0, keep).square().sum(0)
        col -= x.index_select(0, keep).square().sum(0)
    return row.clamp_min(0.0), col.clamp_min(0.0)


def sparse_token_responses(inputs: torch.Tensor, output_gradient: torch.Tensor, displacement: torch.Tensor, token_indices: torch.Tensor) -> torch.Tensor:
    displacement = displacement.detach().cpu().coalesce()
    idx = displacement.indices().long()
    values = displacement.values().double()
    x = inputs.detach().reshape(-1, inputs.shape[-1]).double().cpu()
    g = output_gradient.detach().reshape(-1, output_gradient.shape[-1]).double().cpu()
    tokens = torch.as_tensor(token_indices, dtype=torch.long, device="cpu").flatten()
    responses = torch.zeros(values.numel(), dtype=torch.float64)
    for token in tokens.tolist():
        responses += g[token, idx[0]] * x[token, idx[1]] * values
    return responses


def cauchy_intervals(approx_scores: torch.Tensor, row_residual_sq: torch.Tensor, col_residual_sq: torch.Tensor, atom_rows: torch.Tensor, atom_cols: torch.Tensor, atom_deltas: torch.Tensor, *, segments: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    approx_scores = torch.as_tensor(approx_scores, dtype=torch.float64, device="cpu").flatten()
    row_residual_sq = torch.as_tensor(row_residual_sq, dtype=torch.float64, device="cpu")
    col_residual_sq = torch.as_tensor(col_residual_sq, dtype=torch.float64, device="cpu")
    atom_rows = torch.as_tensor(atom_rows, dtype=torch.long, device="cpu").flatten()
    atom_cols = torch.as_tensor(atom_cols, dtype=torch.long, device="cpu").flatten()
    atom_deltas = torch.as_tensor(atom_deltas, dtype=torch.float64, device="cpu").flatten()
    if not (approx_scores.numel() == atom_rows.numel() == atom_cols.numel() == atom_deltas.numel()):
        raise ValueError("atom arrays must align")
    beta = atom_deltas.abs() / float(segments) * row_residual_sq[atom_rows].clamp_min(0.0).sqrt() * col_residual_sq[atom_cols].clamp_min(0.0).sqrt()
    return approx_scores - beta, approx_scores + beta, beta


def per_atom_cauchy_intervals(approx_scores: torch.Tensor, per_atom_row_residual_sq: torch.Tensor, per_atom_col_residual_sq: torch.Tensor, atom_deltas: torch.Tensor, *, segments: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cauchy intervals when residual norms have already been gathered per atom.

    This avoids accidentally indexing module-local row/column residual vectors
    with global or cross-module coordinates.
    """

    approx_scores = torch.as_tensor(approx_scores, dtype=torch.float64, device="cpu").flatten()
    row = torch.as_tensor(per_atom_row_residual_sq, dtype=torch.float64, device="cpu").flatten()
    col = torch.as_tensor(per_atom_col_residual_sq, dtype=torch.float64, device="cpu").flatten()
    atom_deltas = torch.as_tensor(atom_deltas, dtype=torch.float64, device="cpu").flatten()
    if not (approx_scores.numel() == row.numel() == col.numel() == atom_deltas.numel()):
        raise ValueError("per-atom interval arrays must align")
    beta = atom_deltas.abs() / float(segments) * row.clamp_min(0.0).sqrt() * col.clamp_min(0.0).sqrt()
    return approx_scores - beta, approx_scores + beta, beta


def sink_rank_audit(sink_inputs: torch.Tensor, *, atol: float = 0.0) -> dict[str, Any]:
    sink_inputs = torch.as_tensor(sink_inputs, dtype=torch.float64, device="cpu")
    if sink_inputs.ndim != 2 or sink_inputs.shape[0] != 3:
        raise ValueError("sink audit expects [3, width] activations")
    equal01 = torch.allclose(sink_inputs[0], sink_inputs[1], atol=atol, rtol=0.0)
    equal02 = torch.allclose(sink_inputs[0], sink_inputs[2], atol=atol, rtol=0.0)
    return {
        "three_segment_activations_equal": bool(equal01 and equal02),
        "max_abs_deviation_from_segment0": float((sink_inputs - sink_inputs[0]).abs().max()),
        "numeric_rank": int(torch.linalg.matrix_rank(sink_inputs).item()),
    }


def build_rank_projection_from_records(
    records: list[dict[str, torch.Tensor | int]],
    displacement: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build one module's low-rank approximation after all 3 segment records exist.

    All three sink tokens are always included in the approximation, but their
    rank cost is the numeric rank of the three sink activation vectors (rank 1
    when equal).  Residual modes are then selected globally across the segment
    top-7 pool, with at most ``rank - sink_rank`` residual tokens.
    """

    if len(records) != 3:
        raise ValueError("CLCR rank projection expects exactly three segment records")
    displacement = displacement.detach().cpu().coalesce()
    idx = displacement.indices().long()
    values = displacement.values().double()
    sink_x = torch.stack([torch.as_tensor(row["sink_x"], dtype=torch.float64) for row in records])
    sink_audit = sink_rank_audit(sink_x)
    sink_rank = int(sink_audit["numeric_rank"])
    residual_budget = max(0, int(rank) - sink_rank)
    residual_pool: list[tuple[float, int, int, torch.Tensor, torch.Tensor, int]] = []
    for segment, record in enumerate(records):
        top_x = torch.as_tensor(record["top_x"], dtype=torch.float64)
        top_g = torch.as_tensor(record["top_g"], dtype=torch.float64)
        top_indices = torch.as_tensor(record["top_indices"], dtype=torch.long)
        top_energies = torch.as_tensor(record["top_energies"], dtype=torch.float64)
        for local in range(top_indices.numel()):
            residual_pool.append((float(top_energies[local]), segment, int(top_indices[local]), top_x[local], top_g[local], local))
    selected = sorted(residual_pool, key=lambda item: (-item[0], item[1], item[2]))[:residual_budget]
    approx = torch.zeros(values.numel(), dtype=torch.float64)
    row_residual = sum(torch.as_tensor(row["global_row_sq"], dtype=torch.float64).clone() for row in records)
    col_residual = sum(torch.as_tensor(row["global_col_sq"], dtype=torch.float64).clone() for row in records)
    for record in records:
        sx = torch.as_tensor(record["sink_x"], dtype=torch.float64)
        sg = torch.as_tensor(record["sink_g"], dtype=torch.float64)
        approx += sg[idx[0]] * sx[idx[1]] * values / 3.0
        row_residual -= sg.square()
        col_residual -= sx.square()
    for _energy, _segment, token_index, x_vec, g_vec, _local in selected:
        approx += g_vec[idx[0]] * x_vec[idx[1]] * values / 3.0
        row_residual -= g_vec.square()
        col_residual -= x_vec.square()
    row_residual = row_residual.clamp_min(0.0)
    col_residual = col_residual.clamp_min(0.0)
    return approx, row_residual, col_residual, {
        **sink_audit,
        "target_rank": int(rank),
        "sink_rank": sink_rank,
        "residual_budget": residual_budget,
        "selected_residual_count": len(selected),
        "actual_rank_upper_bound": sink_rank + len(selected),
        "rank_within_target": bool(sink_rank + len(selected) <= int(rank)),
        "selected_residual_tokens": [{"segment": int(item[1]), "token_index": int(item[2]), "energy": float(item[0])} for item in selected],
    }


def stable_sha256_json(value: Any) -> str:
    return sha256_file_from_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def sha256_file_from_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def load_reference_artifacts(reference_dir: Path, atom_count: int, expected: dict[str, str] | None = None) -> tuple[torch.Tensor, list[int], dict[str, Any]]:
    scores_path = reference_dir / "atom_nll_scores.safetensors"
    frozen_path = reference_dir / "frozen_selection.json"
    if not scores_path.is_file() or not frozen_path.is_file():
        raise FileNotFoundError("reference selection must contain atom_nll_scores.safetensors and frozen_selection.json")
    tensors = load_file(str(scores_path), device="cpu")
    if "atom_nll_scores" not in tensors:
        raise ValueError("reference atom_nll_scores.safetensors missing atom_nll_scores")
    scores = tensors["atom_nll_scores"].double().cpu()
    if scores.ndim != 2 or scores.shape != (3, atom_count):
        raise ValueError("reference atom_nll_scores shape does not match atom count")
    frozen = json.loads(frozen_path.read_text())
    selection = frozen.get("selections", {}).get("nll_gradient", {})
    ids = [int(value) for value in selection.get("global_ids", [])]
    if len(ids) != BUDGET or len(set(ids)) != BUDGET:
        raise ValueError("reference frozen selection must contain 256 unique NLL ids")
    if any(value < 0 or value >= atom_count for value in ids):
        raise ValueError("reference frozen selection id out of range")
    mean = scores.mean(0)
    stable_ids = stable_topk_smallest(mean, BUDGET)
    if stable_ids != ids:
        raise ValueError("reference frozen ids do not match stable top-256 of FP32-saved atom_nll_scores mean")
    summary_path = reference_dir / "summary.json"
    if expected is not None:
        summary_protocol: dict[str, Any] = {}
        if summary_path.is_file():
            summary_protocol = json.loads(summary_path.read_text()).get("protocol", {})
        required_identity = {
            "manifest_sha256",
            "response_sha256",
            "probe_bank_sha256",
            "calibration_inputs_sha256",
        }
        for key, value in expected.items():
            recorded = []
            if key in frozen:
                recorded.append((f"frozen {key}", frozen[key]))
            if key in summary_protocol:
                recorded.append((f"summary protocol.{key}", summary_protocol[key]))
            if key in required_identity and not recorded:
                raise ValueError(f"reference identity is missing required {key}")
            for location, actual in recorded:
                if actual != value:
                    raise ValueError(f"reference {location} mismatch")
    return scores.mean(0), ids, {
        "reference_scores_sha256": sha256_file(scores_path),
        "reference_frozen_selection_sha256": sha256_file(frozen_path),
        "reference_summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
        "reference_self_replays_stable_top256": True,
        "reference_scores_saved_dtype_note": "atom_nll_scores may be FP32 on disk; stable top-256 is recomputed from the loaded values before posthoc use",
    }


def module_key(name: str) -> str:
    return name.replace(".", "__")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--calibration-inputs", type=Path, required=True)
    parser.add_argument("--reference-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    parser.add_argument(
        "--save-autograd-on-cpu",
        action="store_true",
        help="offload tensors saved for backward to CPU without changing the objective",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    metadata = json.loads((args.responses / "summary.json").read_text())
    if metadata.get("protocol", {}).get("manifest_sha256") != sha256_file(args.source_manifest):
        raise ValueError("response metadata manifest hash mismatch")
    response_path = args.responses / "responses.safetensors"
    bank_path = args.probe / "sparse_action_coordinates.safetensors"
    manifest_sha = sha256_file(args.source_manifest)
    response_sha = sha256_file(response_path)
    bank_sha = sha256_file(bank_path)
    calibration_sha = sha256_file(args.calibration_inputs)
    layout_sha = stable_sha256_json(metadata["layout"])
    calibration_ids = load_calibration_inputs(args.calibration_inputs)
    args.output.mkdir(parents=True)

    device = torch.device("cuda:0")
    if args.max_cuda_memory_gib is not None:
        fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("invalid CUDA allocator memory cap")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    bank = load_file(str(bank_path), device="cpu")
    displacements = build_layer_displacements(modules, bank, checked["diagnostic_layers"], device=device)
    atom_count = verify_layout_matches_bank_displacements(metadata["layout"], displacements, bank)
    layout_by_module = {str(entry["module"]): entry for entry in metadata["layout"]}

    atom_rows = torch.empty(atom_count, dtype=torch.long)
    atom_cols = torch.empty(atom_count, dtype=torch.long)
    atom_deltas = torch.empty(atom_count, dtype=torch.float64)
    mode_tensors: dict[str, torch.Tensor] = {}
    compact_records: dict[str, list[dict[str, torch.Tensor | int]]] = {name: [] for name in layout_by_module}
    exact_segment_nll = []
    current = {"segment": None}
    handles = []

    for name, entry in layout_by_module.items():
        delta = displacements[name].detach().cpu().coalesce()
        start, stop = int(entry["start"]), int(entry["stop"])
        atom_rows[start:stop] = delta.indices()[0].long()
        atom_cols[start:stop] = delta.indices()[1].long()
        atom_deltas[start:stop] = delta.values().double()

    def hook_for(module_name: str):
        entry = layout_by_module[module_name]
        start, stop = int(entry["start"]), int(entry["stop"])
        displacement = displacements[module_name]

        def forward_hook(_module, inputs, output):
            if current["segment"] is None:
                return
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient):
                segment = int(current["segment"])
                hidden = inputs[0].detach()
                grad = gradient.detach()
                mode_idx, mode_energy = token_energy_order(hidden, grad)
                flat_x = hidden.reshape(-1, hidden.shape[-1]).detach().float()
                flat_g = grad.reshape(-1, grad.shape[-1]).detach().float()
                top_residual = mode_idx[1:]
                top_residual_device = top_residual.to(flat_x.device)
                # Reductions remain FP64, but only compact vectors and selected
                # token modes cross to CPU; full T x width tensors do not.
                global_row_sq = flat_g.double().square().sum(0).cpu()
                global_col_sq = flat_x.double().square().sum(0).cpu()
                compact_records[module_name].append({
                    "segment": segment,
                    "sink_x": flat_x[0].double().cpu(),
                    "sink_g": flat_g[0].double().cpu(),
                    "top_indices": top_residual.long(),
                    "top_x": flat_x.index_select(0, top_residual_device).double().cpu(),
                    "top_g": flat_g.index_select(0, top_residual_device).double().cpu(),
                    "top_energies": mode_energy[1:].double(),
                    "global_row_sq": global_row_sq,
                    "global_col_sq": global_col_sq,
                })
                prefix = f"{module_key(module_name)}__segment{segment}"
                mode_tensors[f"{prefix}__mode_token_indices"] = mode_idx
                mode_tensors[f"{prefix}__mode_energies"] = mode_energy
                mode_tensors[f"{prefix}__global_row_sq_norms"] = global_row_sq
                mode_tensors[f"{prefix}__global_col_sq_norms"] = global_col_sq
                return gradient

            output.register_hook(backward)

        return forward_hook

    acquisition_started = time.perf_counter()
    try:
        for module_name in layout_by_module:
            handles.append(modules[module_name].register_forward_hook(hook_for(module_name)))
        for segment, row in enumerate(calibration_ids):
            current["segment"] = segment
            ids = row.unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            saved_tensor_context = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.save_autograd_on_cpu else nullcontext()
            with saved_tensor_context:
                logits = model(input_ids=ids, use_cache=False).logits
                loss = causal_shift_mean_nll(logits, ids)
                exact_segment_nll.append(float(loss.detach().cpu()))
                loss.backward()
            del logits, loss
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    acquisition_seconds = time.perf_counter() - acquisition_started

    metrics: dict[str, torch.Tensor] = dict(mode_tensors)
    rank_summaries: dict[str, Any] = {}
    best_efficiency = False
    candidate_masks: dict[int, torch.Tensor] = {}
    structural_by_rank: dict[str, Any] = {}
    for rank in RANKS:
        approx_rank = torch.empty(atom_count, dtype=torch.float64)
        per_atom_row_sq = torch.empty(atom_count, dtype=torch.float64)
        per_atom_col_sq = torch.empty(atom_count, dtype=torch.float64)
        structural_by_rank[str(rank)] = {}
        for name, entry in layout_by_module.items():
            start, stop = int(entry["start"]), int(entry["stop"])
            module_approx, row_sq, col_sq, structure = build_rank_projection_from_records(compact_records[name], displacements[name], rank)
            approx_rank[start:stop] = module_approx
            per_atom_row_sq[start:stop] = row_sq[atom_rows[start:stop]]
            per_atom_col_sq[start:stop] = col_sq[atom_cols[start:stop]]
            structural_by_rank[str(rank)][name] = structure
        lower, upper, beta = per_atom_cauchy_intervals(approx_rank, per_atom_row_sq, per_atom_col_sq, atom_deltas)
        candidate_mask, threshold = safe_candidate_mask(lower, upper, BUDGET)
        candidate_masks[rank] = candidate_mask
        metrics[f"rank{rank}__approx_scores"] = approx_rank
        metrics[f"rank{rank}__lower"] = lower
        metrics[f"rank{rank}__upper"] = upper
        metrics[f"rank{rank}__beta"] = beta
        metrics[f"rank{rank}__candidate_mask"] = candidate_mask.to(torch.int8)
        candidate_count = int(candidate_mask.sum())
        best_efficiency = best_efficiency or candidate_count / atom_count <= 0.10
        residual_tokens_upper_bound = 3 * 2048
        residual_tokens_after_projection_estimate = max(
            residual_tokens_upper_bound - min(int(row["actual_rank_upper_bound"]) for row in structural_by_rank[str(rank)].values()),
            0,
        )
        rank_summaries[str(rank)] = {
            "upper_threshold_B": threshold,
            "candidate_count": candidate_count,
            "candidate_fraction": candidate_count / atom_count,
            "exact_fallback_atoms_needed": candidate_count,
            "exact_fallback_status": "posthoc_simulated_not_implemented_in_this_probe",
            "estimated_exact_fallback_token_atom_madds_upper_bound": int(candidate_count * residual_tokens_upper_bound),
            "estimated_exact_fallback_token_atom_madds_after_projection_estimate": int(candidate_count * residual_tokens_after_projection_estimate),
            "estimated_full_exact_token_atom_madds": int(atom_count * 3 * 2048),
            "interval_audit": None,
            "replay_matches_reference_top256": None,
            "replay_top256_ids": None,
            "estimated_lowrank_atom_ops": int(atom_count * rank),
            "estimated_exact_fallback_atom_ops": candidate_count,
            "full_exact_atom_ops": atom_count,
        }
    save_file(metrics, str(args.output / "metrics.safetensors"))
    construction_receipt = {
        "scope": "CLCR fixed-bank-direction interval construction; candidate masks frozen before posthoc reference loading",
        "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        "reference_loaded": False,
        "reference_used_for_candidate_construction": False,
        "posthoc_exact_fallback_implemented": False,
        "rank_summaries_before_reference": {
            rank: {key: value for key, value in row.items() if key not in ("replay_top256_ids",)}
            for rank, row in rank_summaries.items()
        },
    }
    (args.output / "construction_receipt.json").write_text(json.dumps(construction_receipt, indent=2), encoding="utf-8")

    reference_scores, reference_ids, reference_hashes = load_reference_artifacts(args.reference_selection, atom_count, expected={
        "manifest_sha256": manifest_sha,
        "response_sha256": response_sha,
        "probe_bank_sha256": bank_sha,
        "calibration_inputs_sha256": calibration_sha,
        "layout_sha256": layout_sha,
    })
    correctness_by_rank = {}
    for rank in RANKS:
        lower = metrics[f"rank{rank}__lower"]
        upper = metrics[f"rank{rank}__upper"]
        candidate_mask = candidate_masks[rank]
        replay_ids = exact_fallback_topb(reference_scores, candidate_mask, BUDGET)
        coverage = interval_audit(reference_scores, lower, upper)
        rank_summaries[str(rank)]["interval_audit"] = coverage
        rank_summaries[str(rank)]["replay_matches_reference_top256"] = replay_ids == reference_ids
        rank_summaries[str(rank)]["replay_top256_ids"] = replay_ids
        correctness_by_rank[str(rank)] = bool(coverage["covered"] and replay_ids == reference_ids)
    structure_gate_by_rank = {
        rank: bool(all(row["rank_within_target"] for row in modules_.values()))
        for rank, modules_ in structural_by_rank.items()
    }
    qualified_ranks = [
        rank for rank, row in rank_summaries.items()
        if correctness_by_rank[rank]
        and structure_gate_by_rank[rank]
        and float(row["candidate_fraction"]) <= 0.10
    ]
    summary = {
        "protocol": {
            "responses": str(args.responses),
            "source_manifest": str(args.source_manifest),
            "probe": str(args.probe),
            "calibration_inputs": str(args.calibration_inputs),
            "reference_selection": str(args.reference_selection),
            "anchor": checked["anchor"],
            "manifest_sha256": manifest_sha,
            "response_sha256": response_sha,
            "probe_bank_sha256": bank_sha,
            "calibration_inputs_sha256": calibration_sha,
            "layout_sha256": layout_sha,
            "source_sha256": sha256_file(Path(__file__)),
            "construction_receipt_sha256": sha256_file(args.output / "construction_receipt.json"),
            **reference_hashes,
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
            "labels_used": "no external labels; next-token self-supervised targets only",
            "reference_used_for_candidate_construction": False,
            "action_space_scope": "fixed upstream sparse action bank directions only; not all legal model actions",
            "saved_autograd_tensors_on_cpu": bool(args.save_autograd_on_cpu),
        },
        "atom_count": atom_count,
        "budget": BUDGET,
        "ranks": rank_summaries,
        "structure_by_rank": structural_by_rank,
        "gate_summary": {
            "correctness_gate": bool(all(correctness_by_rank.values())),
            "efficiency_gate_any_rank_le_10pct": bool(best_efficiency),
            "structure_gate_by_rank": structure_gate_by_rank,
            "structure_gate_any_rank": bool(any(structure_gate_by_rank.values())),
            "qualified_ranks_passing_structure_correctness_and_efficiency": qualified_ranks,
            "all_required_gates_same_rank": bool(qualified_ranks),
            "candidate_checkpoints": 0,
        },
        "initial_segment_nll": exact_segment_nll,
        "counts": {"forward_passes": 3, "backward_passes": 3, "candidate_materializations": 0, "checkpoint_exports": 0},
        "timing_seconds": {
            "streaming_acquisition": acquisition_seconds,
            "total_probe_walltime_not_full_algorithm_time": time.perf_counter() - started,
        },
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    receipt = {
        "scope": "CLCR fixed-bank-direction structural certificate diagnostic; no quality evaluation and no implemented exact fallback run",
        "summary_sha256": sha256_file(args.output / "summary.json"),
        "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        "construction_receipt_sha256": sha256_file(args.output / "construction_receipt.json"),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "ranks"}, indent=2))


if __name__ == "__main__":
    main()
