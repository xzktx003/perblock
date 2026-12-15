"""Functional Majorized Code Repair (FMCR) selector.

FMCR is a pre-registered diagnostic selector.  It fixes the quantized anchor
layer input and Q/K routing, applies FP V weights only to that same input, and
selects legal W3 code moves with a local post-W_O Gershgorin majorizer.  The
guarantee is only for this fixed local squared objective; it does not bound
downstream layers, recomputed trajectories, generation, or NLL, and novelty is
unproven.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.collect_attention_prefix_moments import attention_rows, fixed_query_indices
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.probe_option_action_response import module_layer, sha256_file, validate_manifest, validate_quant_module
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_sink_functional_code_projection import load_fp_v_weights, validate_fp_shapes


RULES = (
    "postwo_majorized_full_teacher",
    "preo_full_teacher",
    "local_full_teacher",
    "postwo_majorized_sink_teacher",
)


def dequant_qlinear_weight_bf16(module: torch.nn.Module, *, expected_group_size: int = 128) -> torch.Tensor:
    """Return the deployed BF16 dequantized packed W3 linear weight [out, in]."""

    validate_quant_module(module, expected_group_size=expected_group_size)
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (int(module.outfeatures), int(module.infeatures)):
        raise ValueError("qweight code shape does not match module features")
    zeros = _unpack_zero_codes(
        module.qzeros.detach().cpu(), bits=3, out_features=int(module.outfeatures)
    ).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    groups = torch.arange(int(module.infeatures), dtype=torch.long) // expected_group_size
    weight = scales[:, groups] * (codes.float() - zeros[:, groups].float())
    return weight.to(torch.bfloat16)


def legal_code_delta_matrices(
    module: torch.nn.Module, *, expected_group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return legal masks and actual BF16 dequantized ±1 deltas for all coords."""

    validate_quant_module(module, expected_group_size=expected_group_size)
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    zeros = _unpack_zero_codes(
        module.qzeros.detach().cpu(), bits=3, out_features=int(module.outfeatures)
    ).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    groups = torch.arange(int(module.infeatures), dtype=torch.long) // expected_group_size
    zero = zeros[:, groups]
    scale = scales[:, groups]
    old = (scale * (codes.float() - zero.float())).to(torch.bfloat16).float()
    minus_legal = codes > 0
    plus_legal = codes < 7
    minus_delta = (scale * ((codes - 1).float() - zero.float())).to(torch.bfloat16).float() - old
    plus_delta = (scale * ((codes + 1).float() - zero.float())).to(torch.bfloat16).float() - old
    return minus_legal, plus_legal, minus_delta.double(), plus_delta.double()


def gqa_feature_slice(kv: int, head_dim: int, heads_per_kv: int) -> tuple[slice, torch.Tensor]:
    """Map one KV head to the repeated query-head pre-W_O feature columns."""

    head_start = kv * heads_per_kv
    head_stop = (kv + 1) * heads_per_kv
    cols = []
    for head in range(head_start, head_stop):
        cols.extend(range(head * head_dim, (head + 1) * head_dim))
    return slice(head_start, head_stop), torch.tensor(cols, dtype=torch.long)


def gershgorin_majorizer(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return H=W^T W and D=diag(sum abs row H)."""

    w = weight.float().double()
    hessian = w.t().matmul(w)
    diag = hessian.abs().sum(dim=1)
    return hessian, diag


def min_psd_margin(matrix: torch.Tensor) -> float:
    """Small dense PSD check used only for diagnostics/tests."""

    return float(torch.linalg.eigvalsh(matrix.double()).min().cpu())


def majorizer_dominance_margin(hessian: torch.Tensor, diag: torch.Tensor, *, atol: float = 1e-8) -> dict[str, float]:
    """Check the real-model Gershgorin certificate without full eigendecomposition."""

    h = hessian.double()
    d = diag.double()
    symmetry = float((h - h.t()).abs().max().cpu())
    offdiag_abs = h.abs().sum(dim=1) - h.diag().abs()
    margins = d - h.diag() - offdiag_abs
    min_margin = float(margins.min().cpu())
    min_diag = float((d - h.diag()).min().cpu())
    if symmetry > atol:
        raise ValueError(f"H is not symmetric within tolerance: {symmetry}")
    if min_diag < -atol or min_margin < -atol:
        raise ValueError("D-H failed diagonal dominance certificate")
    return {"symmetry_max_abs": symmetry, "min_diagonal": min_diag, "min_diagonal_dominance_margin": min_margin}


def accumulate_fmcr_coefficients(
    coeffs: dict[str, torch.Tensor],
    hidden: torch.Tensor,
    alpha_group: torch.Tensor,
    residual_group: torch.Tensor,
    hessian_sub: torch.Tensor,
    diag_sub: torch.Tensor,
    *,
    heads_per_kv: int,
) -> None:
    """Accumulate all-channel coefficients for one KV group.

    Shapes:
      hidden: [B,L,I], alpha_group: [B,G,Q,L], residual_group: [B,L,D],
      hessian_sub: [G*D,G*D], diag_sub: [G*D].
    """

    bsz, group, q_count, _ = alpha_group.shape
    head_dim = residual_group.shape[-1]
    if group != heads_per_kv:
        raise ValueError("alpha group/head replication mismatch")
    m = torch.matmul(alpha_group.float(), hidden.float()).double()  # [B,G,Q,I]
    target = torch.matmul(alpha_group.float(), residual_group.float()).double()  # [B,G,Q,D]
    sink_target = alpha_group[..., 0].double().unsqueeze(-1) * residual_group[:, 0, :].double().reshape(bsz, 1, 1, head_dim)
    flat_target = target.reshape(-1, group * head_dim)
    flat_sink = sink_target.reshape(-1, group * head_dim)
    ht_full = flat_target.matmul(hessian_sub.double()).reshape(bsz, group, q_count, head_dim)
    ht_sink = flat_sink.matmul(hessian_sub.double()).reshape(bsz, group, q_count, head_dim)
    diag = diag_sub.double().reshape(group, head_dim)
    m2 = m.square()

    major_a = torch.einsum("bgqi,gd->di", m2, diag)
    coeffs["postwo_majorized_full_teacher_a"] += major_a.cpu()
    coeffs["postwo_majorized_sink_teacher_a"] += major_a.cpu()
    coeffs["postwo_majorized_full_teacher_b"] += torch.einsum("bgqi,bgqd->di", m, ht_full).cpu()
    coeffs["postwo_majorized_sink_teacher_b"] += torch.einsum("bgqi,bgqd->di", m, ht_sink).cpu()

    pre_a = m2.sum(dim=(0, 1, 2)).reshape(1, -1).expand(head_dim, -1)
    coeffs["preo_full_teacher_a"] += pre_a.cpu()
    coeffs["preo_full_teacher_b"] += torch.einsum("bgqi,bgqd->di", m, target).cpu()

    local_a = hidden.float().double().square().sum(dim=(0, 1)).reshape(1, -1).expand(head_dim, -1)
    coeffs["local_full_teacher_a"] += local_a.cpu()
    coeffs["local_full_teacher_b"] += torch.einsum("bli,bld->di", hidden.float().double(), residual_group.double()).cpu()


def flatten_preq(x: torch.Tensor) -> torch.Tensor:
    """Convert [B,H,Q,D] pre-W_O tensors to [B,Q,H*D]."""

    if x.ndim != 4:
        raise ValueError("expected [B,H,Q,D]")
    return x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], x.shape[1] * x.shape[3])


def unflatten_preq(x: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    """Convert [B,Q,H*D] to [B,H,Q,D]."""

    return x.reshape(x.shape[0], x.shape[1], heads, head_dim).permute(0, 2, 1, 3)


def full_and_sink_targets(alpha: torch.Tensor, residual: torch.Tensor, heads_per_kv: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full and sink-only teacher targets in [B,Hq,Q,D].

    ``residual`` is [B,L,Hkv,D].  GQA replication is explicit.
    """

    bsz, q_heads, q_count, _ = alpha.shape
    kv_heads = residual.shape[2]
    head_dim = residual.shape[3]
    if q_heads != kv_heads * heads_per_kv:
        raise ValueError("GQA head mapping mismatch")
    full = torch.zeros(bsz, q_heads, q_count, head_dim, device=alpha.device, dtype=torch.float64)
    sink = torch.zeros_like(full)
    for kv in range(kv_heads):
        hslice, _ = gqa_feature_slice(kv, head_dim, heads_per_kv)
        a = alpha[:, hslice].double()
        r = residual[:, :, kv, :].double()
        full[:, hslice] = torch.matmul(a, r)
        sink[:, hslice] = a[..., 0].unsqueeze(-1) * r[:, 0, :].reshape(bsz, 1, 1, head_dim)
    return full, sink


def accumulate_layer_coefficients(
    coeffs: dict[str, torch.Tensor],
    hidden: torch.Tensor,
    alpha: torch.Tensor,
    residual: torch.Tensor,
    hessian: torch.Tensor,
    diag: torch.Tensor,
    *,
    heads_per_kv: int,
) -> None:
    """Accumulate all-channel FMCR coefficients for one layer/segment.

    The post-WO linear term is computed with the full query-head ``T @ H`` before
    extracting a KV group's support, so cross-KV/query-head H blocks contribute
    correctly to singleton action scores.
    """

    full, sink = full_and_sink_targets(alpha, residual, heads_per_kv)
    bsz, q_heads, q_count, head_dim = full.shape
    hidden = hidden.float().double()
    h = hessian.to(device=hidden.device, dtype=torch.float64)
    d = diag.to(device=hidden.device, dtype=torch.float64)
    ht_full = unflatten_preq(flatten_preq(full).matmul(h), q_heads, head_dim)
    ht_sink = unflatten_preq(flatten_preq(sink).matmul(h), q_heads, head_dim)
    for kv in range(residual.shape[2]):
        hslice, cols = gqa_feature_slice(kv, head_dim, heads_per_kv)
        start = kv * head_dim
        stop = start + head_dim
        alpha_group = alpha[:, hslice].double()
        m = torch.matmul(alpha_group, hidden)  # [B,G,Q,I]
        m2 = m.square()
        diag_group = d.index_select(0, cols.to(d.device)).reshape(heads_per_kv, head_dim)
        major_a = torch.einsum("bgqi,gd->di", m2, diag_group).cpu()
        coeffs["postwo_majorized_full_teacher_a"][start:stop] += major_a
        coeffs["postwo_majorized_sink_teacher_a"][start:stop] += major_a
        coeffs["postwo_majorized_full_teacher_b"][start:stop] += torch.einsum("bgqi,bgqd->di", m, ht_full[:, hslice]).cpu()
        coeffs["postwo_majorized_sink_teacher_b"][start:stop] += torch.einsum("bgqi,bgqd->di", m, ht_sink[:, hslice]).cpu()

        target_group = full[:, hslice]
        pre_a = m2.sum(dim=(0, 1, 2)).reshape(1, -1).expand(head_dim, -1).cpu()
        coeffs["preo_full_teacher_a"][start:stop] += pre_a
        coeffs["preo_full_teacher_b"][start:stop] += torch.einsum("bgqi,bgqd->di", m, target_group).cpu()

        local_a = hidden.square().sum(dim=(0, 1)).reshape(1, -1).expand(head_dim, -1).cpu()
        coeffs["local_full_teacher_a"][start:stop] += local_a
        coeffs["local_full_teacher_b"][start:stop] += torch.einsum("bli,bld->di", hidden, residual[:, :, kv, :].double()).cpu()


def init_layer_coeffs(outfeatures: int, infeatures: int) -> dict[str, torch.Tensor]:
    """Allocate one coefficient row for every physical KV-output row."""

    return {
        f"{rule}_{suffix}": torch.zeros(outfeatures, infeatures, dtype=torch.float64)
        for rule in RULES
        for suffix in ("a", "b")
    }


def action_scores(a: torch.Tensor, b: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return a.double() * delta.double().square() - 2.0 * b.double() * delta.double()


def best_actions_for_rule(
    a_by_row: torch.Tensor,
    b_by_row: torch.Tensor,
    minus_legal: torch.Tensor,
    plus_legal: torch.Tensor,
    minus_delta: torch.Tensor,
    plus_delta: torch.Tensor,
) -> list[dict[str, Any]]:
    """Matrix search all channels, keeping one stable legal action per output row."""

    minus_score = action_scores(a_by_row, b_by_row, minus_delta).masked_fill(~minus_legal, torch.inf)
    plus_score = action_scores(a_by_row, b_by_row, plus_delta).masked_fill(~plus_legal, torch.inf)
    # Stable tie: direction -1 is considered before +1, then lower channel.
    stacked_scores = torch.stack([minus_score, plus_score], dim=1)  # [O,2,I]
    flat_scores = stacked_scores.flatten(1)
    best_scores, best_flat = flat_scores.min(dim=1)
    directions = torch.where(best_flat < a_by_row.shape[1], -1, 1)
    channels = torch.remainder(best_flat, a_by_row.shape[1])
    best: list[dict[str, Any]] = []
    infeatures = int(a_by_row.shape[1])
    for row, score in enumerate(best_scores.tolist()):
        if not torch.isfinite(best_scores[row]):
            continue
        channel = int(channels[row])
        direction = int(directions[row])
        delta = float(minus_delta[row, channel] if direction == -1 else plus_delta[row, channel])
        best.append({"row": row, "channel": channel, "index": row * infeatures + channel, "direction": direction, "delta": delta, "score": score})
    return best


def stable_top_negative_actions(actions: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    ranked = sorted(
        (item for item in actions if float(item["score"]) < 0.0),
        key=lambda item: (
            float(item["score"]),
            module_layer(str(item["module"])),
            str(item["module"]),
            int(item["row"]),
            int(item["channel"]),
            int(item["direction"]),
        ),
    )
    if len(ranked) < budget:
        raise ValueError("fewer than requested strictly negative actions")
    return ranked[:budget]


def build_union_layout(selections: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[int]]]]:
    """Build compact standalone layout only for the union of selected actions."""

    action_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    for rule, actions in selections.items():
        for action in actions:
            key = (str(action["module"]), int(action["index"]), int(action["direction"]))
            action_map.setdefault(key, {
                "module": key[0],
                "index": key[1],
                "direction": key[2],
                "delta": float(action["delta"]),
                "row": int(action["row"]),
                "channel": int(action["channel"]),
            })
    sorted_actions = sorted(action_map.values(), key=lambda item: (module_layer(str(item["module"])), int(item["index"]), int(item["direction"])))
    action_to_id: dict[tuple[str, int, int], int] = {}
    per_module: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for global_id, action in enumerate(sorted_actions):
        key = (str(action["module"]), int(action["index"]), int(action["direction"]))
        action_to_id[key] = global_id
        row = dict(action)
        row["global_id"] = global_id
        per_module[str(action["module"])].append(row)
    encoded: dict[str, dict[str, list[int]]] = {}
    for rule, actions in selections.items():
        encoded[rule] = {"global_ids": [action_to_id[(str(action["module"]), int(action["index"]), int(action["direction"]))] for action in actions]}
    layout = []
    cursor = 0
    for module in sorted(per_module, key=module_layer):
        entries = sorted(per_module[module], key=lambda item: item["global_id"])
        if entries and entries[0]["global_id"] != cursor:
            raise ValueError("internal layout remap lost contiguity")
        layout.append({
            "module": module,
            "start": cursor,
            "stop": cursor + len(entries),
            "indices": [int(item["index"]) for item in entries],
            "directions": [int(item["direction"]) for item in entries],
            "deltas": [float(item["delta"]) for item in entries],
            "rows": [int(item["row"]) for item in entries],
            "channels": [int(item["channel"]) for item in entries],
        })
        cursor += len(entries)
    return layout, encoded


def load_standalone_selection(frozen: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a compact standalone frozen-selection payload."""

    layout = frozen.get("layout")
    if not isinstance(layout, list):
        raise ValueError("layout must be a list")
    cursor = 0
    seen: set[tuple[str, int, int]] = set()
    for block in layout:
        start = int(block.get("start", -1))
        stop = int(block.get("stop", -1))
        if start != cursor or stop < start:
            raise ValueError("layout start/stop must be contiguous")
        n = stop - start
        for key in ("indices", "directions", "deltas", "rows", "channels"):
            if len(block.get(key, [])) != n:
                raise ValueError(f"layout field {key} length mismatch")
        module = str(block["module"])
        for index, direction in zip(block["indices"], block["directions"]):
            action_key = (module, int(index), int(direction))
            if action_key in seen:
                raise ValueError("duplicate physical action in layout")
            seen.add(action_key)
        cursor = stop
    if int(frozen.get("atom_count", -1)) != cursor:
        raise ValueError("atom_count does not match layout")
    for rule, selection in frozen.get("selections", {}).items():
        ids = [int(x) for x in selection.get("global_ids", [])]
        if len(ids) != int(frozen.get("budget", len(ids))):
            raise ValueError(f"selection {rule} budget mismatch")
        if len(set(ids)) != len(ids) or any(x < 0 or x >= cursor for x in ids):
            raise ValueError(f"selection {rule} contains invalid global IDs")
    return {"atom_count": cursor, "layout": layout, "selections": frozen.get("selections", {})}


def explicit_objective_change(response: torch.Tensor, target: torch.Tensor, hessian: torch.Tensor) -> float:
    diff0 = -target.double().reshape(-1, target.shape[-1])
    diff1 = (response.double() - target.double()).reshape(-1, target.shape[-1])
    h = hessian.double()
    return float((diff1.matmul(h) * diff1).sum() - (diff0.matmul(h) * diff0).sum())


def response_from_actions(
    actions: list[dict[str, Any]],
    hidden: torch.Tensor,
    alpha: torch.Tensor,
    *,
    num_key_value_heads: int,
    head_dim: int,
    heads_per_kv: int,
) -> torch.Tensor:
    """Build selected-action pre-W_O response [B,Hq,Q,D]."""

    bsz, _, q_count, _ = alpha.shape
    response_v = torch.zeros(bsz, hidden.shape[1], num_key_value_heads, head_dim, device=hidden.device, dtype=torch.float64)
    for action in actions:
        row = int(action["row"])
        kv = row // head_dim
        dim = row % head_dim
        channel = int(action["channel"])
        response_v[:, :, kv, dim] += hidden[:, :, channel].double() * float(action["delta"])
    response = torch.zeros(bsz, num_key_value_heads * heads_per_kv, q_count, head_dim, device=hidden.device, dtype=torch.float64)
    for kv in range(num_key_value_heads):
        hslice, _ = gqa_feature_slice(kv, head_dim, heads_per_kv)
        response[:, hslice] = torch.matmul(alpha[:, hslice].double(), response_v[:, :, kv, :])
    return response


def majorized_postwo_change(response: torch.Tensor, target: torch.Tensor, hessian: torch.Tensor, diag: torch.Tensor) -> float:
    response_flat = flatten_preq(response).reshape(-1, response.shape[1] * response.shape[3]).double()
    target_flat = flatten_preq(target).reshape_as(response_flat).double()
    h = hessian.to(response_flat.device, dtype=torch.float64)
    d = diag.to(response_flat.device, dtype=torch.float64)
    linear = 2.0 * ((-target_flat).matmul(h) * response_flat).sum()
    quad = response_flat.square().mul(d.reshape(1, -1)).sum()
    return float((linear + quad).detach().cpu())


def verify_o_proj_dequant(module: torch.nn.Module, sample: torch.Tensor, weight: torch.Tensor, *, atol: float = 2e-2) -> dict[str, float]:
    bias = getattr(module, "bias", None)
    expected = F.linear(sample.to(weight.device, dtype=torch.bfloat16), weight.to(sample.device), bias)
    actual = module(sample)
    max_abs = float((actual.float() - expected.float()).abs().max().detach().cpu())
    if max_abs > atol:
        raise ValueError(f"o_proj BF16 dequant verification failed: {max_abs}")
    return {"max_abs_error": max_abs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--fp-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")

    started = time.perf_counter()
    checked = validate_manifest(json.loads(args.source_manifest.read_text()))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()

    fp_cpu = load_fp_v_weights(args.fp_model)
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    num_attention_heads = int(model.config.num_attention_heads)
    num_key_value_heads = int(model.config.num_key_value_heads)
    if num_attention_heads % num_key_value_heads:
        raise ValueError("query heads must be divisible by KV heads")
    heads_per_kv = num_attention_heads // num_key_value_heads
    v_modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and name.endswith("self_attn.v_proj") and hasattr(module, "qweight")}
    validate_fp_shapes(fp_cpu, v_modules, args.fp_model)
    fp_weights = {name: tensor.to(device=device, dtype=torch.bfloat16) for name, tensor in fp_cpu.items()}
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    query_indices = fixed_query_indices()

    contexts: dict[int, dict[str, Any]] = {}
    psd_margins: list[dict[str, Any]] = []
    o_proj_audits: list[dict[str, Any]] = []
    action_count = 0
    for layer, block in enumerate(model.model.layers):
        attn = block.self_attn
        v_name = f"model.layers.{layer}.self_attn.v_proj"
        o_weight = dequant_qlinear_weight_bf16(attn.o_proj).to(device)
        hessian, diag = gershgorin_majorizer(o_weight)
        psd_margins.append({"layer": layer, **majorizer_dominance_margin(hessian.cpu(), diag.cpu())})
        sample = torch.linspace(
            -0.5,
            0.5,
            steps=4 * int(attn.o_proj.infeatures),
            device=device,
            dtype=torch.float32,
        ).reshape(1, 4, int(attn.o_proj.infeatures)).to(torch.bfloat16)
        o_proj_audits.append({"layer": layer, **verify_o_proj_dequant(attn.o_proj, sample, o_weight)})
        contexts[layer] = {
            "attn": attn,
            "v_name": v_name,
            "hessian": hessian,
            "diag": diag,
            "coeff": init_layer_coeffs(int(attn.v_proj.outfeatures), int(attn.v_proj.infeatures)),
            "audit_coeff": init_layer_coeffs(int(attn.v_proj.outfeatures), int(attn.v_proj.infeatures)),
            "captures": {},
            "reconstruction": [],
        }

    mode = {"name": "construction", "phase": "construction"}
    handles = []

    def make_pre(layer: int):
        def hook(_module, args_, kwargs):
            hidden = args_[0] if args_ else kwargs["hidden_states"]
            contexts[layer]["captures"] = {"hidden": hidden.detach(), "position_embeddings": kwargs["position_embeddings"], "attention_mask": kwargs.get("attention_mask")}
        return hook

    def make_q(layer: int):
        def hook(_module, _inputs, output):
            contexts[layer]["captures"]["q"] = output.detach()
        return hook

    def make_k(layer: int):
        def hook(_module, _inputs, output):
            contexts[layer]["captures"]["k"] = output.detach()
        return hook

    def make_v(layer: int):
        def hook(_module, inputs, output):
            cap = contexts[layer]["captures"]
            cap["anchor_v"] = output.detach()
            cap["fp_v"] = F.linear(inputs[0].detach(), fp_weights[contexts[layer]["v_name"]])
        return hook

    metrics = {phase: {rule: {"true": 0.0, "surrogate": 0.0} for rule in RULES} for phase in ("construction", "audit")}
    selected_by_layer_rule: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {rule: [] for rule in RULES})

    def make_o(layer: int):
        def hook(_module, args_):
            ctx = contexts[layer]
            attn = ctx["attn"]
            cap = ctx["captures"]
            q = cap["q"].transpose(1, 2)
            k = cap["k"].transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *cap["position_embeddings"])
            alpha = attention_rows(q, k, query_indices, scaling=attn.scaling, attention_mask=cap["attention_mask"])
            hidden = cap["hidden"].float()
            residual = (cap["fp_v"] - cap["anchor_v"]).view(1, hidden.shape[1], num_key_value_heads, attn.head_dim)
            actual = args_[0].detach().float().reshape(1, hidden.shape[1], num_attention_heads, attn.head_dim).transpose(1, 2)
            anchor_v = cap["anchor_v"].view(1, hidden.shape[1], num_key_value_heads, attn.head_dim).transpose(1, 2).float()
            recon = torch.matmul(alpha, anchor_v.repeat_interleave(heads_per_kv, dim=1))
            target_actual = actual.index_select(2, query_indices.to(actual.device))
            diff = recon - target_actual
            ctx["reconstruction"].append({
                "rmse": float(diff.square().mean().sqrt().cpu()),
                "relative_energy": float((diff.square().mean() / target_actual.square().mean().clamp_min(1e-30)).cpu()),
            })
            if mode["name"] == "construction":
                accumulate_layer_coefficients(ctx["coeff"], hidden, alpha, residual, ctx["hessian"], ctx["diag"], heads_per_kv=heads_per_kv)
                return
            if mode["phase"] == "audit":
                accumulate_layer_coefficients(ctx["audit_coeff"], hidden, alpha, residual, ctx["hessian"], ctx["diag"], heads_per_kv=heads_per_kv)
            full_target, sink_target = full_and_sink_targets(alpha, residual, heads_per_kv)
            for rule, actions in selected_by_layer_rule[layer].items():
                if not actions:
                    continue
                response = response_from_actions(actions, hidden, alpha, num_key_value_heads=num_key_value_heads, head_dim=attn.head_dim, heads_per_kv=heads_per_kv)
                target = sink_target if rule == "postwo_majorized_sink_teacher" else full_target
                true_delta = explicit_objective_change(flatten_preq(response), flatten_preq(target), ctx["hessian"])
                surrogate = majorized_postwo_change(response, target, ctx["hessian"], ctx["diag"])
                metrics[str(mode["phase"])][rule]["true"] += true_delta
                metrics[str(mode["phase"])][rule]["surrogate"] += surrogate
        return hook

    try:
        for layer, block in enumerate(model.model.layers):
            attn = block.self_attn
            handles.extend([
                attn.register_forward_pre_hook(make_pre(layer), with_kwargs=True),
                attn.q_norm.register_forward_hook(make_q(layer)),
                attn.k_norm.register_forward_hook(make_k(layer)),
                attn.v_proj.register_forward_hook(make_v(layer)),
                attn.o_proj.register_forward_pre_hook(make_o(layer)),
            ])
        forward_count = 0
        with torch.inference_mode():
            for row in input_ids[:2]:
                mode["name"] = "construction"
                mode["phase"] = "construction"
                forward_count += 1
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits

        selections_by_rule: dict[str, list[dict[str, Any]]] = {rule: [] for rule in RULES}
        construction_score_by_key: dict[str, dict[tuple[str, int, int], float]] = {rule: {} for rule in RULES}
        for layer, ctx in contexts.items():
            attn = ctx["attn"]
            minus_legal, plus_legal, minus_delta, plus_delta = legal_code_delta_matrices(attn.v_proj)
            action_count += int(minus_legal.sum() + plus_legal.sum())
            for rule in RULES:
                actions = best_actions_for_rule(ctx["coeff"][f"{rule}_a"], ctx["coeff"][f"{rule}_b"], minus_legal, plus_legal, minus_delta, plus_delta)
                for action in actions:
                    action["module"] = ctx["v_name"]
                    action["layer"] = layer
                    key = (str(action["module"]), int(action["index"]), int(action["direction"]))
                    construction_score_by_key[rule][key] = float(action["score"])
                selections_by_rule[rule].extend(actions)
        selected_top = {rule: stable_top_negative_actions(actions, 256) for rule, actions in selections_by_rule.items()}
        for rule, actions in selected_top.items():
            for action in actions:
                selected_by_layer_rule[int(action["layer"])][rule].append(action)

        args.output.mkdir(parents=True)
        layout, encoded = build_union_layout(selected_top)
        atom_count = sum(block["stop"] - block["start"] for block in layout)
        frozen = {
            "anchor": checked["anchor"],
            "budget": 256,
            "manifest_sha256": sha256_file(args.source_manifest),
            "source_sha256": sha256_file(Path(__file__)),
            "fp_model": str(args.fp_model),
            "fp_model_sha256": sha256_file(args.fp_model / "model.safetensors.index.json"),
            "rules": list(RULES),
            "layout": layout,
            "layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
            "atom_count": atom_count,
            "selections": encoded,
            "construction_segments": [0, 1],
            "audit_segments": [2, 3],
            "query_indices": query_indices.tolist(),
            "objective": "fixed anchor X/Q/K; full V teacher residual; post-WO Gershgorin majorized local code repair",
            "frozen_at_unix": time.time(),
        }
        load_standalone_selection(frozen)
        (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        frozen_time = time.time()
        audit_started_at_unix: float | None = None

        with torch.inference_mode():
            for phase, rows in (("construction", input_ids[:2]), ("audit", input_ids[2:])):
                if phase == "audit":
                    audit_started_at_unix = time.time()
                for row in rows:
                    mode["name"] = "verify"
                    mode["phase"] = phase
                    forward_count += 1
                    _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()

    selected_tensors = {}
    audit_score_by_key: dict[str, dict[tuple[str, int, int], float]] = {rule: {} for rule in RULES}
    for layer, ctx in contexts.items():
        for rule in RULES:
            for action in selected_by_layer_rule[layer][rule]:
                row = int(action["row"])
                channel = int(action["channel"])
                delta = torch.tensor(float(action["delta"]), dtype=torch.float64)
                key = (str(action["module"]), int(action["index"]), int(action["direction"]))
                audit_score_by_key[rule][key] = float(action_scores(ctx["audit_coeff"][f"{rule}_a"][row, channel], ctx["audit_coeff"][f"{rule}_b"][row, channel], delta))
    for rule, actions in selected_top.items():
        selected_tensors[f"{rule}_construction_score"] = torch.tensor(
            [construction_score_by_key[rule][(str(a["module"]), int(a["index"]), int(a["direction"]))] for a in actions],
            dtype=torch.float64,
        )
        selected_tensors[f"{rule}_audit_score"] = torch.tensor(
            [audit_score_by_key[rule][(str(a["module"]), int(a["index"]), int(a["direction"]))] for a in actions],
            dtype=torch.float64,
        )
    save_file(selected_tensors, str(args.output / "coefficients.safetensors"))
    main_rule = "postwo_majorized_full_teacher"
    construction_score_sum = float(selected_tensors[f"{main_rule}_construction_score"].sum())
    audit_score_sum = float(selected_tensors[f"{main_rule}_audit_score"].sum())
    construction_direct_surrogate = float(metrics["construction"][main_rule]["surrogate"])
    audit_direct_surrogate = float(metrics["audit"][main_rule]["surrogate"])
    construction_tolerance = 1e-8 * max(1.0, abs(construction_score_sum))
    audit_tolerance = 1e-8 * max(1.0, abs(audit_score_sum))
    construction_score_match = abs(construction_direct_surrogate - construction_score_sum) <= construction_tolerance
    audit_score_match = abs(audit_direct_surrogate - audit_score_sum) <= audit_tolerance
    main_ok = (
        metrics["construction"][main_rule]["true"]
        <= construction_direct_surrogate + construction_tolerance
    )
    audit_ok = (
        metrics["audit"][main_rule]["true"]
        <= audit_direct_surrogate + audit_tolerance
    )
    audit = {
        "scope": "local surrogate receipt; no downstream evaluation performed",
        "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
        "frozen_at_unix": frozen_time,
        "audit_started_at_unix": audit_started_at_unix,
        "audit_started_after_frozen": bool(
            audit_started_at_unix is not None and audit_started_at_unix >= frozen_time
        ),
        "construction_selected_score_matches_direct_surrogate": bool(construction_score_match),
        "audit_selected_score_matches_direct_surrogate": bool(audit_score_match),
        "construction_true_delta_le_surrogate": bool(main_ok),
        "audit_true_delta_le_surrogate": bool(audit_ok),
        "real_path_note": "true deltas use explicit dequantized W_O; reconstruction relative error is reported separately",
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    overlaps = {f"{a}_vs_{b}": len(set(encoded[a]["global_ids"]) & set(encoded[b]["global_ids"])) for i, a in enumerate(RULES) for b in RULES[i + 1:]}
    summary = {
        "protocol": {"source_manifest": str(args.source_manifest), "fp_model": str(args.fp_model), "candidate_checkpoints": 0, "candidate_quality_evaluations": 0, "forward_count": forward_count, "analytic_action_count": action_count},
        "psd_margins": psd_margins,
        "reconstruction_audits": {layer: contexts[layer]["reconstruction"] for layer in contexts},
        "o_proj_audits": o_proj_audits,
        "selected_objectives": metrics,
        "rule_objective_changes": {rule: float(selected_tensors[f"{rule}_construction_score"].sum()) for rule in RULES},
        "overlaps": overlaps,
        "layer_distribution": {rule: dict(sorted({int(a["layer"]): sum(1 for b in selected_top[rule] if int(b["layer"]) == int(a["layer"])) for a in selected_top[rule]}.items())) for rule in RULES},
        "timing_seconds": {"total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "FMCR fixed-route local majorized selector; no checkpoint export or downstream evaluation",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"reconstruction_audits", "o_proj_audits"}}, indent=2))


if __name__ == "__main__":
    main()
