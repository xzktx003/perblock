"""Sink Functional Code Projection (SFCP) selector.

SFCP is a candidate-free local projection diagnostic.  It solves a fixed-input,
fixed-Q/K local quadratic in the pre-o attention/V space and freezes W3 code
moves.  This is not a full-network or NLL bound, and novelty is unproven.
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

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from research_propagation.collect_attention_prefix_moments import attention_rows, fixed_query_indices
from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.probe_option_action_response import module_layer, sha256_file, validate_manifest, validate_quant_module
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_sink_channel_code_atoms import channel_scores, choose_channel_from_stats


RULES = ("attention_sink_teacher", "local_sink_teacher", "attention_position1_teacher")


def v_proj_weight_keys(index: dict[str, Any]) -> list[str]:
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("invalid safetensors index: missing weight_map")
    keys = sorted(key for key in weight_map if key.startswith("model.layers.") and key.endswith(".self_attn.v_proj.weight"))
    if not keys:
        raise ValueError("no v_proj FP weights found")
    return keys


def load_fp_v_weights(fp_model: Path) -> dict[str, torch.Tensor]:
    index_path = fp_model / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    index = json.loads(index_path.read_text())
    keys = v_proj_weight_keys(index)
    by_file: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_file[index["weight_map"][key]].append(key)
    result = {}
    for filename, names in by_file.items():
        with safe_open(fp_model / filename, framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for name in names:
                if name not in available:
                    raise KeyError(f"missing FP tensor {name}")
                result[name.removesuffix(".weight")] = handle.get_tensor(name).contiguous()
    return result


def validate_fp_shapes(fp_weights: dict[str, torch.Tensor], v_modules: dict[str, torch.nn.Module], fp_model: Path) -> dict[str, Any]:
    """Validate shard-loaded FP v_proj tensors against the quantized anchor."""

    config_path = fp_model / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text())
    if set(fp_weights) != set(v_modules):
        raise ValueError("FP v_proj weight set does not match anchor v_proj modules")
    for name, module in v_modules.items():
        expected = (int(module.outfeatures), int(module.infeatures))
        if tuple(fp_weights[name].shape) != expected:
            raise ValueError(f"FP tensor {name} shape {tuple(fp_weights[name].shape)} != {expected}")
    if int(config.get("hidden_size", -1)) != int(next(iter(v_modules.values())).infeatures):
        raise ValueError("FP config hidden_size does not match anchor v_proj input width")
    return config


def quadratic_score(a: torch.Tensor, b: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return a.double() * delta.double().square() - 2.0 * b.double() * delta.double()


def choose_best_direction_per_row(row_entries: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    if not row_entries:
        raise ValueError("empty row entries")
    return min(row_entries, key=lambda item: (float(item[score_key]), int(item["direction"])))


def select_top_negative_unique(rows: dict[tuple[str, int], list[dict[str, Any]]], score_key: str, budget: int) -> list[int]:
    best = [choose_best_direction_per_row(items, score_key) for items in rows.values()]
    ranked = sorted((item for item in best if float(item[score_key]) < 0.0), key=lambda item: (float(item[score_key]), int(item["global_id"])))
    if len(ranked) < budget:
        raise ValueError("fewer than requested strictly negative row choices")
    return [int(item["global_id"]) for item in ranked[:budget]]


def channel_legal_code_moves(
    module: torch.nn.Module,
    channel: int,
    *,
    expected_group_size: int = 128,
) -> list[dict[str, int | float]]:
    """Enumerate all legal moves in one input column with one unpack.

    Calling the scalar sparse-displacement helper once per atom would unpack the
    complete qweight tens of thousands of times.  This routine reconstructs the
    column once and still computes the exact BF16 dequantized displacement used
    by the deployed packed module.
    """

    validate_quant_module(module, expected_group_size=expected_group_size)
    if not 0 <= channel < int(module.infeatures):
        raise ValueError("channel is outside module input width")
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (int(module.outfeatures), int(module.infeatures)):
        raise ValueError("qweight code shape does not match module features")
    zeros = _unpack_zero_codes(
        module.qzeros.detach().cpu(), bits=3, out_features=int(module.outfeatures)
    ).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    group = channel // expected_group_size
    current = codes[:, channel]
    zero = zeros[:, group]
    scale = scales[:, group]
    old = (scale * (current.float() - zero.float())).to(torch.bfloat16).float()
    moves: list[dict[str, int | float]] = []
    all_rows = torch.arange(int(module.outfeatures), dtype=torch.long)
    for direction in (-1, 1):
        legal = current > 0 if direction == -1 else current < 7
        rows = all_rows[legal]
        edited = current[legal] + direction
        new = (scale[legal] * (edited.float() - zero[legal].float())).to(torch.bfloat16).float()
        delta = new - old[legal]
        for row, value in zip(rows.tolist(), delta.tolist()):
            moves.append({
                "row": int(row),
                "index": int(row) * int(module.infeatures) + channel,
                "direction": direction,
                "delta": float(value),
            })
    return moves


def accumulate_quadratic_coefficients(
    coeffs: dict[str, dict[str, torch.Tensor]],
    phase: str,
    module: str,
    kv: int,
    alpha_group: torch.Tensor,
    hidden_channel: torch.Tensor,
    x0: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
) -> None:
    m = torch.matmul(alpha_group.float(), hidden_channel.float().unsqueeze(-1)).squeeze(-1).double()
    alpha0 = alpha_group[..., 0].double()
    alpha1 = alpha_group[..., 1].double()
    base = coeffs[phase][module]
    head_dim = r0.numel()
    start = kv * head_dim
    stop = start + head_dim
    a = m.square().sum().cpu()
    b0 = (m.unsqueeze(-1) * alpha0.unsqueeze(-1) * r0.double()).sum((0, 1, 2)).cpu()
    b1 = (m.unsqueeze(-1) * alpha1.unsqueeze(-1) * r1.double()).sum((0, 1, 2)).cpu()
    base["attention_sink_teacher_a"][start:stop] += a
    base["attention_sink_teacher_b"][start:stop] += b0
    base["attention_position1_teacher_a"][start:stop] += a
    base["attention_position1_teacher_b"][start:stop] += b1
    local_a = x0.double().square().sum().cpu()
    base["local_sink_teacher_a"][start:stop] += local_a
    base["local_sink_teacher_b"][start:stop] += (
        x0.double().reshape(-1, 1) * r0.double()
    ).sum(0).cpu()


def init_coeffs(module_names: list[str], outfeatures: dict[str, int]) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    result: dict[str, dict[str, dict[str, torch.Tensor]]] = {"construction": {}, "audit": {}}
    for phase in result:
        for name in module_names:
            result[phase][name] = {f"{rule}_{suffix}": torch.zeros(outfeatures[name], dtype=torch.float64)
                                   for rule in RULES for suffix in ("a", "b")}
    return result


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
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    fp_cpu_weights = load_fp_v_weights(args.fp_model)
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
    fp_config = validate_fp_shapes(fp_cpu_weights, v_modules, args.fp_model)
    fp_weights = {name: tensor.to(device=device, dtype=torch.bfloat16) for name, tensor in fp_cpu_weights.items()}
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    first_sum = torch.zeros(len(v_modules), next(iter(v_modules.values())).infeatures, dtype=torch.float64)
    first_sq = torch.zeros_like(first_sum)
    nonfirst_sq = torch.zeros_like(first_sum)
    audit_first_sum = torch.zeros_like(first_sum)
    audit_first_sq = torch.zeros_like(first_sum)
    audit_nonfirst_sq = torch.zeros_like(first_sum)
    module_names = sorted(v_modules, key=module_layer)
    name_pos = {name: i for i, name in enumerate(module_names)}
    current = {"segment": None}
    captures: dict[int, dict[str, Any]] = {}
    handles = []
    query_indices = fixed_query_indices()
    outfeatures = {name: int(module.outfeatures) for name, module in v_modules.items()}
    coeffs = init_coeffs(module_names, outfeatures)
    reconstruction = []

    def v_input_hook(name: str):
        def hook(_module, inputs, output):
            pos = name_pos[name]
            x = inputs[0].detach()
            target = (first_sum, first_sq, nonfirst_sq) if int(current["segment"]) < 2 else (audit_first_sum, audit_first_sq, audit_nonfirst_sq)
            target[0][pos] += x[:, 0, :].float().double().sum(0).cpu()
            target[1][pos] += x[:, 0, :].float().double().square().sum(0).cpu()
            target[2][pos] += x[:, 1:, :].float().double().square().sum((0, 1)).cpu()
        return hook

    channel_frozen_at_unix: float | None = None
    try:
        for name, module in v_modules.items():
            handles.append(module.register_forward_hook(v_input_hook(name)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[:2]):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
        chosen_channel, construction_channel_score, _coh, _sel = choose_channel_from_stats(
            first_sum, first_sq, nonfirst_sq, first_count=2, nonfirst_count=2 * 2047
        )
        channel_frozen_at_unix = time.time()
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[2:], start=2):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    audit_channel_score, *_ = channel_scores(audit_first_sum, audit_first_sq, audit_nonfirst_sq, first_count=2, nonfirst_count=2 * 2047)

    # Phase B captures fixed-X/Q/K coefficients after the channel is frozen.
    handles = []
    current = {"segment": None}

    def attn_pre(layer: int):
        def hook(_module, args_, kwargs):
            hidden = args_[0] if args_ else kwargs["hidden_states"]
            captures[layer] = {"hidden": hidden.detach(), "position_embeddings": kwargs["position_embeddings"], "attention_mask": kwargs.get("attention_mask")}
        return hook

    def q_hook(layer: int):
        def hook(_module, _inputs, output):
            captures[layer]["q"] = output.detach()
        return hook

    def k_hook(layer: int):
        def hook(_module, _inputs, output):
            captures[layer]["k"] = output.detach()
        return hook

    def v_hook(name: str, layer: int):
        def hook(_module, inputs, output):
            hidden = inputs[0].detach()
            anchor_v = output.detach()
            fp_v = F.linear(hidden, fp_weights[name])
            captures[layer]["v_name"] = name
            captures[layer]["hidden"] = hidden
            captures[layer]["anchor_v"] = anchor_v
            captures[layer]["fp_v"] = fp_v
        return hook

    def o_pre(layer: int):
        def hook(module, args_):
            row = captures.pop(layer)
            attn = model.model.layers[layer].self_attn
            q = row["q"].transpose(1, 2)
            k = row["k"].transpose(1, 2)
            cos, sin = row["position_embeddings"]
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            alpha = attention_rows(q, k, query_indices, scaling=attn.scaling, attention_mask=row["attention_mask"])
            actual = args_[0].detach().float().reshape(1, row["hidden"].shape[1], num_attention_heads, attn.head_dim).transpose(1, 2)
            value = row["anchor_v"].view(1, row["hidden"].shape[1], num_key_value_heads, attn.head_dim).transpose(1, 2).float()
            recon = torch.matmul(alpha, value.repeat_interleave(heads_per_kv, dim=1))
            target = actual.index_select(2, query_indices.to(actual.device))
            diff_energy = (recon - target).square().mean()
            target_energy = target.square().mean().clamp_min(1e-30)
            reconstruction.append({
                "segment": int(current["segment"]),
                "layer": layer,
                "rmse": float(diff_energy.sqrt().cpu()),
                "relative_energy": float((diff_energy / target_energy).cpu()),
                "max_abs_error": float((recon - target).abs().max().cpu()),
            })
            phase = "construction" if int(current["segment"]) < 2 else "audit"
            name = row["v_name"]
            hidden_channel = row["hidden"][..., chosen_channel]
            fp_v = row["fp_v"].view(1, row["hidden"].shape[1], num_key_value_heads, attn.head_dim)
            anchor_v = row["anchor_v"].view_as(fp_v)
            for kv in range(num_key_value_heads):
                hslice = slice(kv * heads_per_kv, (kv + 1) * heads_per_kv)
                r0 = (fp_v[:, 0, kv, :] - anchor_v[:, 0, kv, :]).reshape(-1)
                r1 = (fp_v[:, 1, kv, :] - anchor_v[:, 1, kv, :]).reshape(-1)
                accumulate_quadratic_coefficients(coeffs, phase, name, kv, alpha[:, hslice], hidden_channel, hidden_channel[:, 0], r0, r1)
        return hook

    selection_frozen_at_unix: float | None = None
    audit_started_at_unix: float | None = None
    try:
        for layer in range(len(model.model.layers)):
            attn = model.model.layers[layer].self_attn
            name = f"model.layers.{layer}.self_attn.v_proj"
            handles.append(attn.register_forward_pre_hook(attn_pre(layer), with_kwargs=True))
            handles.append(attn.q_norm.register_forward_hook(q_hook(layer)))
            handles.append(attn.k_norm.register_forward_hook(k_hook(layer)))
            handles.append(attn.v_proj.register_forward_hook(v_hook(name, layer)))
            handles.append(attn.o_proj.register_forward_pre_hook(o_pre(layer)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[:2]):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits

        # Enumerate deployment-legal moves and freeze all rules before the two
        # audit segments are ever passed through the Phase-B hooks.
        layout = []
        rows: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        cursor = 0
        for name in module_names:
            indices = []
            directions = []
            for action in channel_legal_code_moves(v_modules[name], chosen_channel):
                item: dict[str, Any] = {"global_id": cursor, "module": name, **action}
                row_index = int(action["row"])
                delta = torch.tensor(float(action["delta"]), dtype=torch.float64)
                for rule in RULES:
                    a = coeffs["construction"][name][f"{rule}_a"][row_index]
                    b = coeffs["construction"][name][f"{rule}_b"][row_index]
                    item[f"construction_{rule}_score"] = float(quadratic_score(a, b, delta))
                rows[(name, row_index)].append(item)
                indices.append(int(action["index"]))
                directions.append(int(action["direction"]))
                cursor += 1
            layout.append({
                "module": name,
                "start": cursor - len(indices),
                "stop": cursor,
                "indices": indices,
                "directions": directions,
            })
        selections = {}
        selected_masks = {rule: torch.zeros(cursor, dtype=torch.int8) for rule in RULES}
        for rule in RULES:
            selected = select_top_negative_unique(rows, f"construction_{rule}_score", 256)
            selected_masks[rule][selected] = 1
            selections[rule] = {"global_ids": selected, "rule": rule}
        args.output.mkdir(parents=True)
        frozen = {
            "manifest_sha256": sha256_file(args.source_manifest),
            "fp_model": str(args.fp_model),
            "fp_model_sha256": sha256_file(args.fp_model / "model.safetensors.index.json"),
            "fp_config_sha256": sha256_file(args.fp_model / "config.json"),
            "fp_hidden_size": int(fp_config.get("hidden_size")),
            "source_sha256": sha256_file(Path(__file__)),
            "anchor": checked["anchor"],
            "chosen_channel": chosen_channel,
            "query_indices": query_indices.tolist(),
            "construction_segments": [0, 1],
            "audit_segments": [2, 3],
            "objective": "fixed-X/Q/K pre-o local quadratic; no downstream/NLL guarantee",
            "layout": layout,
            "layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
            "atom_count": cursor,
            "budget": 256,
            "selections": selections,
        }
        (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        selection_frozen_at_unix = time.time()
        audit_started_at_unix = time.time()
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[2:], start=2):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        captures.clear()
        for handle in handles:
            handle.remove()

    coefficient_tensors: dict[str, torch.Tensor] = {}
    for phase in ("construction", "audit"):
        for rule in RULES:
            a_values = torch.empty(cursor, dtype=torch.float64)
            b_values = torch.empty(cursor, dtype=torch.float64)
            score_values = torch.empty(cursor, dtype=torch.float64)
            for items in rows.values():
                for item in items:
                    global_id = int(item["global_id"])
                    row_index = int(item["row"])
                    a = coeffs[phase][str(item["module"])][f"{rule}_a"][row_index]
                    b = coeffs[phase][str(item["module"])][f"{rule}_b"][row_index]
                    delta = torch.tensor(float(item["delta"]), dtype=torch.float64)
                    a_values[global_id] = a
                    b_values[global_id] = b
                    score_values[global_id] = quadratic_score(a, b, delta)
            coefficient_tensors[f"{phase}_{rule}_a"] = a_values
            coefficient_tensors[f"{phase}_{rule}_b"] = b_values
            coefficient_tensors[f"{phase}_{rule}_score"] = score_values
    tensors = dict(coefficient_tensors)
    tensors.update({f"selected_{rule}": selected_masks[rule] for rule in RULES})
    save_file(tensors, str(args.output / "coefficients.safetensors"))
    audit = {
        "scope": "receipt; no downstream evaluation performed",
        "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
        "selection_frozen_at_unix": selection_frozen_at_unix,
        "audit_started_at_unix": audit_started_at_unix,
        "frozen_before_phase_b_audit": bool(
            selection_frozen_at_unix is not None
            and audit_started_at_unix is not None
            and selection_frozen_at_unix <= audit_started_at_unix
        ),
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    overlap = {f"{a}_vs_{b}": len(set(selections[a]["global_ids"]) & set(selections[b]["global_ids"])) for i, a in enumerate(RULES) for b in RULES[i+1:]}
    construction_ranking = sorted(range(construction_channel_score.numel()), key=lambda i: (-float(construction_channel_score[i]), i))
    audit_ranking = sorted(range(audit_channel_score.numel()), key=lambda i: (-float(audit_channel_score[i]), i))
    max_reconstruction_relative_energy = max(float(item["relative_energy"]) for item in reconstruction)
    summary = {"protocol": {"source_manifest": str(args.source_manifest), "fp_model": str(args.fp_model), "anchor": checked["anchor"],
                             "manifest_sha256": sha256_file(args.source_manifest), "source_sha256": sha256_file(Path(__file__)),
                             "candidate_checkpoints": 0, "candidate_quality_evaluations": 0,
                             "phase_a_forwards": 4, "phase_b_forwards": 4,
                             "channel_frozen_at_unix": channel_frozen_at_unix,
                             "selection_frozen_at_unix": selection_frozen_at_unix,
                             "audit_started_at_unix": audit_started_at_unix},
               "chosen_channel": chosen_channel,
               "construction_channel_rank": construction_ranking.index(chosen_channel) + 1,
               "audit_channel_rank": audit_ranking.index(chosen_channel) + 1,
               "top10_construction_channels": construction_ranking[:10],
               "top10_audit_channels": audit_ranking[:10],
               "audit_score_for_chosen_channel": float(audit_channel_score[chosen_channel]),
               "max_reconstruction_relative_energy": max_reconstruction_relative_energy,
               "reconstruction_audits": reconstruction,
               "rule_objective_changes": {phase: {rule: float(coefficient_tensors[f"{phase}_{rule}_score"][selections[rule]["global_ids"]].sum()) for rule in RULES} for phase in ("construction", "audit")},
               "overlaps": overlap, "timing_seconds": {"total": time.perf_counter() - started}, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "scope": "SFCP local fixed-input/Q/K quadratic selector; innovation and downstream value unproven"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "reconstruction_audits"}, indent=2))
if __name__ == "__main__":
    main()
