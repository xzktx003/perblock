"""Collect attention prefix moments for first-token V-response diagnostics.

This collector does not change model outputs.  It reconstructs fixed query-row
attention weights for selected layers, then accumulates moments of
``m = alpha @ hidden`` and ``d = alpha[..., 0]`` by KV head group.  The moments
diagnose whether a static input-column compiler can explain first-token V
responses through attention; they are not a full-network bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from safetensors.torch import save_file
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.evaluate_code_atom_ppl import shifted_nll_sum_from_logits


LAYERS = [0, 7, 14, 21, 28, 35]


def fixed_query_indices(seqlen: int = 2048, count: int = 64) -> torch.Tensor:
    values = torch.linspace(0, seqlen - 1, count).long()
    if values.unique().numel() != count:
        raise ValueError("query index grid contains duplicates")
    return values


def attention_rows(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return reconstructed causal attention rows [B, Hq, Q, K]."""

    if query_states.ndim != 4 or key_states.ndim != 4:
        raise ValueError("query/key states must have shape [B, H, L, D]")
    if query_states.shape[0] != key_states.shape[0] or query_states.shape[-1] != key_states.shape[-1]:
        raise ValueError("query/key batch or head_dim mismatch")
    if query_states.shape[2] != key_states.shape[2]:
        raise ValueError("query/key sequence length mismatch")
    if query_states.shape[1] % key_states.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    device = query_states.device
    query_indices = query_indices.to(device=device, dtype=torch.long)
    selected_q = query_states.index_select(2, query_indices).float()
    repeated_k = key_states.repeat_interleave(query_states.shape[1] // key_states.shape[1], dim=1).float()
    scores = torch.matmul(selected_q, repeated_k.transpose(-1, -2)) * float(scaling)
    key_positions = torch.arange(key_states.shape[2], device=device)
    scores = scores.masked_fill(key_positions.reshape(1, 1, 1, -1) > query_indices.reshape(1, 1, -1, 1), -torch.inf)
    if attention_mask is not None:
        if attention_mask.ndim != 4:
            raise ValueError("attention_mask must broadcast as [B,1,Q,K]")
        mask = attention_mask[:, :, :, : key_states.shape[2]]
        if mask.shape[-2] != 1:
            mask = mask.index_select(-2, query_indices)
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        else:
            scores = scores + mask.float()
    return torch.softmax(scores, dim=-1).to(torch.bfloat16).float()


def prefix_moments_for_layer(
    hidden_states: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    actual_attention_output: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Return mm/md/dd by KV group plus SDPA-vs-eager reconstruction audit."""

    alpha = attention_rows(query_states, key_states, query_indices, scaling=scaling, attention_mask=attention_mask)
    bsz, q_heads, q_count, _ = alpha.shape
    kv_heads = key_states.shape[1]
    group = q_heads // kv_heads
    hidden = hidden_states.detach().float()
    value = value_states.detach().float()
    actual = actual_attention_output.detach().float().reshape(bsz, hidden.shape[1], q_heads, -1).transpose(1, 2)
    mm = torch.zeros(kv_heads, hidden.shape[-1], dtype=torch.float64)
    md = torch.zeros_like(mm)
    dd = torch.zeros(kv_heads, dtype=torch.float64)
    audits: list[dict[str, Any]] = []
    query_indices = query_indices.to(alpha.device)
    for kv in range(kv_heads):
        head_slice = slice(kv * group, (kv + 1) * group)
        a = alpha[:, head_slice]
        m = torch.matmul(a, hidden).double()
        d = a[..., 0].double()
        mm[kv] = m.square().sum(dim=(0, 1, 2)).cpu()
        md[kv] = (m * d.unsqueeze(-1)).sum(dim=(0, 1, 2)).cpu()
        dd[kv] = d.square().sum().cpu()
        reconstructed = torch.matmul(a, value[:, kv : kv + 1].expand(-1, group, -1, -1))
        target = actual[:, head_slice].index_select(2, query_indices)
        diff = reconstructed - target
        target_energy = target.square().mean().clamp_min(1e-30)
        audits.append({
            "kv_group": kv,
            "rmse": float(diff.square().mean().sqrt().cpu()),
            "relative_energy": float((diff.square().mean() / target_energy).cpu()),
            "max_abs_error": float(diff.abs().max().cpu()),
        })
    return mm, md, dd, audits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    args.output.mkdir(parents=True)
    (args.output / 'protocol.json').write_text(json.dumps({
        'started_at_unix': time.time(), 'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
        'source_sha256': sha256_file(Path(__file__)), 'forward_passes': 4,
        'source_manifest': str(args.source_manifest), 'layers': LAYERS}, indent=2))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(16 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    query_indices = fixed_query_indices()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    hidden_size = int(model.config.hidden_size)
    kv_heads = int(model.config.num_key_value_heads)
    mm = torch.zeros(4, len(LAYERS), kv_heads, hidden_size, dtype=torch.float64)
    md = torch.zeros_like(mm)
    dd = torch.zeros(4, len(LAYERS), kv_heads, dtype=torch.float64)
    layer_pos = {layer: i for i, layer in enumerate(LAYERS)}
    captures: dict[int, dict[str, Any]] = {}
    current = {"segment": None}
    audits: list[dict[str, Any]] = []
    handles = []
    segment_nll = []

    def pre_attn(layer: int):
        def hook(_module, args_, kwargs):
            hidden = args_[0] if args_ else kwargs['hidden_states']
            captures[layer] = {"hidden": hidden.detach().clone(),
                               "position_embeddings": kwargs["position_embeddings"],
                               "attention_mask": kwargs.get("attention_mask")}
        return hook

    def q_hook(layer: int):
        def hook(_module, _inputs, output):
            captures[layer]["q_norm"] = output.detach().clone()
        return hook

    def k_hook(layer: int):
        def hook(_module, _inputs, output):
            captures[layer]["k_norm"] = output.detach().clone()
        return hook

    def v_hook(layer: int, num_key_value_heads: int, head_dim: int):
        def hook(module, _inputs, output):
            bsz, seq, _ = output.shape
            captures[layer]["v"] = output.detach().view(bsz, seq, num_key_value_heads, head_dim).transpose(1, 2).clone()
        return hook

    def o_pre(layer: int):
        def hook(_module, args_):
            row = captures.pop(layer)
            q = row["q_norm"].transpose(1, 2)
            k = row["k_norm"].transpose(1, 2)
            cos, sin = row["position_embeddings"]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            lpos = layer_pos[layer]
            seg = int(current["segment"])
            out = args_[0]
            row_mm, row_md, row_dd, row_audits = prefix_moments_for_layer(
                row["hidden"], q, k, row["v"], out, query_indices, scaling=model.model.layers[layer].self_attn.scaling,
                attention_mask=row["attention_mask"])
            mm[seg, lpos] = row_mm
            md[seg, lpos] = row_md
            dd[seg, lpos] = row_dd
            for item in row_audits:
                item.update({"segment": seg, "layer": layer})
                audits.append(item)
        return hook

    try:
        for layer in LAYERS:
            attn = model.model.layers[layer].self_attn
            handles.append(attn.register_forward_pre_hook(pre_attn(layer), with_kwargs=True))
            handles.append(attn.q_norm.register_forward_hook(q_hook(layer)))
            handles.append(attn.k_norm.register_forward_hook(k_hook(layer)))
            handles.append(attn.v_proj.register_forward_hook(v_hook(layer, kv_heads, attn.head_dim)))
            handles.append(attn.o_proj.register_forward_pre_hook(o_pre(layer)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids):
                current["segment"] = segment
                ids = row.unsqueeze(0).to(device)
                logits = model(input_ids=ids, use_cache=False).logits
                total, count = shifted_nll_sum_from_logits(logits, ids)
                segment_nll.append({'segment': segment, 'mean_nll': total/count})
                del logits
    finally:
        current["segment"] = None
        captures.clear()
        for handle in handles:
            handle.remove()
    save_file({"mm": mm, "md": md, "dd": dd}, str(args.output / "moments.safetensors"))
    summary = {"protocol": {"source_manifest": str(args.source_manifest), "anchor": checked["anchor"],
                             "manifest_sha256": sha256_file(args.source_manifest), "source_sha256": sha256_file(Path(__file__)),
                             "layers": LAYERS, "query_indices": query_indices.tolist(), "train_segments": [0, 1, 2, 3],
                             "forward_passes": 4, "checkpoint_exports": 0, "cuda_memory_cap_gib": 16},
               "input_sha256": hashlib.sha256(input_ids.numpy().tobytes()).hexdigest(),
               "segment_nll": segment_nll,
               "reconstruction_audits": audits,
               "moments_sha256": sha256_file(args.output / "moments.safetensors"),
               "timing_seconds": {"total": time.perf_counter() - started},
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "scope": "conditional V-response prefix moments only; not a full-network bound"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "reconstruction_audits"}, indent=2))


if __name__ == "__main__":
    main()
