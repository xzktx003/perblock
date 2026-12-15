"""Candidate-free sink-channel task-CE code selector.

This diagnostic selector first freezes one global v_proj input channel from
Wiki construction segments, then ranks all rows of that channel by streamed
task-CE gradients on ARC construction documents.  It creates no candidate
checkpoints and performs no evaluation.  The gradient/code geometry overlaps
known gradient-guided quantization ideas (e.g. GradCodeS); novelty is unproven.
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

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.option_action_response import continuation_score
from research_propagation.probe_option_action_response import module_layer, sha256_file, validate_manifest, validate_quant_module
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_task_ce_code_atoms import construction_documents, task_ce_coefficients


def channel_scores(first_sum: torch.Tensor, first_sq_sum: torch.Tensor, nonfirst_sq_sum: torch.Tensor, *, first_count: int, nonfirst_count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_first = first_sum.double() / first_count
    mean_first_sq = first_sq_sum.double() / first_count
    mean_nonfirst_sq = nonfirst_sq_sum.double() / nonfirst_count
    coherence = mean_first.square() / mean_first_sq.clamp_min(1e-30)
    selectivity = mean_first_sq / mean_nonfirst_sq.clamp_min(1e-30)
    score = torch.log1p(coherence * selectivity).sum(0)
    return score, coherence, selectivity


def choose_channel_from_stats(first_sum: torch.Tensor, first_sq_sum: torch.Tensor, nonfirst_sq_sum: torch.Tensor, *, first_count: int, nonfirst_count: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    score, coherence, selectivity = channel_scores(first_sum, first_sq_sum, nonfirst_sq_sum, first_count=first_count, nonfirst_count=nonfirst_count)
    chosen = min(range(score.numel()), key=lambda index: (-float(score[index]), index))
    return int(chosen), score, coherence, selectivity


def stable_topk_negative(scores: torch.Tensor, budget: int) -> list[int]:
    if scores.ndim != 1 or budget < 0 or budget > scores.numel():
        raise ValueError("invalid score vector or budget")
    if not torch.isfinite(scores).all():
        raise ValueError("finite scores required")
    negative = [index for index in range(scores.numel()) if float(scores[index]) < 0]
    ranked = sorted(negative, key=lambda index: (float(scores[index]), index))[:budget]
    if len(ranked) != budget:
        raise ValueError("fewer than requested legal negative atoms")
    return ranked


def channel_row_actions(
    module: torch.nn.Module,
    channel: int,
    gradients: torch.Tensor,
    *,
    expected_group_size: int = 128,
) -> tuple[list[int], list[int], list[float]]:
    """Return each row's best legal one-code move without per-row unpacking."""

    validate_quant_module(module, expected_group_size=expected_group_size)
    if not 0 <= channel < int(module.infeatures):
        raise ValueError("channel is outside module input width")
    gradients = torch.as_tensor(gradients, dtype=torch.float64).flatten().cpu()
    if gradients.numel() != int(module.outfeatures) or not torch.isfinite(gradients).all():
        raise ValueError("one finite gradient per output row is required")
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

    minus_legal = current > 0
    plus_legal = current < 7
    minus_delta = (scale * ((current - 1).float() - zero.float())).to(torch.bfloat16).float() - old
    plus_delta = (scale * ((current + 1).float() - zero.float())).to(torch.bfloat16).float() - old
    infinity = torch.full_like(gradients, float("inf"))
    minus_score = torch.where(minus_legal, gradients * minus_delta.double(), infinity)
    plus_score = torch.where(plus_legal, gradients * plus_delta.double(), infinity)
    # Match the scalar reference tie-break: -1 precedes +1 on equal scores.
    choose_minus = minus_score <= plus_score
    directions = torch.where(choose_minus, -torch.ones_like(current), torch.ones_like(current))
    scores = torch.where(choose_minus, minus_score, plus_score)
    if not torch.isfinite(scores).all():
        raise ValueError("every W3 code must have at least one legal one-step direction")
    rows = torch.arange(int(module.outfeatures), dtype=torch.long)
    indices = rows * int(module.infeatures) + channel
    return indices.tolist(), directions.tolist(), scores.tolist()


def build_layout_and_scores(modules: dict[str, torch.nn.Module], gradients: dict[str, torch.Tensor], channel: int) -> tuple[list[dict[str, Any]], torch.Tensor, list[int]]:
    layout = []
    atom_scores = []
    directions = []
    cursor = 0
    names = sorted(gradients, key=module_layer)
    if not names or set(names) != set(modules):
        raise ValueError("gradient/module keys must match a nonempty V-projection set")
    for name in names:
        module = modules[name]
        indices, dirs, scores = channel_row_actions(module, channel, gradients[name])
        layout.append({"module": name, "start": cursor, "stop": cursor + int(module.outfeatures), "indices": indices, "directions": dirs})
        cursor += int(module.outfeatures)
        atom_scores.extend(scores)
        directions.extend(dirs)
    return layout, torch.tensor(atom_scores, dtype=torch.float64), directions


def maybe_set_cuda_memory_cap(gib: float | None, device: torch.device) -> dict[str, Any]:
    if gib is None:
        return {"requested_gib": None, "applied": False}
    if gib <= 0:
        raise ValueError("--max-cuda-memory-gib must be positive")
    total = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    fraction = min(gib / total, 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    return {"requested_gib": gib, "device_total_gib": total, "fraction": fraction, "applied": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    start_unix = time.time()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    docs = construction_documents(manifest)
    if not manifest.get("protocol", {}).get("construction_labels_allowed"):
        raise ValueError("construction labels must be explicitly allowed")
    device = torch.device("cuda:0")
    memory_cap = maybe_set_cuda_memory_cap(args.max_cuda_memory_gib, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    all_quant_modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    v_names = sorted((name for name in all_quant_modules if name.endswith(".self_attn.v_proj")), key=module_layer)
    if not v_names:
        raise ValueError("anchor contains no packed self-attention V projections")
    modules = {name: all_quant_modules[name] for name in v_names}
    input_widths = {int(module.infeatures) for module in modules.values()}
    if len(input_widths) != 1:
        raise ValueError("all V projections must share one input width")
    input_width = input_widths.pop()

    wiki_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    first_sum = torch.zeros(len(v_names), input_width, dtype=torch.float64)
    first_sq = torch.zeros_like(first_sum)
    nonfirst_sq = torch.zeros_like(first_sum)
    audit_first_sum = torch.zeros_like(first_sum)
    audit_first_sq = torch.zeros_like(first_sum)
    audit_nonfirst_sq = torch.zeros_like(first_sum)
    current = {"segment": None}
    handles = []

    def hook_for(layer: int):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float().cpu()
            target = (first_sum, first_sq, nonfirst_sq) if int(current["segment"]) < 2 else (audit_first_sum, audit_first_sq, audit_nonfirst_sq)
            target[0][layer] += x[:, 0, :].double().sum(0)
            target[1][layer] += x[:, 0, :].double().square().sum(0)
            target[2][layer] += x[:, 1:, :].double().square().sum((0, 1))
        return hook

    phase_a_started = time.perf_counter()
    try:
        for layer, name in enumerate(v_names):
            handles.append(modules[name].register_forward_hook(hook_for(layer)))
        with torch.inference_mode():
            for segment, row in enumerate(wiki_ids):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    chosen_channel, construction_score, construction_coherence, construction_selectivity = choose_channel_from_stats(
        first_sum, first_sq, nonfirst_sq, first_count=2, nonfirst_count=2 * 2047)
    audit_score, audit_coherence, audit_selectivity = channel_scores(audit_first_sum, audit_first_sq, audit_nonfirst_sq, first_count=2, nonfirst_count=2 * 2047)
    phase_a_seconds = time.perf_counter() - phase_a_started

    score_tensor = []
    with torch.no_grad():
        for doc in docs:
            row_scores = []
            for option in doc["encoded_options"]:
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                row_scores.append(float(continuation_score(logits, ids, int(option["context_tokens"]), choice_characters=int(option["choice_characters"]))))
            score_tensor.append(row_scores)
    coeff = task_ce_coefficients(torch.tensor(score_tensor, dtype=torch.float64), torch.tensor([int(doc["gold_index"]) for doc in docs]))

    gradients = {name: torch.zeros(int(modules[name].outfeatures), dtype=torch.float64) for name in v_names}
    current = {"coefficient": 0.0}
    handles = []

    def grad_hook_for(name: str):
        def hook(_module, inputs, output):
            if not output.requires_grad:
                output.requires_grad_(True)
            def backward(grad):
                x = inputs[0].detach().float()[..., chosen_channel]
                value = (grad.detach().float() * x.unsqueeze(-1)).sum((0, 1)).detach().cpu().float().double()
                gradients[name] += value * float(current["coefficient"])
                return grad
            output.register_hook(backward)
        return hook

    phase_b_started = time.perf_counter()
    try:
        for name in v_names:
            handles.append(modules[name].register_forward_hook(grad_hook_for(name)))
        for doc_i, doc in enumerate(docs):
            for option_i, option in enumerate(doc["encoded_options"]):
                current["coefficient"] = float(coeff[doc_i, option_i])
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                continuation_score(logits, ids, int(option["context_tokens"]), choice_characters=int(option["choice_characters"])).backward()
    finally:
        for handle in handles:
            handle.remove()
    phase_b_seconds = time.perf_counter() - phase_b_started
    layout, atom_scores, directions = build_layout_and_scores(modules, gradients, chosen_channel)
    selected_ids = stable_topk_negative(atom_scores, 256)
    args.output.mkdir(parents=True)
    save_file({"construction_score": construction_score, "audit_score": audit_score,
               "construction_coherence": construction_coherence, "construction_selectivity": construction_selectivity,
               "audit_coherence": audit_coherence, "audit_selectivity": audit_selectivity}, str(args.output / "channel_stats.safetensors"))
    save_file({"atom_scores": atom_scores}, str(args.output / "atom_scores.safetensors"))
    frozen = {"manifest_sha256": sha256_file(args.source_manifest), "source_sha256": sha256_file(Path(__file__)),
              "anchor": checked["anchor"], "construction_ids": [doc["id"] for doc in docs],
              "budget": 256, "layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
              "layout": layout, "atom_count": int(atom_scores.numel()),
              "chosen_channel": chosen_channel, "selections": {"sink_channel_task_ce": {"global_ids": selected_ids,
              "rule": "Wiki construction sink-channel + ARC construction task-CE row gradient"}},
              "selection_total_seconds": time.perf_counter() - started}
    (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    receipt = {"scope": "receipt; no evaluation performed", "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json")}
    (args.output / "audit.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary = {"protocol": {"source_manifest": str(args.source_manifest), "anchor": checked["anchor"],
                             "manifest_sha256": sha256_file(args.source_manifest), "source_sha256": sha256_file(Path(__file__)),
                             "start_unix": start_unix, "pid": os.getpid(), "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                             "cuda_memory_cap": memory_cap, "labels_used": "ARC construction only", "audit_or_test_labels_used": False,
                             "candidate_checkpoints": 0, "evaluations": 0},
               "chosen_channel": chosen_channel,
               "top10_construction_channels": sorted(range(construction_score.numel()), key=lambda i: (-float(construction_score[i]), i))[:10],
               "audit_score_for_chosen_channel": float(audit_score[chosen_channel]),
               "layout": layout,
               "selected_global_ids": selected_ids,
               "counts": {"wiki_forwards": 4, "no_grad_option_forwards": 64, "weighted_option_forwards": 64, "backward_passes": 64},
               "timing_seconds": {"phase_a_channel": phase_a_seconds, "phase_b_task_ce": phase_b_seconds, "total": time.perf_counter() - started},
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "scope": "candidate-free sink-channel row selector; gradient/code geometry overlaps prior gradient-guided quantization, novelty unproven"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("layout", "selected_global_ids")}, indent=2))


if __name__ == "__main__":
    main()
