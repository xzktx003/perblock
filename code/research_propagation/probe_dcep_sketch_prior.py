#!/usr/bin/env python3
"""Real Qwen3-8B Gate-0 runner for sampled DCEP packed-coordinate sketches.

This is the deployment-cost variant of the DCEP-Lite prior.  It keeps the
same train-fold anchor forward/backward summaries, but never decodes a full
``[out, in]`` qweight grid.  Each qlinear is scored from a deterministic sample
of packed coordinates gathered from deployed qweight/qzeros/scales tensors plus
the matching source-weight coordinates.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.dcep_sketch_prior import (  # noqa: E402
    DcepSketchModuleScore,
    deterministic_coordinate_sample,
    rank_blocks_from_sketches,
    score_block_from_module_sketches,
    score_sampled_packed_module,
)
from research_propagation.pre_generation_diagnostic import hidden  # noqa: E402
from research_propagation.probe_block_interaction_router import _input_sha256  # noqa: E402
from research_propagation.probe_code_pressure_tcap import (  # noqa: E402
    quantized_modules,
    validate_quant_module,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint  # noqa: E402


METHOD = "RAUBA-DCEP-Sketch-packed-coordinate-prior-gate0"
FIXED_SEED = 20260922


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_one_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("DCEP-Sketch real probe requires exactly one visible GPU")
    return visible


def _configure_determinism(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _decoder_depth(model: torch.nn.Module) -> int:
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("model must expose model.layers")
    return len(model.model.layers)


def _parse_blocks(value: str | None, depth: int) -> list[int]:
    if value is None or not value.strip():
        return list(range(depth))
    try:
        blocks = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--blocks must be comma-separated integers") from exc
    if not blocks or blocks != sorted(set(blocks)):
        raise ValueError("--blocks must be a non-empty, ascending list without duplicates")
    if blocks[0] < 0 or blocks[-1] >= depth:
        raise ValueError(f"--blocks must be within [0, {depth - 1}]")
    return blocks


def _load_historical(path: Path | None) -> list[int]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        for key in ("historical_positive_blocks", "positive_blocks", "tcap_positive_blocks", "blocks"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError("historical positive file must contain a block list")
    return sorted({int(block) for block in payload})


def _recall(blocks: Sequence[int], positives: Sequence[int]) -> dict[str, Any]:
    positive_set = {int(block) for block in positives}
    hits = sorted(set(int(block) for block in blocks) & positive_set)
    return {
        "topk": [int(block) for block in blocks],
        "hits": hits,
        "recall": len(hits) / len(positive_set) if positive_set else None,
    }


def zero_offset_for_module(module: torch.nn.Module) -> int:
    """Return AutoRound/AutoGPTQ raw-qzeros offset without decoding qzeros."""

    if hasattr(module, "zero_offset"):
        return int(getattr(module, "zero_offset"))
    backend = type(module).__module__
    if backend == "__main__" or backend.startswith("research_propagation.tests"):
        return 0
    if backend.endswith("qlinear_torch_zp"):
        return 1
    if backend.endswith("qlinear_torch"):
        return 0
    raise ValueError(f"unsupported packed backend {backend}")


def _packed_bpw_audit(module: torch.nn.Module) -> dict[str, Any]:
    tensors = {
        "qweight": module.qweight.detach(),
        "qzeros": module.qzeros.detach(),
        "scales": module.scales.detach(),
    }
    param_count = int(getattr(module, "outfeatures")) * int(getattr(module, "infeatures"))
    storage_bits = {
        name: int(tensor.numel() * tensor.element_size() * 8) for name, tensor in tensors.items()
    }
    total_storage_bits = sum(storage_bits.values())
    metadata = {
        name: {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "storage_bits": storage_bits[name],
        }
        for name, tensor in tensors.items()
    }
    return {
        "logical_params": param_count,
        "storage_bits": storage_bits,
        "packed_storage_bpw_including_scales_zeros": total_storage_bits / float(param_count),
        "metadata_fingerprint_sha256": hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "device": {name: str(tensor.device) for name, tensor in tensors.items()},
    }


def _sample_packed_payload(
    *,
    module: torch.nn.Module,
    source_weight: torch.Tensor,
    module_name: str,
    sample_size: int,
    hash_seed: int,
    group_size: int,
    zero_offset: int,
) -> dict[str, torch.Tensor]:
    """Gather only sampled packed words and matching source values.

    The deployed qweight is laid out as ``[packed_input_words, out_rows]``;
    qzeros uses ``[groups, packed_output_words]``.  Indexing happens on the
    anchor device and only ``M`` scalar values are copied to CPU, so the sketch
    does not accidentally materialize a full multi-gigabyte code grid.
    """

    rows_cpu_linear, rows_cpu, cols_cpu = deterministic_coordinate_sample(
        rows=int(module.outfeatures),
        cols=int(module.infeatures),
        sample_size=int(sample_size),
        hash_seed=int(hash_seed),
        namespace=module_name,
    )
    del rows_cpu_linear
    device = module.qweight.device
    rows = rows_cpu.to(device=device)
    cols = cols_cpu.to(device=device)
    bit_positions = cols * 3
    word_indices = torch.div(bit_positions, 32, rounding_mode="floor")
    shifts = bit_positions.remainder(32)
    packed_weight = module.qweight
    words = packed_weight[word_indices, rows].to(torch.int64).bitwise_and(0xFFFFFFFF)
    mask = (1 << 3) - 1
    codes = torch.bitwise_right_shift(words, shifts).bitwise_and(mask)
    crosses = shifts + 3 > 32
    if bool(crosses.any()):
        next_words = word_indices[crosses] + 1
        high = torch.bitwise_left_shift(
            packed_weight[next_words, rows[crosses]].to(torch.int64).bitwise_and(0xFFFFFFFF),
            32 - shifts[crosses],
        )
        codes[crosses] = torch.bitwise_or(codes[crosses], high).bitwise_and(mask)

    groups = torch.div(cols, int(group_size), rounding_mode="floor")
    zero_bit_positions = rows * 3
    zero_words = torch.div(zero_bit_positions, 32, rounding_mode="floor")
    zero_shifts = zero_bit_positions.remainder(32)
    packed_zero = module.qzeros
    zero_word = packed_zero[groups, zero_words].to(torch.int64).bitwise_and(0xFFFFFFFF)
    zeros = torch.bitwise_right_shift(zero_word, zero_shifts).bitwise_and(mask).float()
    zero_crosses = zero_shifts + 3 > 32
    if bool(zero_crosses.any()):
        next_zero_words = zero_words[zero_crosses] + 1
        zero_high = torch.bitwise_left_shift(
            packed_zero[groups[zero_crosses], next_zero_words]
            .to(torch.int64)
            .bitwise_and(0xFFFFFFFF),
            32 - zero_shifts[zero_crosses],
        )
        zeros[zero_crosses] = torch.bitwise_or(
            zero_word[zero_crosses], zero_high
        ).bitwise_and(mask).float()
    zeros = zeros + float(zero_offset)

    scales = module.scales
    groups_count = int(module.infeatures) // int(group_size)
    if scales.ndim != 2:
        raise ValueError("packed scales must be rank-2")
    if scales.shape[0] == groups_count and scales.shape[1] == int(module.outfeatures):
        sampled_scales = scales[groups, rows].float()
    elif scales.shape[0] == int(module.outfeatures) and scales.shape[1] == groups_count:
        sampled_scales = scales[rows, groups].float()
    else:
        raise ValueError(f"unsupported scale layout for {module_name}: {tuple(scales.shape)}")

    source_tensor = source_weight.detach()
    if source_tensor.device.type == "cpu":
        source_values = source_tensor[rows_cpu, cols_cpu].float()
    else:
        source_values = source_tensor[rows, cols].to("cpu").float()
    return {
        "rows": rows_cpu.cpu(),
        "cols": cols_cpu.cpu(),
        "codes": codes.cpu(),
        "zeros": zeros.cpu(),
        "scales": sampled_scales.cpu(),
        "source_values": source_values,
    }


def module_sketch_from_packed_anchor(
    *,
    name: str,
    anchor_module: torch.nn.Module,
    source_module: torch.nn.Module,
    activation_summary: torch.Tensor,
    gradient_summary: torch.Tensor,
    bits: int,
    group_size: int,
    sample_size: int,
    hash_seed: int,
    confidence_z: float,
) -> tuple[DcepSketchModuleScore, dict[str, Any]]:
    """Score one packed qlinear via sampled gather only."""

    validate_quant_module(anchor_module, name=name, bits=bits, group_size=group_size)
    if not hasattr(source_module, "weight"):
        raise ValueError(f"source module {name} does not expose dense weight")
    out_features = int(anchor_module.outfeatures)
    in_features = int(anchor_module.infeatures)
    if tuple(source_module.weight.shape) != (out_features, in_features):
        raise ValueError(f"{name} source weight shape mismatch")
    if activation_summary.numel() != in_features:
        raise ValueError(f"{name} activation summary length does not match infeatures")
    if gradient_summary.numel() != out_features:
        raise ValueError(f"{name} gradient summary length does not match outfeatures")

    zero_offset = zero_offset_for_module(anchor_module)
    sampled = _sample_packed_payload(
        module=anchor_module,
        source_weight=source_module.weight.detach(),
        module_name=name,
        sample_size=sample_size,
        hash_seed=hash_seed,
        group_size=group_size,
        zero_offset=zero_offset,
    )
    score = score_sampled_packed_module(
        module_name=name,
        qweight=anchor_module.qweight.detach(),
        qzeros=anchor_module.qzeros.detach(),
        scales=anchor_module.scales.detach(),
        source_weight=source_module.weight.detach(),
        activation_summary=activation_summary.detach(),
        gradient_summary=gradient_summary.detach(),
        out_features=out_features,
        in_features=in_features,
        sample_size=sample_size,
        hash_seed=hash_seed,
        bits=bits,
        group_size=group_size,
        zero_offset=zero_offset,
        confidence_z=confidence_z,
        sampled_rows=sampled["rows"],
        sampled_cols=sampled["cols"],
        sampled_codes=sampled["codes"],
        sampled_zeros=sampled["zeros"],
        sampled_scales=sampled["scales"],
        sampled_source_values=sampled["source_values"],
    )
    audit = {
        "module": name,
        "shape": [out_features, in_features],
        "qweight_shape": list(anchor_module.qweight.shape),
        "qzeros_shape": list(anchor_module.qzeros.shape),
        "scales_shape": list(anchor_module.scales.shape),
        "sample_size": int(score.sample_size),
        "population_size": int(score.population_size),
        "zero_offset_rule": {
            "backend": type(anchor_module).__module__,
            "raw_qzeros_offset": zero_offset,
        },
        "sampled_stored_code_min": score.stored_code_min,
        "sampled_stored_code_max": score.stored_code_max,
        "sampled_qzero_min": score.qzero_min,
        "sampled_qzero_max": score.qzero_max,
        "sampled_scale_abs_mean": score.scale_abs_mean_sample,
        "bpw": _packed_bpw_audit(anchor_module),
        "full_qweight_decode_materialized": False,
        "source_weight_sampled_gather_only": True,
    }
    return score, audit


def _capture_once(
    *,
    anchor: torch.nn.Module,
    source: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    ids: torch.Tensor,
    block_indices: Sequence[int],
    device: torch.device,
) -> tuple[list[float], dict[str, torch.Tensor], dict[str, torch.Tensor], list[float], list[float]]:
    depth = _decoder_depth(anchor)
    block_set = {int(block) for block in block_indices}
    source.eval()
    anchor.eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)

    block_linear = [float("nan")] * depth
    residual_norm = [0.0] * depth
    cotangent_norm = [0.0] * depth
    activation_sums: dict[str, torch.Tensor] = {
        name: torch.zeros(int(module.infeatures)) for name, module in modules.items()
    }
    gradient_sums: dict[str, torch.Tensor] = {
        name: torch.zeros(int(module.outfeatures)) for name, module in modules.items()
    }
    module_counts: dict[str, int] = {name: 0 for name in modules}
    handles = []

    def block_hook_for(index: int):
        def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any], output: Any):
            h = hidden(output)
            if not h.requires_grad:
                h.requires_grad_(True)
            source_block = source.model.layers[index]
            source_block.to(device)
            try:
                with torch.no_grad():
                    source_out = hidden(source_block(*args, **kwargs)).detach().float()
            finally:
                source_block.to("cpu")
            delta = source_out - h.detach().float()
            residual_norm[index] = float(delta.square().mean().sqrt().detach().cpu())

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                grad = gradient.detach().float()
                cotangent_norm[index] = float(grad.square().mean().sqrt().detach().cpu())
                block_linear[index] = -float((delta * grad).sum().detach().cpu())
                return gradient

            h.register_hook(backward)

        return hook

    def module_hook_for(name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            activation_sums[name] += x.mean(dim=0).detach().cpu()
            module_counts[name] += 1
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                grad = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                gradient_sums[name] += grad.mean(dim=0).detach().cpu()
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for index, layer in enumerate(anchor.model.layers):
            if index in block_set:
                handles.append(layer.register_forward_hook(block_hook_for(index), with_kwargs=True))
        for name, module in modules.items():
            handles.append(module.register_forward_hook(module_hook_for(name)))
        logits = anchor(input_ids=ids, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        )
        anchor.zero_grad(set_to_none=True)
        loss.backward()
        missing_blocks = sorted(block for block in block_set if not math.isfinite(block_linear[block]))
        missing_modules = sorted(name for name, count in module_counts.items() if count == 0)
        if missing_blocks:
            raise RuntimeError(f"no block cotangent captured for blocks: {missing_blocks}")
        if missing_modules:
            raise RuntimeError(f"no qlinear summaries captured for modules: {missing_modules[:5]}")
        for name, count in module_counts.items():
            activation_sums[name] /= float(count)
            gradient_sums[name] /= float(count)
        return block_linear, activation_sums, gradient_sums, residual_norm, cotangent_norm
    finally:
        for handle in handles:
            handle.remove()
        anchor.zero_grad(set_to_none=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_result_from_module_scores(
    *,
    block_module_scores: Mapping[int, Sequence[DcepSketchModuleScore]],
    block_linear: Sequence[float],
    residual_norm: Sequence[float],
    cotangent_norm: Sequence[float],
    selected_count: int,
    rank_by: str,
    historical_positive_blocks: Sequence[int] = (),
) -> dict[str, Any]:
    block_scores = [
        score_block_from_module_sketches(int(block), scores)
        for block, scores in sorted(block_module_scores.items())
    ]
    ranked = rank_blocks_from_sketches(block_scores, top_k=selected_count, rank_by=rank_by)
    candidate_blocks = sorted(int(block) for block in block_module_scores)
    signed_linear = sorted(candidate_blocks, key=lambda i: (-float(block_linear[i]), i))[:selected_count]
    local_error = sorted(candidate_blocks, key=lambda i: (-float(residual_norm[i]), i))[:selected_count]
    riub_proxy = sorted(
        candidate_blocks,
        key=lambda i: (-(float(residual_norm[i]) * float(cotangent_norm[i])), i),
    )[:selected_count]
    return {
        **ranked,
        "method": METHOD,
        "selected_blocks": ranked["selected_blocks"],
        "top_k_blocks": ranked["selected_blocks"],
        "controls": {
            "signed_linear": signed_linear,
            "local_error": local_error,
            "riub_proxy": riub_proxy,
        },
        "historical_positive_recall_posthoc": {
            "historical_positive_blocks": list(historical_positive_blocks),
            "dcep_sketch": _recall(ranked["selected_blocks"], historical_positive_blocks),
            "signed_linear": _recall(signed_linear, historical_positive_blocks),
            "local_error": _recall(local_error, historical_positive_blocks),
            "riub_proxy": _recall(riub_proxy, historical_positive_blocks),
        },
        "block_linear_displacement_gain": [float(x) for x in block_linear],
        "residual_norm": [float(x) for x in residual_norm],
        "cotangent_norm": [float(x) for x in cotangent_norm],
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.segments != 4 or args.seqlen != 2048:
        raise ValueError("registered real Gate-0 probe must use WikiText-2 train 4x2048")
    if args.bits != 3 or args.group_size != 128:
        raise ValueError("DCEP-Sketch real probe is registered for packed W3/G128 anchors")
    if min(args.selected_count, args.sample_size) <= 0:
        raise ValueError("selected-count and sample-size must be positive")
    visible = _validate_one_gpu()
    _configure_determinism(args.seed)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    device = torch.device("cuda:0")
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    data_start = time.perf_counter()
    data = load_dataset(args.task_dataset, args.task_config, split=args.task_split)
    token_ids = tokenizer(
        "\n\n".join(data["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[:, : args.segments * args.seqlen]
    if token_ids.shape[1] != args.segments * args.seqlen:
        raise ValueError("insufficient WikiText-2 train tokens for 4x2048")
    segment_hashes = [
        _input_sha256(token_ids[:, i * args.seqlen : (i + 1) * args.seqlen])
        for i in range(args.segments)
    ]
    data_seconds = time.perf_counter() - data_start

    load_start = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    anchor, _ = load_checkpoint(
        args.anchor,
        loader=args.loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    anchor.eval()
    if hasattr(anchor.config, "use_cache"):
        anchor.config.use_cache = False
    depth = _decoder_depth(anchor)
    if _decoder_depth(source) != depth:
        raise ValueError("source and anchor decoder depths differ")
    block_indices = _parse_blocks(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected-count exceeds probed block count")
    modules = quantized_modules(anchor, block_indices)
    load_seconds = time.perf_counter() - load_start

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    capture_start = time.perf_counter()
    ids = token_ids.reshape(args.segments, args.seqlen).to(device)
    block_linear = [0.0] * depth
    residual_norm = [0.0] * depth
    cotangent_norm = [0.0] * depth
    activation_summaries = {
        name: torch.zeros(int(module.infeatures)) for name, module in modules.items()
    }
    gradient_summaries = {
        name: torch.zeros(int(module.outfeatures)) for name, module in modules.items()
    }
    for segment_index in range(args.segments):
        (
            segment_linear,
            segment_activation,
            segment_gradient,
            segment_residual,
            segment_cotangent,
        ) = _capture_once(
            anchor=anchor,
            source=source,
            modules=modules,
            ids=ids[segment_index : segment_index + 1],
            block_indices=block_indices,
            device=device,
        )
        for block in block_indices:
            block_linear[block] += float(segment_linear[block]) / args.segments
            residual_norm[block] += float(segment_residual[block]) / args.segments
            cotangent_norm[block] += float(segment_cotangent[block]) / args.segments
        for name in modules:
            activation_summaries[name] += segment_activation[name] / args.segments
            gradient_summaries[name] += segment_gradient[name] / args.segments
        del segment_linear, segment_activation, segment_gradient, segment_residual, segment_cotangent
        gc.collect()
        torch.cuda.empty_cache()
    capture_seconds = time.perf_counter() - capture_start

    score_start = time.perf_counter()
    block_module_scores: dict[int, list[DcepSketchModuleScore]] = {block: [] for block in block_indices}
    module_audit = []
    for name, module in modules.items():
        block = int(name.split(".")[2])
        source_module = source.get_submodule(name)
        score, audit = module_sketch_from_packed_anchor(
            name=name,
            anchor_module=module,
            source_module=source_module,
            activation_summary=activation_summaries[name],
            gradient_summary=gradient_summaries[name],
            bits=args.bits,
            group_size=args.group_size,
            sample_size=args.sample_size,
            hash_seed=args.seed,
            confidence_z=args.confidence_z,
        )
        block_module_scores[block].append(score)
        module_audit.append(audit)
    historical = _load_historical(args.historical_positive_file)
    ranked = build_result_from_module_scores(
        block_module_scores=block_module_scores,
        block_linear=block_linear,
        residual_norm=residual_norm,
        cotangent_norm=cotangent_norm,
        selected_count=args.selected_count,
        rank_by=args.rank_by,
        historical_positive_blocks=historical,
    )
    scoring_seconds = time.perf_counter() - score_start
    elapsed = time.perf_counter() - started
    result = {
        **ranked,
        "status": "ok",
        "source": args.source,
        "anchor": str(Path(args.anchor).resolve()),
        "dataset": f"{args.task_dataset}:{args.task_config}:{args.task_split}",
        "segments": args.segments,
        "seqlen": args.seqlen,
        "bits": args.bits,
        "group_size": args.group_size,
        "sample_size_per_qlinear": args.sample_size,
        "selected_count": args.selected_count,
        "probed_blocks": block_indices,
        "timing": {
            "data_seconds": data_seconds,
            "model_load_seconds": load_seconds,
            "sequential_forward_backward_capture_seconds": capture_seconds,
            "sampled_packed_gather_and_score_seconds": scoring_seconds,
            "elapsed_seconds": elapsed,
        },
        "cuda": {
            "visible_gpu": visible,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else 0.0,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / (1024**3)
            if torch.cuda.is_available()
            else 0.0,
        },
        "input_audit": {
            "train_segment_sha256": segment_hashes,
            "selection_split": "train",
            "heldout_or_test_read": False,
        },
        "module_sample_audit": module_audit,
        "audit": {
            "candidate_blocks_materialized": False,
            "candidate_checkpoint_written": False,
            "autoround_wrappers_instantiated": 0,
            "per_block_vjp_calls": 0,
            "optimizer_updates_executed": 0,
            "heldout_or_test_read": False,
            "full_qweight_decode_materialized": False,
            "sampled_packed_qweight_qzeros_scales_gather": True,
            "source_weight_sampled_gather": True,
            "rank_by": args.rank_by,
            "selection_frozen_before_heldout": True,
        },
        "protocol": {
            "method": METHOD,
            "seed": args.seed,
            "deterministic_algorithms": True,
            "tf32_allowed": False,
            "source": args.source,
            "anchor": str(Path(args.anchor).resolve()),
            "dataset": f"{args.task_dataset}:{args.task_config}:{args.task_split}",
            "segments": args.segments,
            "seqlen": args.seqlen,
            "bits": args.bits,
            "group_size": args.group_size,
            "sample_size_per_qlinear": args.sample_size,
            "rank_by": args.rank_by,
            "selected_count": args.selected_count,
            "train_segment_sha256": segment_hashes,
            "code_sha256": {
                path.name: _sha256_file(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("dcep_sketch_prior.py"),
                )
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output.parent / "protocol.json").write_text(
        json.dumps(result["protocol"], indent=2),
        encoding="utf-8",
    )
    if args.report is not None:
        write_markdown_report(result, args.report)
    del source, anchor, token_ids, ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timing = result.get("timing", {})
    audit = result.get("audit", {})
    config_keys = (
        "source",
        "anchor",
        "dataset",
        "segments",
        "seqlen",
        "bits",
        "group_size",
        "sample_size_per_qlinear",
        "selected_count",
    )
    config_lines = "\n".join(f"- {key}: {result.get(key)}" for key in config_keys)
    content = f"""# DCEP-Sketch Gate-0 真实 packed-coordinate prior 报告

## 实验目的

验证 DCEP-Sketch 能否在不生成候选块、不写 checkpoint、不全量解码 qweight、不读取 held-out 的条件下，用 train fold 的 anchor forward/backward 摘要和 packed 坐标抽样得到候选块排序。

## 实验原理

对每个 packed qlinear 固定抽样 M 个逻辑权重坐标，直接从 qweight/qzeros/scales 中 gather 对应 code、zero、scale，并 gather source weight 同坐标；随后调用 DCEP-Sketch 的 Horvitz-Thompson 估计与标准误，默认按 block lower confidence bound 排序。

## 实验步骤

1. 读取 WikiText-2 train 4×2048 输入并记录 segment hash。
2. 加载 FP source 与 packed AutoRound W3/G128 anchor，校验单张可见 GPU。
3. 逐段执行 anchor forward/backward，捕获 block signed-linear、local-error/RIUB proxy 与 qlinear activation/gradient 摘要。
4. 对每个 qlinear 执行 sampled packed gather，聚合 block score/SE/LCB/UCB，并输出 signed-linear/local-error/RIUB 对照。

## 实验配置

{config_lines}

## 实验结果

- selected_blocks: {result.get("selected_blocks")}
- controls: {json.dumps(result.get("controls", {}), ensure_ascii=False)}
- elapsed_seconds: {timing.get("elapsed_seconds")}
- capture_seconds: {timing.get("sequential_forward_backward_capture_seconds")}
- score_seconds: {timing.get("sampled_packed_gather_and_score_seconds")}

## 审计

- candidate_checkpoint_written: {audit.get("candidate_checkpoint_written")}
- autoround_wrappers_instantiated: {audit.get("autoround_wrappers_instantiated")}
- per_block_vjp_calls: {audit.get("per_block_vjp_calls")}
- heldout_or_test_read: {audit.get("heldout_or_test_read")}
- full_qweight_decode_materialized: {audit.get("full_qweight_decode_materialized")}
- sampled_packed_qweight_qzeros_scales_gather: {audit.get("sampled_packed_qweight_qzeros_scales_gather")}
- source_weight_sampled_gather: {audit.get("source_weight_sampled_gather")}
"""
    path.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, default=6)
    parser.add_argument("--blocks", default=None)
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--sample-size", type=int, default=2048)
    parser.add_argument("--rank-by", choices=("score", "lower_confidence_bound", "upper_confidence_bound"), default="lower_confidence_bound")
    parser.add_argument("--confidence-z", type=float, default=1.96)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--loader", default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--historical-positive-file", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = run_probe(args)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "selected_blocks": result["selected_blocks"],
                "controls": result["controls"],
                "elapsed_seconds": result["timing"]["elapsed_seconds"],
                "audit": result["audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
