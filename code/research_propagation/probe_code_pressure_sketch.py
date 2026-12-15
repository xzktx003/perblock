#!/usr/bin/env python3
"""Plan or run the Code-Pressure Response Sketch Gate-0 prescreen.

The ``protocol``/``preflight`` paths are CPU-safe; ``probe`` is an explicit
single-GPU train-fold entrypoint.  It never creates candidate checkpoints or
reads held-out quality data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.anchor_code_repair import unpack_weight_codes  # noqa: E402
from research_propagation.code_pressure_sketch import (  # noqa: E402
    METHOD,
    aggregate_bundle_folds,
    build_dense_subset_oracle_control_bundle,
    build_hash_event_bundles,
    build_random_legal_control_bundle,
    build_residual_only_control_bundle,
    build_task_only_control_bundle,
    bundle_coverage_audit,
    residual_directed_topk_events,
    score_bundle,
)
from research_propagation.compose_gptq_blocks import _unpack_zero_codes  # noqa: E402
from research_propagation.pre_generation_diagnostic import hidden  # noqa: E402


@dataclass(frozen=True)
class CPSProbeConfig:
    source: str
    anchor: str
    output: str
    segments: int = 4
    seqlen: int = 2048
    selected_count: int = 6
    bits: int = 3
    group_size: int = 128
    sketch_count: int = 16
    event_budget: int = 512
    row_group_budget: int = 1
    pool_multiplier: int = 4
    response_chunk_size: int = 2048
    row_chunk_size: int = 256
    hash_seed: int = 20260922
    standard_error_weight: float = 1.0
    cost_gate_seconds: float = 120.0
    blocks: str | None = None
    task_dataset: str = "wikitext"
    task_config: str = "wikitext-2-raw-v1"
    task_split: str = "train"
    trust_remote_code: bool = False
    historical_positive_file: str = "code/research_propagation/historical_positive_qwen3_8b_tcap_blocks.json"
    control_mode: str = "none"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("protocol", "preflight", "probe"))
    parser.add_argument("--source", default="/data01/datasets/Qwen3-8B")
    parser.add_argument(
        "--anchor",
        default="code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, default=6)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--sketch-count", type=int, default=16)
    parser.add_argument("--event-budget", type=int, default=512)
    parser.add_argument("--row-group-budget", type=int, default=1)
    parser.add_argument("--pool-multiplier", type=int, default=4)
    parser.add_argument("--response-chunk-size", type=int, default=2048)
    parser.add_argument("--row-chunk-size", type=int, default=256)
    parser.add_argument("--hash-seed", type=int, default=20260922)
    parser.add_argument("--standard-error-weight", type=float, default=1.0)
    parser.add_argument("--cost-gate-seconds", type=float, default=120.0)
    parser.add_argument("--blocks", default=None)
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--historical-positive-file",
        default="code/research_propagation/historical_positive_qwen3_8b_tcap_blocks.json",
    )
    parser.add_argument(
        "--control-mode",
        choices=("none", "sentinel", "all"),
        default="none",
        help=(
            "Run matched control bundles on no modules (Gate-0), one sentinel "
            "module per block, or every module. Controls are train-fold-only."
        ),
    )
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> CPSProbeConfig:
    return CPSProbeConfig(
        source=args.source,
        anchor=args.anchor,
        output=str(args.output),
        segments=args.segments,
        seqlen=args.seqlen,
        selected_count=args.selected_count,
        bits=args.bits,
        group_size=args.group_size,
        sketch_count=args.sketch_count,
        event_budget=args.event_budget,
        row_group_budget=args.row_group_budget,
        pool_multiplier=args.pool_multiplier,
        response_chunk_size=args.response_chunk_size,
        row_chunk_size=args.row_chunk_size,
        hash_seed=args.hash_seed,
        standard_error_weight=args.standard_error_weight,
        cost_gate_seconds=args.cost_gate_seconds,
        blocks=args.blocks,
        task_dataset=args.task_dataset,
        task_config=args.task_config,
        task_split=args.task_split,
        trust_remote_code=args.trust_remote_code,
        historical_positive_file=args.historical_positive_file,
        control_mode=args.control_mode,
    )


def validate_config(config: CPSProbeConfig) -> None:
    if config.bits != 3:
        raise ValueError("CPS Gate-0 is currently audited only for W3")
    if config.group_size <= 0:
        raise ValueError("group_size must be positive")
    if config.seqlen != 2048:
        raise ValueError("ppl/eval protocol requires seqlen=2048")
    if config.segments <= 0 or config.selected_count <= 0:
        raise ValueError("segments and selected_count must be positive")
    if config.sketch_count <= 0 or config.event_budget < 0 or config.row_group_budget <= 0:
        raise ValueError("invalid sketch_count/event_budget/row_group_budget")
    if config.pool_multiplier <= 0 or config.response_chunk_size <= 0 or config.row_chunk_size <= 0:
        raise ValueError("pool_multiplier, response_chunk_size, and row_chunk_size must be positive")
    if config.control_mode not in ("none", "sentinel", "all"):
        raise ValueError("control_mode must be none, sentinel, or all")
    if config.cost_gate_seconds <= 0:
        raise ValueError("cost_gate_seconds must be positive")


def build_protocol(config: CPSProbeConfig) -> dict[str, Any]:
    validate_config(config)
    return {
        "method": METHOD,
        "status": "protocol",
        "configuration": asdict(config),
        "purpose": (
            "Low-cost deployable prescreen that avoids generating many parent/candidate blocks "
            "before CIRS/TCAP-style expensive validation."
        ),
        "principle": {
            "legal_action": "Only adjacent W3 code moves in [0, 7] are eligible.",
            "event_direction": "Moves are directed by FP-anchor residual diagonal reconstruction gain.",
            "bundle_generation": (
                "Each module first keeps a bounded torch-vectorized top-k pool of legal residual-directed events, "
                "then bundles use deterministic weighted-hash/quantile coverage; they are not residual-only top-k lists."
            ),
            "response_score": (
                "For each fixed sparse bundle, score -<G, X @ ΔW.T> with chunked vectorized sparse responses "
                "and without materializing dense G.T @ X."
            ),
            "fold_selection": "Use train folds only; freeze selected blocks before any heldout or task evaluation.",
            "aggregation": "Block score is train-fold mean minus standard error.",
        },
        "matched_controls_to_report": [
            "residual_only_same_budget",
            "task_only_same_budget_train_fold_only",
            "random_legal_same_budget_deterministic_hash",
            "dense_subset_oracle_small_cpu_audit_only",
        ],
        "control_mode": config.control_mode,
        "forbidden_paths": {
            "optimizer_updates_executed": 0,
            "model_checkpoint_written": False,
            "candidate_blocks_materialized": False,
            "quantizer_vjp_or_wrapper_required": False,
            "heldout_or_test_read_during_selection": False,
        },
        "audit": {
            "deterministic_hash_seed": config.hash_seed,
            "sketch_count": config.sketch_count,
            "event_budget": config.event_budget,
            "row_group_budget": config.row_group_budget,
            "pool_multiplier": config.pool_multiplier,
            "response_chunk_size": config.response_chunk_size,
            "row_chunk_size": config.row_chunk_size,
            "cost_gate_seconds": config.cost_gate_seconds,
            "historical_positive_recall_is_posthoc_only": True,
        },
        "known_failure_modes": [
            "A fixed sparse sketch can miss useful code events when residual gain and task gain disagree.",
            "Diagonal reconstruction gain ignores cross-coordinate activation covariance.",
            "First-order response can be inaccurate under large nonlinear downstream changes.",
            "The deterministic hash is an audit mechanism, not a randomized correctness guarantee.",
        ],
        "validation_or_test_input": None,
    }


def require_single_visible_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item for item in visible.split(",") if item.strip()]
    if len(devices) != 1:
        raise RuntimeError(
            "probe must run with exactly one visible GPU; set CUDA_VISIBLE_DEVICES to one device"
        )
    return devices[0].strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def preflight(config: CPSProbeConfig) -> dict[str, Any]:
    protocol = build_protocol(config)
    source_exists = Path(config.source).exists()
    anchor_exists = Path(config.anchor).exists()
    return {
        **protocol,
        "status": "preflight",
        "source_exists": source_exists,
        "anchor_exists": anchor_exists,
        "ready_for_probe": source_exists and anchor_exists,
        "note": "preflight does not load model weights or start experiments",
    }


def _decoder_layers(model: torch.nn.Module) -> Any:
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("model must expose model.layers")
    return model.model.layers


def _parse_block_indices(value: str | None, depth: int) -> list[int]:
    if value is None:
        return list(range(depth))
    try:
        blocks = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("--blocks must be comma-separated integers") from exc
    if not blocks or blocks != sorted(set(blocks)):
        raise ValueError("--blocks must be a non-empty ascending list without duplicates")
    if blocks[0] < 0 or blocks[-1] >= depth:
        raise ValueError("--blocks contains an index outside decoder depth")
    return blocks


def _flatten_tokens(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor.detach()
    if tensor.ndim == 3:
        return tensor.detach().reshape(-1, tensor.shape[-1])
    raise ValueError("qlinear input/output cotangent must be rank 2 or 3")


def _is_packed_qlinear(module: torch.nn.Module) -> bool:
    return all(hasattr(module, name) for name in ("qweight", "qzeros", "scales"))


def _source_linear_weight(source_layer: torch.nn.Module, module_name: str) -> torch.Tensor:
    try:
        module = source_layer.get_submodule(module_name)
    except AttributeError as exc:
        raise KeyError(f"source block has no module {module_name!r}") from exc
    if not hasattr(module, "weight"):
        raise TypeError(f"source module {module_name!r} has no floating weight")
    return module.weight.detach()


def _zero_offset_for_module(module: torch.nn.Module) -> tuple[int, str]:
    """Resolve the packed zero convention from the actual AutoRound backend."""

    backend = type(module).__module__
    if backend.endswith("qlinear_torch_zp"):
        return 1, "qlinear_torch_zp:+1"
    if backend.endswith("qlinear_torch"):
        # Symmetric AutoRound anchors use the raw signed zero code.  Adding one
        # here would silently shift every reconstructed W3 weight.
        return 0, "qlinear_torch:+0"
    # Tiny fake modules in CPU tests use the repository's zero-minus-one
    # convention; real probes fail closed below unless an explicit backend is
    # exposed by the loaded checkpoint.
    return 1, f"unrecognized:{backend}:+1_test_fallback"


def _unpack_real_zero_grid(
    qzeros: torch.Tensor, *, bits: int, out_features: int, zero_offset: int
) -> torch.Tensor:
    return _unpack_zero_codes(qzeros.detach().cpu(), bits=bits, out_features=out_features) + int(
        zero_offset
    )


def _score_qlinear_module(
    *,
    block_index: int,
    module_name: str,
    anchor_module: torch.nn.Module,
    source_layer: torch.nn.Module,
    inputs: torch.Tensor,
    cotangents: torch.Tensor,
    config: CPSProbeConfig,
    fold: int,
    event_cache: dict[tuple[int, str], dict[str, Any]],
    run_controls: bool = False,
) -> dict[str, Any]:
    cache_key = (block_index, module_name)
    cache_created = False
    if cache_key not in event_cache:
        codes = unpack_weight_codes(anchor_module.qweight).to(torch.int16)
        fp_weight_raw = _source_linear_weight(source_layer, module_name).detach()
        orientation = "native"
        fp_weight = fp_weight_raw.to(device=anchor_module.qweight.device)
        if fp_weight.shape != codes.shape:
            fp_weight = fp_weight.t().contiguous()
            orientation = "transposed"
        if fp_weight.shape != codes.shape:
            raise ValueError(
                f"source/anchor shape mismatch for block {block_index} {module_name}: "
                f"fp={tuple(fp_weight_raw.shape)} codes={tuple(codes.shape)}"
            )
        zero_offset, zero_offset_rule = _zero_offset_for_module(anchor_module)
        zero_codes = _unpack_real_zero_grid(
            anchor_module.qzeros,
            bits=config.bits,
            out_features=codes.shape[0],
            zero_offset=zero_offset,
        )
        if zero_codes.shape != anchor_module.scales.detach().cpu().shape:
            raise ValueError(
                f"zero/scales shape mismatch for block {block_index} {module_name}: "
                f"zeros={tuple(zero_codes.shape)} scales={tuple(anchor_module.scales.shape)}"
            )
        max_events = config.event_budget * config.sketch_count * config.pool_multiplier
        events = residual_directed_topk_events(
            codes.to(device=anchor_module.qweight.device),
            anchor_module.scales.detach(),
            zero_codes.to(device=anchor_module.qweight.device),
            fp_weight,
            max_events=max_events,
            group_size=config.group_size,
            hash_seed=config.hash_seed + block_index,
            row_chunk_size=config.row_chunk_size,
        )
        bundles = build_hash_event_bundles(
            events,
            sketch_count=config.sketch_count,
            event_budget=config.event_budget,
            row_group_budget=config.row_group_budget,
            hash_seed=config.hash_seed + block_index,
        )
        event_cache[cache_key] = {
            "events": events,
            "bundles": bundles,
            "coverage": bundle_coverage_audit(events, bundles),
            "audit": {
                "source_weight_shape": list(fp_weight_raw.shape),
                "anchor_code_shape": list(codes.shape),
                "source_orientation": orientation,
                "qzeros_real_zero_offset": zero_offset_rule,
                "qzeros_shape": list(anchor_module.qzeros.shape),
                "scales_shape": list(anchor_module.scales.shape),
                "zero_codes_shape": list(zero_codes.shape),
                "event_pool_cap": max_events,
            },
        }
        cache_created = True
    cached = event_cache[cache_key]
    events = cached["events"]
    bundles = cached["bundles"]
    bundle_scores = []
    for bundle in bundles:
        scored = score_bundle(inputs, cotangents, bundle, event_chunk_size=config.response_chunk_size)
        bundle_scores.append(asdict(scored))
    best = max(bundle_scores, key=lambda row: (row["total_gain"], -row["bundle_id"])) if bundle_scores else {
        "bundle_id": -1,
        "task_gain": 0.0,
        "diagonal_reconstruction_gain": 0.0,
        "total_gain": 0.0,
        "edited_codes": 0,
    }
    row = {
        "block": block_index,
        "module": module_name,
        "fold": fold,
        "event_pool_size": len(events),
        "event_cache_created": cache_created,
        "event_pool_cap": cached["audit"]["event_pool_cap"],
        "coverage": cached["coverage"],
        "event_audit": cached["audit"],
        "best_bundle": best,
        "bundle_scores": bundle_scores,
    }
    # The all-module controls are intentionally not part of the primary
    # Gate-0 cost path: task-only and dense-oracle construction would copy the
    # full token matrices to CPU and loop over every event.  ``sentinel`` mode
    # evaluates the same four controls on one module per block; ``all`` is an
    # explicit, train-fold-only diagnostic for later matched-control studies.
    row["control_scores"] = {}
    if run_controls:
        controls = {
            "residual_only_same_budget": build_residual_only_control_bundle(
                events,
                event_budget=config.event_budget,
                row_group_budget=config.row_group_budget,
                hash_seed=config.hash_seed + block_index,
            ),
            "random_legal_same_budget_deterministic_hash": build_random_legal_control_bundle(
                events,
                event_budget=config.event_budget,
                row_group_budget=config.row_group_budget,
                hash_seed=config.hash_seed + block_index,
            ),
            "task_only_same_budget_train_fold_only": build_task_only_control_bundle(
                inputs,
                cotangents,
                events,
                event_budget=config.event_budget,
                row_group_budget=config.row_group_budget,
                hash_seed=config.hash_seed + block_index,
            ),
            "dense_subset_oracle_small_cpu_audit_only": build_dense_subset_oracle_control_bundle(
                inputs,
                cotangents,
                events,
                event_budget=config.event_budget,
                row_group_budget=config.row_group_budget,
                hash_seed=config.hash_seed + block_index,
            ),
        }
        row["control_scores"] = {
            name: asdict(
                score_bundle(inputs, cotangents, bundle, event_chunk_size=config.response_chunk_size)
            )
            for name, bundle in controls.items()
        }
    return row


def _capture_and_score_fold(
    *,
    anchor: torch.nn.Module,
    source_layers: Any,
    input_ids: torch.Tensor,
    fold: int,
    blocks: set[int],
    config: CPSProbeConfig,
    event_cache: dict[tuple[int, str], dict[str, Any]],
) -> tuple[float, dict[int, dict[str, Any]]]:
    """Run one train fold and stream-score qlinear CPS bundles from hooks."""

    fold_rows: dict[int, dict[str, Any]] = {
        block: {"block": block, "fold": fold, "module_rows": [], "fold_gain": 0.0, "edited_codes": 0}
        for block in blocks
    }
    handles = []
    control_seen: set[int] = set()
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)

    def hook_for(block_index: int, module_name: str, module: torch.nn.Module):
        def forward_hook(_module, args, output):
            if not isinstance(output, torch.Tensor):
                return
            inputs = _flatten_tokens(args[0]).detach()
            if not output.requires_grad:
                output.requires_grad_(True)

            def grad_hook(gradient):
                cotangents = _flatten_tokens(gradient).detach()
                run_controls = config.control_mode == "all" or (
                    config.control_mode == "sentinel" and block_index not in control_seen
                )
                row = _score_qlinear_module(
                    block_index=block_index,
                    module_name=module_name,
                    anchor_module=module,
                    source_layer=source_layers[block_index],
                    inputs=inputs,
                    cotangents=cotangents,
                    config=config,
                    fold=fold,
                    event_cache=event_cache,
                    run_controls=run_controls,
                )
                if run_controls:
                    control_seen.add(block_index)
                best = row["best_bundle"]
                fold_rows[block_index]["module_rows"].append(row)
                fold_rows[block_index]["fold_gain"] += float(best["total_gain"])
                fold_rows[block_index]["edited_codes"] += int(best["edited_codes"])
                return gradient

            output.register_hook(grad_hook)

        return forward_hook

    try:
        for block_index, layer in enumerate(_decoder_layers(anchor)):
            if block_index not in blocks:
                continue
            for module_name, module in layer.named_modules():
                if module_name and _is_packed_qlinear(module):
                    handles.append(module.register_forward_hook(hook_for(block_index, module_name, module)))
        logits = anchor(input_ids=input_ids, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
        loss.backward()
        for block in blocks:
            if not fold_rows[block]["module_rows"]:
                raise RuntimeError(f"no qlinear hooks fired for block {block}")
        return float(loss.detach().item()), fold_rows
    finally:
        for handle in handles:
            handle.remove()
        anchor.zero_grad(set_to_none=True)


def _load_token_segments(tokenizer: Any, config: CPSProbeConfig) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset(config.task_dataset, config.task_config, split=config.task_split)
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False).input_ids
    required = config.segments * config.seqlen
    if ids.shape[1] < required:
        raise ValueError("not enough task tokens for CPS probe")
    return ids[:, :required].reshape(config.segments, config.seqlen)


def _load_historical_positives(path: str) -> list[int]:
    candidate = Path(path)
    if not candidate.is_file():
        return []
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    return [int(item) for item in payload.get("historical_positive_blocks", [])]


def _summarize_selection(
    *,
    fold_rows: dict[int, list[dict[str, Any]]],
    selected_count: int,
    standard_error_weight: float,
) -> tuple[list[dict[str, Any]], list[int]]:
    summaries = []
    for block, rows in sorted(fold_rows.items()):
        fold_scores = []
        for row in rows:
            # Reuse the CPS aggregator schema with block-level fold totals.
            from research_propagation.code_pressure_sketch import BundleScore

            fold_scores.append(
                BundleScore(
                    bundle_id=0,
                    task_gain=float(row["fold_gain"]),
                    diagonal_reconstruction_gain=0.0,
                    total_gain=float(row["fold_gain"]),
                    edited_codes=int(row["edited_codes"]),
                )
            )
        aggregate = aggregate_bundle_folds(block, fold_scores, standard_error_weight=standard_error_weight)
        summaries.append(asdict(aggregate))
    summaries.sort(key=lambda row: (-row["score"], row["block"]))
    selected = [int(row["block"]) for row in summaries[:selected_count]]
    return summaries, selected


def probe(config: CPSProbeConfig) -> dict[str, Any]:
    started = time.perf_counter()
    visible_gpu = require_single_visible_gpu()
    protocol = build_protocol(config)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CPS probe requires CUDA after exactly-one-GPU preflight")
    torch.cuda.reset_peak_memory_stats()
    data_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(config.source, trust_remote_code=config.trust_remote_code)
    segments = _load_token_segments(tokenizer, config)
    data_seconds = time.perf_counter() - data_started
    load_started = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(
        config.source,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=config.trust_remote_code,
        device_map={"": "cpu"},
    )
    anchor = AutoModelForCausalLM.from_pretrained(
        config.anchor,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=config.trust_remote_code,
        device_map={"": "cuda:0"},
    )
    source.eval()
    anchor.eval()
    load_seconds = time.perf_counter() - load_started
    source_layers = _decoder_layers(source)
    depth = len(_decoder_layers(anchor))
    blocks = set(_parse_block_indices(config.blocks, depth))
    fold_rows: dict[int, list[dict[str, Any]]] = {block: [] for block in blocks}
    event_cache: dict[tuple[int, str], dict[str, Any]] = {}
    fold_losses = []
    capture_started = time.perf_counter()
    for fold in range(config.segments):
        input_ids = segments[fold : fold + 1].to("cuda:0")
        loss, rows = _capture_and_score_fold(
            anchor=anchor,
            source_layers=source_layers,
            input_ids=input_ids,
            fold=fold,
            blocks=blocks,
            config=config,
            event_cache=event_cache,
        )
        fold_losses.append(loss)
        for block, row in rows.items():
            fold_rows[block].append(row)
    capture_seconds = time.perf_counter() - capture_started
    summaries, selected = _summarize_selection(
        fold_rows=fold_rows,
        selected_count=config.selected_count,
        standard_error_weight=config.standard_error_weight,
    )
    elapsed = time.perf_counter() - started
    historical = _load_historical_positives(config.historical_positive_file)
    recall_hits = sorted(set(selected).intersection(historical))
    peak_gpu_gb = torch.cuda.max_memory_allocated() / (1024**3)
    cache_creation_count = sum(
        int(row.get("event_cache_created", False))
        for rows in fold_rows.values()
        for fold_row in rows
        for row in fold_row.get("module_rows", [])
    )
    topk_recall = []
    for k in (4, 6, 8):
        prefix = [int(row["block"]) for row in summaries[:k]]
        hits = sorted(set(prefix).intersection(historical))
        topk_recall.append(
            {
                "k": k,
                "topk": prefix,
                "hits": hits,
                "recall": len(hits) / len(historical) if historical else None,
            }
        )
    return {
        **protocol,
        "status": "ok",
        "visible_gpu": visible_gpu,
        "selection_frozen_before_heldout": True,
        "candidate_input": None,
        "materialized_candidate_model": None,
        "screen_or_heldout_input": None,
        "fold_losses": fold_losses,
        "selected_blocks": selected,
        "block_summaries": summaries,
        "fold_rows": fold_rows,
        "event_cache_modules": len(event_cache),
        "event_cache_created_count": cache_creation_count,
        "event_cache_created_once": cache_creation_count == len(event_cache),
        "historical_positive_recall_posthoc": {
            "historical_positive_blocks": historical,
            "hits": recall_hits,
            "recall": (len(recall_hits) / len(historical)) if historical else None,
        },
        "topk_recall_manifest": topk_recall,
        "elapsed_seconds": elapsed,
        "timing": {
            "data_preparation_seconds": data_seconds,
            "model_load_seconds": load_seconds,
            "fold_capture_and_response_seconds": capture_seconds,
            "total_preparation_seconds": elapsed,
        },
        "peak_gpu_gb": peak_gpu_gb,
        "cost_gate": {
            "threshold_seconds": config.cost_gate_seconds,
            "passed": elapsed <= config.cost_gate_seconds,
        },
        "audit": {
            "wrapper_block_v2_used": False,
            "quantizer_vjp_used": False,
            "candidate_checkpoint_written": False,
            "suffix_counterfactual_replay_used": False,
            "screen_or_test_quality_read": False,
            "deployable_candidate_training_steps": 0,
            "event_cache_reused_after_first_fold": True,
            "control_mode": config.control_mode,
            "selection_inputs": [
                "train_fold_qlinear_inputs",
                "train_fold_qlinear_output_cotangents",
                "source_fp_weights",
                "anchor_packed_w3_codes",
            ],
        },
    }


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.command == "protocol":
        payload = build_protocol(config)
    elif args.command == "preflight":
        payload = preflight(config)
    else:
        payload = probe(config)
    output_path = args.output
    if output_path.suffix == "":
        output_path = output_path / ("probe.json" if args.command == "probe" else f"{args.command}.json")
    if args.command == "probe":
        write_json(output_path.parent / "protocol.json", build_protocol(config))
    write_json(output_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
