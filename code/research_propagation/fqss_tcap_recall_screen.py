#!/usr/bin/env python3
"""First-order quick suffix screen for TCAP-Synth block recall.

This runner is intentionally a prefilter, not a quality gate.  It reuses the
TCAP one-step W3/QDQ candidate construction, but replaces expensive frozen
suffix replay with a single anchor cotangent score:

    predicted_gain(block) = - < d loss / d h_l, h_l(candidate) - h_l(anchor) >

The score is measured on the same anchor input context used to capture the
cotangent.  The output reports top-k recall against the frozen TCAP-Synth
positive set [8, 29, 33, 34].
"""

from __future__ import annotations

import argparse
from copy import deepcopy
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

from research_propagation.consumer_projection import QDQ_SAMPLER_VERSION  # noqa: E402
from research_propagation.pre_generation_diagnostic import hidden  # noqa: E402
from research_propagation.probe_exact_reachable_candidates import (  # noqa: E402
    configure_w3_linears,
    tree_detach_to,
)
from research_propagation.probe_reachable_candidates import trainable_quantizer_entries  # noqa: E402
from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: E402
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAST_LR,
    DEFAULT_LR_HORIZON,
    DEFAULT_PEAK_LR,
    FIXED_REPRODUCIBILITY_SEED,
    QDQ_DISPLACEMENT_RATIO,
    QDQ_GRID_STEPS,
    QDQ_SAMPLE_COUNT,
    _average_linear_imatrix,
    _attach_imatrix,
    _decoder_layers,
    _load_token_segments,
    average_reconstruction_gradients,
    block_one_step_lr,
    first_cosine_lr,
    mean_reconstruction_loss,
    project_wrapped_block_qdq,
    require_exactly_one_visible_gpu,
    sha256_tensor,
)


METHOD = "FQSS-TCAP-one-cotangent-recall-screen-v0"
SCHEMA_VERSION = "fqss_tcap_recall_screen_v1"
TCAP_SYNTH_POSITIVE_BLOCKS = (8, 29, 33, 34)
FROZEN_FQSS_K = 8
DEFAULT_TOPK = (8,)
REQUIRED_PROTOCOL_FOLDS = 4
REQUIRED_SEQLEN = 2048
REQUIRED_BITS = 3
REQUIRED_GROUP_SIZE = 128
REQUIRED_SOURCE_DATASET = "NeelNanda/pile-10k"
REQUIRED_ANCHOR_DATASET = "wikitext"
REQUIRED_ANCHOR_CONFIG = "wikitext-2-raw-v1"


def next_token_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits must be [batch, seq, vocab] aligned with input_ids [batch, seq]")
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
    )


def linearized_nll_gain(
    cotangent: torch.Tensor,
    anchor_hidden: torch.Tensor,
    candidate_hidden: torch.Tensor,
) -> float:
    """Return ``-g·Δh`` after strict shape and finite-value checks."""

    if cotangent.shape != anchor_hidden.shape or candidate_hidden.shape != anchor_hidden.shape:
        raise ValueError("cotangent, anchor_hidden, and candidate_hidden shapes must match exactly")
    delta = candidate_hidden.detach().float() - anchor_hidden.detach().float()
    grad = cotangent.detach().float()
    if not torch.isfinite(delta).all() or not torch.isfinite(grad).all():
        raise ValueError("non-finite cotangent or hidden delta")
    return float(-(grad * delta).sum())


def validate_same_context_and_projection(
    *,
    cotangent: torch.Tensor,
    anchor_hidden: torch.Tensor,
    candidate_hidden: torch.Tensor,
    qdq_rows: Sequence[Mapping[str, Any]],
    anchor_context: Mapping[str, Any],
    candidate_context: Mapping[str, Any],
    max_projected_ratio: float = QDQ_DISPLACEMENT_RATIO,
) -> None:
    """Fail closed unless scoring uses one exact context and projected QDQ rows.

    Matching provenance keys guard the fold, layer, token sequence, and exact
    anchor boundary input. The shape check is an additional structural guard,
    not a substitute for provenance. The projection check rejects unprojected
    or out-of-budget deltas.
    """

    if cotangent.shape != anchor_hidden.shape or candidate_hidden.shape != anchor_hidden.shape:
        raise ValueError("candidate must be measured on the exact anchor hidden-state context")
    for key in (
        "fold",
        "block",
        "task_input_sha256",
        "anchor_boundary_input_sha256",
        "anchor_output_sha256",
        "cotangent_sha256",
    ):
        if anchor_context.get(key) != candidate_context.get(key):
            raise ValueError(f"context audit mismatch for {key}")
    if not qdq_rows:
        raise ValueError("at least one QDQ projection diagnostic row is required")
    for row in qdq_rows:
        if "alpha" not in row or "projected_ratio" not in row:
            raise ValueError("QDQ rows must include alpha and projected_ratio")
        ratio = float(row["projected_ratio"])
        alpha = float(row["alpha"])
        if not math.isfinite(ratio) or not math.isfinite(alpha):
            raise ValueError("QDQ projection diagnostics must be finite")
        if ratio > max_projected_ratio + 1.0e-6:
            raise ValueError("QDQ projected_ratio exceeds the configured displacement budget")


def aggregate_fqss_fold_scores(
    block_rows: Mapping[int, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Aggregate fold-matched FQSS gains as mean minus unbiased SE."""

    summaries: list[dict[str, Any]] = []
    for block, rows in block_rows.items():
        if not rows:
            raise ValueError(f"block {block} has no fold rows")
        gains = [float(row["linearized_nll_gain"]) for row in rows]
        if any(not math.isfinite(value) for value in gains):
            raise ValueError(f"block {block} contains a non-finite fold gain")
        folds = [int(row["fold"]) for row in rows]
        if folds != list(range(len(folds))):
            raise ValueError(f"block {block} fold rows must be contiguous and ordered from 0")
        mean = sum(gains) / len(gains)
        if len(gains) > 1:
            variance = sum((value - mean) ** 2 for value in gains) / (len(gains) - 1)
            se = math.sqrt(variance / len(gains))
        else:
            se = 0.0
        qdq_calls = [int(row.get("qdq_projection_calls", 0)) for row in rows]
        projected_calls = [int(row.get("qdq_projected_calls", 0)) for row in rows]
        qdq_ratios = [float(row.get("qdq_mean_projected_ratio", 0.0)) for row in rows]
        summaries.append(
            {
                "block": int(block),
                "fold_count": len(gains),
                "mean_linearized_nll_gain": mean,
                "linearized_nll_gain_standard_error": se,
                "linearized_nll_gain": mean - se,
                "acquisition_score": mean - se,
                "fold_linearized_nll_gains": gains,
                "anchor_boundary_input_sha256": [row.get("anchor_boundary_input_sha256") for row in rows],
                "anchor_output_sha256": [row.get("anchor_output_sha256") for row in rows],
                "cotangent_sha256": [row.get("cotangent_sha256") for row in rows],
                "qdq_projection_calls": max(qdq_calls) if qdq_calls else 0,
                "qdq_projected_calls": max(projected_calls) if projected_calls else 0,
                "qdq_mean_projected_ratio": sum(qdq_ratios) / len(qdq_ratios) if qdq_ratios else 0.0,
            }
        )
    summaries.sort(key=lambda row: int(row["block"]))
    blocks = [int(row["block"]) for row in summaries]
    if blocks != list(range(len(blocks))):
        raise ValueError("block rows must contain contiguous block ids from 0")
    return summaries


def rank_fqss_rows(rows: Sequence[Mapping[str, Any]], *, selected_count: int) -> tuple[list[dict[str, Any]], list[int]]:
    if selected_count != FROZEN_FQSS_K:
        raise ValueError("FQSS-TCAP recall screen freezes K=8")
    if selected_count <= 0:
        raise ValueError("selected_count must be positive")
    if not rows:
        raise ValueError("at least one row is required")
    normalized: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        block = int(row["block"])
        score = float(row["linearized_nll_gain"])
        if block in seen:
            raise ValueError("duplicate block row")
        if not math.isfinite(score):
            raise ValueError("non-finite score")
        seen.add(block)
        normalized.append(dict(row, block=block, linearized_nll_gain=score))
    ranked = sorted(normalized, key=lambda item: (-float(item["linearized_nll_gain"]), int(item["block"])))
    return ranked, [int(row["block"]) for row in ranked[: min(selected_count, len(ranked))]]


def topk_overlap_report(
    ranked_blocks: Sequence[int],
    *,
    positives: Sequence[int] = TCAP_SYNTH_POSITIVE_BLOCKS,
    topk_values: Sequence[int] = DEFAULT_TOPK,
) -> list[dict[str, Any]]:
    positive_set = {int(block) for block in positives}
    report = []
    for topk in topk_values:
        if topk <= 0:
            raise ValueError("top-k values must be positive")
        predicted = [int(block) for block in ranked_blocks[:topk]]
        hits = sorted(positive_set.intersection(predicted))
        report.append(
            {
                "topk": int(topk),
                "hits": hits,
                "hit_count": len(hits),
                "recall": len(hits) / len(positive_set) if positive_set else 0.0,
            }
        )
    return report


def build_result_payload(
    *,
    source: str,
    anchor: str,
    dataset: str,
    configuration: Mapping[str, Any],
    anchor_nll: float,
    rows: Sequence[Mapping[str, Any]],
    selected_count: int,
    topk_values: Sequence[int],
    positives: Sequence[int],
    physical_gpu: str,
    torch_cuda_device_count: int,
    elapsed_seconds: float,
    peak_cuda_allocated_bytes: int,
    peak_cuda_reserved_bytes: int,
    input_hashes: Mapping[str, str],
    frozen_at_unix: float,
) -> dict[str, Any]:
    """Build the stable JSON consumed by the later FQSS gate validator."""

    if selected_count != FROZEN_FQSS_K:
        raise ValueError("FQSS result schema requires frozen K=8")
    ranked, selected = rank_fqss_rows(rows, selected_count=selected_count)
    ranked_blocks = [int(row["block"]) for row in ranked]
    layer_scores = sorted(
        (
            {
                "block": int(row["block"]),
                "linearized_nll_gain": float(row["linearized_nll_gain"]),
                "mean_linearized_nll_gain": float(row.get("mean_linearized_nll_gain", row["linearized_nll_gain"])),
                "linearized_nll_gain_standard_error": float(row.get("linearized_nll_gain_standard_error", 0.0)),
                "fold_count": int(row.get("fold_count", 1)),
                "fold_linearized_nll_gains": row.get("fold_linearized_nll_gains"),
                "anchor_boundary_input_sha256": row.get("anchor_boundary_input_sha256"),
                "anchor_output_sha256": row.get("anchor_output_sha256"),
                "cotangent_sha256": row.get("cotangent_sha256"),
                "qdq_projection_calls": int(row.get("qdq_projection_calls", 0)),
                "qdq_projected_calls": int(row.get("qdq_projected_calls", 0)),
                "qdq_mean_projected_ratio": float(row.get("qdq_mean_projected_ratio", 0.0)),
            }
            for row in rows
        ),
        key=lambda row: row["block"],
    )
    depth = len(layer_scores)
    if [row["block"] for row in layer_scores] != list(range(depth)):
        raise ValueError("layer scores must contain contiguous block ids from 0")
    topk_overlap = topk_overlap_report(ranked_blocks, positives=positives, topk_values=topk_values)
    top8 = next((row for row in topk_overlap if int(row["topk"]) == 8), None)
    if top8 is None:
        top8 = topk_overlap_report(ranked_blocks, positives=positives, topk_values=[8])[0]
    qdq_ratios = [float(row["qdq_mean_projected_ratio"]) for row in layer_scores]
    qdq_calls = [int(row["qdq_projection_calls"]) for row in layer_scores]
    result = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "source": str(Path(source).resolve()),
        "anchor": str(Path(anchor).resolve()),
        "candidate_input": None,
        "materialized_candidate_model": None,
        "validation_or_test_input": None,
        "dataset": dataset,
        "configuration": dict(configuration),
        "fqss": {
            "top8_blocks": ranked_blocks[:8],
            "top8_hits": top8["hits"],
            "top8_hit_count": top8["hit_count"],
            "top8_recall": top8["recall"],
            "positive_blocks": list(positives),
            "selected_blocks": ranked_blocks[:8],
            "selected_blocks_equal_top8": selected == ranked_blocks[:8],
        },
        "anchor_nll": float(anchor_nll),
        "selected_blocks": ranked_blocks[:8],
        "ranked_blocks": ranked_blocks,
        "layer_scores": layer_scores,
        "layer_score_count": depth,
        "topk_overlap": topk_overlap,
        "context_qdq_checks": {
            "exact_anchor_context_guard": True,
            "fold_matched_cotangent_delta_guard": True,
            "cotangent_delta_shape_guard": True,
            "qdq_rows_required": True,
            "qdq_budget_checked": True,
            "all_qdq_rows_present": all(call_count > 0 for call_count in qdq_calls),
            "required_protocol_folds": REQUIRED_PROTOCOL_FOLDS,
            "all_layers_have_required_fold_count": all(
                int(row.get("fold_count", 0)) == REQUIRED_PROTOCOL_FOLDS for row in layer_scores
            ),
            "max_mean_projected_ratio": max(qdq_ratios) if qdq_ratios else 0.0,
            "qdq_displacement_ratio": QDQ_DISPLACEMENT_RATIO,
            "qdq_samples_per_layer": QDQ_SAMPLE_COUNT,
            "qdq_grid_steps": QDQ_GRID_STEPS,
            "qdq_sampler_version": QDQ_SAMPLER_VERSION,
            "expected_qwen3_8b_layer_count": 36,
            "observed_layer_count": depth,
            "observed_36_layer_scores": depth == 36,
        },
        "gpu": {
            "visible_physical_gpu": physical_gpu,
            "torch_cuda_device_count": int(torch_cuda_device_count),
            "exactly_one_visible_gpu": int(torch_cuda_device_count) == 1 and bool(physical_gpu) and "," not in physical_gpu,
        },
        "physical_gpu": physical_gpu,
        "cost": {
            "elapsed_probe_seconds": float(elapsed_seconds),
            "elapsed_seconds": float(elapsed_seconds),
            "peak_cuda_allocated_bytes": int(peak_cuda_allocated_bytes),
            "peak_cuda_reserved_bytes": int(peak_cuda_reserved_bytes),
            "anchor_backward_passes": REQUIRED_PROTOCOL_FOLDS,
            "w3_wrapped_source_blocks": depth,
            "suffix_replays": 0,
        },
        "audit": {
            "checkpoint_writes": 0,
            "model_checkpoint_written": False,
            "validation_or_test_reads": 0,
            "validation_or_test_input": None,
            "parent_candidates_materialized": 0,
            "deployable_candidate_training_steps": 0,
            "ephemeral_optimizer_steps": depth,
            "anchor_backward_passes": REQUIRED_PROTOCOL_FOLDS,
            "suffix_replays": 0,
            "layer_scores_written": depth,
        },
        "frozen_at_unix": frozen_at_unix,
        "input_hashes": dict(input_hashes),
        "summary": ranked,
        "interpretation": (
            "Recall-oriented candidate prefilter only.  It uses the exact TCAP one-step W3/QDQ "
            "candidate construction, but approximates suffix quality with one anchor cotangent "
            "instead of replaying the frozen suffix.  It is not validation/test evidence."
        ),
    }
    return result


def _replace_hidden(output: Any, replacement: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return replacement
    if isinstance(output, tuple):
        return (replacement, *output[1:])
    if isinstance(output, list):
        return [replacement, *output[1:]]
    raise TypeError("unsupported decoder output")


def capture_anchor_contexts_and_cotangents(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> tuple[float, dict[int, dict[str, Any]]]:
    """One full-model anchor pass/backward with per-layer suffix cotangents.

    Frozen parameters are supported by driving the model through detached
    ``inputs_embeds`` with ``requires_grad=True``.  Layer outputs stay connected
    to the full suffix graph, so all cotangents come from one exact loss.
    """

    layers = _decoder_layers(model)
    records: dict[int, dict[str, Any]] = {}
    live_outputs: dict[int, torch.Tensor] = {}
    handles = []

    def hook_for(index: int):
        def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            value = hidden(output)
            value.retain_grad()
            saved_args = tree_detach_to(args, "cpu")
            if not saved_args or not isinstance(saved_args[0], torch.Tensor):
                raise TypeError("decoder block must receive its hidden-state boundary as first tensor argument")
            output_digest = sha256_tensor(value.detach())
            records[index] = {
                "args": saved_args,
                "kwargs": tree_detach_to(kwargs, "cpu"),
                "output": value.detach().to("cpu"),
                "anchor_boundary_input_sha256": sha256_tensor(saved_args[0]),
                "output_sha256": output_digest,
                "anchor_output_sha256": output_digest,
            }
            live_outputs[index] = value

        return hook

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        embeddings = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=embeddings, use_cache=False).logits
        loss = next_token_nll(logits, input_ids)
        loss.backward()
        if len(records) != len(layers):
            raise RuntimeError("incomplete anchor context capture")
        for index in range(len(layers)):
            grad = live_outputs[index].grad
            if grad is None:
                raise RuntimeError(f"missing cotangent for block {index}")
            records[index]["cotangent"] = grad.detach().to("cpu")
            records[index]["cotangent_sha256"] = sha256_tensor(grad.detach())
        return float(loss.detach()), records
    finally:
        for handle in handles:
            handle.remove()


def build_projected_one_step_block(
    source_block: torch.nn.Module,
    *,
    source_records: Sequence[Mapping[str, Any]],
    block_index: int,
    depth: int,
    device: torch.device,
    bits: int,
    group_size: int,
    middle_lr: float,
    last_lr: float,
    lr_horizon: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reuse the TCAP one-step SignSGD + QDQ projection semantics."""

    from auto_round.alg_ext import wrapper_block_v2

    candidate_seed = FIXED_REPRODUCIBILITY_SEED + block_index
    torch.manual_seed(candidate_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(candidate_seed)
    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    imatrix = _average_linear_imatrix(block, source_records, device=device)
    imatrix_count = _attach_imatrix(block, imatrix)
    linear_count = configure_w3_linears(block, bits=bits, group_size=group_size)
    wrapper_block_v2(
        block,
        enable_minmax_tuning=True,
        enable_norm_bias_tuning=False,
        enable_torch_compile=False,
        device=device,
    )
    entries = trainable_quantizer_entries(block)
    if not entries:
        raise RuntimeError("AutoRound wrapper exposed no trainable quantizer variables")
    parameters = tuple(entry[2] for entry in entries)
    first_middle_lr = first_cosine_lr(peak_lr=middle_lr, horizon=lr_horizon)
    first_last_lr = first_cosine_lr(peak_lr=last_lr, horizon=lr_horizon)
    lr = block_one_step_lr(
        block_index,
        depth=depth,
        middle_lr=first_middle_lr,
        last_lr=first_last_lr,
    )
    gradients, before = average_reconstruction_gradients(
        block,
        source_records,
        parameters,
        device=device,
    )
    with torch.no_grad():
        for (_name, _group, parameter), gradient in zip(entries, gradients):
            if gradient is not None:
                parameter.add_(torch.sign(gradient), alpha=-lr)
    qdq = project_wrapped_block_qdq(
        block,
        ratio=QDQ_DISPLACEMENT_RATIO,
        sample_count=QDQ_SAMPLE_COUNT,
        grid_steps=QDQ_GRID_STEPS,
    )
    after = mean_reconstruction_loss(block, source_records, device=device)
    projected_ratios = [float(row["projected_ratio"]) for row in qdq]
    diagnostics = {
        "first_lr": lr,
        "optimizer": "SignSGD",
        "optimizer_steps": 1,
        "huber_delta": DEFAULT_HUBER_DELTA,
        "reconstruction_loss_before_step": before,
        "reconstruction_loss_after_step": after,
        "linear_count": linear_count,
        "imatrix_linear_count": imatrix_count,
        "qdq_projection_calls": len(qdq),
        "qdq_projected_calls": sum(int(item["projected"]) for item in qdq),
        "qdq_mean_projected_ratio": (
            sum(projected_ratios) / len(projected_ratios) if projected_ratios else 0.0
        ),
        "qdq": qdq,
    }
    return block, diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--source-segments", type=int, default=REQUIRED_PROTOCOL_FOLDS)
    parser.add_argument("--task-segments", type=int, default=REQUIRED_PROTOCOL_FOLDS)
    parser.add_argument("--selected-count", "--k", dest="selected_count", type=int, default=FROZEN_FQSS_K)
    parser.add_argument("--topk", default="4,8,12,16")
    parser.add_argument("--source-dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--anchor-dataset", default="wikitext")
    parser.add_argument("--anchor-config", default="wikitext-2-raw-v1")
    parser.add_argument("--anchor-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--middle-lr", type=float, default=DEFAULT_PEAK_LR)
    parser.add_argument("--last-lr", type=float, default=DEFAULT_LAST_LR)
    parser.add_argument("--lr-horizon", type=int, default=DEFAULT_LR_HORIZON)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--cpu-preflight-only",
        action="store_true",
        help="Validate protocol constants and train-only splits, print JSON, and exit before CUDA/model/data load.",
    )
    return parser.parse_args()


def cpu_preflight(args: argparse.Namespace) -> dict[str, Any]:
    checks = {
        "frozen_k": int(args.selected_count),
        "source_segments": int(args.source_segments),
        "task_segments": int(args.task_segments),
        "seqlen": int(args.seqlen),
        "bits": int(args.bits),
        "group_size": int(args.group_size),
        "source_split": args.source_split,
        "source_dataset": args.source_dataset,
        "anchor_dataset": args.anchor_dataset,
        "anchor_config": args.anchor_config,
        "anchor_split": args.anchor_split,
        "qdq_displacement_ratio": QDQ_DISPLACEMENT_RATIO,
        "qdq_sample_count": QDQ_SAMPLE_COUNT,
        "qdq_grid_steps": QDQ_GRID_STEPS,
        "qdq_sampler_version": QDQ_SAMPLER_VERSION,
        "projection_identity": "project_wrapped_block_qdq -> project_symmetric_qdq_displacement_budget",
    }
    failures = []
    if args.selected_count != FROZEN_FQSS_K:
        failures.append("K must be frozen to 8")
    if args.source_segments != REQUIRED_PROTOCOL_FOLDS or args.task_segments != REQUIRED_PROTOCOL_FOLDS:
        failures.append("source/task folds must be exactly 4+4")
    if args.seqlen != REQUIRED_SEQLEN:
        failures.append("seqlen must be 2048")
    if args.bits != REQUIRED_BITS or args.group_size != REQUIRED_GROUP_SIZE:
        failures.append("quantization must be W3/G128")
    if args.source_dataset != REQUIRED_SOURCE_DATASET:
        failures.append("source dataset must be NeelNanda/pile-10k")
    if args.anchor_dataset != REQUIRED_ANCHOR_DATASET or args.anchor_config != REQUIRED_ANCHOR_CONFIG:
        failures.append("task dataset must be wikitext/wikitext-2-raw-v1")
    if args.source_split != "train" or args.anchor_split != "train":
        failures.append("source and task splits must both be train")
    if QDQ_DISPLACEMENT_RATIO != 0.10 or QDQ_SAMPLE_COUNT != 4096 or QDQ_GRID_STEPS != 16:
        failures.append("QDQ projection constants drifted")
    result = {
        "schema_version": "fqss_tcap_cpu_preflight_v1",
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "validation_or_test_reads": 0,
    }
    if failures:
        raise ValueError(json.dumps(result, sort_keys=True))
    return result


def _load_task_segments(tokenizer: Any, args: argparse.Namespace) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset(args.anchor_dataset, args.anchor_config, split=args.anchor_split)
    if "text" not in dataset.column_names:
        raise ValueError("anchor dataset must expose a text column")
    ids = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    required = args.task_segments * args.seqlen
    if ids.shape[1] < required:
        raise ValueError("not enough task tokens")
    return ids[:, :required].reshape(args.task_segments, args.seqlen)


def _parse_topk(value: str) -> list[int]:
    try:
        topk = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("--topk must be comma-separated integers") from exc
    if not topk or any(item <= 0 for item in topk):
        raise ValueError("--topk must contain positive integers")
    return topk


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.seqlen, args.source_segments, args.task_segments, args.selected_count, args.bits, args.group_size) <= 0:
        raise ValueError("probe sizes must be positive")
    preflight = cpu_preflight(args)
    visible = require_exactly_one_visible_gpu()
    started = time.perf_counter()
    torch.manual_seed(FIXED_REPRODUCIBILITY_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXED_REPRODUCIBILITY_SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.probe_tcap_suffix_counterfactual import capture_layer_contexts
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    source_segments = _load_token_segments(
        tokenizer,
        dataset_name=args.source_dataset,
        split=args.source_split,
        segments=args.source_segments,
        seqlen=args.seqlen,
    )
    task_segments = _load_task_segments(tokenizer, args)
    input_hashes = {
        "source_segments_sha256": sha256_tensor(source_segments),
        "task_segments_sha256": sha256_tensor(task_segments),
    }

    reference = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    reference.to(device)
    source_contexts = []
    for segment_index in range(args.source_segments):
        _, records = capture_layer_contexts(
            reference,
            source_segments[segment_index : segment_index + 1].to(device),
        )
        source_contexts.append(records)
    reference.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    depth = len(_decoder_layers(anchor))
    if len(_decoder_layers(reference)) != depth:
        raise ValueError("source and anchor decoder depths differ")
    if args.selected_count > depth:
        raise ValueError("selected count exceeds decoder depth")

    torch.cuda.reset_peak_memory_stats()
    anchor_nlls = []
    anchor_contexts = []
    task_hashes = [
        sha256_tensor(task_segments[segment_index : segment_index + 1])
        for segment_index in range(args.task_segments)
    ]
    memory_preflight = None
    for segment_index in range(args.task_segments):
        if segment_index == 0:
            torch.cuda.reset_peak_memory_stats()
        anchor_nll, anchor_records = capture_anchor_contexts_and_cotangents(
            anchor,
            task_segments[segment_index : segment_index + 1].to(device),
        )
        for block_index, record in anchor_records.items():
            record["fold"] = segment_index
            record["block"] = block_index
            record["task_input_sha256"] = task_hashes[segment_index]
        anchor_nlls.append(anchor_nll)
        anchor_contexts.append(anchor_records)
        if segment_index == 0:
            torch.cuda.synchronize()
            device_total = int(torch.cuda.get_device_properties(0).total_memory)
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            memory_preflight = {
                "fold": 0,
                "peak_cuda_allocated_bytes": peak_allocated,
                "peak_cuda_reserved_bytes": peak_reserved,
                "device_total_memory_bytes": device_total,
                "allocated_fraction": peak_allocated / device_total,
                "reserved_fraction": peak_reserved / device_total,
                "threshold_fraction": 0.95,
                "passed": peak_allocated <= 0.95 * device_total and peak_reserved <= 0.95 * device_total,
            }
            if not memory_preflight["passed"]:
                raise RuntimeError(
                    "FQSS memory preflight exceeded 95% device memory before candidate scan: "
                    + json.dumps(memory_preflight, sort_keys=True)
                )
        gc.collect()
        torch.cuda.empty_cache()
    block_rows: dict[int, list[dict[str, Any]]] = {block_index: [] for block_index in range(depth)}
    for block_index in range(depth):
        candidate, diagnostics = build_projected_one_step_block(
            reference.model.layers[block_index],
            source_records=[
                source_contexts[segment_index][block_index]
                for segment_index in range(args.source_segments)
            ],
            block_index=block_index,
            depth=depth,
            device=device,
            bits=args.bits,
            group_size=args.group_size,
            middle_lr=args.middle_lr,
            last_lr=args.last_lr,
            lr_horizon=args.lr_horizon,
        )
        for fold_index in range(args.task_segments):
            anchor_record = anchor_contexts[fold_index][block_index]
            with torch.no_grad():
                candidate_hidden = hidden(
                    candidate(
                        *tree_detach_to(anchor_record["args"], device),
                        **tree_detach_to(anchor_record["kwargs"], device),
                    )
                ).detach().to("cpu")
            validate_same_context_and_projection(
                cotangent=anchor_record["cotangent"],
                anchor_hidden=anchor_record["output"],
                candidate_hidden=candidate_hidden,
                qdq_rows=diagnostics["qdq"],
                anchor_context=anchor_record,
            candidate_context={
                "fold": fold_index,
                "block": block_index,
                "task_input_sha256": task_hashes[fold_index],
                "anchor_boundary_input_sha256": anchor_record["anchor_boundary_input_sha256"],
                "anchor_output_sha256": anchor_record["output_sha256"],
                "cotangent_sha256": anchor_record["cotangent_sha256"],
            },
            )
            score = linearized_nll_gain(
                anchor_record["cotangent"],
                anchor_record["output"],
                candidate_hidden,
            )
            block_rows[block_index].append(
                {
                    "block": block_index,
                    "fold": fold_index,
                    "anchor_nll": anchor_nlls[fold_index],
                    "linearized_nll_gain": score,
                    "anchor_boundary_input_sha256": anchor_record["anchor_boundary_input_sha256"],
                    "anchor_output_sha256": anchor_record["output_sha256"],
                    "cotangent_sha256": anchor_record["cotangent_sha256"],
                    **{key: value for key, value in diagnostics.items() if key != "qdq"},
                    "qdq": diagnostics["qdq"],
                }
            )
            del candidate_hidden
        candidate.to("cpu")
        del candidate
        gc.collect()
        torch.cuda.empty_cache()

    rows = aggregate_fqss_fold_scores(block_rows)
    topk_values = _parse_topk(args.topk)
    elapsed = time.perf_counter() - started
    result = build_result_payload(
        source=args.source,
        anchor=args.anchor,
        dataset=(
            f"{args.source_dataset}:{args.source_split} reconstruction + "
            f"{args.anchor_dataset}/{args.anchor_config}:{args.anchor_split} anchor-cotangent"
        ),
        configuration={
            "bits": args.bits,
            "group_size": args.group_size,
            "source_segments": args.source_segments,
            "task_segments": args.task_segments,
            "seqlen": args.seqlen,
            "selected_count": args.selected_count,
            "positive_blocks": list(TCAP_SYNTH_POSITIVE_BLOCKS),
            "topk_values": topk_values,
            "optimizer": "SignSGD",
            "ephemeral_optimizer_steps_per_block": 1,
            "middle_lr": args.middle_lr,
            "last_lr": args.last_lr,
            "lr_horizon": args.lr_horizon,
            "qdq_displacement_ratio": QDQ_DISPLACEMENT_RATIO,
            "qdq_samples_per_layer": QDQ_SAMPLE_COUNT,
            "qdq_grid_steps": QDQ_GRID_STEPS,
            "qdq_sampler_version": QDQ_SAMPLER_VERSION,
            "cpu_preflight": preflight,
            "memory_preflight": memory_preflight,
            "selection_rule": "rank all blocks by four fold-matched anchor cotangent gains using mean(-g_l dot delta_h_l) minus unbiased SE",
        },
        anchor_nll=sum(anchor_nlls) / len(anchor_nlls),
        rows=rows,
        selected_count=args.selected_count,
        topk_values=topk_values,
        positives=TCAP_SYNTH_POSITIVE_BLOCKS,
        physical_gpu=visible,
        torch_cuda_device_count=torch.cuda.device_count(),
        elapsed_seconds=elapsed,
        peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        peak_cuda_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        input_hashes=input_hashes,
        frozen_at_unix=time.time(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main() -> None:
    args = parse_args()
    if args.cpu_preflight_only:
        print(json.dumps(cpu_preflight(args), indent=2))
        return
    result = run(args)
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "fqss_top8_recall": result["fqss"]["top8_recall"],
                "fqss_top8_hits": result["fqss"]["top8_hits"],
                "elapsed_probe_seconds": result["cost"]["elapsed_probe_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
