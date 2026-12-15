#!/usr/bin/env python3
"""Train-fold counterfactual activation propagation probe for RAUBA Gate-0.

Every candidate block is copied, wrapped, moved by exactly one reconstruction
SignSGD step, projected back to the repository's deployable QDQ displacement
budget, and evaluated by replaying the frozen quantized-anchor suffix after
replacing only the probed block activation. By default the probe writes JSON
only; an optional export mode materializes only the frozen selected candidates.
The probe never reads validation or test data.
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
from typing import Any, Callable, Iterable, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for _path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0605" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0609" / "scripts",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from research_propagation.pre_generation_diagnostic import hidden  # noqa: E402
from research_propagation.probe_exact_reachable_candidates import (  # noqa: E402
    configure_w3_linears,
    tree_detach_to,
)
from research_propagation.probe_reachable_candidates import (  # noqa: E402
    trainable_quantizer_entries,
)
from research_propagation.consumer_projection import (  # noqa: E402
    QDQ_SAMPLER_VERSION,
    project_symmetric_qdq_displacement_budget,
)


METHOD = "RAUBA-TCAP-one-step-suffix-counterfactual-gate0"
QDQ_DISPLACEMENT_RATIO = 0.10
QDQ_SAMPLE_COUNT = 4096
QDQ_GRID_STEPS = 16
DEFAULT_PEAK_LR = 0.02
DEFAULT_LAST_LR = 0.01
DEFAULT_LR_HORIZON = 50
DEFAULT_HUBER_DELTA = 1.0
REQUIRED_SEGMENTS = 4
REQUIRED_SEQLEN = 2048
FIXED_REPRODUCIBILITY_SEED = 42


def require_exactly_one_visible_gpu() -> str:
    """Return the visible physical GPU id after enforcing the probe contract."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise ValueError("TCAP Gate-0 requires exactly one visible physical GPU")
    return visible


def first_cosine_lr(*, peak_lr: float = DEFAULT_PEAK_LR, horizon: int = DEFAULT_LR_HORIZON) -> float:
    """First point of the 50-step cosine schedule used by the one-step probe."""

    if peak_lr <= 0 or horizon <= 0 or not math.isfinite(peak_lr):
        raise ValueError("peak_lr and horizon must be positive")
    return float(peak_lr * 0.5 * (1.0 + math.cos(math.pi * 0.0 / float(horizon))))


def block_one_step_lr(
    block_index: int,
    *,
    depth: int,
    middle_lr: float = DEFAULT_PEAK_LR,
    last_lr: float = DEFAULT_LAST_LR,
) -> float:
    if block_index < 0 or block_index >= depth:
        raise ValueError("block_index is outside decoder depth")
    if middle_lr <= 0 or last_lr <= 0 or not math.isfinite(middle_lr + last_lr):
        raise ValueError("block learning rates must be positive finite values")
    return float(last_lr if block_index == depth - 1 else middle_lr)


def sha256_tensor(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    # NumPy does not implement direct conversion for every torch dtype
    # (notably bfloat16); hash the exact storage bytes through uint8 instead.
    raw_bytes = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def _as_hidden(output: Any) -> torch.Tensor:
    return hidden(output)


def next_token_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("logits must be [batch, seq, vocab] and input_ids [batch, seq]")
    if logits.shape[:2] != input_ids.shape:
        raise ValueError("logit and label sequence shapes differ")
    labels = input_ids[:, 1:].to(device=logits.device)
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
    )


def _decoder_layers(model: torch.nn.Module) -> Sequence[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    from research_propagation.spcr_qwen35_adapter_20261012 import decoders

    return decoders(model)


def _has_mixed_layer_types(model: torch.nn.Module) -> bool:
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    layer_types = getattr(config, "layer_types", None)
    return layer_types is not None and len(set(layer_types)) > 1


def replay_frozen_suffix(
    anchor: torch.nn.Module,
    *,
    block_index: int,
    replacement_hidden: torch.Tensor,
    layer_kwargs: Mapping[str, Any] | None = None,
    enable_grad: bool = False,
    layer_contexts: Mapping[int, Mapping[str, Any]] | None = None,
) -> torch.Tensor:
    """Run layers ``block_index + 1 .. end`` plus norm and lm_head.

    The caller is responsible for providing the exact hidden state after the
    replaced block.  ``layer_kwargs`` are the anchor forward kwargs captured at
    the replacement boundary; decoder-only models such as Qwen reuse these
    values for later layers when ``use_cache=False``. Mixed decoder types need
    ``layer_contexts`` from the complete forward, preserving each layer's mask
    and positional arguments. Omitting that map retains homogeneous replay.
    """

    if layer_contexts is not None:
        from research_propagation.spcr_qwen35_adapter_20261012 import replay_suffix

        return replay_suffix(
            anchor,
            block_index=block_index,
            replacement_hidden=replacement_hidden,
            contexts=layer_contexts,
            enable_grad=enable_grad,
        )
    if _has_mixed_layer_types(anchor):
        raise ValueError("mixed decoder suffix requires complete per-layer contexts")

    layers = _decoder_layers(anchor)
    if block_index < 0 or block_index >= len(layers):
        raise ValueError("block_index is outside decoder depth")
    hidden_state = replacement_hidden
    kwargs = dict(layer_kwargs or {})
    context = torch.enable_grad() if enable_grad else torch.no_grad()
    with context:
        for layer in layers[block_index + 1 :]:
            hidden_state = _as_hidden(layer(hidden_state, **kwargs))
        if hasattr(anchor.model, "norm"):
            hidden_state = anchor.model.norm(hidden_state)
        logits = anchor.lm_head(hidden_state)
    return logits


def suffix_counterfactual_nll(
    anchor: torch.nn.Module,
    *,
    block_index: int,
    replacement_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    layer_kwargs: Mapping[str, Any] | None = None,
    layer_contexts: Mapping[int, Mapping[str, Any]] | None = None,
) -> float:
    logits = replay_frozen_suffix(
        anchor,
        block_index=block_index,
        replacement_hidden=replacement_hidden,
        layer_kwargs=layer_kwargs,
        layer_contexts=layer_contexts,
    )
    return float(next_token_nll(logits, input_ids).detach())


def aggregate_block_gains(
    block_rows: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    selected_count: int,
    allow_nonpositive: bool = False,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Aggregate train-fold gains and select the top K ranked blocks.

    By default, only strict-positive scores are eligible, as in the original
    full-fidelity probe.  The low-fidelity screening stage can instead retain
    exactly the top K scores (including negative scores) so that a fixed-size
    shortlist is available for the high-fidelity stage.
    """

    if selected_count <= 0 or selected_count > len(block_rows):
        raise ValueError("selected_count must be within the number of probed blocks")
    summaries: list[dict[str, Any]] = []
    for block, rows_iter in block_rows.items():
        rows = list(rows_iter)
        if not rows:
            raise ValueError(f"block {block} has no fold rows")
        gains = [float(row["nll_gain"]) for row in rows]
        if any(not math.isfinite(value) for value in gains):
            raise ValueError(f"block {block} contains a non-finite gain")
        mean = sum(gains) / len(gains)
        if len(gains) > 1:
            variance = sum((value - mean) ** 2 for value in gains) / (len(gains) - 1)
            se = math.sqrt(variance / len(gains))
        else:
            se = 0.0
        summaries.append(
            {
                "block": int(block),
                "probe_count": len(gains),
                "mean_nll_gain": mean,
                "nll_gain_standard_error": se,
                "acquisition_score": mean - se,
                "mean_anchor_nll": sum(float(row["anchor_nll"]) for row in rows) / len(rows),
                "mean_counterfactual_nll": sum(
                    float(row["counterfactual_nll"]) for row in rows
                )
                / len(rows),
                "mean_reconstruction_loss_before_step": sum(
                    float(row["reconstruction_loss_before_step"]) for row in rows
                )
                / len(rows),
                "mean_reconstruction_loss_after_step": sum(
                    float(row["reconstruction_loss_after_step"]) for row in rows
                )
                / len(rows),
                "qdq_projection_calls": (
                    max(int(row["qdq_projection_calls"]) for row in rows)
                    if all(row.get("shared_candidate_across_folds") is True for row in rows)
                    else sum(int(row["qdq_projection_calls"]) for row in rows)
                ),
                "qdq_projected_calls": (
                    max(int(row["qdq_projected_calls"]) for row in rows)
                    if all(row.get("shared_candidate_across_folds") is True for row in rows)
                    else sum(int(row["qdq_projected_calls"]) for row in rows)
                ),
                "mean_qdq_projected_ratio": sum(
                    float(row["qdq_mean_projected_ratio"]) for row in rows
                )
                / len(rows),
            }
        )
    blocks = sorted(row["block"] for row in summaries)
    if not blocks or blocks != sorted(set(blocks)) or blocks[0] < 0:
        raise ValueError("block rows must contain unique non-negative block indices")
    ranked = sorted(summaries, key=lambda row: (-float(row["acquisition_score"]), row["block"]))
    selected = [
        int(row["block"])
        for row in ranked
        if allow_nonpositive or float(row["acquisition_score"]) > 0.0
    ][:selected_count]
    return summaries, selected


def validate_probe_audit(payload: Mapping[str, Any]) -> None:
    audit = payload.get("audit")
    if not isinstance(audit, Mapping):
        raise ValueError("missing audit")
    materialized = bool(audit.get("selected_candidate_materialized", False))
    if audit.get("model_checkpoint_written") is not materialized:
        raise ValueError("checkpoint audit must match selected-candidate materialization")
    if int(audit.get("deployable_candidate_training_steps", -1)) != 0:
        raise ValueError("TCAP probe must not run parent candidate training")
    if int(audit.get("ephemeral_optimizer_steps", -1)) < 0:
        raise ValueError("missing ephemeral optimizer step count")
    materialized_blocks = audit.get("materialized_blocks", [])
    if not isinstance(materialized_blocks, list) or any(
        not isinstance(block, int) for block in materialized_blocks
    ):
        raise ValueError("materialized blocks must be an integer list")
    if materialized_blocks != sorted(set(materialized_blocks)):
        raise ValueError("materialized blocks must be sorted and unique")
    probed_blocks = payload.get("configuration", {}).get("probed_blocks")
    if probed_blocks is not None and any(block not in probed_blocks for block in materialized_blocks):
        raise ValueError("materialized blocks must be a subset of probed blocks")
    if materialized and not materialized_blocks:
        raise ValueError("checkpoint materialization requires at least one materialized block")
    if not materialized and materialized_blocks:
        raise ValueError("unselected candidate materialization is forbidden")
    if "selected_candidate_replay_optimizer_steps" in audit:
        reused_selection_candidate = bool(
            audit.get("selection_candidate_tensors_reused_for_materialization", False)
        )
        replay_steps = 0 if (materialized and reused_selection_candidate) else (
            len(materialized_blocks) if materialized else 0
        )
        if int(audit["selected_candidate_replay_optimizer_steps"]) != replay_steps:
            raise ValueError("candidate replay audit must match actual materialization")
        if int(audit.get("materialized_candidate_replay_optimizer_steps", replay_steps)) != replay_steps:
            raise ValueError("materialized candidate replay audit must match actual materialization")
        expected_steps = int(audit.get("selection_probe_optimizer_steps", -1)) + replay_steps
        if int(audit.get("optimizer_updates_executed", -1)) != expected_steps:
            raise ValueError("optimizer update audit does not match executed probe and replay steps")
    if payload.get("validation_or_test_input") is not None:
        raise ValueError("TCAP probe must not read validation/test input")


def _load_token_segments(
    tokenizer: Any,
    *,
    dataset_name: str,
    split: str,
    segments: int,
    seqlen: int,
) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    if "text" not in dataset.column_names:
        raise ValueError(f"{dataset_name}:{split} does not expose a text column")
    ids = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    required = segments * seqlen
    if ids.shape[1] < required:
        raise ValueError(f"not enough tokens in {dataset_name}:{split} for {segments}x{seqlen}")
    return ids[:, :required].reshape(segments, seqlen)


def capture_layer_contexts(model: torch.nn.Module, input_ids: torch.Tensor) -> tuple[float, dict[int, dict[str, Any]]]:
    """Capture exact per-layer args/kwargs/output for a single train segment."""

    records: dict[int, dict[str, Any]] = {}
    handles = []

    def hook_for(index: int) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            records[index] = {
                "args": tree_detach_to(args, "cpu"),
                "kwargs": tree_detach_to(kwargs, "cpu"),
                "output": _as_hidden(output).detach().to("cpu"),
            }

        return hook

    try:
        for index, layer in enumerate(_decoder_layers(model)):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        with torch.no_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
            nll = next_token_nll(logits, input_ids)
        if len(records) != len(_decoder_layers(model)):
            raise RuntimeError("incomplete layer context capture")
        return float(nll.detach()), records
    finally:
        for handle in handles:
            handle.remove()


def capture_layer_contexts_with_gradients(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> tuple[float, dict[int, dict[str, Any]]]:
    """Capture layer contexts plus d(NLL)/d(block output) cotangents.

    This is an optional low-fidelity screening aid.  It keeps the legacy exact
    capture path untouched and computes cotangents by differentiating the
    frozen anchor suffix from each captured block boundary.
    """

    # A previous implementation replayed the frozen suffix independently for
    # every block.  That is O(L^2) in the decoder depth and defeats the purpose
    # of a cheap prefilter.  Instead, expose every block boundary during one
    # normal forward and attach a gradient hook to each boundary.  Because the
    # anchor parameters are frozen, making a boundary require gradients turns
    # the boundary into the only activation leaf needed for the backward pass;
    # all cotangents are then obtained from one reverse pass.
    records: dict[int, dict[str, Any]] = {}
    handles = []

    def hook_for(index: int) -> Callable[..., None]:
        def hook(
            _module: torch.nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
        ) -> None:
            boundary = _as_hidden(output)
            if not boundary.requires_grad:
                boundary.requires_grad_(True)
            record: dict[str, Any] = {
                "args": tree_detach_to(args, "cpu"),
                "kwargs": tree_detach_to(kwargs, "cpu"),
                "output": boundary.detach().to("cpu"),
            }
            records[index] = record

            def save_cotangent(gradient: torch.Tensor) -> torch.Tensor:
                record["cotangent"] = gradient.detach().to("cpu")
                return gradient

            boundary.register_hook(save_cotangent)

        return hook

    try:
        for index, layer in enumerate(_decoder_layers(model)):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        with torch.enable_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
            nll = next_token_nll(logits, input_ids)
            model.zero_grad(set_to_none=True)
            nll.backward()
        anchor_nll = float(nll.detach())
        if len(records) != len(_decoder_layers(model)):
            raise RuntimeError("incomplete layer context capture")
        missing = [index for index, record in records.items() if "cotangent" not in record]
        if missing:
            raise RuntimeError(f"no block cotangent captured for blocks: {missing}")
        for record in records.values():
            record["cotangent_nll"] = anchor_nll
        return anchor_nll, records
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)


def _accumulate_linear_imatrix(block: torch.nn.Module, args: Any, kwargs: Any, *, device: torch.device) -> dict[str, torch.Tensor]:
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def hook_for(name: str) -> Callable[..., None]:
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            value = inputs[0].detach().float()
            flat = value.reshape(-1, value.shape[-1])
            sums[name] = sums.get(name, torch.zeros(flat.shape[-1], device=flat.device)) + flat.square().sum(dim=0)
            counts[name] = counts.get(name, 0) + int(flat.shape[0])

        return hook

    for name, module in block.named_modules():
        if type(module) is torch.nn.Linear:
            handles.append(module.register_forward_pre_hook(hook_for(name)))
    try:
        with torch.no_grad():
            block(*tree_detach_to(args, device), **tree_detach_to(kwargs, device))
    finally:
        for handle in handles:
            handle.remove()
    return {
        name: total / max(counts[name], 1)
        for name, total in sums.items()
    }


def _attach_imatrix(block: torch.nn.Module, imatrix: Mapping[str, torch.Tensor]) -> int:
    count = 0
    for name, module in block.named_modules():
        if type(module) is torch.nn.Linear and name in imatrix:
            value = imatrix[name].detach().float().to(module.weight.device)
            module._qdq_input_importance = value
            module.imatrix = value
            count += 1
    return count


def _average_linear_imatrix(
    block: torch.nn.Module,
    source_records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not source_records:
        raise ValueError("source_records must not be empty")
    totals: dict[str, torch.Tensor] = {}
    for record in source_records:
        imatrix = _accumulate_linear_imatrix(
            block,
            record["args"],
            record["kwargs"],
            device=device,
        )
        for name, value in imatrix.items():
            totals[name] = totals.get(name, torch.zeros_like(value)) + value
    return {
        name: total / len(source_records)
        for name, total in totals.items()
    }




def reconstruction_loss_value(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_kind: str = "smooth_l1",
) -> torch.Tensor:
    if loss_kind == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, beta=DEFAULT_HUBER_DELTA, reduction="mean")
    if loss_kind == "mse":
        return F.mse_loss(prediction, target, reduction="mean")
    raise ValueError("reconstruction loss must be 'smooth_l1' or 'mse'")


def average_reconstruction_gradients(
    block: torch.nn.Module,
    source_records: Sequence[Mapping[str, Any]],
    parameters: Sequence[torch.Tensor],
    *,
    device: torch.device,
    loss_kind: str = "smooth_l1",
) -> tuple[tuple[torch.Tensor | None, ...], float]:
    """Average reconstruction gradients over equal-length captured source records.

    RAUBA-V6 trains with batch size 4.  The probe mirrors the first optimizer
    step by averaging per-segment reconstruction gradients before taking one
    SignSGD step, while computing each segment independently to avoid holding
    all long-sequence graphs at once.
    """

    if not source_records:
        raise ValueError("source_records must not be empty")
    if not parameters:
        raise ValueError("parameters must not be empty")
    gradient_sums: list[torch.Tensor | None] = [None for _ in parameters]
    before_losses = []
    for record in source_records:
        source_args = tree_detach_to(record["args"], device)
        source_kwargs = tree_detach_to(record["kwargs"], device)
        source_target = tree_detach_to(record["output"], device).float()
        quantized_source = _as_hidden(block(*source_args, **source_kwargs)).float()
        if quantized_source.shape != source_target.shape:
            raise ValueError("source block output and reconstruction target shapes differ")
        reconstruction = reconstruction_loss_value(
            quantized_source,
            source_target,
            loss_kind=loss_kind,
        )
        before_losses.append(float(reconstruction.detach()))
        gradients = torch.autograd.grad(
            reconstruction,
            parameters,
            retain_graph=False,
            allow_unused=True,
        )
        for index, gradient in enumerate(gradients):
            if gradient is None:
                continue
            detached = gradient.detach()
            if gradient_sums[index] is None:
                gradient_sums[index] = torch.zeros_like(detached)
            gradient_sums[index] = gradient_sums[index] + detached
        del source_args, source_kwargs, source_target, quantized_source, reconstruction, gradients
    averaged = tuple(
        None if gradient_sum is None else gradient_sum / len(source_records)
        for gradient_sum in gradient_sums
    )
    return averaged, sum(before_losses) / len(before_losses)


def average_anchor_proximal_gradients(
    block: torch.nn.Module,
    anchor_records: Sequence[Mapping[str, Any]],
    parameters: Sequence[torch.Tensor],
    *,
    device: torch.device,
) -> tuple[tuple[torch.Tensor | None, ...], float]:
    """Average gradients of an anchor-output proximal objective.

    A candidate generated from the floating-point source can reduce local
    reconstruction error while moving away from the already-deployed anchor
    on the anchor's actual hidden-state distribution.  This helper exposes a
    second, train-only objective that keeps the candidate's block response
    close to the anchor response.  The caller combines this gradient with the
    source reconstruction gradient before the discrete QDQ projection.

    The function deliberately uses only captured anchor contexts and does not
    run a suffix or read any held-out/test metric.  It is therefore suitable
    for the candidate-construction stage and remains auditable as a proximal
    trust term rather than an implicit quality gate.
    """

    if not anchor_records:
        raise ValueError("anchor_records must not be empty")
    if not parameters:
        raise ValueError("parameters must not be empty")
    gradient_sums: list[torch.Tensor | None] = [None for _ in parameters]
    before_losses = []
    for record in anchor_records:
        anchor_args = tree_detach_to(record["args"], device)
        anchor_kwargs = tree_detach_to(record["kwargs"], device)
        anchor_target = _as_hidden(tree_detach_to(record["output"], device)).float()
        candidate_output = _as_hidden(block(*anchor_args, **anchor_kwargs)).float()
        if candidate_output.shape != anchor_target.shape:
            raise ValueError("candidate block output and anchor target shapes differ")
        proximal = F.smooth_l1_loss(
            candidate_output,
            anchor_target,
            beta=1.0,
            reduction="mean",
        )
        before_losses.append(float(proximal.detach()))
        gradients = torch.autograd.grad(
            proximal,
            parameters,
            retain_graph=False,
            allow_unused=True,
        )
        for index, gradient in enumerate(gradients):
            if gradient is None:
                continue
            detached = gradient.detach()
            if gradient_sums[index] is None:
                gradient_sums[index] = torch.zeros_like(detached)
            gradient_sums[index] = gradient_sums[index] + detached
        del anchor_args, anchor_kwargs, anchor_target, candidate_output, proximal, gradients
    averaged = tuple(
        None if gradient_sum is None else gradient_sum / len(anchor_records)
        for gradient_sum in gradient_sums
    )
    return averaged, sum(before_losses) / len(before_losses)


def average_suffix_linear_gradients(
    block: torch.nn.Module,
    anchor_records: Sequence[Mapping[str, Any]],
    parameters: Sequence[torch.Tensor],
    *,
    device: torch.device,
) -> tuple[tuple[torch.Tensor | None, ...], float]:
    """Average a first-order downstream-NLL gradient through a candidate block.

    ``capture_layer_contexts_with_gradients`` stores the anchor suffix
    cotangent ``d NLL / d h_l`` at each block boundary.  Replacing the block
    output with ``h_l + delta`` gives the local linearized suffix objective
    ``<cotangent, delta>``.  Differentiating that objective with respect to
    quantizer parameters adds propagation awareness without constructing a
    separate parent model or reading held-out/test metrics.
    """

    if not anchor_records:
        raise ValueError("anchor_records must not be empty")
    if not parameters:
        raise ValueError("parameters must not be empty")
    gradient_sums: list[torch.Tensor | None] = [None for _ in parameters]
    before_values = []
    for record in anchor_records:
        if "cotangent" not in record:
            raise ValueError("anchor record lacks suffix cotangent")
        anchor_args = tree_detach_to(record["args"], device)
        anchor_kwargs = tree_detach_to(record["kwargs"], device)
        anchor_output = _as_hidden(tree_detach_to(record["output"], device)).float()
        cotangent = tree_detach_to(record["cotangent"], device).float()
        candidate_output = _as_hidden(block(*anchor_args, **anchor_kwargs)).float()
        if candidate_output.shape != anchor_output.shape or cotangent.shape != anchor_output.shape:
            raise ValueError("candidate, anchor output, and suffix cotangent shapes differ")
        linearized = (cotangent.detach() * (candidate_output - anchor_output)).sum()
        before_values.append(float(linearized.detach()))
        gradients = torch.autograd.grad(
            linearized,
            parameters,
            retain_graph=False,
            allow_unused=True,
        )
        for index, gradient in enumerate(gradients):
            if gradient is None:
                continue
            detached = gradient.detach()
            if gradient_sums[index] is None:
                gradient_sums[index] = torch.zeros_like(detached)
            gradient_sums[index] = gradient_sums[index] + detached
        del anchor_args, anchor_kwargs, anchor_output, cotangent, candidate_output, linearized, gradients
    averaged = tuple(
        None if gradient_sum is None else gradient_sum / len(anchor_records)
        for gradient_sum in gradient_sums
    )
    return averaged, sum(before_values) / len(before_values)


@torch.no_grad()
def mean_reconstruction_loss(
    block: torch.nn.Module,
    source_records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    loss_kind: str = "smooth_l1",
) -> float:
    if not source_records:
        raise ValueError("source_records must not be empty")
    losses = []
    for record in source_records:
        source_args = tree_detach_to(record["args"], device)
        source_kwargs = tree_detach_to(record["kwargs"], device)
        source_target = tree_detach_to(record["output"], device).float()
        quantized_source = _as_hidden(block(*source_args, **source_kwargs)).float()
        if quantized_source.shape != source_target.shape:
            raise ValueError("source block output and reconstruction target shapes differ")
        losses.append(float(reconstruction_loss_value(
            quantized_source,
            source_target,
            loss_kind=loss_kind,
        )))
        del source_args, source_kwargs, source_target, quantized_source
    return sum(losses) / len(losses)


def _align_qdq_weight_and_importance(
    orig_layer: torch.nn.Module,
    value: torch.Tensor,
    importance: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    from auto_round.wrapper import reshape_and_pad_tensor

    weight = orig_layer.weight.detach()
    group_size = int(getattr(orig_layer, "group_size", 128))
    weight_reshape = reshape_and_pad_tensor(weight, group_size)
    if (
        weight_reshape.shape != value.shape
        and weight_reshape.ndim == 2
        and value.ndim == 2
        and weight_reshape.shape[0] == value.shape[0]
        and weight_reshape.shape[1] < value.shape[1]
    ):
        weight_reshape = F.pad(weight_reshape, (0, value.shape[1] - weight_reshape.shape[1]))
    transposed = False
    if weight_reshape.shape != value.shape and weight.ndim == 2:
        candidate = reshape_and_pad_tensor(weight.t(), group_size)
        if (
            candidate.shape != value.shape
            and candidate.ndim == 2
            and value.ndim == 2
            and candidate.shape[0] == value.shape[0]
            and candidate.shape[1] < value.shape[1]
        ):
            candidate = F.pad(candidate, (0, value.shape[1] - candidate.shape[1]))
        if candidate.shape == value.shape:
            weight_reshape = candidate
            transposed = True
    if weight_reshape.shape != value.shape:
        raise RuntimeError(
            f"cannot align QDQ weight shape {tuple(weight_reshape.shape)} with rounding {tuple(value.shape)}"
        )
    if importance is None or transposed:
        return weight_reshape, None, transposed
    importance = importance.detach().float()
    padded_width = weight_reshape.numel() // weight.shape[0]
    if padded_width > importance.numel():
        importance = F.pad(importance, (0, padded_width - importance.numel()))
    return weight_reshape, importance.to(weight_reshape.device), transposed


@torch.no_grad()
def project_wrapped_block_qdq(
    block: torch.nn.Module,
    *,
    ratio: float = QDQ_DISPLACEMENT_RATIO,
    sample_count: int = QDQ_SAMPLE_COUNT,
    grid_steps: int = QDQ_GRID_STEPS,
) -> list[dict[str, Any]]:
    diagnostics = []
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        orig_layer = getattr(module, "orig_layer", None)
        if not isinstance(params, dict) or orig_layer is None:
            continue
        if "value" not in params or "max_scale" not in params or not hasattr(orig_layer, "weight"):
            continue
        importance = getattr(orig_layer, "_qdq_input_importance", None)
        if importance is None:
            importance = getattr(orig_layer, "imatrix", None)
        weight, aligned_importance, transposed = _align_qdq_weight_and_importance(
            orig_layer, params["value"], importance
        )
        result = project_symmetric_qdq_displacement_budget(
            weight,
            params["value"],
            params["max_scale"],
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(getattr(orig_layer, "bits", 3)),
            max_displacement_ratio=ratio,
            sample_count=sample_count,
            grid_steps=grid_steps,
            importance=aligned_importance,
        )
        if result.projected and "min_scale" in params:
            params["min_scale"].copy_(1.0 + result.alpha * (params["min_scale"] - 1.0))
        diagnostics.append(
            {
                "module": module_name,
                "transposed_weight_layout": transposed,
                **result.__dict__,
            }
        )
    return diagnostics


def one_step_counterfactual_block(
    source_block: torch.nn.Module,
    *,
    source_records: Sequence[Mapping[str, Any]],
    anchor_records: Sequence[Mapping[str, Any]],
    anchor: torch.nn.Module,
    block_index: int,
    task_input_ids: Sequence[torch.Tensor],
    anchor_nlls: Sequence[float],
    device: torch.device,
    bits: int,
    group_size: int,
    lr: float,
    linearized_gradients: Sequence[torch.Tensor] | None = None,
    packed_tensor_output: dict[str, torch.Tensor] | None = None,
    should_pack_candidate: Callable[[list[dict[str, Any]]], bool] | None = None,
    layer_contexts_per_fold: Sequence[Mapping[int, Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Copy one source block, take one batch-averaged SignSGD step, score folds."""

    candidate_seed = FIXED_REPRODUCIBILITY_SEED + block_index
    torch.manual_seed(candidate_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(candidate_seed)

    from auto_round.alg_ext import wrapper_block_v2

    fold_count = len(source_records)
    if fold_count <= 0 or not (
        fold_count
        == len(anchor_records)
        == len(task_input_ids)
        == len(anchor_nlls)
    ):
        raise ValueError("TCAP candidate requires matching, non-empty source/task folds")
    if linearized_gradients is not None and len(linearized_gradients) != fold_count:
        raise ValueError("linearized gradients must match the fold count")
    if layer_contexts_per_fold is not None and len(layer_contexts_per_fold) != fold_count:
        raise ValueError("complete layer contexts must match the fold count")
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
    with torch.no_grad():
        after = mean_reconstruction_loss(block, source_records, device=device)
    projected_ratios = [float(row["projected_ratio"]) for row in qdq]
    shared_candidate = {
        "reconstruction_loss_before_step": before,
        "reconstruction_loss_after_step": after,
        "first_lr": lr,
        "optimizer": "SignSGD",
        "optimizer_steps": 1,
        "shared_candidate_across_folds": True,
        "averaged_gradient_segments": len(source_records),
        "huber_delta": DEFAULT_HUBER_DELTA,
        "qdq_projection_calls": len(qdq),
        "qdq_projected_calls": sum(int(item["projected"]) for item in qdq),
        "qdq_mean_projected_ratio": (
            sum(projected_ratios) / len(projected_ratios) if projected_ratios else 0.0
        ),
        "linear_count": linear_count,
        "imatrix_linear_count": imatrix_count,
        "rounding_parameter_numel": sum(
            parameter.numel() for _name, group, parameter in entries if group == "rounding"
        ),
        "scale_parameter_numel": sum(
            parameter.numel() for _name, group, parameter in entries if group == "scale"
        ),
        "qdq": qdq,
    }
    rows = []
    with torch.no_grad():
        for fold_index, (anchor_record, task_input, anchor_nll) in enumerate(
            zip(anchor_records, task_input_ids, anchor_nlls)
        ):
            task_input_on_device = task_input.to(device)
            if task_input_on_device.ndim != 2 or task_input_on_device.shape[0] != 1:
                raise ValueError("each task input fold must have shape [1, seqlen]")
            anchor_args = tree_detach_to(anchor_record["args"], device)
            anchor_kwargs = tree_detach_to(anchor_record["kwargs"], device)
            replacement = _as_hidden(block(*anchor_args, **anchor_kwargs)).detach()
            if linearized_gradients is None:
                counterfactual_nll = suffix_counterfactual_nll(
                    anchor,
                    block_index=block_index,
                    replacement_hidden=replacement,
                    input_ids=task_input_on_device,
                    layer_kwargs=anchor_kwargs,
                    layer_contexts=(
                        layer_contexts_per_fold[fold_index]
                        if layer_contexts_per_fold is not None
                        else None
                    ),
                )
                linearized_delta_nll = None
                linearized_suffix = False
            else:
                anchor_output = tree_detach_to(anchor_record["output"], device)
                gradient = linearized_gradients[fold_index].to(device)
                if gradient.shape != replacement.shape or anchor_output.shape != replacement.shape:
                    raise ValueError("linearized gradient, anchor output, and replacement shape differ")
                linearized_delta = (gradient.float() * (replacement.float() - anchor_output.float())).sum()
                linearized_delta_nll = float(linearized_delta.detach())
                counterfactual_nll = float(anchor_nll) + linearized_delta_nll
                linearized_suffix = True
            rows.append(
                {
                    "fold": fold_index,
                    "anchor_nll": float(anchor_nll),
                    "counterfactual_nll": counterfactual_nll,
                    "nll_gain": float(anchor_nll) - counterfactual_nll,
                    "linearized_suffix": linearized_suffix,
                    "linearized_delta_nll": linearized_delta_nll,
                    **shared_candidate,
                }
            )
            del anchor_args, anchor_kwargs, replacement, task_input_on_device
    if packed_tensor_output is not None and (
        should_pack_candidate is None or should_pack_candidate(rows)
    ):
        from research_propagation.tcap_synth_export import pack_wrapped_block_tensors

        packed_tensor_output.update(
            pack_wrapped_block_tensors(
                block,
                block_index,
            )
        )
    del (
        block,
        gradients,
        imatrix,
        qdq,
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument(
        "--blocks",
        default=None,
        help="Optional comma-separated decoder block indices to probe (default: all blocks).",
    )
    parser.add_argument(
        "--allow-nonpositive-topk",
        action="store_true",
        help="Retain the top K scores even if negative; intended for low-fidelity screening only.",
    )
    parser.add_argument(
        "--linearized-suffix",
        action="store_true",
        help=(
            "Use first-order suffix ΔNLL=<dNLL/dh, candidate_h-anchor_h> for screening. "
            "Default is exact suffix replay; candidate materialization forces exact scoring."
        ),
    )
    parser.add_argument("--seqlen", type=int, required=True)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, required=True)
    parser.add_argument("--source-dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--middle-lr", type=float, default=DEFAULT_PEAK_LR)
    parser.add_argument("--last-lr", type=float, default=DEFAULT_LAST_LR)
    parser.add_argument("--lr-horizon", type=int, default=DEFAULT_LR_HORIZON)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--materialize-selected-candidate-root",
        type=Path,
        default=None,
        help=(
            "Optionally export the same one-step W3 candidates used for acquisition, "
            "after recomputation checks, into a full checkpoint copied from the anchor."
        ),
    )
    parser.add_argument(
        "--materialize-blocks",
        default=None,
        help=(
            "Optional comma-separated probed block indices to export under "
            "--materialize-selected-candidate-root. Defaults to selected blocks."
        ),
    )
    parser.add_argument(
        "--reuse-probed-candidate-tensors",
        action="store_true",
        help=(
            "When exporting selected candidates, reuse tensors packed during the exact "
            "selection probe instead of rebuilding the selected block a second time. "
            "This keeps selection train-only/frozen while removing materialization "
            "replay optimizer steps."
        ),
    )
    parser.add_argument(
        "--adaptive-policy",
        type=Path,
        default=None,
        help=(
            "Frozen AC-CPC selector manifest. The probe evaluates its ordered queue "
            "in-process and applies the train-only stopping rule after each block."
        ),
    )
    parser.add_argument(
        "--adaptive-positive-stop",
        action="store_true",
        help=(
            "After the adaptive soft prefix, stop when an observed exact train-fold "
            "mean-minus-one-standard-error gain is strictly positive. This rule "
            "does not read held-out or quality metrics."
        ),
    )
    parser.add_argument("--adaptive-confidence-z", type=float, default=1.96)
    parser.add_argument("--adaptive-delta-resolution", type=float, default=0.0)
    return parser.parse_args()


def _load_wikitext_segments(tokenizer: Any, args: argparse.Namespace) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset(args.task_dataset, args.task_config, split=args.task_split)
    ids = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    required = args.segments * args.seqlen
    if ids.shape[1] < required:
        raise ValueError("not enough task tokens")
    return ids[:, :required].reshape(args.segments, args.seqlen)


def _parse_block_indices(value: str | None, depth: int) -> list[int]:
    if value is None:
        return list(range(depth))
    try:
        blocks = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("--blocks must be comma-separated integers") from exc
    if not blocks or blocks != sorted(set(blocks)):
        raise ValueError("--blocks must be a non-empty, ascending list without duplicates")
    if blocks[0] < 0 or blocks[-1] >= depth:
        raise ValueError("--blocks contains an index outside the decoder depth")
    return blocks


def _resolve_materialized_block_indices(
    value: str | None,
    *,
    probed_blocks: Sequence[int],
    selected_blocks: Sequence[int],
) -> list[int]:
    """Resolve export blocks while preserving selected-only legacy behavior."""

    if value is None:
        # Audit payloads require a canonical ascending block order. Selection
        # ranking remains available in ``selected_blocks``; export order is a
        # serialization detail and must not make a valid multi-block choice
        # fail validation.
        return sorted(int(block) for block in selected_blocks)
    materialized = _parse_block_indices(value, max(probed_blocks) + 1 if probed_blocks else 0)
    probed_set = set(probed_blocks)
    if any(block not in probed_set for block in materialized):
        raise ValueError("--materialize-blocks must be a subset of --blocks")
    return materialized


def _load_adaptive_policy(
    path: Path,
    *,
    depth: int,
    selected_count: int,
) -> tuple[dict[str, Any], list[int], int, int]:
    """Validate a frozen AC-CPC queue before any exact candidate is built."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    queue = payload.get("ordered_acquisition_queue")
    if not isinstance(queue, list) or not queue:
        raise ValueError("adaptive policy must contain a non-empty ordered_acquisition_queue")
    try:
        queue = [int(block) for block in queue]
    except (TypeError, ValueError) as exc:
        raise ValueError("adaptive queue must contain integer block indices") from exc
    if queue != list(dict.fromkeys(queue)) or any(block < 0 or block >= depth for block in queue):
        raise ValueError("adaptive queue must contain unique in-range block indices")
    hard = int(payload.get("hard_max_generate", len(queue)))
    soft = int(payload.get("soft_max_generate", selected_count))
    if hard < selected_count or hard < soft or soft <= 0 or hard > len(queue):
        raise ValueError("adaptive policy budget is inconsistent with selected_count and queue")
    if payload.get("selection_split") != "train" or payload.get("heldout_or_test_read") is not False:
        raise ValueError("adaptive policy must be frozen from train-only inputs")
    if payload.get("quality_metrics_read") is not False:
        raise ValueError("adaptive policy consumed quality metrics")
    intervals = payload.get("intervals")
    if not isinstance(intervals, Mapping):
        raise ValueError("adaptive policy must contain proxy intervals")
    for block in queue[:hard]:
        row = intervals.get(str(block))
        if not isinstance(row, Mapping) or "proxy_ucb" not in row:
            raise ValueError(f"adaptive policy is missing proxy_ucb for block {block}")
        if not math.isfinite(float(row["proxy_ucb"])):
            raise ValueError(f"adaptive proxy_ucb is non-finite for block {block}")
    return payload, queue, soft, hard


def _fold_lcb(rows: Sequence[Mapping[str, Any]], confidence_z: float) -> float:
    gains = [float(row["nll_gain"]) for row in rows]
    if not gains:
        raise ValueError("cannot compute an exact lower bound without fold rows")
    mean = sum(gains) / len(gains)
    if len(gains) == 1:
        standard_error = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in gains) / (len(gains) - 1)
        standard_error = math.sqrt(variance / len(gains))
    return mean - confidence_z * standard_error


def adaptive_positive_train_gate(
    observed_rows: Mapping[int, Sequence[Mapping[str, Any]]],
    remaining_ucb: Mapping[int, float],
    *,
    min_generate: int,
    confidence_z: float = 1.0,
) -> dict[str, Any]:
    """Stop an ACE queue only after a strict positive train-fold LCB.

    This gate is intentionally independent of held-out metrics and of the
    proxy calibration used by the older AC-CPC policy.  It is useful when a
    model's proxy intervals are degenerate: the deterministic reserve queue is
    consumed until an exact train-only candidate is certified positive or the
    hard budget is exhausted.
    """

    if min_generate <= 0 or confidence_z < 0.0 or not math.isfinite(confidence_z):
        raise ValueError("min_generate must be positive and confidence_z non-negative")
    observed_lcb = {
        int(block): _fold_lcb(rows, confidence_z)
        for block, rows in observed_rows.items()
    }
    positive_blocks = sorted(block for block, value in observed_lcb.items() if value > 0.0)
    best = max(observed_lcb.values(), default=None)
    return {
        "stop": bool(len(observed_rows) >= min_generate and positive_blocks),
        "reason": "positive_train_lcb_observed" if positive_blocks else "no_positive_train_lcb_observed",
        "fallback_to_fixed_k": False,
        "threshold": 0.0,
        "max_remaining_ucb": max((float(value) for value in remaining_ucb.values()), default=None),
        "best_observed_lcb": best,
        "positive_blocks": positive_blocks,
        "observed_blocks": sorted(int(block) for block in observed_rows),
        "remaining_blocks": sorted(int(block) for block in remaining_ucb),
        "min_generate": int(min_generate),
        "calibration": {
            "status": "direct_train_lcb_gate",
            "utility_unit": "train_nll_gain",
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.segments, args.seqlen, args.selected_count, args.bits, args.group_size) <= 0:
        raise ValueError("probe sizes must be positive")
    if args.segments > REQUIRED_SEGMENTS or args.seqlen != REQUIRED_SEQLEN:
        raise ValueError("TCAP probe requires 1..4 train-fold inputs, each with seqlen 2048")
    if args.allow_nonpositive_topk and args.segments != 1:
        raise ValueError("non-positive top-K retention is reserved for the 1-fold screening stage")
    linearized_suffix_for_selection = (
        bool(args.linearized_suffix) and args.materialize_selected_candidate_root is None
    )
    torch.manual_seed(FIXED_REPRODUCIBILITY_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXED_REPRODUCIBILITY_SEED)
    torch.use_deterministic_algorithms(True)
    visible = require_exactly_one_visible_gpu()
    started = time.perf_counter()
    device = torch.device("cuda:0")
    first_middle_lr = first_cosine_lr(peak_lr=args.middle_lr, horizon=args.lr_horizon)
    first_last_lr = first_cosine_lr(peak_lr=args.last_lr, horizon=args.lr_horizon)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    source_segments = _load_token_segments(
        tokenizer,
        dataset_name=args.source_dataset,
        split=args.source_split,
        segments=args.segments,
        seqlen=args.seqlen,
    )
    task_segments = _load_wikitext_segments(tokenizer, args)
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
    for segment_index in range(args.segments):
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
    adaptive_policy = None
    adaptive_queue: list[int] | None = None
    adaptive_soft = None
    adaptive_hard = None
    if args.adaptive_policy is not None:
        if args.blocks is not None:
            raise ValueError("--adaptive-policy and --blocks are mutually exclusive")
        adaptive_policy, adaptive_queue, adaptive_soft, adaptive_hard = _load_adaptive_policy(
            args.adaptive_policy,
            depth=depth,
            selected_count=args.selected_count,
        )
        block_indices = adaptive_queue[:adaptive_hard]
        input_hashes["adaptive_policy_sha256"] = hashlib.sha256(
            args.adaptive_policy.resolve().read_bytes()
        ).hexdigest()
    else:
        block_indices = _parse_block_indices(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected count exceeds the number of probed blocks")

    torch.cuda.reset_peak_memory_stats()
    block_rows: dict[int, list[dict[str, Any]]] = {}
    observed_blocks: list[int] = []
    adaptive_decision: dict[str, Any] | None = None
    records_payload = [
        {
            "segment": segment_index,
            "source_input_sha256": sha256_tensor(source_segments[segment_index : segment_index + 1]),
            "task_input_sha256": sha256_tensor(task_segments[segment_index : segment_index + 1]),
            "blocks": [],
        }
        for segment_index in range(args.segments)
    ]
    anchor_nlls = []
    anchor_contexts = []
    for segment_index in range(args.segments):
        task_input = task_segments[segment_index : segment_index + 1].to(device)
        if linearized_suffix_for_selection:
            anchor_nll, anchor_records = capture_layer_contexts_with_gradients(anchor, task_input)
        else:
            anchor_nll, anchor_records = capture_layer_contexts(anchor, task_input)
        anchor_nlls.append(anchor_nll)
        anchor_contexts.append(anchor_records)
        records_payload[segment_index]["anchor_nll"] = anchor_nll
        gc.collect()
        torch.cuda.empty_cache()

    task_inputs = [
        task_segments[segment_index : segment_index + 1]
        for segment_index in range(args.segments)
    ]
    reuse_candidate_tensors = bool(
        args.reuse_probed_candidate_tensors
        and args.materialize_selected_candidate_root is not None
    )
    selection_packed_tensors_by_block: dict[int, dict[str, torch.Tensor]] = {}
    for block_index in block_indices:
        lr = block_one_step_lr(
            block_index,
            depth=depth,
            middle_lr=first_middle_lr,
            last_lr=first_last_lr,
        )
        selection_packed_tensors: dict[str, torch.Tensor] | None = (
            {} if reuse_candidate_tensors else None
        )

        def should_cache_current_candidate(rows: list[dict[str, Any]]) -> bool:
            prefix_rows = dict(block_rows)
            prefix_rows[block_index] = rows
            _prefix_summary, prefix_selected = aggregate_block_gains(
                prefix_rows,
                selected_count=min(args.selected_count, len(prefix_rows)),
                allow_nonpositive=args.allow_nonpositive_topk,
            )
            return int(block_index) in set(prefix_selected)

        rows = one_step_counterfactual_block(
            reference.model.layers[block_index],
            source_records=[
                source_contexts[segment_index][block_index]
                for segment_index in range(args.segments)
            ],
            anchor_records=[
                anchor_contexts[segment_index][block_index]
                for segment_index in range(args.segments)
            ],
            anchor=anchor,
            block_index=block_index,
            task_input_ids=task_inputs,
            anchor_nlls=anchor_nlls,
            device=device,
            bits=args.bits,
            group_size=args.group_size,
            lr=lr,
            linearized_gradients=(
                [
                    anchor_contexts[segment_index][block_index]["cotangent"]
                    for segment_index in range(args.segments)
                ]
                if linearized_suffix_for_selection
                else None
            ),
            packed_tensor_output=selection_packed_tensors,
            should_pack_candidate=(
                should_cache_current_candidate if reuse_candidate_tensors else None
            ),
            layer_contexts_per_fold=(
                anchor_contexts if _has_mixed_layer_types(anchor) else None
            ),
        )
        if selection_packed_tensors:
            selection_packed_tensors_by_block[block_index] = selection_packed_tensors
        block_rows[block_index] = []
        observed_blocks.append(block_index)
        for segment_index, row in enumerate(rows):
            block_rows[block_index].append(row)
            records_payload[segment_index]["blocks"].append({"block": block_index, **row})
        gc.collect()
        torch.cuda.empty_cache()

        if adaptive_policy is not None:
            # The exact fold result is converted to the calibrated train-NLL
            # utility unit only after this block has been fully evaluated.
            observed_utility = {
                block: {"utility_lcb": _fold_lcb(block_rows[block], args.adaptive_confidence_z)}
                for block in observed_blocks
            }
            remaining = {
                block: float(adaptive_policy["intervals"][str(block)]["proxy_ucb"])
                for block in adaptive_queue[ len(observed_blocks) : adaptive_hard ]
            }
            if args.adaptive_positive_stop:
                adaptive_decision = adaptive_positive_train_gate(
                    block_rows,
                    remaining,
                    min_generate=int(adaptive_soft),
                    confidence_z=args.adaptive_confidence_z,
                )
            else:
                from research_propagation.select_anytime_cpc_lazytcap import should_stop_anytime

                adaptive_decision = should_stop_anytime(
                    observed_utility,
                    remaining,
                    delta_resolution=args.adaptive_delta_resolution,
                    calibration=adaptive_policy.get("calibration"),
                )
            adaptive_decision["observed_blocks"] = list(observed_blocks)
            adaptive_decision["remaining_blocks"] = list(remaining)
            adaptive_decision["min_generate"] = int(adaptive_soft)
            if (
                len(observed_blocks) >= int(adaptive_soft)
                and adaptive_decision.get("stop") is True
            ):
                break

    # A calibrated certificate may stop before the hard prefix.  Otherwise the
    # loop deliberately reaches the fixed hard budget and the final decision is
    # recorded as a non-certifying fallback.
    block_indices = list(observed_blocks)
    if adaptive_policy is not None and adaptive_decision is None:
        adaptive_decision = {
            "stop": False,
            "reason": "adaptive_probe_did_not_evaluate_a_block",
            "fallback_to_fixed_k": True,
            "observed_blocks": [],
            "remaining_blocks": list(adaptive_queue[:adaptive_hard]),
        }
    if (
        adaptive_policy is not None
        and len(block_indices) >= int(adaptive_hard)
        and not bool((adaptive_decision or {}).get("stop"))
    ):
        adaptive_decision = dict(adaptive_decision or {})
        adaptive_decision["fallback_to_fixed_k"] = True
        adaptive_decision["reason"] = "hard_budget_exhausted_fallback_to_fixed_k"
        adaptive_decision["stop"] = False

    summary, selected = aggregate_block_gains(
        block_rows,
        # An adaptive queue may stop before its hard budget after a positive
        # train-fold gate.  The final strict-positive top-K cannot exceed the
        # number of blocks actually probed in that prefix.
        selected_count=min(args.selected_count, len(block_rows)),
        allow_nonpositive=args.allow_nonpositive_topk,
    )
    if args.materialize_blocks is not None and args.materialize_selected_candidate_root is None:
        raise ValueError("--materialize-blocks requires --materialize-selected-candidate-root")
    materialized_blocks = (
        _resolve_materialized_block_indices(
            args.materialize_blocks,
            probed_blocks=block_indices,
            selected_blocks=selected,
        )
        if args.materialize_selected_candidate_root is not None
        else []
    )
    materialized_candidate = None
    synthesis_replay_max_abs_gain_delta = None
    if args.materialize_selected_candidate_root is not None and materialized_blocks:
        from research_propagation.tcap_synth_export import materialize_patched_anchor

        packed_tensors: dict[str, torch.Tensor] = {}
        if reuse_candidate_tensors:
            missing_cached = [
                block for block in materialized_blocks if block not in selection_packed_tensors_by_block
            ]
            if missing_cached:
                raise RuntimeError(
                    "missing packed selection candidate tensors for materialized blocks: "
                    f"{missing_cached}"
                )
            for block_index in materialized_blocks:
                for key, tensor in selection_packed_tensors_by_block[block_index].items():
                    if key in packed_tensors:
                        raise RuntimeError(f"duplicate packed tensor key while reusing block {block_index}: {key}")
                    packed_tensors[key] = tensor
            synthesis_replay_max_abs_gain_delta = 0.0
        else:
            max_abs_delta = 0.0
            for block_index in materialized_blocks:
                replay_rows = one_step_counterfactual_block(
                    reference.model.layers[block_index],
                    source_records=[
                        source_contexts[segment_index][block_index]
                        for segment_index in range(args.segments)
                    ],
                    anchor_records=[
                        anchor_contexts[segment_index][block_index]
                        for segment_index in range(args.segments)
                    ],
                    anchor=anchor,
                    block_index=block_index,
                    task_input_ids=task_inputs,
                    anchor_nlls=anchor_nlls,
                    device=device,
                    bits=args.bits,
                    group_size=args.group_size,
                    lr=block_one_step_lr(
                        block_index,
                        depth=depth,
                        middle_lr=first_middle_lr,
                        last_lr=first_last_lr,
                    ),
                    packed_tensor_output=packed_tensors,
                )
                original_rows = block_rows[block_index]
                if len(replay_rows) != len(original_rows):
                    raise RuntimeError("materialized candidate replay changed the number of folds")
                for original, replay in zip(original_rows, replay_rows):
                    delta = abs(float(original["nll_gain"]) - float(replay["nll_gain"]))
                    max_abs_delta = max(max_abs_delta, delta)
                    if delta > 1e-5:
                        raise RuntimeError(
                            f"materialized candidate replay mismatch for block {block_index}: {delta}"
                        )
            synthesis_replay_max_abs_gain_delta = max_abs_delta
        materialized_candidate = materialize_patched_anchor(
            args.anchor,
            args.materialize_selected_candidate_root,
            packed_tensors,
        )
        del packed_tensors
    elapsed = time.perf_counter() - started
    source_files = [Path(__file__)]
    replay_steps = (
        0
        if (materialized_candidate is not None and reuse_candidate_tensors)
        else (len(materialized_blocks) if materialized_candidate is not None else 0)
    )
    result: dict[str, Any] = {
        "method": METHOD,
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "candidate_input": None,
        "materialized_candidate_model": materialized_candidate,
        "synthesis_replay_max_abs_gain_delta": synthesis_replay_max_abs_gain_delta,
        "validation_or_test_input": None,
        # Keep leakage status explicit at the probe root as well as inside the
        # nested audit.  Downstream runners must not infer a clean selection
        # path merely because a legacy probe omitted these fields.
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "dataset": (
            f"{args.source_dataset}:{args.source_split} reconstruction + "
            f"{args.task_dataset}/{args.task_config}:{args.task_split} task"
        ),
        "configuration": {
            "bits": args.bits,
            "group_size": args.group_size,
            "segments": args.segments,
            "seqlen": args.seqlen,
            "probed_blocks": block_indices,
            "selected_count": args.selected_count,
            "optimizer": "SignSGD",
            "fixed_reproducibility_seed": FIXED_REPRODUCIBILITY_SEED,
            "deterministic_algorithms": True,
            "ephemeral_optimizer_steps_per_block": 1,
            "source_gradient_batch_size": args.segments,
            "fold_task_scores_per_block": args.segments,
            "huber_delta": DEFAULT_HUBER_DELTA,
            "middle_lr": args.middle_lr,
            "last_lr": args.last_lr,
            "lr_horizon": args.lr_horizon,
            "first_middle_lr": first_middle_lr,
            "first_last_lr": first_last_lr,
            "qdq_displacement_ratio": QDQ_DISPLACEMENT_RATIO,
            "qdq_samples_per_layer": QDQ_SAMPLE_COUNT,
            "qdq_grid_steps": QDQ_GRID_STEPS,
            "qdq_sampler_version": QDQ_SAMPLER_VERSION,
            "selection_rule": (
                "rank all screened blocks by mean(train NLL gain) minus one fold standard error; "
                "retain top-K regardless of sign for low-fidelity shortlisting"
                if args.allow_nonpositive_topk
                else "rank by mean(train NLL gain) minus one fold standard error as a dispersion penalty; "
                "select up to top-K strict-positive scores; no fallback"
            ),
            "selected_candidate_materialization": (
                (
                    "same projected one-step QDQ candidate tensors packed during selection; "
                    "no selected-block rebuild and no 50-step parent retraining"
                )
                if reuse_candidate_tensors and materialized_candidate is not None
                else "same projected one-step QDQ candidate used for scoring; no 50-step parent retraining"
                if materialized_candidate is not None
                else None
            ),
            "reuse_probed_candidate_tensors": reuse_candidate_tensors,
            "materialized_block_rule": (
                "explicit --materialize-blocks subset of probed blocks"
                if args.materialize_blocks is not None
                else "selected blocks"
            ),
            "linearized_suffix_requested": bool(args.linearized_suffix),
            "linearized_suffix_used_for_selection": linearized_suffix_for_selection,
            "linearized_suffix_rule": (
                "first-order suffix inner product for screening only"
                if linearized_suffix_for_selection
                else "exact suffix replay"
            ),
            "adaptive_acquisition": (
                {
                    "enabled": True,
                    "policy": str(args.adaptive_policy.resolve()),
                    "soft_max_generate": int(adaptive_soft),
                    "hard_max_generate": int(adaptive_hard),
                    "confidence_z": float(args.adaptive_confidence_z),
                    "delta_resolution": float(args.adaptive_delta_resolution),
                    "ordered_queue": list(adaptive_queue),
                    "observed_blocks": list(block_indices),
                    "decision": adaptive_decision,
                }
                if adaptive_policy is not None
                else {"enabled": False}
            ),
        },
        "selected_blocks": selected,
        "physical_gpu": visible,
        "cost": {
            "elapsed_seconds": elapsed,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        },
        "frozen_at_unix": time.time(),
        "input_hashes": input_hashes,
        "audit": {
            "optimizer_updates_executed": len(block_indices) + replay_steps,
            "ephemeral_optimizer_steps": len(block_indices) + replay_steps,
            "selection_probe_optimizer_steps": len(block_indices),
            "selected_candidate_replay_optimizer_steps": replay_steps,
            "materialized_candidate_replay_optimizer_steps": replay_steps,
            "selection_candidate_tensors_reused_for_materialization": (
                materialized_candidate is not None and reuse_candidate_tensors
            ),
            "selection_candidate_packed_blocks": sorted(selection_packed_tensors_by_block)
            if reuse_candidate_tensors
            else [],
            "deployable_candidate_training_steps": 0,
            "model_checkpoint_written": materialized_candidate is not None,
            "selected_candidate_materialized": materialized_candidate is not None,
            "materialized_blocks": materialized_blocks if materialized_candidate is not None else [],
            "materialized_blocks_are_selected_blocks": set(materialized_blocks) == set(selected),
            "requested_materialize_blocks": (
                materialized_blocks if args.materialize_blocks is not None else None
            ),
            "anchor_suffix_replays": (
                args.segments * replay_steps
                + (
                    args.segments * depth
                    if linearized_suffix_for_selection
                    else args.segments * len(block_indices)
                )
            ),
            "selection_probe_suffix_replays": (
                0 if linearized_suffix_for_selection else args.segments * len(block_indices)
            ),
            "linearized_selection_inner_products": (
                args.segments * len(block_indices) if linearized_suffix_for_selection else 0
            ),
            "linearized_cotangent_suffix_replays": (
                args.segments * depth if linearized_suffix_for_selection else 0
            ),
            "selected_candidate_replay_suffix_forwards": args.segments * replay_steps,
            "exact_anchor_forward_passes": args.segments,
            "floating_source_context_forward_passes": args.segments,
            "w3_wrapped_source_blocks": len(block_indices),
            "parent_candidates_materialized": (
                len(materialized_blocks) if materialized_candidate is not None else 0
            ),
            "adaptive_candidate_generation_count": len(block_indices)
            if adaptive_policy is not None
            else None,
            "adaptive_early_stop": (
                bool(adaptive_decision and adaptive_decision.get("stop"))
                if adaptive_policy is not None
                else False
            ),
            "adaptive_fallback_to_fixed_k": (
                bool(adaptive_decision and adaptive_decision.get("fallback_to_fixed_k"))
                if adaptive_policy is not None
                else False
            ),
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
            "selection_frozen_before_heldout": True,
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files
        },
        "summary": summary,
        "records": records_payload,
        "interpretation": (
            "Exploratory Gate-0 train-fold counterfactual only. It tests whether a "
            "single batch-averaged, optimizer-faithful quantized block step improves "
            f"the frozen anchor suffix NLL; this fidelity stage uses {args.segments}/4 calibration segments "
            "and 1/50 steps, so it is not parent-endpoint, validation/test, or paper evidence."
        ),
    }
    validate_probe_audit(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "elapsed_seconds": result["cost"]["elapsed_seconds"],
                "peak_cuda_allocated_bytes": result["cost"]["peak_cuda_allocated_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
