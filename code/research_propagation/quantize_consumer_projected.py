#!/usr/bin/env python3
"""Consumer-constrained LOQ with gradient-cone projection on the terminal block."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import types
import time

# cuBLAS requires this setting before the first CUDA context is created when
# deterministic algorithms are requested.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0605" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0609" / "scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from auto_round import AutoRound  # noqa: E402
from auto_round.compressors.base import BaseCompressor  # noqa: E402
from research_propagation.consumer_projection import (  # noqa: E402
    QDQ_SAMPLER_VERSION,
    enforce_quantizer_trust_region,
    is_terminal_block,
    project_consumer_gradient,
    project_parameter_gradients,
    project_symmetric_code_flip_budget,
    project_symmetric_dual_certificate_budget,
    project_symmetric_qdq_displacement_budget,
    project_symmetric_risk_credit_budget,
    resolve_layer_trust_bounds,
    value_preserving_surrogate,
    value_preserving_parameter_surrogate,
)
from auto_round.wrapper import reshape_and_pad_tensor  # noqa: E402
from hidden_losses import compute_hidden_loss  # noqa: E402
from loss_functions import band_rkl_kl_joint, compute_distribution_pair  # noqa: E402
from lr_scheduler_utils import configure_lr_scheduler  # noqa: E402
from research_propagation.decision_margin import teacher_margin_hinge  # noqa: E402
from research_propagation.method_provenance import (  # noqa: E402
    resolve_effective_method_components,
)


def _decoder_topology(config) -> tuple[str, int]:
    """Return the decoder block prefix/count for text and Qwen3.5 models."""
    model_type = getattr(config, "model_type", "")
    if model_type in {"qwen3_5", "qwen3_5_text"}:
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        count = getattr(text_config, "num_hidden_layers", None)
        if count is None:
            raise ValueError("Qwen3.5 config does not expose text num_hidden_layers")
        return "model.language_model.layers", int(count)
    count = getattr(config, "num_hidden_layers", None)
    if count is None:
        raise ValueError(f"model config {model_type!r} does not expose num_hidden_layers")
    return "model.layers", int(count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--candidate-blocks", type=str, default=None,
        help="Comma-separated blocks to optimize only. Intermediate output is NOT deployable; compose selected blocks into a W3 anchor.",
    )
    parser.add_argument(
        "--mode",
        choices=("mse", "loq", "projected_output", "projected"),
        default="projected",
    )
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument(
        "--low-gpu-mem-usage",
        action="store_true",
        help=(
            "Move inactive blocks and cached calibration tensors to CPU. "
            "This preserves the quantization objective while allowing large "
            "models to run on one visible GPU."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--last-block", default=None)
    parser.add_argument("--middle-lr", type=float, default=None)
    parser.add_argument("--last-lr-alpha", type=float, default=0.5)
    parser.add_argument("--last-lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=("signsgd", "adamw"), default="signsgd")
    parser.add_argument("--enable-alg-ext", action="store_true")
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lambda-fwd-kl", type=float, default=0.1)
    parser.add_argument(
        "--middle-consumer-projection",
        action="store_true",
        help=(
            "Use a frozen norm+LM-head logit lens as a projected consumer "
            "gradient on every non-terminal block."
        ),
    )
    parser.add_argument(
        "--lambda-margin",
        type=float,
        default=0.0,
        help="Weight of the FP top-1 decision-margin preservation loss.",
    )
    parser.add_argument(
        "--margin-cap",
        type=float,
        default=4.0,
        help="Maximum teacher log-probability gap required from the quantized policy.",
    )
    parser.add_argument("--num-positions", type=int, default=32)
    parser.add_argument("--anchor-strength", type=float, default=0.05)
    parser.add_argument("--max-consumer-ratio", type=float, default=5.0)
    parser.add_argument(
        "--rounding-radius",
        type=float,
        default=None,
        help="Optional L-infinity radius (<=0.5) for discrete rounding updates.",
    )
    parser.add_argument(
        "--min-scale-floor",
        type=float,
        default=None,
        help="Optional minimum clipping/scale coefficient.",
    )
    parser.add_argument("--max-scale-ceiling", type=float, default=1.0)
    parser.add_argument("--late-rounding-radius", type=float, default=None)
    parser.add_argument("--late-min-scale-floor", type=float, default=None)
    parser.add_argument("--trust-depth-power", type=float, default=2.0)
    parser.add_argument(
        "--code-flip-budget",
        type=float,
        default=None,
        help="Maximum sampled fraction of codes changed from the symmetric RTN anchor.",
    )
    parser.add_argument("--code-flip-samples-per-layer", type=int, default=4096)
    parser.add_argument("--code-flip-grid-steps", type=int, default=16)
    parser.add_argument(
        "--qdq-displacement-budget",
        type=float,
        default=None,
        help="Maximum QDQ movement divided by the RTN anchor quantization error.",
    )
    parser.add_argument("--qdq-samples-per-layer", type=int, default=4096)
    parser.add_argument("--qdq-grid-steps", type=int, default=16)
    parser.add_argument(
        "--qdq-metric",
        choices=("weight", "response_diag"),
        default="weight",
        help="Trust geometry: ordinary QDQ weights or activation-diagonal response.",
    )
    parser.add_argument(
        "--risk-credit-budget",
        type=float,
        default=None,
        help=(
            "Maximum sampled reconstruction debit minus credited improvement, "
            "normalized by RTN anchor error."
        ),
    )
    parser.add_argument(
        "--risk-credit-rate",
        type=float,
        default=1.0,
        help="Fraction of reconstruction improvement that can fund degrading moves.",
    )
    parser.add_argument("--risk-credit-samples-per-layer", type=int, default=4096)
    parser.add_argument("--risk-credit-grid-steps", type=int, default=16)
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument(
        "--export-format",
        choices=("auto_round", "auto_gptq"),
        default="auto_round",
        help="Packed checkpoint format; auto_gptq is the standard W3 evaluation path.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable nondeterministic CUDA attention kernels for reproducible tuning.",
    )
    parser.add_argument("--experiment-name", default=None)
    return parser.parse_args()


def configure_determinism(enabled: bool) -> None:
    """Select deterministic CUDA kernels before model construction."""
    if not enabled:
        return
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def _distribution_loss(
    compressor,
    output_q: torch.Tensor,
    current_output: torch.Tensor,
    indices: torch.Tensor,
    device: str | torch.device,
    *,
    topk: int,
    temperature: float,
    lambda_fwd_kl: float,
    lambda_margin: float,
    margin_cap: float,
) -> torch.Tensor:
    compressor._ensure_output_distribution_tensors(device)
    reference = compressor._select_output_distribution_hidden_states(
        current_output, indices, device
    )
    quantized = compressor._select_output_distribution_hidden_states(
        output_q, indices, device
    )
    count = min(reference.shape[0], quantized.shape[0])
    ref_probs, quant_probs = compute_distribution_pair(
        reference[:count],
        quantized[:count],
        compressor._output_distribution_lm_head_weight,
        compressor._output_distribution_lm_head_bias,
        compressor._apply_output_distribution_norm,
        temperature,
    )
    loss = band_rkl_kl_joint(
        ref_probs,
        quant_probs,
        topk,
        lambda_fwd_kl=lambda_fwd_kl,
        lambda_full_kl=0.0,
    )
    if lambda_margin > 0.0:
        loss = loss + lambda_margin * teacher_margin_hinge(
            ref_probs,
            quant_probs,
            margin_cap=margin_cap,
        )
    return loss


def _topology_fingerprint(entries: list[tuple[str, torch.Tensor]]) -> str:
    payload = [
        (name, tuple(parameter.shape), str(parameter.dtype))
        for name, parameter in entries
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@torch.no_grad()
def _capture_response_diagonal(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
    """Accumulate the FP calibration-pass diagonal input covariance."""

    if not inputs:
        return
    activation = inputs[0]
    if isinstance(activation, (tuple, list)):
        activation = activation[0]
    if not isinstance(activation, torch.Tensor) or activation.numel() == 0:
        return
    flattened = activation.detach().reshape(-1, activation.shape[-1]).float()
    squared = flattened.square().sum(dim=0)
    if hasattr(module, "_qdq_input_importance"):
        module._qdq_input_importance.add_(squared)
    else:
        module._qdq_input_importance = squared


@torch.no_grad()
def _project_block_code_flip_budget(
    block: torch.nn.Module,
    args: argparse.Namespace,
    stats: dict[str, object],
) -> None:
    """Apply sampled discrete-code projection to every supported wrapped layer."""

    block_name = getattr(block, "tmp_name", None)
    block_stats = stats["code_flip_by_block"].setdefault(
        block_name,
        {
            "calls": 0,
            "projected_calls": 0,
            "sampled_codes": 0,
            "candidate_flips": 0.0,
            "projected_flips": 0.0,
            "alpha_sum": 0.0,
        },
    )
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        orig_layer = getattr(module, "orig_layer", None)
        if not isinstance(params, dict) or orig_layer is None:
            continue
        if "value" not in params or "max_scale" not in params:
            continue
        data_type = str(getattr(module, "data_type", ""))
        if not data_type.startswith("int") or not bool(getattr(orig_layer, "sym", False)):
            stats["code_flip_unsupported_modules"].append(
                f"{block_name}.{module_name}:{data_type}"
            )
            continue

        weight = getattr(orig_layer, "get_weight", lambda: orig_layer.weight)()
        value = params["value"]
        weight_reshape = reshape_and_pad_tensor(weight.detach(), orig_layer.group_size)
        if weight_reshape.shape != value.shape and weight.ndim == 2:
            weight_reshape = reshape_and_pad_tensor(weight.detach().t(), orig_layer.group_size)
        if weight_reshape.shape != value.shape:
            raise RuntimeError(
                f"cannot align quantizer codes for {block_name}.{module_name}: "
                f"weight {tuple(weight_reshape.shape)} vs rounding {tuple(value.shape)}"
            )

        result = project_symmetric_code_flip_budget(
            weight_reshape,
            value,
            params["max_scale"],
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(orig_layer.bits),
            max_flip_rate=args.code_flip_budget,
            sample_count=args.code_flip_samples_per_layer,
            grid_steps=args.code_flip_grid_steps,
        )
        if result.projected and "min_scale" in params:
            minimum_scale = params["min_scale"]
            minimum_scale.copy_(1.0 + result.alpha * (minimum_scale - 1.0))

        sampled = result.sampled_codes
        stats["code_flip_calls"] += 1
        stats["code_flip_projected_calls"] += int(result.projected)
        stats["code_flip_sampled_codes"] += sampled
        stats["code_flip_candidate_flips"] += result.candidate_flip_rate * sampled
        stats["code_flip_projected_flips"] += result.projected_flip_rate * sampled
        stats["code_flip_alpha_sum"] += result.alpha
        block_stats["calls"] += 1
        block_stats["projected_calls"] += int(result.projected)
        block_stats["sampled_codes"] += sampled
        block_stats["candidate_flips"] += result.candidate_flip_rate * sampled
        block_stats["projected_flips"] += result.projected_flip_rate * sampled
        block_stats["alpha_sum"] += result.alpha


@torch.no_grad()
def _project_block_qdq_displacement_budget(
    block: torch.nn.Module,
    args: argparse.Namespace,
    stats: dict[str, object],
) -> None:
    """Project every supported wrapped layer in deployable QDQ geometry."""

    block_name = getattr(block, "tmp_name", None)
    block_stats = stats["qdq_by_block"].setdefault(
        block_name,
        {
            "calls": 0,
            "projected_calls": 0,
            "sampled_weights": 0,
            "candidate_ratio_sum": 0.0,
            "projected_ratio_sum": 0.0,
            "alpha_sum": 0.0,
        },
    )
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        orig_layer = getattr(module, "orig_layer", None)
        if not isinstance(params, dict) or orig_layer is None:
            continue
        if "value" not in params or "max_scale" not in params:
            continue
        data_type = str(getattr(module, "data_type", ""))
        if not data_type.startswith("int") or not bool(getattr(orig_layer, "sym", False)):
            stats["qdq_unsupported_modules"].append(
                f"{block_name}.{module_name}:{data_type}"
            )
            continue

        weight = getattr(orig_layer, "get_weight", lambda: orig_layer.weight)()
        value = params["value"]
        weight_reshape = reshape_and_pad_tensor(weight.detach(), orig_layer.group_size)
        transposed = False
        if weight_reshape.shape != value.shape and weight.ndim == 2:
            weight_reshape = reshape_and_pad_tensor(weight.detach().t(), orig_layer.group_size)
            transposed = True
        if weight_reshape.shape != value.shape:
            raise RuntimeError(
                f"cannot align QDQ weights for {block_name}.{module_name}: "
                f"weight {tuple(weight_reshape.shape)} vs rounding {tuple(value.shape)}"
            )

        importance = None
        if args.qdq_metric == "response_diag":
            if transposed:
                raise RuntimeError(
                    f"response-diagonal QDQ metric does not support transposed layout: "
                    f"{block_name}.{module_name}"
                )
            imatrix = getattr(orig_layer, "_qdq_input_importance", None)
            if imatrix is None or imatrix.numel() != weight.shape[1]:
                raise RuntimeError(
                    f"missing input-channel imatrix for {block_name}.{module_name}: "
                    f"expected {weight.shape[1]} entries"
                )
            importance = imatrix.detach().float()
            padded_width = weight_reshape.numel() // weight.shape[0]
            if padded_width > importance.numel():
                importance = torch.nn.functional.pad(
                    importance, (0, padded_width - importance.numel())
                )
            importance = importance.to(weight_reshape.device)

        result = project_symmetric_qdq_displacement_budget(
            weight_reshape,
            value,
            params["max_scale"],
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(orig_layer.bits),
            max_displacement_ratio=args.qdq_displacement_budget,
            sample_count=args.qdq_samples_per_layer,
            grid_steps=args.qdq_grid_steps,
            importance=importance,
        )
        if result.projected and "min_scale" in params:
            minimum_scale = params["min_scale"]
            minimum_scale.copy_(1.0 + result.alpha * (minimum_scale - 1.0))

        stats["qdq_calls"] += 1
        stats["qdq_projected_calls"] += int(result.projected)
        stats["qdq_sampled_weights"] += result.sampled_weights
        stats["qdq_candidate_ratio_sum"] += result.candidate_ratio
        stats["qdq_projected_ratio_sum"] += result.projected_ratio
        stats["qdq_alpha_sum"] += result.alpha
        block_stats["calls"] += 1
        block_stats["projected_calls"] += int(result.projected)
        block_stats["sampled_weights"] += result.sampled_weights
        block_stats["candidate_ratio_sum"] += result.candidate_ratio
        block_stats["projected_ratio_sum"] += result.projected_ratio
        block_stats["alpha_sum"] += result.alpha


@torch.no_grad()
def _project_block_risk_credit_budget(
    block: torch.nn.Module,
    args: argparse.Namespace,
    stats: dict[str, object],
) -> None:
    """Project deployable updates using reconstruction risk and improvement credit."""

    block_name = getattr(block, "tmp_name", None)
    block_stats = stats["risk_credit_by_block"].setdefault(
        block_name,
        {
            "calls": 0,
            "projected_calls": 0,
            "sampled_weights": 0,
            "candidate_excess_sum": 0.0,
            "projected_excess_sum": 0.0,
            "candidate_debit_sum": 0.0,
            "candidate_credit_sum": 0.0,
            "alpha_sum": 0.0,
        },
    )
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        orig_layer = getattr(module, "orig_layer", None)
        if not isinstance(params, dict) or orig_layer is None:
            continue
        if "value" not in params or "max_scale" not in params:
            continue
        data_type = str(getattr(module, "data_type", ""))
        if not data_type.startswith("int") or not bool(getattr(orig_layer, "sym", False)):
            stats["risk_credit_unsupported_modules"].append(
                f"{block_name}.{module_name}:{data_type}"
            )
            continue

        weight = getattr(orig_layer, "get_weight", lambda: orig_layer.weight)()
        value = params["value"]
        weight_reshape = reshape_and_pad_tensor(weight.detach(), orig_layer.group_size)
        if weight_reshape.shape != value.shape and weight.ndim == 2:
            weight_reshape = reshape_and_pad_tensor(weight.detach().t(), orig_layer.group_size)
        if weight_reshape.shape != value.shape:
            raise RuntimeError(
                f"cannot align risk-credit weights for {block_name}.{module_name}: "
                f"weight {tuple(weight_reshape.shape)} vs rounding {tuple(value.shape)}"
            )

        result = project_symmetric_risk_credit_budget(
            weight_reshape,
            value,
            params["max_scale"],
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(orig_layer.bits),
            max_excess_ratio=args.risk_credit_budget,
            credit_rate=args.risk_credit_rate,
            sample_count=args.risk_credit_samples_per_layer,
            grid_steps=args.risk_credit_grid_steps,
        )
        if result.projected and "min_scale" in params:
            minimum_scale = params["min_scale"]
            minimum_scale.copy_(1.0 + result.alpha * (minimum_scale - 1.0))

        stats["risk_credit_calls"] += 1
        stats["risk_credit_projected_calls"] += int(result.projected)
        stats["risk_credit_sampled_weights"] += result.sampled_weights
        stats["risk_credit_candidate_excess_sum"] += result.candidate_excess_ratio
        stats["risk_credit_projected_excess_sum"] += result.projected_excess_ratio
        stats["risk_credit_candidate_debit_sum"] += result.candidate_debit_ratio
        stats["risk_credit_candidate_credit_sum"] += result.candidate_credit_ratio
        stats["risk_credit_alpha_sum"] += result.alpha
        block_stats["calls"] += 1
        block_stats["projected_calls"] += int(result.projected)
        block_stats["sampled_weights"] += result.sampled_weights
        block_stats["candidate_excess_sum"] += result.candidate_excess_ratio
        block_stats["projected_excess_sum"] += result.projected_excess_ratio
        block_stats["candidate_debit_sum"] += result.candidate_debit_ratio
        block_stats["candidate_credit_sum"] += result.candidate_credit_ratio
        block_stats["alpha_sum"] += result.alpha


@torch.no_grad()
def _project_block_dual_certificate_budget(
    block: torch.nn.Module,
    args: argparse.Namespace,
    stats: dict[str, object],
) -> None:
    """Project each wrapped layer onto the intersection of both certificates."""

    block_name = getattr(block, "tmp_name", None)
    block_stats = stats["dual_certificate_by_block"].setdefault(
        block_name,
        {
            "calls": 0,
            "projected_calls": 0,
            "sampled_weights": 0,
            "candidate_displacement_sum": 0.0,
            "projected_displacement_sum": 0.0,
            "candidate_excess_sum": 0.0,
            "projected_excess_sum": 0.0,
            "alpha_sum": 0.0,
        },
    )
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        orig_layer = getattr(module, "orig_layer", None)
        if not isinstance(params, dict) or orig_layer is None:
            continue
        if "value" not in params or "max_scale" not in params:
            continue
        data_type = str(getattr(module, "data_type", ""))
        if not data_type.startswith("int") or not bool(getattr(orig_layer, "sym", False)):
            stats["dual_certificate_unsupported_modules"].append(
                f"{block_name}.{module_name}:{data_type}"
            )
            continue

        weight = getattr(orig_layer, "get_weight", lambda: orig_layer.weight)()
        value = params["value"]
        weight_reshape = reshape_and_pad_tensor(weight.detach(), orig_layer.group_size)
        if weight_reshape.shape != value.shape and weight.ndim == 2:
            weight_reshape = reshape_and_pad_tensor(weight.detach().t(), orig_layer.group_size)
        if weight_reshape.shape != value.shape:
            raise RuntimeError(
                f"cannot align dual-certificate weights for {block_name}.{module_name}: "
                f"weight {tuple(weight_reshape.shape)} vs rounding {tuple(value.shape)}"
            )

        result = project_symmetric_dual_certificate_budget(
            weight_reshape,
            value,
            params["max_scale"],
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(orig_layer.bits),
            max_displacement_ratio=args.qdq_displacement_budget,
            max_excess_ratio=args.risk_credit_budget,
            credit_rate=args.risk_credit_rate,
            sample_count=max(
                args.qdq_samples_per_layer, args.risk_credit_samples_per_layer
            ),
            grid_steps=max(args.qdq_grid_steps, args.risk_credit_grid_steps),
        )
        if result.projected and "min_scale" in params:
            minimum_scale = params["min_scale"]
            minimum_scale.copy_(1.0 + result.alpha * (minimum_scale - 1.0))

        stats["dual_certificate_calls"] += 1
        stats["dual_certificate_projected_calls"] += int(result.projected)
        stats["dual_certificate_sampled_weights"] += result.sampled_weights
        stats["dual_certificate_candidate_displacement_sum"] += (
            result.candidate_displacement_ratio
        )
        stats["dual_certificate_projected_displacement_sum"] += (
            result.projected_displacement_ratio
        )
        stats["dual_certificate_candidate_excess_sum"] += result.candidate_excess_ratio
        stats["dual_certificate_projected_excess_sum"] += result.projected_excess_ratio
        stats["dual_certificate_alpha_sum"] += result.alpha
        block_stats["calls"] += 1
        block_stats["projected_calls"] += int(result.projected)
        block_stats["sampled_weights"] += result.sampled_weights
        block_stats["candidate_displacement_sum"] += result.candidate_displacement_ratio
        block_stats["projected_displacement_sum"] += result.projected_displacement_ratio
        block_stats["candidate_excess_sum"] += result.candidate_excess_ratio
        block_stats["projected_excess_sum"] += result.projected_excess_ratio
        block_stats["alpha_sum"] += result.alpha


def install_patch(compressor, args: argparse.Namespace, stats: dict[str, object]) -> None:
    original_quantize_block = BaseCompressor._quantize_block
    original_get_loss = BaseCompressor._get_loss
    original_step = BaseCompressor._step
    base_parameters = list(compressor.model.named_parameters())
    stats["base_parameter_count"] = len(base_parameters)
    stats["base_parameter_fingerprint"] = _topology_fingerprint(base_parameters)
    runtime_role = {
        "is_last": False,
        "block_name": None,
        "block": None,
        "block_base_parameters": (),
        "trust_bounds": None,
    }

    def patched_quantize_block(
        self, block, input_ids, input_others, q_input=None, device="cpu", auto_offload=True
    ):
        block_name = getattr(block, "tmp_name", None)
        if args.candidate_blocks is not None:
            allowed = {f"{args.decoder_block_prefix}.{i}" for i in args.candidate_blocks}
            if block_name not in allowed:
                raise RuntimeError(f"attempted optimization outside sparse scope: {block_name}")
        block_started = time.perf_counter()
        is_last = is_terminal_block(block_name, args.last_block)
        saved_lr = self.lr
        previous_role = runtime_role["is_last"]
        previous_block_name = runtime_role["block_name"]
        previous_block = runtime_role["block"]
        previous_base_parameters = runtime_role["block_base_parameters"]
        previous_trust_bounds = runtime_role["trust_bounds"]
        runtime_role["is_last"] = is_last
        runtime_role["block_name"] = block_name
        runtime_role["block"] = block
        # Keep strong references while the block is wrapped. This prevents
        # Python object-id reuse from looking like optimizer/base overlap after
        # earlier blocks are materialized into quantized weights.
        runtime_role["block_base_parameters"] = tuple(block.parameters())
        runtime_role["trust_bounds"] = resolve_layer_trust_bounds(
            block_name,
            args.last_block,
            rounding_radius=args.rounding_radius,
            late_rounding_radius=args.late_rounding_radius,
            min_scale=args.min_scale_floor,
            late_min_scale=args.late_min_scale_floor,
            max_scale=args.max_scale_ceiling,
            depth_power=args.trust_depth_power,
        )
        bounds = runtime_role["trust_bounds"]
        stats["trust_bounds_by_block"][block_name] = {
            "rounding_radius": bounds.rounding_radius,
            "min_scale": bounds.min_scale,
            "max_scale": bounds.max_scale,
        }
        self.lr = args.last_lr if is_last else args.middle_lr
        stats["last_blocks_entered"] += int(is_last)
        if not stats["base_freeze_checked"]:
            violations = sum(
                int(parameter.requires_grad)
                for parameter in self.model.parameters()
            )
            stats["base_trainable_violations"] = violations
            stats["base_freeze_checked"] = True
        response_hook_handles = []
        response_hook_modules = []
        if args.qdq_displacement_budget is not None and args.qdq_metric == "response_diag":
            for candidate in block.modules():
                candidate_weight = getattr(candidate, "weight", None)
                if (
                    isinstance(candidate_weight, torch.Tensor)
                    and candidate_weight.ndim == 2
                    and not any(candidate.children())
                ):
                    response_hook_modules.append(candidate)
                    response_hook_handles.append(
                        candidate.register_forward_pre_hook(_capture_response_diagonal)
                    )
        try:
            return original_quantize_block(
                self, block, input_ids, input_others, q_input, device, auto_offload
            )
        finally:
            stats.setdefault("optimization_blocks", []).append({
                "block": block_name, "iterations": int(self.iters),
                "elapsed_seconds": time.perf_counter() - block_started,
            })
            for handle in response_hook_handles:
                handle.remove()
            for candidate in response_hook_modules:
                if hasattr(candidate, "_qdq_input_importance"):
                    delattr(candidate, "_qdq_input_importance")
            self.lr = saved_lr
            runtime_role["is_last"] = previous_role
            runtime_role["block_name"] = previous_block_name
            runtime_role["block"] = previous_block
            runtime_role["block_base_parameters"] = previous_base_parameters
            runtime_role["trust_bounds"] = previous_trust_bounds

    def patched_get_loss(self, output_q, current_output, indices, _mse_loss, device="cpu"):
        if args.mode == "mse":
            return original_get_loss(
                self, output_q, current_output, indices, _mse_loss, device
            )

        def parameter_projected_surrogate(
            consumer: torch.Tensor,
            reconstruction: torch.Tensor,
        ) -> torch.Tensor:
            block = runtime_role["block"]
            parameters: list[torch.Tensor] = []
            seen: set[int] = set()
            for module in block.modules():
                for parameter in getattr(module, "params", {}).values():
                    if parameter.requires_grad and id(parameter) not in seen:
                        parameters.append(parameter)
                        seen.add(id(parameter))
            if not parameters:
                raise RuntimeError("no deployable quantizer parameters found for projection")
            parameter_tuple = tuple(parameters)
            reconstruction_gradients_raw = torch.autograd.grad(
                reconstruction,
                parameter_tuple,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            consumer_gradients_raw = torch.autograd.grad(
                consumer,
                parameter_tuple,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
            reconstruction_gradients = tuple(
                torch.zeros_like(parameter) if gradient is None else gradient
                for parameter, gradient in zip(parameter_tuple, reconstruction_gradients_raw)
            )
            consumer_gradients = tuple(
                torch.zeros_like(parameter) if gradient is None else gradient
                for parameter, gradient in zip(parameter_tuple, consumer_gradients_raw)
            )
            projection = project_parameter_gradients(
                consumer_gradients,
                reconstruction_gradients,
                anchor_strength=args.anchor_strength,
                max_primary_ratio=args.max_consumer_ratio,
            )
            stats["calls"] += 1
            stats["conflicts"] += int(projection.projected)
            stats["cosine_sum"] += projection.cosine
            stats["norm_ratio_sum"] += projection.primary_to_constraint_norm
            return value_preserving_parameter_surrogate(
                parameter_tuple,
                consumer + args.anchor_strength * reconstruction,
                projection.gradients,
            )

        if not runtime_role["is_last"]:
            reconstruction = compute_hidden_loss(
                "huber",
                output_q,
                current_output,
                indices,
                self.attention_mask,
                device,
                gamma_cos=0.0,
                huber_delta=args.huber_delta,
                probe_dim=256,
            )
            if not args.middle_consumer_projection:
                return reconstruction
            consumer = _distribution_loss(
                self,
                output_q,
                current_output,
                indices,
                device,
                topk=args.topk,
                temperature=args.temperature,
                lambda_fwd_kl=args.lambda_fwd_kl,
                lambda_margin=0.0,
                margin_cap=args.margin_cap,
            )
            return parameter_projected_surrogate(consumer, reconstruction)

        consumer = _distribution_loss(
            self,
            output_q,
            current_output,
            indices,
            device,
            topk=args.topk,
            temperature=args.temperature,
            lambda_fwd_kl=args.lambda_fwd_kl,
            lambda_margin=args.lambda_margin,
            margin_cap=args.margin_cap,
        )
        if args.mode == "loq":
            return consumer

        reconstruction = compute_hidden_loss(
            "mse",
            output_q,
            current_output,
            indices,
            self.attention_mask,
            device,
            gamma_cos=0.0,
            huber_delta=args.huber_delta,
            probe_dim=256,
        )
        if args.mode == "projected_output":
            reconstruction_gradient = torch.autograd.grad(
                reconstruction, output_q, retain_graph=True, create_graph=False
            )[0]
            consumer_gradient = torch.autograd.grad(
                consumer, output_q, retain_graph=True, create_graph=False
            )[0]
            projection = project_consumer_gradient(
                consumer_gradient,
                reconstruction_gradient,
                anchor_strength=args.anchor_strength,
                max_primary_ratio=args.max_consumer_ratio,
            )
            surrogate = value_preserving_surrogate(
                output_q,
                consumer + args.anchor_strength * reconstruction,
                projection.gradient,
            )
        else:
            return parameter_projected_surrogate(consumer, reconstruction)
        stats["calls"] += 1
        stats["conflicts"] += int(projection.projected)
        stats["cosine_sum"] += projection.cosine
        stats["norm_ratio_sum"] += projection.primary_to_constraint_norm
        return surrogate

    BaseCompressor._quantize_block = patched_quantize_block
    BaseCompressor._get_loss = patched_get_loss
    # INT2 algorithm extension binds its own loss directly on the AutoRound
    # instance during construction. An instance binding here deliberately runs
    # after that initialization and therefore cannot be shadowed by it.
    compressor._quantize_block = types.MethodType(patched_quantize_block, compressor)
    compressor._get_loss = types.MethodType(patched_get_loss, compressor)

    # Audit optimizer membership on every block and optionally project each
    # quantizer update. This is stronger evidence than relying on a method name:
    # optimizer tensors must be disjoint from every original model parameter.
    def patched_step(self, scaler, optimizer, lr_schedule):
        original_step(self, scaler, optimizer, lr_schedule)
        groups = optimizer.param_groups
        block_name = runtime_role["block_name"]
        counts = stats.setdefault('executed_optimizer_steps', {})
        counts[block_name] = counts.get(block_name, 0) + 1
        if block_name not in stats["optimizer_audited_blocks"]:
            optimizer_parameters = [
                parameter for group in groups for parameter in group["params"]
            ]
            current_base_ids = {
                id(parameter) for parameter in runtime_role["block_base_parameters"]
            }
            overlap = sum(id(parameter) in current_base_ids for parameter in optimizer_parameters)
            stats["optimizer_base_parameter_overlap"] += overlap
            topology = [
                (f"group{group_index}.param{param_index}", parameter)
                for group_index, group in enumerate(groups)
                for param_index, parameter in enumerate(group["params"])
            ]
            stats["optimizer_audited_blocks"][block_name] = {
                "parameter_count": len(optimizer_parameters),
                "numel": sum(parameter.numel() for parameter in optimizer_parameters),
                "topology_fingerprint": _topology_fingerprint(topology),
            }

        bounds = runtime_role["trust_bounds"]
        if bounds.rounding_radius is not None or bounds.min_scale is not None:
            # AutoRound creates the rounding group first and clipping/scale
            # group second. The next forward never leaves the valid box.
            rounding_parameters = groups[0]["params"] if groups else []
            scale_parameters = groups[1]["params"] if len(groups) > 1 else []
            enforce_quantizer_trust_region(
                rounding_parameters,
                scale_parameters,
                rounding_radius=bounds.rounding_radius,
                min_scale=bounds.min_scale,
                max_scale=bounds.max_scale,
            )
            stats["trust_region_steps"] += 1
        if args.code_flip_budget is not None:
            _project_block_code_flip_budget(runtime_role["block"], args, stats)
        if (
            args.qdq_displacement_budget is not None
            and args.risk_credit_budget is not None
        ):
            _project_block_dual_certificate_budget(runtime_role["block"], args, stats)
        elif args.qdq_displacement_budget is not None:
            _project_block_qdq_displacement_budget(runtime_role["block"], args, stats)
        elif args.risk_credit_budget is not None:
            _project_block_risk_credit_budget(runtime_role["block"], args, stats)

    BaseCompressor._step = patched_step
    compressor._step = types.MethodType(patched_step, compressor)


def main() -> None:
    generation_started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    args = parse_args()
    sparse_kwargs = {}
    decoder_block_prefix = "model.layers"
    decoder_layer_count = None
    from transformers import AutoConfig
    topology_config = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    decoder_block_prefix, decoder_layer_count = _decoder_topology(topology_config)
    args.decoder_block_prefix = decoder_block_prefix
    if args.candidate_blocks is not None:
        from research_propagation.sparse_candidate_config import sparse_configuration

        if args.mode not in ("mse", "loq"):
            raise ValueError("sparse candidates currently support mse/loq, not consumer projection modes")
        args.candidate_blocks = [int(i.strip()) for i in args.candidate_blocks.split(",")]
        if decoder_block_prefix != "model.layers":
            raise ValueError("sparse candidate configuration does not yet support nested Qwen3.5 blocks")
        sparse_kwargs = sparse_configuration(args.candidate_blocks, decoder_layer_count,
                                             topology_config.model_type, args.bits)
    if args.lambda_margin < 0.0:
        raise ValueError("--lambda-margin must be non-negative")
    if args.margin_cap <= 0.0:
        raise ValueError("--margin-cap must be positive")
    if args.code_flip_budget is not None and (
        args.qdq_displacement_budget is not None or args.risk_credit_budget is not None
    ):
        raise ValueError("deployment constraints are mutually exclusive")
    if not 0.0 <= args.risk_credit_rate <= 1.0:
        raise ValueError("--risk-credit-rate must lie in [0, 1]")
    configure_determinism(args.deterministic)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.middle_lr is None:
        args.middle_lr = 1.0 / args.iters
    if args.last_lr is None:
        args.last_lr = args.last_lr_alpha / args.iters

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False

    # Resolve the last decoder block from the model metadata when not supplied.
    if args.last_block is None:
        args.last_block = f"{decoder_block_prefix}.{decoder_layer_count - 1}"

    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)
    stats: dict[str, object] = {
        "calls": 0,
        "conflicts": 0,
        "cosine_sum": 0.0,
        "norm_ratio_sum": 0.0,
        "last_blocks_entered": 0,
        "trust_region_steps": 0,
        "base_freeze_checked": False,
        "base_trainable_violations": 0,
        "optimizer_base_parameter_overlap": 0,
        "optimizer_audited_blocks": {},
        "trust_bounds_by_block": {},
        "code_flip_calls": 0,
        "code_flip_projected_calls": 0,
        "code_flip_sampled_codes": 0,
        "code_flip_candidate_flips": 0.0,
        "code_flip_projected_flips": 0.0,
        "code_flip_alpha_sum": 0.0,
        "code_flip_by_block": {},
        "code_flip_unsupported_modules": [],
        "qdq_calls": 0,
        "qdq_projected_calls": 0,
        "qdq_sampled_weights": 0,
        "qdq_candidate_ratio_sum": 0.0,
        "qdq_projected_ratio_sum": 0.0,
        "qdq_alpha_sum": 0.0,
        "qdq_by_block": {},
        "qdq_unsupported_modules": [],
        "risk_credit_calls": 0,
        "risk_credit_projected_calls": 0,
        "risk_credit_sampled_weights": 0,
        "risk_credit_candidate_excess_sum": 0.0,
        "risk_credit_projected_excess_sum": 0.0,
        "risk_credit_candidate_debit_sum": 0.0,
        "risk_credit_candidate_credit_sum": 0.0,
        "risk_credit_alpha_sum": 0.0,
        "risk_credit_by_block": {},
        "risk_credit_unsupported_modules": [],
        "dual_certificate_calls": 0,
        "dual_certificate_projected_calls": 0,
        "dual_certificate_sampled_weights": 0,
        "dual_certificate_candidate_displacement_sum": 0.0,
        "dual_certificate_projected_displacement_sum": 0.0,
        "dual_certificate_candidate_excess_sum": 0.0,
        "dual_certificate_projected_excess_sum": 0.0,
        "dual_certificate_alpha_sum": 0.0,
        "dual_certificate_by_block": {},
        "dual_certificate_unsupported_modules": [],
    }
    autoround = AutoRound(
        args.model,
        scheme=f"W{args.bits}A16",
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        dataset=args.dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        lr=args.middle_lr,
        minmax_lr=args.middle_lr,
        low_gpu_mem_usage=args.low_gpu_mem_usage,
        trust_remote_code=args.trust_remote_code,
        enable_adam=args.optimizer == "adamw",
        enable_alg_ext=args.enable_alg_ext,
        quantization_objective="mse" if args.mode == "mse" else "dist_overlap",
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=args.num_positions,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
        **sparse_kwargs,
    )
    install_patch(autoround, args, stats)
    autoround.quantize_and_save(output_dir=str(output_dir), format=args.export_format)

    expected_last = int(args.candidate_blocks is None or int(args.last_block.rsplit('.', 1)[1]) in args.candidate_blocks)
    if int(stats["last_blocks_entered"]) != expected_last:
        raise RuntimeError(
            f"consumer routing failed: expected {expected_last} terminal block, got "
            f"{stats['last_blocks_entered']}"
        )
    if args.mode in ("projected_output", "projected") and int(stats["calls"]) <= 0:
        raise RuntimeError("consumer projection was requested but never executed")
    if not stats["base_freeze_checked"] or int(stats["base_trainable_violations"]) != 0:
        raise RuntimeError("original model parameters were trainable during quantizer optimization")
    if int(stats["optimizer_base_parameter_overlap"]) != 0:
        raise RuntimeError("optimizer unexpectedly contained original model parameters")
    if args.code_flip_budget is not None and int(stats["code_flip_calls"]) <= 0:
        raise RuntimeError("code-flip projection was requested but never executed")
    dual_requested = (
        args.qdq_displacement_budget is not None and args.risk_credit_budget is not None
    )
    if (
        args.qdq_displacement_budget is not None
        and not dual_requested
        and int(stats["qdq_calls"]) <= 0
    ):
        raise RuntimeError("QDQ displacement projection was requested but never executed")
    if (
        args.risk_credit_budget is not None
        and not dual_requested
        and int(stats["risk_credit_calls"]) <= 0
    ):
        raise RuntimeError("risk-credit projection was requested but never executed")
    if dual_requested and int(stats["dual_certificate_calls"]) <= 0:
        raise RuntimeError("dual-certificate projection was requested but never executed")
    if args.middle_consumer_projection and int(stats["calls"]) <= 0:
        raise RuntimeError("middle consumer projection was requested but never executed")

    calls = max(int(stats["calls"]), 1)
    effective_components = resolve_effective_method_components(
        mode=args.mode,
        enable_alg_ext=args.enable_alg_ext,
        qdq_displacement_budget=args.qdq_displacement_budget,
        code_flip_budget=args.code_flip_budget,
        risk_credit_budget=args.risk_credit_budget,
        middle_consumer_projection=args.middle_consumer_projection,
    )
    if args.mode == "mse":
        method_name = "autoround_mse_audited"
    elif args.middle_consumer_projection:
        method_name = "hierarchical_logit_lens_qdq_projection"
    elif args.mode == "projected":
        method_name = "quantizer_manifold_consumer_projection"
    elif args.mode == "projected_output":
        method_name = "output_space_consumer_gradient_projection"
    elif args.qdq_displacement_budget is not None and args.risk_credit_budget is None:
        method_name = (
            "loq_huber_terminal_band_rkl_margin_qdq_trust"
            if args.lambda_margin > 0.0
            else "loq_huber_terminal_band_rkl_qdq_trust"
        )
    elif dual_requested:
        method_name = "loq_huber_terminal_band_rkl_dual_certificate_trust"
    elif args.risk_credit_budget is not None:
        method_name = "loq_huber_terminal_band_rkl_risk_credit_trust"
    elif args.code_flip_budget is not None:
        method_name = "loq_huber_terminal_band_rkl_code_flip_trust"
    else:
        method_name = "loq_huber_terminal_band_rkl"
    metadata = vars(args).copy()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    metadata['candidate_generation_cost'] = {
        'wall_seconds_including_load_cache_optimization_export': time.perf_counter()-generation_started,
        'configured_block_steps': sum(r['iterations'] for r in stats.get('optimization_blocks', [])),
        'executed_optimizer_steps': stats.get('executed_optimizer_steps', {}),
        'executed_block_steps': sum(stats.get('executed_optimizer_steps', {}).values()),
        'block_wall_seconds': stats.get('optimization_blocks', []),
        'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'peak_cuda_allocated_bytes': (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        ),
        'peak_cuda_reserved_bytes': (
            torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
        ),
    }
    if args.candidate_blocks is not None:
        entered = [row['block'] for row in stats.get('optimization_blocks', [])]
        if sorted(entered) != sorted(f'{decoder_block_prefix}.{i}' for i in args.candidate_blocks):
            raise RuntimeError('sparse optimization scope did not match requested blocks')
        metadata['sparse_candidate'] = {
            'intermediate_not_deployable': True,
            'finalization': 'compose selected complete packed blocks into unchanged quantized anchor',
            'input_context': 'float source prefixes per contiguous selected run; quantized propagation within run',
            'optimization_blocks': stats['optimization_blocks'],
            'optimization_block_steps': sum(row['iterations'] for row in stats['optimization_blocks']),
        }
    metadata.update(
        {
            "method": method_name,
            "trainable_scope": "rounding_clipping_scale_only",
            "original_weights_frozen": True,
            "effective_components": effective_components.to_dict(),
            "routing_valid": True,
            "parameter_scope_audit": {
                "base_parameter_count": stats["base_parameter_count"],
                "base_parameter_fingerprint": stats["base_parameter_fingerprint"],
                "base_freeze_checked": stats["base_freeze_checked"],
                "base_trainable_violations": stats["base_trainable_violations"],
                "optimizer_base_parameter_overlap": stats[
                    "optimizer_base_parameter_overlap"
                ],
                "optimizer_audited_blocks": stats["optimizer_audited_blocks"],
            },
            "projection_stats": {
                "calls": stats["calls"],
                "last_blocks_entered": stats["last_blocks_entered"],
                "conflicts": stats["conflicts"],
                "conflict_rate": float(stats["conflicts"]) / calls,
                "mean_cosine": float(stats["cosine_sum"]) / calls,
                "mean_consumer_to_reconstruction_norm": float(stats["norm_ratio_sum"])
                / calls,
                "trust_region_steps": stats["trust_region_steps"],
                "trust_bounds_by_block": stats["trust_bounds_by_block"],
                "code_flip_budget": args.code_flip_budget,
                "code_flip_calls": stats["code_flip_calls"],
                "code_flip_projected_calls": stats["code_flip_projected_calls"],
                "code_flip_projection_rate": (
                    float(stats["code_flip_projected_calls"])
                    / max(int(stats["code_flip_calls"]), 1)
                ),
                "code_flip_mean_alpha": (
                    float(stats["code_flip_alpha_sum"])
                    / max(int(stats["code_flip_calls"]), 1)
                ),
                "code_flip_candidate_rate": (
                    float(stats["code_flip_candidate_flips"])
                    / max(int(stats["code_flip_sampled_codes"]), 1)
                ),
                "code_flip_projected_rate": (
                    float(stats["code_flip_projected_flips"])
                    / max(int(stats["code_flip_sampled_codes"]), 1)
                ),
                "code_flip_sampled_codes": stats["code_flip_sampled_codes"],
                "code_flip_by_block": stats["code_flip_by_block"],
                "code_flip_unsupported_modules": stats[
                    "code_flip_unsupported_modules"
                ],
                "qdq_displacement_budget": args.qdq_displacement_budget,
                "qdq_metric": args.qdq_metric,
                "qdq_sampler": (
                    QDQ_SAMPLER_VERSION
                    if args.qdq_displacement_budget is not None
                    else None
                ),
                "qdq_calls": stats["qdq_calls"],
                "qdq_projected_calls": stats["qdq_projected_calls"],
                "qdq_projection_rate": (
                    float(stats["qdq_projected_calls"])
                    / max(int(stats["qdq_calls"]), 1)
                ),
                "qdq_mean_alpha": (
                    float(stats["qdq_alpha_sum"])
                    / max(int(stats["qdq_calls"]), 1)
                ),
                "qdq_mean_candidate_ratio": (
                    float(stats["qdq_candidate_ratio_sum"])
                    / max(int(stats["qdq_calls"]), 1)
                ),
                "qdq_mean_projected_ratio": (
                    float(stats["qdq_projected_ratio_sum"])
                    / max(int(stats["qdq_calls"]), 1)
                ),
                "qdq_sampled_weights": stats["qdq_sampled_weights"],
                "qdq_by_block": stats["qdq_by_block"],
                "qdq_unsupported_modules": stats["qdq_unsupported_modules"],
                "risk_credit_budget": args.risk_credit_budget,
                "risk_credit_rate": args.risk_credit_rate,
                "risk_credit_calls": stats["risk_credit_calls"],
                "risk_credit_projected_calls": stats[
                    "risk_credit_projected_calls"
                ],
                "risk_credit_projection_rate": (
                    float(stats["risk_credit_projected_calls"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_mean_alpha": (
                    float(stats["risk_credit_alpha_sum"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_mean_candidate_excess": (
                    float(stats["risk_credit_candidate_excess_sum"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_mean_projected_excess": (
                    float(stats["risk_credit_projected_excess_sum"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_mean_candidate_debit": (
                    float(stats["risk_credit_candidate_debit_sum"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_mean_candidate_credit": (
                    float(stats["risk_credit_candidate_credit_sum"])
                    / max(int(stats["risk_credit_calls"]), 1)
                ),
                "risk_credit_sampled_weights": stats["risk_credit_sampled_weights"],
                "risk_credit_by_block": stats["risk_credit_by_block"],
                "risk_credit_unsupported_modules": stats[
                    "risk_credit_unsupported_modules"
                ],
                "dual_certificate_calls": stats["dual_certificate_calls"],
                "dual_certificate_projected_calls": stats[
                    "dual_certificate_projected_calls"
                ],
                "dual_certificate_projection_rate": (
                    float(stats["dual_certificate_projected_calls"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_mean_alpha": (
                    float(stats["dual_certificate_alpha_sum"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_mean_candidate_displacement": (
                    float(stats["dual_certificate_candidate_displacement_sum"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_mean_projected_displacement": (
                    float(stats["dual_certificate_projected_displacement_sum"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_mean_candidate_excess": (
                    float(stats["dual_certificate_candidate_excess_sum"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_mean_projected_excess": (
                    float(stats["dual_certificate_projected_excess_sum"])
                    / max(int(stats["dual_certificate_calls"]), 1)
                ),
                "dual_certificate_sampled_weights": stats[
                    "dual_certificate_sampled_weights"
                ],
                "dual_certificate_by_block": stats["dual_certificate_by_block"],
                "dual_certificate_unsupported_modules": stats[
                    "dual_certificate_unsupported_modules"
                ],
            },
        }
    )
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
