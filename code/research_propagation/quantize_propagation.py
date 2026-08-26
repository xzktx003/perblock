#!/usr/bin/env python3
"""Propagation-aware, quantizer-only AutoRound experiment entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0609" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0605" / "scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from auto_round import AutoRound  # noqa: E402
from auto_round.compressors.base import BaseCompressor  # noqa: E402
from loss_functions import band_rkl, compute_distribution_pair  # noqa: E402
from lr_scheduler_utils import configure_lr_scheduler  # noqa: E402
from propagation_loss import (  # noqa: E402
    allocate_iteration_budget,
    normalize_channel_price,
    propagation_adjoint_loss,
    propagation_cvar_loss,
    propagation_curvature_loss,
)


OBJECTIVES = (
    "mse",
    "fisher_mean",
    "fisher_cvar",
    "fisher_cvar_loq",
    "fisher_lowrank",
    "trajectory_adjoint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--price-path", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument(
        "--objective",
        choices=OBJECTIVES,
        default="mse",
        help="MSE is the safe default; propagation objectives are research ablations.",
    )
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--nblocks",
        type=int,
        default=1,
        help="Joint propagation window. Values >1 optimize qparams against the window endpoint.",
    )
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--minmax-lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=("signsgd", "adamw"), default="signsgd")
    parser.add_argument(
        "--enable-alg-ext",
        action="store_true",
        help="Enable AutoRound's low-bit algorithm extension, primarily for INT2.",
    )
    parser.add_argument("--cvar-alpha", type=float, default=0.9)
    parser.add_argument("--cvar-weight", type=float, default=0.5)
    parser.add_argument(
        "--curvature-mix",
        type=float,
        default=0.5,
        help="Mixture weight for the non-diagonal low-rank curvature term.",
    )
    parser.add_argument(
        "--adjoint-mix",
        type=float,
        default=0.1,
        help="Mixture weight for sample-conditioned trajectory response matching.",
    )
    parser.add_argument(
        "--price-strength",
        type=float,
        default=1.0,
        help="Power shrinkage for channel prices: 0 gives uniform MSE, 1 uses the full Fisher price.",
    )
    parser.add_argument("--last-block", default=None)
    parser.add_argument("--last-band-weight", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--budget-strength", type=float, default=0.0)
    parser.add_argument("--budget-min-ratio", type=float, default=0.5)
    parser.add_argument("--budget-max-ratio", type=float, default=1.5)
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--experiment-name", default=None)
    return parser.parse_args()


def _selected_mask(compressor, indices: torch.Tensor, device: str | torch.device):
    if not compressor.attention_mask:
        return None
    mask = [compressor.attention_mask[i] for i in indices]
    return torch.cat(mask, dim=0).to(device)


def _resolve_price(
    prices: dict[str, torch.Tensor], block_name: str, hidden_dim: int, strength: float
) -> torch.Tensor:
    names = block_name.split(",")
    endpoint = names[-1]
    if endpoint not in prices:
        raise KeyError(f"no Fisher price for block {block_name!r}")
    price = prices[endpoint].float()
    if price.numel() != hidden_dim:
        raise ValueError(
            f"Fisher price for {block_name} has {price.numel()} channels; hidden output has {hidden_dim}"
        )
    if not 0 <= strength <= 1:
        raise ValueError("price-strength must be in [0, 1]")
    return normalize_channel_price(price.clamp_min(1e-12).pow(strength))


def _resolve_curvature_factor(
    factors: dict[str, torch.Tensor], block_name: str, hidden_dim: int
) -> torch.Tensor:
    endpoint = block_name.split(",")[-1]
    if endpoint not in factors:
        raise KeyError(
            f"no low-rank curvature factor for endpoint {endpoint!r}; "
            "rerun estimate_fisher_prices.py with --curvature-rank > 0"
        )
    factor = factors[endpoint].float()
    if factor.ndim != 2 or factor.shape[1] != hidden_dim:
        raise ValueError(
            f"curvature factor for {endpoint} has shape {tuple(factor.shape)}; "
            f"expected [rank, {hidden_dim}]"
        )
    return factor


def _distribution_loss(compressor, output_q, current_output, indices, device, topk, temperature):
    compressor._ensure_output_distribution_tensors(device)
    ref_hidden = compressor._select_output_distribution_hidden_states(current_output, indices, device)
    quant_hidden = compressor._select_output_distribution_hidden_states(output_q, indices, device)
    count = min(ref_hidden.shape[0], quant_hidden.shape[0])
    ref_probs, quant_probs = compute_distribution_pair(
        ref_hidden[:count],
        quant_hidden[:count],
        compressor._output_distribution_lm_head_weight,
        compressor._output_distribution_lm_head_bias,
        compressor._apply_output_distribution_norm,
        temperature,
    )
    return band_rkl(ref_probs, quant_probs, topk, rel_p_floor=0.0)


def install_patch(args: argparse.Namespace, price_artifact: dict) -> dict[str, int]:
    prices = price_artifact["prices"]
    curvature_factors = price_artifact.get("curvature_factors", {})
    adjoint_positions = price_artifact.get("adjoint_positions")
    trajectory_adjoints = price_artifact.get("trajectory_adjoints", {})
    layer_mass = price_artifact.get("layer_mass", {})
    iteration_map = {}
    if args.budget_strength > 0:
        iteration_map = allocate_iteration_budget(
            layer_mass,
            base_iters=args.iters,
            strength=args.budget_strength,
            min_ratio=args.budget_min_ratio,
            max_ratio=args.budget_max_ratio,
        )

    original_quantize_block = BaseCompressor._quantize_block

    def patched_quantize_block(
        self, block, input_ids, input_others, q_input=None, device="cpu", auto_offload=True
    ):
        block_name = getattr(block, "tmp_name", None)
        saved_iters = self.iters
        if block_name in iteration_map:
            self.iters = iteration_map[block_name]
        try:
            return original_quantize_block(
                self, block, input_ids, input_others, q_input, device, auto_offload
            )
        finally:
            self.iters = saved_iters

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        if args.objective == "mse":
            return self._get_hidden_state_mse_loss(output_q, current_output, indices, mse_loss, device)

        block_name = self._active_output_distribution_block_name
        if args.objective == "trajectory_adjoint":
            endpoint = block_name.split(",")[-1]
            if adjoint_positions is None or endpoint not in trajectory_adjoints:
                raise KeyError(
                    "trajectory adjoint artifact is missing; rerun the estimator with --save-adjoint"
                )
            sample_indices = indices.detach().cpu().long()
            selected_positions = adjoint_positions.index_select(0, sample_indices)
            selected_factors = trajectory_adjoints[endpoint].index_select(0, sample_indices)
            return propagation_adjoint_loss(
                current_output,
                output_q,
                selected_positions,
                selected_factors,
                attention_mask=_selected_mask(self, indices, device),
                adjoint_mix=args.adjoint_mix,
            ).loss

        price = _resolve_price(
            prices, block_name, output_q.shape[-1], args.price_strength
        ).to(device)
        mask = _selected_mask(self, indices, device)
        cvar_weight = 0.0 if args.objective == "fisher_mean" else args.cvar_weight
        prop = propagation_cvar_loss(
            current_output,
            output_q,
            price,
            attention_mask=mask,
            cvar_alpha=args.cvar_alpha,
            cvar_weight=cvar_weight,
        ).loss

        if args.objective == "fisher_lowrank":
            factor = _resolve_curvature_factor(
                curvature_factors, block_name, output_q.shape[-1]
            ).to(device)
            prop = propagation_curvature_loss(
                current_output,
                output_q,
                price,
                factor,
                attention_mask=mask,
                curvature_mix=args.curvature_mix,
            ).loss

        if args.objective == "fisher_cvar_loq" and block_name == args.last_block:
            dist = _distribution_loss(
                self,
                output_q,
                current_output,
                indices,
                device,
                args.topk,
                args.temperature,
            )
            return (1.0 - args.last_band_weight) * prop + args.last_band_weight * dist
        return prop

    BaseCompressor._quantize_block = patched_quantize_block
    BaseCompressor._get_loss = patched_get_loss
    return iteration_map


def main() -> None:
    args = parse_args()
    if args.nblocks <= 0:
        raise ValueError("nblocks must be positive")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    price_artifact = torch.load(args.price_path, map_location="cpu", weights_only=False)
    prices = price_artifact.get("prices")
    if not isinstance(prices, dict) or not prices:
        raise ValueError("price artifact does not contain a non-empty 'prices' mapping")
    if args.objective == "trajectory_adjoint":
        metadata = price_artifact.get("metadata", {})
        expected = {
            "dataset": args.dataset,
            "seqlen": args.seqlen,
            "processed_nsamples": args.nsamples,
            "seed": args.seed,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(
                "trajectory adjoints must use the identical calibration stream; "
                f"metadata mismatches: {mismatches}"
            )
    block_names = price_artifact.get("metadata", {}).get("block_names", list(prices))
    if args.last_block is None:
        args.last_block = block_names[-1]

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False

    if args.lr is None:
        args.lr = 1.0 / args.iters
    if args.minmax_lr is None:
        args.minmax_lr = args.lr
    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)
    iteration_map = install_patch(args, price_artifact)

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
        nblocks=args.nblocks,
        device_map=args.device_map,
        seed=args.seed,
        lr=args.lr,
        minmax_lr=args.minmax_lr,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        enable_adam=args.optimizer == "adamw",
        enable_alg_ext=args.enable_alg_ext,
        quantization_objective=(
            "dist_overlap" if args.objective == "fisher_cvar_loq" else "mse"
        ),
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=32,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = vars(args).copy()
    metadata.update(
        {
            "method": (
                "autoround_mse_baseline"
                if args.objective == "mse"
                else "propagation_curvature_quantizer_optimization"
            ),
            "price_metadata": price_artifact.get("metadata", {}),
            "iteration_map": iteration_map,
            "trainable_scope": "rounding_clipping_scale_only",
            "original_weights_frozen": True,
        }
    )
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
