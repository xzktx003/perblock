#!/usr/bin/env python3
"""Adaptive LOQ: Layer-adaptive loss weighting + adaptive loss selection (research_0612)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_0612 = Path(__file__).resolve().parents[1]
RESEARCH_0609 = WORKSPACE_ROOT / "research_rkd" / "research_0609"
RESEARCH_0608_SCRIPTS = WORKSPACE_ROOT / "research_rkd" / "research_0608" / "scripts"
RESEARCH_0605_SCRIPTS = WORKSPACE_ROOT / "research_rkd" / "research_0605" / "scripts"
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
SCRIPT_DIR = Path(__file__).resolve().parent

for p in (WORKSPACE_ROOT, LEGACY_SCRIPT_DIR, RESEARCH_0605_SCRIPTS, RESEARCH_0608_SCRIPTS,
          str(RESEARCH_0609 / "scripts"), SCRIPT_DIR):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from hidden_losses import compute_hidden_loss, HIDDEN_OBJECTIVES  # noqa: E402
from loss_functions import band_rkl, band_rkl_kl_joint, compute_distribution_pair  # noqa: E402
from lr_scheduler_utils import configure_lr_scheduler  # noqa: E402


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source():
    from model_utils import enable_transformers_source, read_model_type
    transformers_src = get_argv_value("--transformers-src")
    model_path = get_argv_value("--model")
    if not transformers_src and model_path:
        model_type = read_model_type(model_path)
        if model_type in {"qwen3", "qwen3_5"}:
            for candidate in (
                WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main",
                WORKSPACE_ROOT / "research" / "research-20260403" / "third_party" / "transformers_main",
            ):
                if candidate.exists():
                    transformers_src = str(candidate)
                    break
    enable_transformers_source(transformers_src)


maybe_enable_transformers_source()

import torch  # noqa: E402
from auto_round import AutoRound  # noqa: E402
from auto_round.compressors.base import BaseCompressor  # noqa: E402

LAST_OBJECTIVES = ("mse", "band_rkl", "band_rkl_kl_joint")
ADAPTIVE_MODES = ("none", "lalw", "als", "lalw_als", "lalr", "lalr_als")
LALR_SCALE_MODES = ("raw", "sqrt", "rho_mix")


def uses_als(adaptive_mode: str) -> bool:
    return adaptive_mode in ("als", "lalw_als", "lalr_als")


def uses_lalw_loss(adaptive_mode: str) -> bool:
    return adaptive_mode in ("lalw", "lalw_als")


def uses_lalr(adaptive_mode: str) -> bool:
    return adaptive_mode in ("lalr", "lalr_als")


def resolve_lalr_scale(
    block_name: str | None,
    lalw_weights: dict,
    min_scale: float,
    max_scale: float,
    scale_mode: str = "raw",
    rho: float = 1.0,
) -> float:
    layer_info = lalw_weights.get(block_name, {}) if block_name else {}
    alpha = float(layer_info.get("alpha_weight", 1.0))

    if scale_mode == "raw":
        scale = alpha
    elif scale_mode == "sqrt":
        scale = math.sqrt(max(alpha, 0.0))
    elif scale_mode == "rho_mix":
        clipped_alpha = min(max(alpha, min_scale), max_scale)
        scale = 1.0 + rho * (clipped_alpha - 1.0)
    else:
        raise ValueError(f"Unsupported LALR scale mode: {scale_mode}")

    return min(max(scale, min_scale), max_scale)


def load_layer_weights(analysis_path: str | Path | None, model_path: str, num_layers: int, beta: float,
                        als_kappa_percentile=None, als_kappa_thresh=None):
    """Load or compute adaptive weights per layer."""
    if analysis_path and Path(analysis_path).exists():
        data = json.loads(Path(analysis_path).read_text())
        lalw = data.get("lalw_weights", {})
        als = data.get("als_selection", {})
        return lalw, als

    from analyze_weight_distribution import compute_layer_stats, compute_adaptive_weights, compute_loss_selection
    from transformers import AutoModelForCausalLM
    print("[Adaptive] Computing weight distribution on-the-fly...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True
    )
    stats = compute_layer_stats(model)
    lalw = compute_adaptive_weights(stats, beta=beta)
    als_sel, _ = compute_loss_selection(stats, percentile=als_kappa_percentile, kappa_thresh=als_kappa_thresh)
    del model
    torch.cuda.empty_cache()
    return lalw, als_sel


def _dist_loss_fn(self, output_q, current_output, indices, device,
                  last_objective, topk, temperature, lambda_fwd_kl):
    self._ensure_output_distribution_tensors(device)
    ref_hidden = self._select_output_distribution_hidden_states(current_output, indices, device)
    quant_hidden = self._select_output_distribution_hidden_states(output_q, indices, device)
    n = min(ref_hidden.shape[0], quant_hidden.shape[0])
    ref_hidden, quant_hidden = ref_hidden[:n], quant_hidden[:n]

    ref_probs, quant_probs = compute_distribution_pair(
        ref_hidden, quant_hidden,
        self._output_distribution_lm_head_weight,
        self._output_distribution_lm_head_bias,
        self._apply_output_distribution_norm,
        temperature,
    )

    if last_objective == "band_rkl":
        return band_rkl(ref_probs, quant_probs, topk, rel_p_floor=0.0)
    if last_objective == "band_rkl_kl_joint":
        return band_rkl_kl_joint(ref_probs, quant_probs, topk,
                                  lambda_fwd_kl=lambda_fwd_kl, lambda_full_kl=0.0)
    return band_rkl(ref_probs, quant_probs, topk)


def patch_adaptive_loq(
    *,
    last_block_name: str,
    middle_objective: str,
    last_objective: str,
    topk: int,
    temperature: float,
    lambda_fwd_kl: float,
    gamma_cos: float,
    huber_delta: float,
    probe_dim: int,
    middle_lr: float,
    last_lr: float,
    adaptive_mode: str,
    lalw_weights: dict,
    als_selection: dict,
    lalr_min_scale: float,
    lalr_max_scale: float,
    lalr_scale_mode: str,
    lalr_rho: float,
):
    original_quantize_block = BaseCompressor._quantize_block

    def patched_quantize_block(self, block, input_ids, input_others,
                                q_input=None, device="cpu", auto_offload=True):
        block_name = getattr(block, "tmp_name", None)
        saved_lr = self.lr
        if block_name == last_block_name:
            self.lr = last_lr
        elif uses_lalr(adaptive_mode):
            self.lr = middle_lr * resolve_lalr_scale(
                block_name,
                lalw_weights,
                lalr_min_scale,
                lalr_max_scale,
                lalr_scale_mode,
                lalr_rho,
            )
        else:
            self.lr = middle_lr
        try:
            return original_quantize_block(self, block, input_ids, input_others,
                                           q_input, device, auto_offload)
        finally:
            self.lr = saved_lr

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        block_name = self._active_output_distribution_block_name
        is_last = block_name == last_block_name

        # Determine which hidden objective to use
        effective_middle = middle_objective
        if not is_last and uses_als(adaptive_mode):
            layer_sel = als_selection.get(block_name, {})
            if layer_sel.get("loss_type") == "mse":
                effective_middle = "mse"
            else:
                effective_middle = "huber"

        hidden_loss = compute_hidden_loss(
            "mse" if (is_last and last_objective != "mse") else effective_middle,
            output_q, current_output, indices, self.attention_mask, device,
            gamma_cos=gamma_cos, huber_delta=huber_delta, probe_dim=probe_dim,
        )

        # Apply LALW weighting
        loss_weight = 1.0
        if not is_last and uses_lalw_loss(adaptive_mode):
            layer_info = lalw_weights.get(block_name, {})
            loss_weight = layer_info.get("alpha_weight", 1.0)

        if is_last and last_objective == "mse":
            return hidden_loss * loss_weight

        if is_last and last_objective in ("band_rkl", "band_rkl_kl_joint"):
            dist = _dist_loss_fn(self, output_q, current_output, indices, device,
                                 last_objective, topk, temperature, lambda_fwd_kl)
            block_w = self._resolve_output_distribution_block_weight()
            return dist * block_w

        return hidden_loss * loss_weight

    BaseCompressor._quantize_block = patched_quantize_block
    BaseCompressor._get_loss = patched_get_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive LOQ quantization (research_0612)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--middle-objective", default="huber")
    parser.add_argument("--last-objective", choices=LAST_OBJECTIVES, default="band_rkl_kl_joint")
    parser.add_argument("--last-block", default="model.layers.35")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--middle-lr", type=float, default=None)
    parser.add_argument("--last-lr-alpha", type=float, default=0.5)
    parser.add_argument("--last-lr", type=float, default=None)
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lambda-fwd-kl", type=float, default=0.1)
    parser.add_argument("--gamma-cos", type=float, default=0.1)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--probe-dim", type=int, default=256)
    parser.add_argument("--num-positions", type=int, default=32)
    # Adaptive-specific args
    parser.add_argument("--adaptive-mode", choices=ADAPTIVE_MODES, default="lalw_als")
    parser.add_argument("--analysis-path", default=None, help="Path to weight_distribution_analysis.json")
    parser.add_argument("--lalw-beta", type=float, default=0.5)
    parser.add_argument("--lalr-min-scale", type=float, default=0.25,
                        help="Minimum layer-wise LR multiplier for lalr/lalr_als modes.")
    parser.add_argument("--lalr-max-scale", type=float, default=4.0,
                        help="Maximum layer-wise LR multiplier for lalr/lalr_als modes.")
    parser.add_argument("--lalr-scale-mode", choices=LALR_SCALE_MODES, default="raw",
                        help="Layer-wise LR scale transform for lalr/lalr_als modes.")
    parser.add_argument("--lalr-rho", type=float, default=1.0,
                        help="Mixing strength for --lalr-scale-mode rho_mix.")
    parser.add_argument("--als-kappa-percentile", type=float, default=None,
                        help="ALS kurtosis percentile threshold (0-1). Default None=median.")
    parser.add_argument("--als-kappa-thresh", type=float, default=None,
                        help="Explicit ALS kurtosis threshold. Overrides percentile.")
    # Common
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module
        autoround_module.is_mllm_model = lambda *_, **__: False

    middle_lr = args.middle_lr if args.middle_lr is not None else 1.0 / args.iters
    last_lr = args.last_lr if args.last_lr is not None else args.last_lr_alpha / args.iters

    # Load adaptive weights
    lalw_weights, als_selection = {}, {}
    if args.adaptive_mode != "none":
        lalw_weights, als_selection = load_layer_weights(
            args.analysis_path, args.model, 36, args.lalw_beta,
            als_kappa_percentile=args.als_kappa_percentile,
            als_kappa_thresh=args.als_kappa_thresh,
        )
        print(f"[Adaptive] Mode={args.adaptive_mode}")
        if lalw_weights:
            alphas = [v["alpha_weight"] for v in lalw_weights.values()]
            print(f"[Adaptive] LALW weight range: {min(alphas):.3f} - {max(alphas):.3f}")
            if uses_lalr(args.adaptive_mode):
                scales = [
                    resolve_lalr_scale(
                        name,
                        lalw_weights,
                        args.lalr_min_scale,
                        args.lalr_max_scale,
                        args.lalr_scale_mode,
                        args.lalr_rho,
                    )
                    for name in lalw_weights
                ]
                print(
                    f"[Adaptive] LALR lr scale range: {min(scales):.3f} - {max(scales):.3f} "
                    f"(mode={args.lalr_scale_mode}, rho={args.lalr_rho:.3f}, "
                    f"clip={args.lalr_min_scale:.3f},{args.lalr_max_scale:.3f})"
                )
        if als_selection:
            huber_n = sum(1 for v in als_selection.values() if v.get("loss_type") == "huber")
            print(f"[Adaptive] ALS: {huber_n} Huber / {len(als_selection)-huber_n} MSE")

    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)
    patch_adaptive_loq(
        last_block_name=args.last_block,
        middle_objective=args.middle_objective,
        last_objective=args.last_objective,
        topk=args.topk,
        temperature=args.temperature,
        lambda_fwd_kl=args.lambda_fwd_kl,
        gamma_cos=args.gamma_cos,
        huber_delta=args.huber_delta,
        probe_dim=args.probe_dim,
        middle_lr=middle_lr,
        last_lr=last_lr,
        adaptive_mode=args.adaptive_mode,
        lalw_weights=lalw_weights,
        als_selection=als_selection,
        lalr_min_scale=args.lalr_min_scale,
        lalr_max_scale=args.lalr_max_scale,
        lalr_scale_mode=args.lalr_scale_mode,
        lalr_rho=args.lalr_rho,
    )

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
        lr=middle_lr,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        quantization_objective="dist_overlap",
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=args.num_positions,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = {
        "experiment": "research_0612",
        "experiment_name": args.experiment_name,
        "adaptive_mode": args.adaptive_mode,
        "model": args.model,
        "middle_objective": args.middle_objective,
        "last_objective": args.last_objective,
        "last_block": args.last_block,
        "middle_lr": middle_lr,
        "last_lr": last_lr,
        "iters": args.iters,
        "temperature": args.temperature,
        "topk": args.topk,
        "lambda_fwd_kl": args.lambda_fwd_kl,
        "huber_delta": args.huber_delta,
        "lalw_beta": args.lalw_beta,
        "lalr_min_scale": args.lalr_min_scale,
        "lalr_max_scale": args.lalr_max_scale,
        "lalr_scale_mode": args.lalr_scale_mode,
        "lalr_rho": args.lalr_rho,
        "dataset": args.dataset,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
