#!/usr/bin/env python3
"""Per-block W4 tuning with Band-RKL + forward-KL joint loss (research_0608)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_0608 = Path(__file__).resolve().parents[1]
RESEARCH_0605_SCRIPTS = WORKSPACE_ROOT / "research_rkd" / "research_0605" / "scripts"
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
LOSS_SCRIPT_DIR = Path(__file__).resolve().parent

for p in (WORKSPACE_ROOT, LEGACY_SCRIPT_DIR, RESEARCH_0605_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
_loss_dir = str(LOSS_SCRIPT_DIR)
if _loss_dir in sys.path:
    sys.path.remove(_loss_dir)
sys.path.insert(0, _loss_dir)

from loss_functions import band_rkl, band_rkl_kl_joint, compute_distribution_pair, naive_rkl
from lr_scheduler_utils import configure_lr_scheduler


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

from auto_round import AutoRound
from auto_round.compressors.base import BaseCompressor

OBJECTIVE_CHOICES = (
    "mse",
    "naive_rkl",
    "band_rkl",
    "band_rkl_lr025",
    "band_rkl_kl_joint",
    "band_rkl_kl_joint_lr025",
    "mse_band_rkl",
    "mse_band_rkl_kl_joint",
)


def _dist_loss_fn(
    self,
    output_q,
    current_output,
    indices,
    device,
    objective: str,
    topk: int,
    temperature: float,
    rel_p_floor: float,
    naive_clip_min: float,
    lambda_fwd_kl: float,
    lambda_full_kl: float,
):
    self._ensure_output_distribution_tensors(device)
    ref_hidden = self._select_output_distribution_hidden_states(current_output, indices, device)
    quant_hidden = self._select_output_distribution_hidden_states(output_q, indices, device)
    n = min(ref_hidden.shape[0], quant_hidden.shape[0])
    ref_hidden = ref_hidden[:n]
    quant_hidden = quant_hidden[:n]

    ref_probs, quant_probs = compute_distribution_pair(
        ref_hidden,
        quant_hidden,
        self._output_distribution_lm_head_weight,
        self._output_distribution_lm_head_bias,
        self._apply_output_distribution_norm,
        temperature,
    )

    if objective == "naive_rkl":
        return naive_rkl(ref_probs, quant_probs, topk, clip_min=naive_clip_min)

    if objective in ("band_rkl", "band_rkl_lr025"):
        return band_rkl(ref_probs, quant_probs, topk, rel_p_floor=0.0)

    if objective in ("band_rkl_kl_joint", "band_rkl_kl_joint_lr025", "mse_band_rkl_kl_joint"):
        return band_rkl_kl_joint(
            ref_probs,
            quant_probs,
            topk,
            lambda_fwd_kl=lambda_fwd_kl,
            lambda_full_kl=lambda_full_kl,
        )

    return band_rkl(ref_probs, quant_probs, topk)


def patch_autoround(
    objective: str,
    topk: int = 64,
    temperature: float = 0.65,
    rel_p_floor: float = 1e-3,
    naive_clip_min: float = 1e-8,
    lambda_mse_rkl: float = 0.05,
    lambda_fwd_kl: float = 0.05,
    lambda_full_kl: float = 0.0,
):
    original_get_loss = BaseCompressor._get_loss

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        mse_anchor = self._get_hidden_state_mse_loss(output_q, current_output, indices, mse_loss, device)

        if objective == "mse":
            return mse_anchor

        dist = _dist_loss_fn(
            self,
            output_q,
            current_output,
            indices,
            device,
            objective,
            topk,
            temperature,
            rel_p_floor,
            naive_clip_min,
            lambda_fwd_kl,
            lambda_full_kl,
        )
        block_w = self._resolve_output_distribution_block_weight()

        if objective in (
            "naive_rkl",
            "band_rkl",
            "band_rkl_lr025",
            "band_rkl_kl_joint",
            "band_rkl_kl_joint_lr025",
        ):
            return dist * block_w

        if objective in ("mse_band_rkl", "mse_band_rkl_kl_joint"):
            return mse_anchor + lambda_mse_rkl * dist * block_w

        return original_get_loss(self, output_q, current_output, indices, mse_loss, device)

    BaseCompressor._get_loss = patched_get_loss


def default_lr(objective: str, iters: int, lr_override: float | None, lr_alpha: float) -> float:
    if lr_override is not None:
        return lr_override
    dist_objectives = {
        "band_rkl_lr025",
        "band_rkl_kl_joint_lr025",
        "band_rkl",
        "band_rkl_kl_joint",
        "mse_band_rkl",
        "mse_band_rkl_kl_joint",
    }
    if objective in dist_objectives:
        return lr_alpha / iters
    return 1.0 / iters


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--objective", choices=OBJECTIVE_CHOICES, default="band_rkl_kl_joint_lr025")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-alpha", type=float, default=0.5, help="peak lr = alpha/iters for dist objectives")
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05, help="cosine floor = ratio * peak lr")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lambda-fwd-kl", type=float, default=0.05)
    parser.add_argument("--lambda-full-kl", type=float, default=0.0)
    parser.add_argument("--lambda-mse-rkl", type=float, default=0.05)
    parser.add_argument("--num-positions", type=int, default=32)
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

    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)
    lr = default_lr(args.objective, args.iters, args.lr, args.lr_alpha)

    if args.objective != "mse":
        patch_autoround(
            objective=args.objective,
            topk=args.topk,
            temperature=args.temperature,
            lambda_fwd_kl=args.lambda_fwd_kl,
            lambda_full_kl=args.lambda_full_kl,
            lambda_mse_rkl=args.lambda_mse_rkl,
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
        lr=lr,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        quantization_objective="dist_overlap" if args.objective != "mse" else "mse",
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=args.num_positions,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    loss_formula = "KL(q||p)_band + lambda_fwd*KL(p||q)_band [+ lambda_full*KL(q||p)_full]"
    if args.objective == "mse_band_rkl_kl_joint":
        loss_formula = f"MSE_hidden + {args.lambda_mse_rkl}*({loss_formula})"
    metadata = {
        "experiment": "research_0608",
        "objective": args.objective,
        "model": args.model,
        "lr": lr,
        "lr_alpha": args.lr_alpha,
        "lr_scheduler": args.lr_scheduler,
        "eta_min_ratio": args.eta_min_ratio,
        "iters": args.iters,
        "temperature": args.temperature,
        "topk": args.topk,
        "lambda_fwd_kl": args.lambda_fwd_kl,
        "lambda_full_kl": args.lambda_full_kl,
        "lambda_mse_rkl": args.lambda_mse_rkl,
        "loss_formula": loss_formula,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
