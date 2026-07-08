#!/usr/bin/env python3
"""Layerwise Objective Quantization (LOQ): middle hidden + last Band-RKL (research_0609)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_0609 = Path(__file__).resolve().parents[1]
RESEARCH_0608_SCRIPTS = WORKSPACE_ROOT / "research_rkd" / "research_0608" / "scripts"
RESEARCH_0605_SCRIPTS = WORKSPACE_ROOT / "research_rkd" / "research_0605" / "scripts"
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
SCRIPT_DIR = Path(__file__).resolve().parent

for p in (WORKSPACE_ROOT, LEGACY_SCRIPT_DIR, RESEARCH_0605_SCRIPTS, RESEARCH_0608_SCRIPTS, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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

from auto_round import AutoRound  # noqa: E402
from auto_round.compressors.base import BaseCompressor  # noqa: E402

LAST_OBJECTIVES = ("mse", "band_rkl", "band_rkl_kl_joint", "hybrid")


def _dist_loss_fn(
    self,
    output_q,
    current_output,
    indices,
    device,
    last_objective: str,
    topk: int,
    temperature: float,
    lambda_fwd_kl: float,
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

    if last_objective == "band_rkl":
        return band_rkl(ref_probs, quant_probs, topk, rel_p_floor=0.0)
    if last_objective == "band_rkl_kl_joint":
        return band_rkl_kl_joint(
            ref_probs,
            quant_probs,
            topk,
            lambda_fwd_kl=lambda_fwd_kl,
            lambda_full_kl=0.0,
        )
    return band_rkl(ref_probs, quant_probs, topk)


def patch_loq(
    *,
    last_block_name: str,
    middle_objective: str,
    last_objective: str,
    topk: int,
    temperature: float,
    lambda_fwd_kl: float,
    hybrid_beta: float,
    gamma_cos: float,
    huber_delta: float,
    probe_dim: int,
    middle_lr: float,
    last_lr: float,
):
    original_quantize_block = BaseCompressor._quantize_block

    def patched_quantize_block(
        self,
        block,
        input_ids,
        input_others,
        q_input=None,
        device="cpu",
        auto_offload=True,
    ):
        block_name = getattr(block, "tmp_name", None)
        saved_lr = self.lr
        self.lr = last_lr if block_name == last_block_name else middle_lr
        try:
            return original_quantize_block(
                self, block, input_ids, input_others, q_input, device, auto_offload
            )
        finally:
            self.lr = saved_lr

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        block_name = self._active_output_distribution_block_name
        is_last = block_name == last_block_name

        hidden_loss = compute_hidden_loss(
            "mse" if (is_last and last_objective != "mse") else middle_objective,
            output_q,
            current_output,
            indices,
            self.attention_mask,
            device,
            gamma_cos=gamma_cos,
            huber_delta=huber_delta,
            probe_dim=probe_dim,
        )

        if is_last and last_objective == "mse":
            return hidden_loss

        if is_last and last_objective in ("band_rkl", "band_rkl_kl_joint", "hybrid"):
            dist = _dist_loss_fn(
                self,
                output_q,
                current_output,
                indices,
                device,
                "band_rkl_kl_joint" if last_objective == "band_rkl_kl_joint" else "band_rkl",
                topk,
                temperature,
                lambda_fwd_kl,
            )
            block_w = self._resolve_output_distribution_block_weight()
            if last_objective == "hybrid":
                return hybrid_beta * hidden_loss + (1.0 - hybrid_beta) * dist * block_w
            return dist * block_w

        return hidden_loss

    BaseCompressor._quantize_block = patched_quantize_block
    BaseCompressor._get_loss = patched_get_loss


def parse_args():
    parser = argparse.ArgumentParser(description="LOQ: layerwise hidden + last Band-RKL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--middle-objective", default="H0_mse")
    parser.add_argument("--last-objective", choices=LAST_OBJECTIVES, default="band_rkl")
    parser.add_argument("--last-block", default="model.layers.35")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--middle-lr", type=float, default=None, help="default 1/iters")
    parser.add_argument("--last-lr-alpha", type=float, default=0.5, help="last peak lr = alpha/iters")
    parser.add_argument("--last-lr", type=float, default=None, help="override last peak lr")
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--lambda-fwd-kl", type=float, default=0.1)
    parser.add_argument("--hybrid-beta", type=float, default=0.1, help="last hybrid: beta*MSE + (1-beta)*Band")
    parser.add_argument("--gamma-cos", type=float, default=0.1)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--probe-dim", type=int, default=256)
    parser.add_argument("--num-positions", type=int, default=32)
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

    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)
    patch_loq(
        last_block_name=args.last_block,
        middle_objective=args.middle_objective,
        last_objective=args.last_objective,
        topk=args.topk,
        temperature=args.temperature,
        lambda_fwd_kl=args.lambda_fwd_kl,
        hybrid_beta=args.hybrid_beta,
        gamma_cos=args.gamma_cos,
        huber_delta=args.huber_delta,
        probe_dim=args.probe_dim,
        middle_lr=middle_lr,
        last_lr=last_lr,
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
        "experiment": "research_0609",
        "experiment_name": args.experiment_name,
        "loq_mode": "layerwise",
        "model": args.model,
        "middle_objective": args.middle_objective,
        "last_objective": args.last_objective,
        "last_block": args.last_block,
        "middle_lr": middle_lr,
        "last_lr": last_lr,
        "last_lr_alpha": args.last_lr_alpha,
        "lr_scheduler": args.lr_scheduler,
        "eta_min_ratio": args.eta_min_ratio,
        "iters": args.iters,
        "temperature": args.temperature,
        "topk": args.topk,
        "lambda_fwd_kl": args.lambda_fwd_kl,
        "hybrid_beta": args.hybrid_beta,
        "gamma_cos": args.gamma_cos,
        "huber_delta": args.huber_delta,
        "probe_dim": args.probe_dim,
        "dataset": args.dataset,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
