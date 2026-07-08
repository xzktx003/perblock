#!/usr/bin/env python3
"""Quantize with stable RKL variants and BBH-focused RCA (research_0602)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
LOSS_SCRIPT_DIR = Path(__file__).resolve().parent

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))
if str(LOSS_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LOSS_SCRIPT_DIR))

from loss_functions import (
    capped_hallucination_penalty,
    compute_distribution_pair,
    reasoning_chain_auxiliary,
    truncated_renormalized_rkl,
)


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
    "trunc_rkl",
    "chrkl",
    "mse_chrkl",
    "mse_rca",
    "naive_rkl",  # 0601 reproduction for sanity check
)


def _dist_loss_fn(
    self,
    output_q: torch.Tensor,
    current_output: torch.Tensor,
    indices: torch.Tensor,
    device,
    objective: str,
    topk: int,
    temperature: float,
    rel_p_floor: float,
    log_cap: float,
    lambda_aux: float,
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

    if objective == "trunc_rkl":
        return truncated_renormalized_rkl(ref_probs, quant_probs, topk)
    if objective == "chrkl":
        return capped_hallucination_penalty(
            ref_probs, quant_probs, topk, rel_p_floor=rel_p_floor, log_cap=log_cap
        )
    if objective == "mse_rca":
        return reasoning_chain_auxiliary(ref_probs, quant_probs, topk)
    if objective == "naive_rkl":
        k = min(topk, ref_probs.shape[-1])
        _, top_idx = torch.topk(ref_probs, k=k, dim=-1)
        q_top = torch.gather(quant_probs, dim=-1, index=top_idx)
        p_top = torch.gather(ref_probs, dim=-1, index=top_idx)
        eps = 1e-8
        rkl = q_top * (torch.log(torch.clamp_min(q_top, eps)) - torch.log(torch.clamp_min(p_top, eps)))
        return rkl.sum(dim=-1).mean()
    raise ValueError(f"Unknown dist objective: {objective}")


def patch_autoround(
    objective: str,
    topk: int = 64,
    temperature: float = 0.65,
    rel_p_floor: float = 1e-3,
    log_cap: float = 4.0,
    lambda_aux: float = 0.05,
    lambda_rca: float = 0.08,
):
    original_get_loss = BaseCompressor._get_loss

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        mse_anchor = self._get_hidden_state_mse_loss(output_q, current_output, indices, mse_loss, device)

        if objective == "mse":
            return mse_anchor

        if objective in ("trunc_rkl", "chrkl", "naive_rkl"):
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
                log_cap,
                lambda_aux,
            )
            return dist * self._resolve_output_distribution_block_weight()

        if objective == "mse_chrkl":
            dist = _dist_loss_fn(
                self,
                output_q,
                current_output,
                indices,
                device,
                "chrkl",
                topk,
                temperature,
                rel_p_floor,
                log_cap,
                lambda_aux,
            )
            return mse_anchor + lambda_aux * dist * self._resolve_output_distribution_block_weight()

        if objective == "mse_rca":
            dist = _dist_loss_fn(
                self,
                output_q,
                current_output,
                indices,
                device,
                "mse_rca",
                topk,
                temperature,
                rel_p_floor,
                log_cap,
                lambda_aux,
            )
            return mse_anchor + lambda_rca * dist * self._resolve_output_distribution_block_weight()

        return original_get_loss(self, output_q, current_output, indices, mse_loss, device)

    BaseCompressor._get_loss = patched_get_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--objective", choices=OBJECTIVE_CHOICES, default="mse_chrkl")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--rel-p-floor", type=float, default=1e-3)
    parser.add_argument("--log-cap", type=float, default=4.0)
    parser.add_argument("--lambda-chrkl", type=float, default=0.05)
    parser.add_argument("--lambda-rca", type=float, default=0.08)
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

    if args.objective != "mse":
        patch_autoround(
            objective=args.objective,
            topk=args.topk,
            temperature=args.temperature,
            rel_p_floor=args.rel_p_floor,
            log_cap=args.log_cap,
            lambda_aux=args.lambda_chrkl,
            lambda_rca=args.lambda_rca,
        )

    needs_dist_setup = args.objective != "mse"
    quant_objective = "dist_overlap" if needs_dist_setup else "mse"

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
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        quantization_objective=quant_objective,
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=args.num_positions,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = {
        "experiment": "research_0602",
        "model": args.model,
        "dataset": args.dataset,
        "objective": args.objective,
        "bits": args.bits,
        "group_size": args.group_size,
        "seqlen": args.seqlen,
        "nsamples": args.nsamples,
        "iters": args.iters,
        "topk": args.topk,
        "temperature": args.temperature,
        "rel_p_floor": args.rel_p_floor,
        "log_cap": args.log_cap,
        "lambda_chrkl": args.lambda_chrkl,
        "lambda_rca": args.lambda_rca,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
