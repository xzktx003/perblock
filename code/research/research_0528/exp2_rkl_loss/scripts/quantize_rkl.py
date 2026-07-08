#!/usr/bin/env python3
"""Quantize with Reverse KL divergence loss for exp2.

Loss: RKL(q||p) = sum_i q_i * log(q_i / p_i)
where q = student (quantized model) distribution, p = teacher (FP model) distribution.

Only computed over top-K tokens (by FP ranking) to focus on meaningful probability mass.
No temperature scaling, no overlap metric, completely independent from exp1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))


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


def _rkl_loss_fn(
    self,
    output_q: torch.Tensor,
    current_output: torch.Tensor,
    indices: torch.Tensor,
    device,
    topk: int = 64,
    temperature: float = 1.0,
    clip_min: float = 1e-8,
):
    """Compute Reverse KL: KL(q||p) = sum q_i * log(q_i / p_i) over top-K."""
    self._ensure_output_distribution_tensors(device)
    ref_hidden = self._select_output_distribution_hidden_states(current_output, indices, device)
    quant_hidden = self._select_output_distribution_hidden_states(output_q, indices, device)
    num_positions = min(ref_hidden.shape[0], quant_hidden.shape[0])
    ref_hidden = ref_hidden[:num_positions]
    quant_hidden = quant_hidden[:num_positions]

    ref_hidden = self._apply_output_distribution_norm(ref_hidden)
    quant_hidden = self._apply_output_distribution_norm(quant_hidden)
    lm_head_weight = self._output_distribution_lm_head_weight
    ref_logits = F.linear(
        ref_hidden.to(lm_head_weight.dtype), lm_head_weight, self._output_distribution_lm_head_bias
    )
    quant_logits = F.linear(
        quant_hidden.to(lm_head_weight.dtype), lm_head_weight, self._output_distribution_lm_head_bias
    )

    ref_logits_f = ref_logits.to(torch.float32) / temperature
    quant_logits_f = quant_logits.to(torch.float32) / temperature

    ref_probs = torch.softmax(ref_logits_f, dim=-1)
    quant_probs = torch.softmax(quant_logits_f, dim=-1)

    k = min(topk, ref_probs.shape[-1])
    _, top_indices = torch.topk(ref_probs, k=k, dim=-1)

    q_top = torch.gather(quant_probs, dim=-1, index=top_indices)
    p_top = torch.gather(ref_probs, dim=-1, index=top_indices)

    q_top = torch.clamp(q_top, min=clip_min)
    p_top = torch.clamp(p_top, min=clip_min)

    # RKL: q * log(q/p)
    rkl = q_top * (torch.log(q_top) - torch.log(p_top))
    rkl_per_position = rkl.sum(dim=-1)

    return rkl_per_position.mean()


def patch_autoround_for_rkl(topk: int = 64, temperature: float = 1.0, clip_min: float = 1e-8):
    """Monkey-patch AutoRound to use RKL loss when objective is dist_overlap."""
    original_get_loss = BaseCompressor._get_loss

    def patched_get_loss(self, output_q, current_output, indices, mse_loss, device="cpu"):
        if self.quantization_objective == "dist_overlap":
            return _rkl_loss_fn(
                self, output_q, current_output, indices, device,
                topk=topk, temperature=temperature, clip_min=clip_min,
            )
        return original_get_loss(self, output_q, current_output, indices, mse_loss, device)

    BaseCompressor._get_loss = patched_get_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--objective", choices=["mse", "rkl"], default="rkl")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--rkl-clip-min", type=float, default=1e-8)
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

    if args.objective == "rkl":
        patch_autoround_for_rkl(
            topk=args.topk,
            temperature=args.temperature,
            clip_min=args.rkl_clip_min,
        )

    actual_objective = "dist_overlap" if args.objective == "rkl" else "mse"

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
        quantization_objective=actual_objective,
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=args.num_positions,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = {
        "experiment": "exp2_rkl_loss",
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
        "rkl_clip_min": args.rkl_clip_min,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
