"""Gate-0A1 evaluator for a function-preserving, offline QuaRot export."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


PROMPTS = (
    "Quantization represents model weights with fewer bits.",
    "A small village stood beside a river, and every morning",
    "The product of two matrices can be computed by",
    "In machine learning, a held-out evaluation set should",
)


def _load_logits(model_path: Path, token_ids: list[list[int]]) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to("cuda:0")
    model.eval()
    logits = []
    with torch.inference_mode():
        for ids in token_ids:
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            result = model(input_ids=input_ids, use_cache=False)
            logits.append(result.logits[0].float().cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return logits


def _model_files(model_path: Path) -> list[dict[str, object]]:
    files = [
        path
        for path in model_path.iterdir()
        if path.is_file() and (path.suffix == ".safetensors" or path.name == "config.json")
    ]
    return [{"name": path.name, "size_bytes": path.stat().st_size} for path in sorted(files)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--transformed-model", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", default="0")
    parser.add_argument("--max-mean-kl", type=float, default=1e-3)
    parser.add_argument("--max-logit-delta", type=float, default=0.5)
    parser.add_argument("--min-top1-agreement", type=float, default=0.995)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError(f"Gate-0A1 expected physical GPU {args.physical_gpu} only.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Gate-0A1 requires exactly one visible CUDA device.")

    run_manifest = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    with args.resolved_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config_checks = {
        "model_type_qwen3": config.get("model", {}).get("type") == "Qwen3",
        "method_quarot": config.get("quant", {}).get("method") == "Quarot",
        "offline_rotation": (config.get("quant", {}).get("special", {}).get("online_rotate") is False),
        "save_trans": config.get("save", {}).get("save_trans") is True,
        "w3_group_128": (
            config.get("quant", {}).get("weight", {}).get("bit") == 3
            and config.get("quant", {}).get("weight", {}).get("group_size") == 128
        ),
    }
    if not run_manifest.get("completed") or run_manifest.get("return_code") != 0:
        raise RuntimeError("The pinned QuaRot stage did not complete successfully.")
    if run_manifest.get("physical_gpu") != args.physical_gpu or run_manifest.get("visible_gpu_count") != 1:
        raise RuntimeError("The QuaRot stage did not use exactly physical GPU 0.")
    if not all(config_checks.values()):
        raise RuntimeError(f"Frozen config contract failed: {config_checks}")

    if not (args.transformed_model / "config.json").is_file():
        raise FileNotFoundError(f"Missing HF config in {args.transformed_model}")
    if not list(args.transformed_model.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing standard safetensors in {args.transformed_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.reference_model, trust_remote_code=False)
    token_ids = [tokenizer.encode(prompt, add_special_tokens=True)[:32] for prompt in PROMPTS]
    if any(len(ids) < 2 for ids in token_ids):
        raise RuntimeError("A fixed equivalence prompt produced fewer than two tokens.")

    reference_logits = _load_logits(args.reference_model, token_ids)
    transformed_config = AutoConfig.from_pretrained(args.transformed_model, trust_remote_code=False)
    transformed_logits = _load_logits(args.transformed_model, token_ids)
    if len(reference_logits) != len(transformed_logits):
        raise RuntimeError("Prompt count changed between reference and transformed models.")

    metrics = []
    for ref, candidate in zip(reference_logits, transformed_logits, strict=True):
        if ref.shape != candidate.shape:
            raise RuntimeError(f"Logit shape mismatch: {tuple(ref.shape)} != {tuple(candidate.shape)}")
        ref_logp = F.log_softmax(ref, dim=-1)
        candidate_logp = F.log_softmax(candidate, dim=-1)
        kl = (ref_logp.exp() * (ref_logp - candidate_logp)).sum(dim=-1).mean()
        metrics.append(
            {
                "mean_kl": float(kl.item()),
                "mean_abs_logit_delta": float((ref - candidate).abs().mean().item()),
                "max_abs_logit_delta": float((ref - candidate).abs().max().item()),
                "top1_agreement": float((ref.argmax(dim=-1) == candidate.argmax(dim=-1)).float().mean().item()),
            }
        )

    pooled = {
        "mean_kl": sum(item["mean_kl"] for item in metrics) / len(metrics),
        "mean_abs_logit_delta": sum(item["mean_abs_logit_delta"] for item in metrics) / len(metrics),
        "max_abs_logit_delta": max(item["max_abs_logit_delta"] for item in metrics),
        "top1_agreement": sum(item["top1_agreement"] for item in metrics) / len(metrics),
    }
    checks = {
        **config_checks,
        "run_completed": run_manifest.get("completed") is True,
        "standard_hf_qwen3_config": transformed_config.model_type == "qwen3",
        "mean_kl": pooled["mean_kl"] <= args.max_mean_kl,
        "max_logit_delta": pooled["max_abs_logit_delta"] <= args.max_logit_delta,
        "top1_agreement": pooled["top1_agreement"] >= args.min_top1_agreement,
    }
    result = {
        "gate": "TFQC-Gate-0A1-QuaRot-export-equivalence",
        "passed": all(checks.values()),
        "thresholds": {
            "max_mean_kl": args.max_mean_kl,
            "max_abs_logit_delta": args.max_logit_delta,
            "min_top1_agreement": args.min_top1_agreement,
        },
        "checks": checks,
        "pooled_metrics": pooled,
        "per_prompt_metrics": metrics,
        "fixed_prompt_count": len(PROMPTS),
        "max_prompt_tokens": max(map(len, token_ids)),
        "physical_gpu": args.physical_gpu,
        "transformed_model_type": transformed_config.model_type,
        "transformed_files": _model_files(args.transformed_model),
        "scope_limit": (
            "This only validates function-preserving FP QuaRot export. It is not a W3 "
            "quality result, a TFQC training result, or an ICLR novelty result."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
