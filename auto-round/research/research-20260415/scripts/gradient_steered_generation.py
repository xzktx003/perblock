#!/usr/bin/env python3
"""
Gradient-Steered Generation (GSG) v4
=====================================

Generates calibration samples for quantization, guided by weight gradient
diversity signals.  Uses **per-module** gradient Frobenius norms (e.g. 396-D
for Qwen3-8B) with **population-mean centering** for discriminative diversity
scoring, and **diverse seed prompts** via chat template for high-quality text.

Algorithm overview
------------------
Phase 1 – Warmup (first W samples):
    Generate one sample per seed prompt (round-robin) using chat template.
    Compute per-module gradient signature; establish centering baseline.

Phase 2 – Guided generation (remaining samples):
    For each sample:
      1. Sample B seed prompts (with varied temperature).
      2. Generate a full response for each via chat template.
      3. Re-tokenize the raw response, compute per-module gradient signature.
      4. Score = Entropy(raw_sig) × CenteredDiversity(sig − baseline, bank).
      5. Keep the highest-scoring response.
    Store final signature in memory bank; refresh baseline periodically.

The gradient metric guides generation at the **prompt × temperature** level:
each step chooses which topic direction best complements the existing set.

Output format: JSONL compatible with auto_round – one {"text": "..."} per line.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# ── legacy model utilities ────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers

EPS = 1e-12

# ═══════════════════════════════════════════════════════════════════
#  Diverse seed prompts  (32 across many domains / languages / formats)
# ═══════════════════════════════════════════════════════════════════

SEED_PROMPTS = [
    # Mathematics & logic
    "Give a detailed proof of the Cauchy-Schwarz inequality.",
    "Solve and explain step by step: find all integer solutions to x^3 + y^3 = z^3 for small values.",
    "Derive the formula for the sum of an infinite geometric series from first principles.",
    # Programming (various languages)
    "Write a Python implementation of Dijkstra's shortest-path algorithm with detailed comments.",
    "Implement a concurrent web server in Go that handles graceful shutdown.",
    "Write a Rust function that implements a thread-safe LRU cache using generics.",
    "Implement a binary search tree in C++ with insert, delete, and balance operations.",
    "Write a JavaScript module for reactive state management with dependency tracking.",
    # Science & engineering
    "Explain quantum entanglement and Bell's theorem with mathematical formulations.",
    "Describe the thermodynamic principles behind a Carnot engine efficiency.",
    "Explain the Central Dogma of molecular biology from DNA to protein in detail.",
    "Describe how CRISPR-Cas9 gene editing works at the molecular level.",
    # History & humanities
    "Discuss the major causes and consequences of the French Revolution.",
    "Analyze the philosophical differences between Kant's and Hume's epistemology.",
    "Explain the economic impact of the Silk Road on medieval civilizations.",
    # Data & SQL
    "Write complex SQL queries to analyze sales data across multiple tables with window functions.",
    "Design a normalized relational database schema for an e-commerce platform.",
    # Systems & DevOps
    "Write a Bash script that automates Kubernetes pod deployment with health checks.",
    "Explain the Linux virtual memory system, page tables, and TLB management.",
    # Chinese language content
    "详细推导贝叶斯定理并给出三个实际应用的例子。",
    "用中文解释深度学习中的反向传播算法，包括链式法则的数学推导。",
    "请写一篇关于中国古代四大发明对世界文明影响的文章。",
    "解释量子计算的基本原理、量子比特和量子纠缠。",
    # Japanese
    "ニューラルネットワークの仕組みと学習方法について詳しく説明してください。",
    # Mixed / practical
    "Write a comprehensive technical specification for a REST API authentication system.",
    "Explain how a transformer architecture processes text, covering attention, positional encoding, and layer normalization.",
    "Compare and contrast the economic theories of Keynesianism and Monetarism.",
    "Describe the process of nuclear fusion in stars and nucleosynthesis.",
    "Write a detailed recipe and food science explanation for making artisan sourdough bread.",
    "Explain signal processing fundamentals: Fourier transform, sampling, and aliasing.",
    "Discuss the environmental impact of cryptocurrency mining and proposed solutions.",
    "Write a business plan outline for an AI-powered healthcare startup.",
]


# ═══════════════════════════════════════════════════════════════════
#  Argument parsing
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Gradient-Steered Generation (GSG) for calibration data."
    )
    p.add_argument("--model", required=True, help="HF model path")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-path", required=True,
                   help="Output JSONL path for generated calibration data")
    p.add_argument("--n-samples", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512,
                   help="Target token length per sample")
    p.add_argument("--n-candidates", type=int, default=4,
                   help="Number of prompt candidates per step")
    p.add_argument("--temperature", type=float, default=0.85,
                   help="Base sampling temperature")
    p.add_argument("--top-p", type=float, default=0.92,
                   help="Nucleus sampling threshold")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--transformers-src", default=None,
                   help="Custom transformers source path (for Qwen3.5)")
    p.add_argument("--save-every", type=int, default=8,
                   help="Save checkpoint every N samples")
    p.add_argument("--warmup", type=int, default=8,
                   help="Number of unguided warmup samples for baseline")
    p.add_argument("--min-response-chars", type=int, default=200,
                   help="Minimum response length in characters")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════
#  Gradient computation  (per-module Frobenius norms)
# ═══════════════════════════════════════════════════════════════════

def compute_gradient_signature(
    model: nn.Module,
    input_ids: torch.Tensor,
    layers: list[nn.Module],
) -> tuple[np.ndarray, float]:
    """Forward + backward → per-module weight-gradient Frobenius norm."""
    model.zero_grad()
    for p in model.parameters():
        if p.dtype.is_floating_point:
            p.requires_grad_(True)

    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss
    loss.backward()

    sig = []
    for layer in layers:
        module_norms: dict[str, float] = {}
        for name, param in layer.named_parameters():
            if param.grad is None:
                continue
            parts = name.rsplit(".", 1)
            module_key = parts[0] if len(parts) > 1 else name
            module_norms[module_key] = (
                module_norms.get(module_key, 0.0)
                + param.grad.float().norm().item() ** 2
            )
        for key in sorted(module_norms.keys()):
            sig.append(math.sqrt(module_norms[key]))

    loss_val = loss.item()
    model.zero_grad()
    for p in model.parameters():
        p.requires_grad_(False)

    return np.array(sig, dtype=np.float64), loss_val


def compute_grad_for_text(
    model, tokenizer, text: str, layers, device: str, max_tokens: int = 512,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Tokenize raw text and compute gradient signature."""
    input_ids = tokenizer(
        text, return_tensors="pt", max_length=max_tokens, truncation=True,
    ).input_ids.to(device)
    if input_ids.shape[1] < 10:
        return None, None
    with torch.enable_grad():
        sig, loss = compute_gradient_signature(model, input_ids, layers)
    return sig, loss


# ═══════════════════════════════════════════════════════════════════
#  Scoring functions
# ═══════════════════════════════════════════════════════════════════

def signature_entropy(sig: np.ndarray) -> float:
    """Normalized Shannon entropy of the gradient-share vector."""
    L = len(sig)
    if L <= 1:
        return 0.0
    total = np.abs(sig).sum()
    if total < EPS:
        return 0.0
    share = np.abs(sig) / total
    ent = -np.sum(share * np.log(share + EPS))
    return float(ent / np.log(L))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < EPS or nb < EPS:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class GradientMemoryBank:
    """Stores per-module gradient signatures with population-mean centering."""

    def __init__(self, warmup: int = 8):
        self.signatures: list[np.ndarray] = []
        self.warmup = warmup
        self._baseline: Optional[np.ndarray] = None

    def __len__(self):
        return len(self.signatures)

    def add(self, sig: np.ndarray):
        self.signatures.append(sig.copy())
        if len(self.signatures) == self.warmup:
            self._recompute_baseline()

    def refresh_baseline(self):
        if len(self.signatures) >= 2:
            self._recompute_baseline()

    def _recompute_baseline(self):
        self._baseline = np.mean(self.signatures, axis=0)

    def _center(self, sig: np.ndarray) -> np.ndarray:
        if self._baseline is not None:
            return sig - self._baseline
        return sig

    def diversity(self, g: np.ndarray) -> float:
        """1 − max centered cosine similarity with any stored signature."""
        if not self.signatures:
            return 1.0
        g_c = self._center(g)
        max_cos = -2.0
        for m in self.signatures:
            cos = _cos(g_c, self._center(m))
            if cos > max_cos:
                max_cos = cos
        return max(0.0, 1.0 - max_cos)

    def online_score(self, g: np.ndarray) -> float:
        """OGS = Entropy(raw_g) × CenteredDiversity(g, bank)."""
        return signature_entropy(g) * self.diversity(g)


# ═══════════════════════════════════════════════════════════════════
#  Generation helpers
# ═══════════════════════════════════════════════════════════════════

def _format_prompt(tokenizer, prompt: str, device: str) -> tuple[torch.Tensor, int]:
    """Build chat-template input_ids.  Returns (input_ids, prompt_token_len)."""
    messages = [{"role": "user", "content": prompt}]
    try:
        result = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        )
        # apply_chat_template may return a BatchEncoding or a plain tensor
        if hasattr(result, "input_ids"):
            input_ids = result.input_ids
        else:
            input_ids = result
    except Exception:
        input_ids = tokenizer(prompt + "\n", return_tensors="pt").input_ids
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    return input_ids.to(device), input_ids.shape[1]


def generate_response(
    model, tokenizer, prompt: str, max_tokens: int,
    temperature: float, top_p: float, device: str,
) -> str:
    """Generate a response using chat template and return decoded text."""
    input_ids, prompt_len = _format_prompt(tokenizer, prompt, device)

    with torch.no_grad():
        gen = model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=max(0.3, temperature),
            top_p=top_p,
            top_k=50,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    response = tokenizer.decode(gen[0][prompt_len:], skip_special_tokens=True)
    return response.strip()


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log.json")
    bank_path = out_path.with_suffix(".bank.npz")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    # ── Load model ────────────────────────────────────────────────
    print(f"[GSG] Loading model: {args.model}")
    t0 = time.time()
    if args.transformers_src:
        sys.path.insert(0, str(Path(args.transformers_src).resolve()))
    tokenizer, model = load_tokenizer_and_model(
        args.model, torch_dtype, args.device,
        trust_remote_code=True,
        transformers_src=args.transformers_src,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[GSG] Model loaded in {time.time() - t0:.1f}s")

    # ── Locate decoder layers ────────────────────────────────────
    layers = locate_decoder_layers(model)
    n_layers = len(layers)
    n_modules = len({
        name.rsplit(".", 1)[0] for name, _ in layers[0].named_parameters()
    })
    sig_dim = n_layers * n_modules
    print(f"[GSG] {n_layers} layers × {n_modules} modules/layer = {sig_dim}-D signatures")
    print(f"[GSG] {len(SEED_PROMPTS)} seed prompts available")

    # ── Resume from checkpoint ────────────────────────────────────
    memory_bank = GradientMemoryBank(warmup=args.warmup)
    existing_count = 0
    all_stats: list[dict] = []

    if out_path.exists() and bank_path.exists():
        with open(out_path, "r") as f:
            existing_count = sum(1 for line in f if line.strip())
        bank_data = np.load(bank_path)
        for i in range(bank_data["signatures"].shape[0]):
            memory_bank.add(bank_data["signatures"][i])
        if log_path.exists():
            with open(log_path, "r") as f:
                all_stats = json.load(f)
        print(f"[GSG] Resuming from {existing_count} existing samples")

    start_idx = existing_count

    # Prepare prompt rotation
    prompt_cursor = start_idx % len(SEED_PROMPTS)

    # ── Generation loop ──────────────────────────────────────────
    remaining = args.n_samples - start_idx
    print(f"[GSG] Will generate {remaining} samples  "
          f"(warmup={args.warmup}, B={args.n_candidates})")
    print("=" * 78)

    for sample_idx in range(start_idx, args.n_samples):
        t_start = time.time()
        is_warmup = len(memory_bank) < args.warmup

        if is_warmup:
            # ── Phase 1: warmup ───────────────────────────────────
            prompt_id = prompt_cursor % len(SEED_PROMPTS)
            prompt_cursor += 1
            prompt = SEED_PROMPTS[prompt_id]

            text = generate_response(
                model, tokenizer, prompt, args.max_length,
                args.temperature, args.top_p, args.device,
            )
            sig, loss = compute_grad_for_text(
                model, tokenizer, text, layers, args.device, args.max_length,
            )
            if sig is None:
                sig = np.zeros(sig_dim)
                loss = 0.0

            div_before = memory_bank.diversity(sig)
            memory_bank.add(sig)
            ent = signature_entropy(sig)

            stats = {
                "final_score": ent * div_before,
                "final_loss": loss,
                "final_entropy": ent,
                "final_diversity": div_before,
                "prompt_id": prompt_id,
                "phase": "warmup",
            }

        else:
            # ── Phase 2: guided generation ────────────────────────
            prompt_pool = list(range(len(SEED_PROMPTS)))
            cand_prompt_ids = random.sample(
                prompt_pool, min(args.n_candidates, len(prompt_pool)),
            )
            best_score = -1.0
            best_text, best_sig, best_loss = "", np.zeros(sig_dim), 0.0
            best_div, best_ent = 0.0, 0.0
            best_prompt_id = cand_prompt_ids[0]

            for ci, pid in enumerate(cand_prompt_ids):
                prompt = SEED_PROMPTS[pid]
                temp_c = args.temperature + 0.12 * (ci - (args.n_candidates - 1) / 2.0)
                temp_c = max(0.4, min(1.4, temp_c))

                cand_text = generate_response(
                    model, tokenizer, prompt, args.max_length,
                    temp_c, args.top_p, args.device,
                )
                if len(cand_text) < args.min_response_chars:
                    continue

                cand_sig, cand_loss = compute_grad_for_text(
                    model, tokenizer, cand_text, layers,
                    args.device, args.max_length,
                )
                if cand_sig is None:
                    continue

                score = memory_bank.online_score(cand_sig)
                if score > best_score:
                    best_score = score
                    best_text = cand_text
                    best_sig = cand_sig
                    best_loss = cand_loss
                    best_div = memory_bank.diversity(cand_sig)
                    best_ent = signature_entropy(cand_sig)
                    best_prompt_id = pid

            text, sig, loss = best_text, best_sig, best_loss
            memory_bank.add(sig)

            stats = {
                "final_score": best_score,
                "final_loss": loss,
                "final_entropy": best_ent,
                "final_diversity": best_div,
                "prompt_id": best_prompt_id,
                "phase": "guided",
            }

        elapsed = time.time() - t_start
        stats["sample_idx"] = sample_idx
        stats["elapsed_sec"] = elapsed
        stats["text_len"] = len(text)
        stats["text_preview"] = text[:100].replace("\n", " ")
        all_stats.append(stats)

        # Append to output
        with open(out_path, "a") as f:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

        phase_tag = "W" if is_warmup else "G"
        print(f"  [{sample_idx + 1:>3d}/{args.n_samples}][{phase_tag}] "
              f"loss={loss:.3f}  ent={stats['final_entropy']:.4f}  "
              f"div={stats['final_diversity']:.4f}  "
              f"OGS={stats['final_score']:.4f}  "
              f"bank={len(memory_bank)}  "
              f"time={elapsed:.1f}s  len={len(text):>5d}  "
              f"p={stats['prompt_id']:>2d}  "
              f"\"{text[:50].replace(chr(10), ' ')}…\"")

        # Periodic checkpoint + baseline refresh
        if (sample_idx + 1) % args.save_every == 0:
            memory_bank.refresh_baseline()
            sigs = np.array(memory_bank.signatures)
            np.savez_compressed(bank_path, signatures=sigs)
            with open(log_path, "w") as f:
                json.dump(all_stats, f, indent=1)
            print(f"  [CKPT] Saved {sample_idx + 1} samples, baseline refreshed")

    # ── Final save ───────────────────────────────────────────────
    sigs = np.array(memory_bank.signatures)
    np.savez_compressed(bank_path, signatures=sigs)
    with open(log_path, "w") as f:
        json.dump(all_stats, f, indent=1)

    print("=" * 78)
    print(f"[GSG] Complete. {args.n_samples} samples → {out_path}")

    if all_stats:
        ent_vals = [s["final_entropy"] for s in all_stats]
        div_vals = [s["final_diversity"] for s in all_stats]
        ogs_vals = [s["final_score"] for s in all_stats]
        loss_vals = [s["final_loss"] for s in all_stats]
        wu = [s for s in all_stats if s.get("phase") == "warmup"]
        gu = [s for s in all_stats if s.get("phase") != "warmup"]
        print(f"\n[GSG] Summary  (warmup={len(wu)}, guided={len(gu)}):")
        print(f"  Entropy:   mean={np.mean(ent_vals):.4f}  "
              f"[{np.min(ent_vals):.4f}, {np.max(ent_vals):.4f}]")
        print(f"  Diversity: mean={np.mean(div_vals):.4f}  "
              f"[{np.min(div_vals):.4f}, {np.max(div_vals):.4f}]")
        print(f"  OGS:       mean={np.mean(ogs_vals):.4f}  "
              f"[{np.min(ogs_vals):.4f}, {np.max(ogs_vals):.4f}]")
        print(f"  Loss:      mean={np.mean(loss_vals):.4f}  "
              f"[{np.min(loss_vals):.4f}, {np.max(loss_vals):.4f}]")
        if gu:
            g_div = [s["final_diversity"] for s in gu]
            print(f"  Guided div: mean={np.mean(g_div):.4f}  "
                  f"[{np.min(g_div):.4f}, {np.max(g_div):.4f}]")


if __name__ == "__main__":
    main()
