#!/usr/bin/env python3
"""
Compute **weight gradients** (∂L/∂W) for every linear module in each decoder
layer.  Unlike previous studies that captured *input* gradients (∂L/∂x),
this script directly inspects how the calibration loss flows into the
learnable parameters — the quantities that quantisation actually perturbs.

Output per (model, dataset):
  - Per-layer, per-module Frobenius-norm of weight gradient
  - Per-layer aggregated weight-gradient statistics
  - Per-sample × per-layer heatmap matrix (saved as .npz)

Usage:
  python compute_weight_gradients.py \
      --model /data01/home/chenzx/model/Qwen3-0.6B \
      --dataset gpqa:/path/to/gpqa_calib.json \
      --dataset gsm8k:/path/to/gsm8k_train_calib.json \
      --out-dir ../data/Qwen3-0.6B \
      --max-samples 128 --max-length 512 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# ── legacy model utilities ──────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers

EPS = 1e-12

# ── Linear module groups typical in Qwen / LLaMA-style models ──────
LINEAR_GROUPS = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp":  ("gate_proj", "up_proj", "down_proj"),
}
ALL_LINEAR_SUFFIXES = sum(LINEAR_GROUPS.values(), ())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Weight-gradient observation across decoder layers.")
    p.add_argument("--model", required=True, help="FP model path.")
    p.add_argument("--dataset", action="append", required=True,
                   help="name:path  (may be repeated).")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-samples", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--compute-spectral", action="store_true",
                   help="Also compute spectral norm (slow SVD).")
    return p.parse_args()


def parse_dataset_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for s in specs:
        if ":" not in s:
            raise ValueError(f"Bad spec '{s}', expected name:path")
        name, path = s.split(":", 1)
        out.append((name.strip(), Path(path).expanduser().resolve()))
    return out


def load_texts(path: Path) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            t = row.get("text", "")
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
    return texts


def normalized_entropy(values: np.ndarray) -> float:
    if values.size <= 1:
        return 0.0
    pos = np.clip(values.astype(np.float64), 0.0, None)
    total = pos.sum()
    if total < EPS:
        return 0.0
    p = np.clip(pos / total, EPS, None)
    ent = float(-(p * np.log(p)).sum())
    return ent / math.log(len(values))


def enumerate_linears(layer: nn.Module) -> dict[str, nn.Linear]:
    """Return {short_name: Linear} for all linear sub-modules in a decoder layer."""
    result: dict[str, nn.Linear] = {}
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear):
            short = name.split(".")[-1]
            result[short] = mod
    return result


# ── per-layer weight-gradient statistics ────────────────────────────
@dataclass
class LayerWGradStats:
    """Aggregated weight-gradient stats for one decoder layer on one sample."""
    layer_idx: int
    # per-module Frobenius norm of ∂L/∂W
    module_frob: dict[str, float] = field(default_factory=dict)
    # per-module spectral norm (largest singular value of grad)
    module_spectral: dict[str, float] = field(default_factory=dict)
    # per-module mean |∂L/∂W_ij|
    module_mean_abs: dict[str, float] = field(default_factory=dict)
    # aggregated
    total_frob: float = 0.0
    attn_frob: float = 0.0
    mlp_frob: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "module_frob": self.module_frob,
            "module_spectral": self.module_spectral,
            "module_mean_abs": self.module_mean_abs,
            "total_frob": self.total_frob,
            "attn_frob": self.attn_frob,
            "mlp_frob": self.mlp_frob,
        }


def collect_weight_grad_stats(layer: nn.Module, layer_idx: int,
                               compute_spectral: bool = False) -> LayerWGradStats:
    """Collect gradient statistics for all Linear sub-modules of one layer."""
    stats = LayerWGradStats(layer_idx=layer_idx)
    linears = enumerate_linears(layer)
    for short_name, linear in linears.items():
        w = linear.weight
        if w.grad is None:
            continue
        g = w.grad.detach().float()
        frob = float(g.norm().item())
        # spectral norm approximation: only compute if requested (slow SVD)
        if compute_spectral:
            with torch.no_grad():
                try:
                    if g.shape[0] <= 8192 and g.shape[1] <= 8192:
                        sv = torch.linalg.svdvals(g)
                        spectral = float(sv[0].item())
                    else:
                        spectral = float("nan")
                except Exception:
                    spectral = float("nan")
        else:
            spectral = float("nan")
        mean_abs = float(g.abs().mean().item())

        stats.module_frob[short_name] = frob
        stats.module_spectral[short_name] = spectral
        stats.module_mean_abs[short_name] = mean_abs

        # group aggregation
        stats.total_frob += frob ** 2
        if short_name in LINEAR_GROUPS["attn"]:
            stats.attn_frob += frob ** 2
        elif short_name in LINEAR_GROUPS["mlp"]:
            stats.mlp_frob += frob ** 2

    stats.total_frob = math.sqrt(max(stats.total_frob, 0.0))
    stats.attn_frob = math.sqrt(max(stats.attn_frob, 0.0))
    stats.mlp_frob = math.sqrt(max(stats.mlp_frob, 0.0))
    return stats


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dataset_specs = parse_dataset_specs(args.dataset)
    dtype = getattr(torch, args.dtype)

    print(f"[INFO] Loading model: {args.model}")
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model, dtype=dtype, device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    model.eval()
    # We need gradients for weights, so require_grad must be True (default for parameters)
    for p in model.parameters():
        p.requires_grad_(True)

    decoder_layers = locate_decoder_layers(model)
    num_layers = len(decoder_layers)
    print(f"[INFO] {num_layers} decoder layers detected.")

    # Get all linear module names in layer 0 for consistent ordering
    sample_linears = sorted(enumerate_linears(decoder_layers[0]).keys())
    print(f"[INFO] Linear modules per layer: {sample_linears}")

    for ds_name, ds_path in dataset_specs:
        print(f"\n{'='*60}")
        print(f"[DATASET] {ds_name}: {ds_path}")
        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)

        texts = load_texts(ds_path)[:args.max_samples]
        print(f"  {len(texts)} samples loaded.")

        # Accumulators:  sample × layer  for different metrics
        frob_matrix = []       # total Frobenius per layer
        attn_frob_matrix = []  # attn-only Frobenius
        mlp_frob_matrix = []   # mlp-only Frobenius
        # Per-module detail: module_name → sample × layer
        module_frob_maps: dict[str, list[list[float]]] = defaultdict(list)
        module_spectral_maps: dict[str, list[list[float]]] = defaultdict(list)
        module_mean_abs_maps: dict[str, list[list[float]]] = defaultdict(list)
        sample_losses: list[float] = []
        sample_tokens: list[int] = []

        for si, text in enumerate(texts):
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=args.max_length)
            ids = enc["input_ids"].to(args.device)
            attn_mask = enc.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(args.device)
            if ids.shape[1] < 2:
                continue

            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, attention_mask=attn_mask, labels=ids, use_cache=False)
            loss = out.loss
            loss.backward()

            row_frob, row_attn, row_mlp = [], [], []
            row_module_frob: dict[str, list[float]] = defaultdict(list)
            row_module_spectral: dict[str, list[float]] = defaultdict(list)
            row_module_mean_abs: dict[str, list[float]] = defaultdict(list)

            for li, layer in enumerate(decoder_layers):
                st = collect_weight_grad_stats(layer, li, compute_spectral=args.compute_spectral)
                row_frob.append(st.total_frob)
                row_attn.append(st.attn_frob)
                row_mlp.append(st.mlp_frob)
                for mn in sample_linears:
                    row_module_frob[mn].append(st.module_frob.get(mn, 0.0))
                    row_module_spectral[mn].append(st.module_spectral.get(mn, float("nan")))
                    row_module_mean_abs[mn].append(st.module_mean_abs.get(mn, 0.0))

            frob_matrix.append(row_frob)
            attn_frob_matrix.append(row_attn)
            mlp_frob_matrix.append(row_mlp)
            for mn in sample_linears:
                module_frob_maps[mn].append(row_module_frob[mn])
                module_spectral_maps[mn].append(row_module_spectral[mn])
                module_mean_abs_maps[mn].append(row_module_mean_abs[mn])
            sample_losses.append(float(loss.detach().float().item()))
            sample_tokens.append(int(ids.shape[1]))

            if (si + 1) % 16 == 0 or si == len(texts) - 1:
                print(f"  [{si+1}/{len(texts)}] loss={sample_losses[-1]:.4f}, "
                      f"tokens={sample_tokens[-1]}")

        n_samples = len(frob_matrix)
        if n_samples == 0:
            print(f"  [WARN] No valid samples for {ds_name}, skipping.")
            continue

        # Convert to arrays
        frob_mat = np.array(frob_matrix, dtype=np.float64)       # (S, L)
        attn_frob_mat = np.array(attn_frob_matrix, dtype=np.float64)
        mlp_frob_mat = np.array(mlp_frob_matrix, dtype=np.float64)

        # Derived aggregate metrics
        mean_frob = frob_mat.mean(axis=0)           # (L,)
        std_frob = frob_mat.std(axis=0)
        cv_frob = std_frob / np.clip(mean_frob, EPS, None)

        # Log-scale for heatmap (more interpretable)
        log_frob_mat = np.log(np.clip(frob_mat, EPS, None))
        mean_log_frob = log_frob_mat.mean(axis=0)
        std_log_frob = log_frob_mat.std(axis=0)

        # Normalized share: what fraction of total gradient each layer gets
        total_per_sample = frob_mat.sum(axis=1, keepdims=True)
        share_mat = frob_mat / np.clip(total_per_sample, EPS, None)  # (S, L)
        mean_share = share_mat.mean(axis=0)

        # Layer entropy per sample
        layer_entropies = np.array([normalized_entropy(share_mat[i]) for i in range(n_samples)])

        # Attn vs MLP ratio per layer
        attn_mlp_ratio = attn_frob_mat / np.clip(mlp_frob_mat, EPS, None)

        # Save raw data
        save_dict = {
            "frob_matrix": frob_mat,
            "attn_frob_matrix": attn_frob_mat,
            "mlp_frob_matrix": mlp_frob_mat,
            "log_frob_matrix": log_frob_mat,
            "share_matrix": share_mat,
            "mean_frob": mean_frob,
            "std_frob": std_frob,
            "cv_frob": cv_frob,
            "mean_log_frob": mean_log_frob,
            "std_log_frob": std_log_frob,
            "mean_share": mean_share,
            "layer_entropies": layer_entropies,
            "attn_mlp_ratio": attn_mlp_ratio,
            "sample_losses": np.array(sample_losses),
            "sample_tokens": np.array(sample_tokens),
        }
        # Per-module detail
        for mn in sample_linears:
            save_dict[f"module_{mn}_frob"] = np.array(module_frob_maps[mn], dtype=np.float64)
            save_dict[f"module_{mn}_spectral"] = np.array(module_spectral_maps[mn], dtype=np.float64)
            save_dict[f"module_{mn}_mean_abs"] = np.array(module_mean_abs_maps[mn], dtype=np.float64)

        np.savez_compressed(ds_dir / "weight_gradients.npz", **save_dict)

        # Human-readable summary
        summary = {
            "dataset": ds_name,
            "model": args.model,
            "num_samples": n_samples,
            "num_layers": num_layers,
            "linear_modules": sample_linears,
            "mean_loss": float(np.mean(sample_losses)),
            "std_loss": float(np.std(sample_losses)),
            "mean_layer_entropy": float(layer_entropies.mean()),
            "std_layer_entropy": float(layer_entropies.std()),
            "mean_total_wgrad_frob": float(frob_mat.sum(axis=1).mean()),
            "mean_frob_per_layer": mean_frob.tolist(),
            "std_frob_per_layer": std_frob.tolist(),
            "cv_frob_per_layer": cv_frob.tolist(),
            "mean_share_per_layer": mean_share.tolist(),
            "mean_attn_frob_per_layer": attn_frob_mat.mean(axis=0).tolist(),
            "mean_mlp_frob_per_layer": mlp_frob_mat.mean(axis=0).tolist(),
        }
        with (ds_dir / "summary.json").open("w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"  [DONE] {ds_name}: mean_loss={summary['mean_loss']:.4f}, "
              f"mean_layer_ent={summary['mean_layer_entropy']:.4f}")

    print("\n[COMPLETE] All datasets processed.")


if __name__ == "__main__":
    main()
