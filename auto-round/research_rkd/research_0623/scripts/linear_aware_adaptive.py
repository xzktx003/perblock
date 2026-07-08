"""RLAS: Recurrence-position ALS + Gate-Outlier LALW for Qwen3.5 GatedDeltaNet."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

LAYER_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

LINEAR_ATTN_WEIGHT_MARKERS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.conv1d",
    "linear_attn.out_proj",
)
FULL_ATTN_WEIGHT_MARKERS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)


def extract_layer_index(name: str) -> int | None:
    match = LAYER_KEY_RE.search(name)
    return int(match.group(1)) if match else None


def canonical_block_key(layer_idx: int, prefix: str = "model.layers") -> str:
    return f"{prefix}.{layer_idx}"


def block_names_match(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    ia, ib = extract_layer_index(a), extract_layer_index(b)
    return ia is not None and ia == ib


def load_layer_types(model_path: str) -> dict[int, str]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = list(getattr(text_cfg, "layer_types", []))
    if not layer_types:
        layer_types = ["full_attention"] * int(getattr(text_cfg, "num_hidden_layers", 0))
    return {i: layer_types[i] for i in range(len(layer_types))}


class _OnlineMoments:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.m4 = 0.0
        self.outliers = 0
        self._sigma = 0.0

    def update(self, arr: np.ndarray):
        if arr.size == 0:
            return
        arr = arr.astype(np.float64, copy=False)
        batch_n = arr.size
        batch_mean = float(arr.mean())
        batch_var = float(arr.var()) if batch_n > 1 else 0.0
        batch_m4 = float(((arr - batch_mean) ** 4).mean())

        if self.n == 0:
            self.n = batch_n
            self.mean = batch_mean
            self.m2 = batch_var * batch_n
            self.m4 = batch_m4 * batch_n
        else:
            delta = batch_mean - self.mean
            total = self.n + batch_n
            self.mean += delta * batch_n / total
            self.m2 += batch_var * batch_n + delta * delta * self.n * batch_n / total
            self.m4 += batch_m4 * batch_n
            self.n = total

        self._sigma = (self.m2 / max(self.n, 1)) ** 0.5
        if self._sigma > 0:
            self.outliers += int((np.abs(arr) > 3 * self._sigma).sum())

    def kurtosis(self) -> float:
        var = self.m2 / max(self.n, 1)
        if var <= 0:
            return 0.0
        return float((self.m4 / max(self.n, 1)) / (var**2 + 1e-12))

    def outlier_ratio(self) -> float:
        return float(self.outliers / max(self.n, 1))


def compute_structure_stats(model) -> dict[str, Any]:
    buckets: dict[str, dict[str, _OnlineMoments]] = {}

    for name, param in model.named_parameters():
        if "weight" not in name or extract_layer_index(name) is None:
            continue
        layer_idx = extract_layer_index(name)
        key = canonical_block_key(layer_idx)
        if key not in buckets:
            buckets[key] = {
                "block": _OnlineMoments(),
                "token_mixer": _OnlineMoments(),
            }
        flat = param.data.detach().flatten().float().cpu().numpy()
        buckets[key]["block"].update(flat)
        if any(m in name for m in LINEAR_ATTN_WEIGHT_MARKERS) or any(
            m in name for m in FULL_ATTN_WEIGHT_MARKERS
        ):
            buckets[key]["token_mixer"].update(flat)

    stats: dict[str, Any] = {}
    for key, parts in buckets.items():
        block_m = parts["block"]
        tm_m = parts["token_mixer"] if parts["token_mixer"].n else block_m
        stats[key] = {
            "layer_idx": extract_layer_index(key),
            "kurtosis_block": block_m.kurtosis(),
            "kurtosis_token_mixer": tm_m.kurtosis(),
            "outlier_ratio_block": block_m.outlier_ratio(),
            "outlier_ratio_token_mixer": tm_m.outlier_ratio(),
        }
    return stats


def compute_baseline_lalw(stats: dict[str, Any], beta: float = 0.5) -> dict[str, dict]:
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    kurtoses = np.array([stats[k]["kurtosis_block"] for k in layers])
    outliers = np.array([stats[k]["outlier_ratio_block"] for k in layers])
    kappa_mean = kurtoses.mean()
    r_mean = outliers.mean() + 1e-12
    difficulty = (kurtoses / kappa_mean) * (1 + beta * outliers / r_mean)
    d_mean = difficulty.mean()
    alpha = difficulty / d_mean

    out = {}
    for i, key in enumerate(layers):
        out[key] = {
            "alpha_weight": float(alpha[i]),
            "difficulty_score": float(difficulty[i]),
            "kurtosis": float(kurtoses[i]),
        }
    return out


def compute_baseline_als(stats: dict[str, Any], percentile: float | None = None) -> tuple[dict, float]:
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    kurtoses = [stats[k]["kurtosis_block"] for k in layers]
    thresh = float(np.percentile(kurtoses, (percentile or 0.5) * 100))
    selection = {}
    for key in layers:
        k = stats[key]["kurtosis_block"]
        selection[key] = {
            "loss_type": "huber" if k > thresh else "mse",
            "kurtosis": k,
            "threshold": thresh,
        }
    return selection, thresh


def compute_rlas_lalw(
    stats: dict[str, Any],
    layer_types: dict[int, str],
    beta: float = 0.5,
) -> dict[str, dict]:
    """GO-LALW: amplify linear-attention layers by token-mixer outlier ratio."""
    base = compute_baseline_lalw(stats, beta=beta)
    linear_keys = [k for k in base if layer_types.get(stats[k]["layer_idx"]) == "linear_attention"]
    outlier_tm = np.array([stats[k]["outlier_ratio_token_mixer"] for k in linear_keys])
    outlier_mean = outlier_tm.mean() + 1e-12

    out = {}
    for key, info in base.items():
        idx = stats[key]["layer_idx"]
        alpha = info["alpha_weight"]
        phi = 1.0
        if layer_types.get(idx) == "linear_attention":
            phi = 1.0 + beta * (stats[key]["outlier_ratio_token_mixer"] / outlier_mean)
            alpha *= phi
        out[key] = {
            **info,
            "alpha_weight": float(alpha),
            "amplification_phi": float(phi),
        }

    layers = sorted(out.keys(), key=lambda k: stats[k]["layer_idx"])
    alphas = np.array([out[k]["alpha_weight"] for k in layers])
    alphas = alphas / alphas.mean()
    for i, key in enumerate(layers):
        out[key]["alpha_weight"] = float(alphas[i])
    return out


def compute_rlas_als(
    stats: dict[str, Any],
    layer_types: dict[int, str],
    percentile: float | None = None,
) -> tuple[dict, float]:
    """RP-ALS: all linear-attention layers use recurrence_norm_cos; full layers keep block κ ALS."""
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    block_kurtoses = [stats[k]["kurtosis_block"] for k in layers]
    thresh = float(np.percentile(block_kurtoses, (percentile or 0.5) * 100))

    selection = {}
    for key in layers:
        idx = stats[key]["layer_idx"]
        ltype = layer_types.get(idx, "full_attention")
        if ltype == "linear_attention":
            selection[key] = {
                "loss_type": "recurrence_norm_cos",
                "kurtosis": stats[key]["kurtosis_block"],
                "outlier_ratio_token_mixer": stats[key]["outlier_ratio_token_mixer"],
                "threshold": thresh,
                "layer_type": ltype,
                "reason": "linear_attn_recurrence_path",
            }
        else:
            k = stats[key]["kurtosis_block"]
            selection[key] = {
                "loss_type": "huber" if k > thresh else "mse",
                "kurtosis": k,
                "threshold": thresh,
                "layer_type": ltype,
                "reason": "full_attn_block_kurtosis",
            }
    return selection, thresh


def is_chain_exit_layer(layer_idx: int, layer_types: dict[int, str]) -> bool:
    return layer_types.get(layer_idx) == "linear_attention" and layer_idx % 4 == 2


TAIL_LINEAR_LAYERS = frozenset({28, 29, 30})


def compute_cals_lalw(
    stats: dict[str, Any],
    layer_types: dict[int, str],
    beta: float = 0.5,
    tail_boost: float = 1.25,
) -> dict[str, dict]:
    """CE-LALW: boost chain-exit linear layers (L%4==2) and tail segment L28-30."""
    base = compute_baseline_lalw(stats, beta=beta)
    tm_k = np.array(
        [
            stats[k]["kurtosis_token_mixer"]
            for k in base
            if layer_types.get(stats[k]["layer_idx"]) == "linear_attention"
        ]
    )
    tm_mean = tm_k.mean() + 1e-12

    out = {}
    for key, info in base.items():
        idx = stats[key]["layer_idx"]
        alpha = info["alpha_weight"]
        phi = 1.0
        if is_chain_exit_layer(idx, layer_types):
            phi = 1.0 + beta * (stats[key]["kurtosis_token_mixer"] / tm_mean)
            alpha *= phi
        if idx in TAIL_LINEAR_LAYERS:
            alpha *= tail_boost
        out[key] = {
            **info,
            "alpha_weight": float(alpha),
            "amplification_phi": float(phi),
            "is_chain_exit": is_chain_exit_layer(idx, layer_types),
            "is_tail_segment": idx in TAIL_LINEAR_LAYERS,
        }

    layers = sorted(out.keys(), key=lambda k: stats[k]["layer_idx"])
    alphas = np.array([out[k]["alpha_weight"] for k in layers])
    alphas = alphas / alphas.mean()
    for i, key in enumerate(layers):
        out[key]["alpha_weight"] = float(alphas[i])
    return out


def compute_cals_als(
    stats: dict[str, Any],
    layer_types: dict[int, str],
    percentile: float | None = None,
) -> tuple[dict, float]:
    """CE-ALS: chain-exit linear layers use norm+cos; others keep 0617 block-κ ALS."""
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    block_kurtoses = [stats[k]["kurtosis_block"] for k in layers]
    thresh = float(np.percentile(block_kurtoses, (percentile or 0.5) * 100))

    selection = {}
    for key in layers:
        idx = stats[key]["layer_idx"]
        ltype = layer_types.get(idx, "full_attention")
        if is_chain_exit_layer(idx, layer_types):
            selection[key] = {
                "loss_type": "chain_exit_norm_cos",
                "kurtosis": stats[key]["kurtosis_block"],
                "kurtosis_token_mixer": stats[key]["kurtosis_token_mixer"],
                "threshold": thresh,
                "layer_type": ltype,
                "reason": "chain_exit_before_full_attn",
            }
        elif ltype == "linear_attention":
            k = stats[key]["kurtosis_block"]
            selection[key] = {
                "loss_type": "huber" if k > thresh else "mse",
                "kurtosis": k,
                "threshold": thresh,
                "layer_type": ltype,
                "reason": "linear_inner_segment_baseline_als",
            }
        else:
            k = stats[key]["kurtosis_block"]
            selection[key] = {
                "loss_type": "huber" if k > thresh else "mse",
                "kurtosis": k,
                "threshold": thresh,
                "layer_type": ltype,
                "reason": "full_attn_block_kurtosis",
            }
    return selection, thresh


# Primary method for quantize (replaces RLAS/TLAS)
compute_tlas_lalw = compute_cals_lalw
compute_tlas_als = compute_cals_als


def build_analysis(
    model_path: str,
    model,
    *,
    beta: float = 0.5,
    als_kappa_percentile: float | None = None,
) -> dict[str, Any]:
    layer_types = load_layer_types(model_path)
    stats = compute_structure_stats(model)
    baseline_lalw = compute_baseline_lalw(stats, beta=beta)
    baseline_als, baseline_thresh = compute_baseline_als(stats, percentile=als_kappa_percentile)
    cals_lalw = compute_cals_lalw(stats, layer_types, beta=beta)
    cals_als, cals_thresh = compute_cals_als(stats, layer_types, percentile=als_kappa_percentile)
    rlas_lalw = compute_rlas_lalw(stats, layer_types, beta=beta)
    rlas_als, rlas_thresh = compute_rlas_als(stats, layer_types, percentile=als_kappa_percentile)

    return {
        "model": model_path,
        "method": "CALS",
        "layer_types": layer_types,
        "structure_stats": stats,
        "baseline_lalw_weights": baseline_lalw,
        "baseline_als_selection": baseline_als,
        "baseline_als_threshold": baseline_thresh,
        "cals_lalw_weights": cals_lalw,
        "cals_als_selection": cals_als,
        "cals_als_threshold": cals_thresh,
        "rlas_lalw_weights": rlas_lalw,
        "rlas_als_selection": rlas_als,
        "rlas_als_threshold": rlas_thresh,
        "tlas_lalw_weights": cals_lalw,
        "tlas_als_selection": cals_als,
        "config": {
            "beta": beta,
            "als_kappa_percentile": als_kappa_percentile,
            "tail_boost": 1.25,
            "chain_exit_rule": "linear_attention and layer_idx % 4 == 2",
        },
    }


def save_analysis(path: str | Path, analysis: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")
