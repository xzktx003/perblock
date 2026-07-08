#!/usr/bin/env python3
"""
HAAC — Hessian-Aware Adversarial Coverage utilities.

Implements per-layer gradient-direction coverage with adversarial
(worst-layer-first) greedy selection.  Reuses model_utils from the
research-20260406 legacy scripts and the quantisation-noise prior
estimator from PWRGC (research-20260410).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ── paths -----------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
PWRGC_SCRIPT_DIR = RESEARCH_ROOT / "research-20260410" / "scripts"

for _p in (LEGACY_SCRIPT_DIR, PWRGC_SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_utils import load_tokenizer_and_model, locate_decoder_layers

EPS = 1e-12


# =====================================================================
# Data classes
# =====================================================================
@dataclass(slots=True)
class HAACFeatures:
    """Feature container for a single calibration candidate."""
    text: str
    source: str
    candidate_id: int
    token_count: int
    length_utilization: float
    mean_logprob: float
    loss: float
    total_strength: float
    log_strength: float
    layer_entropy_norm: float
    token_entropy_norm: float
    quality_score: float
    # per-layer gradient direction projections  (L × projection_dim)
    layer_directions: list[list[float]]
    # per-layer gradient strengths
    layer_strengths: list[float]
    # aggregated feature (for backward-compat summary)
    feature_vector: list[float]

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "HAACFeatures":
        return cls(
            text=str(payload["text"]),
            source=str(payload["source"]),
            candidate_id=int(payload["candidate_id"]),
            token_count=int(payload["token_count"]),
            length_utilization=float(payload["length_utilization"]),
            mean_logprob=float(payload["mean_logprob"]),
            loss=float(payload["loss"]),
            total_strength=float(payload["total_strength"]),
            log_strength=float(payload["log_strength"]),
            layer_entropy_norm=float(payload["layer_entropy_norm"]),
            token_entropy_norm=float(payload["token_entropy_norm"]),
            quality_score=float(payload["quality_score"]),
            layer_directions=[[float(v) for v in row] for row in payload["layer_directions"]],
            layer_strengths=[float(v) for v in payload["layer_strengths"]],
            feature_vector=[float(v) for v in payload["feature_vector"]],
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "candidate_id": self.candidate_id,
            "token_count": self.token_count,
            "length_utilization": self.length_utilization,
            "mean_logprob": self.mean_logprob,
            "loss": self.loss,
            "total_strength": self.total_strength,
            "log_strength": self.log_strength,
            "layer_entropy_norm": self.layer_entropy_norm,
            "token_entropy_norm": self.token_entropy_norm,
            "quality_score": self.quality_score,
            "layer_directions": self.layer_directions,
            "layer_strengths": self.layer_strengths,
            "feature_vector": self.feature_vector,
        }


# =====================================================================
# Basic helpers (shared with pwrgc_utils)
# =====================================================================
def normalize_vector(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n > EPS else np.zeros_like(v)


def normalized_entropy(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    pos = np.clip(values.astype(np.float64), 0.0, None)
    total = float(pos.sum())
    if total < EPS:
        return 0.0
    probs = np.clip(pos / total, EPS, None)
    ent = float(-(probs * np.log(probs)).sum())
    return float(ent / math.log(len(values))) if len(values) > 1 else 0.0


def logdet_score(features: np.ndarray, prior: float) -> float:
    if features.size == 0:
        return 0.0
    gram = features.T @ features + np.eye(features.shape[1], dtype=np.float64) * max(prior, EPS)
    sign, val = np.linalg.slogdet(gram)
    return float(val) if sign > 0 else float("-inf")


def mean_pairwise_cosine(features: np.ndarray) -> float:
    if features.shape[0] < 2:
        return 1.0
    normed = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), EPS, None)
    cos = normed @ normed.T
    upper = cos[np.triu_indices_from(cos, k=1)]
    return float(upper.mean()) if upper.size else 1.0


def source_entropy(sources: list[str]) -> float:
    if not sources:
        return 0.0
    counts: dict[str, int] = {}
    for s in sources:
        counts[s] = counts.get(s, 0) + 1
    return normalized_entropy(np.array(list(counts.values()), dtype=np.float64))


def binned_profile(values: np.ndarray, bins: int) -> np.ndarray:
    if bins <= 0 or values.size == 0:
        return np.zeros(max(bins, 0), dtype=np.float64)
    edges = np.linspace(0, values.size, bins + 1, dtype=np.int64)
    out = np.zeros(bins, dtype=np.float64)
    for i in range(bins):
        s, e = int(edges[i]), int(edges[i + 1])
        out[i] = float(values[s:e].mean()) if e > s else float(values[min(s, values.size - 1)])
    return out


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# =====================================================================
# Model & prior utilities
# =====================================================================
def load_model_bundle(model_path: str, dtype: torch.dtype, device: str,
                      trust_remote_code: bool = False,
                      transformers_src: str | None = None):
    tok, model = load_tokenizer_and_model(
        model_path=model_path, dtype=dtype, device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    model.eval()
    return tok, model


def resolve_hidden_size(model: nn.Module, decoder_layers: list[nn.Module]) -> int:
    cfg = getattr(model, "config", None)
    for attr_chain in [
        lambda c: getattr(c, "hidden_size", None),
        lambda c: getattr(getattr(c, "text_config", None), "hidden_size", None),
        lambda c: getattr(getattr(c, "language_config", None), "hidden_size", None),
    ]:
        if cfg is not None:
            val = attr_chain(cfg)
            if isinstance(val, int) and val > 0:
                return val
    for m in decoder_layers[0].modules():
        if isinstance(m, nn.Linear) and m.out_features > 0:
            return int(m.out_features)
    raise RuntimeError("Cannot resolve hidden_size")


def build_projection_matrix(hidden_size: int, proj_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((hidden_size, proj_dim), dtype=np.float64)
    M /= math.sqrt(max(hidden_size, 1))
    return M


def estimate_row_quant_noise(linear: nn.Linear, group_size: int, bits: int) -> np.ndarray:
    W = linear.weight.detach().float().cpu().numpy().astype(np.float64, copy=False)
    out_f, in_f = W.shape
    if in_f <= 0:
        return np.zeros(out_f, dtype=np.float64)
    levels = max((2 ** (bits - 1)) - 1, 1)
    noise = np.zeros(out_f, dtype=np.float64)
    gs = max(group_size, 1)
    for start in range(0, in_f, gs):
        end = min(start + gs, in_f)
        blk = W[:, start:end]
        scales = np.max(np.abs(blk), axis=1) / levels
        noise += (blk.shape[1] / in_f) * (scales ** 2) / 12.0
    return noise


def _iter_residual_output_linears(layer: nn.Module, hidden_size: int):
    preferred = ("o_proj", "down_proj", "out_proj")
    pref, fall = [], []
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == hidden_size:
            fall.append((name, mod))
            if name.endswith(preferred):
                pref.append((name, mod))
    return pref or fall


def build_layer_channel_priors(decoder_layers, hidden_size, group_size, bits):
    priors, summaries = [], []
    for idx, layer in enumerate(decoder_layers):
        modules = _iter_residual_output_linears(layer, hidden_size)
        if not modules:
            p = np.ones(hidden_size, dtype=np.float64)
        else:
            p = np.zeros(hidden_size, dtype=np.float64)
            for _, mod in modules:
                p += estimate_row_quant_noise(mod, group_size, bits)
            p = np.maximum(p, EPS)
        priors.append(p)
        summaries.append({
            "layer_index": idx,
            "prior_mean": float(p.mean()),
            "prior_max": float(p.max()),
            "prior_min": float(p.min()),
        })
    return priors, summaries


def build_layer_quant_weights(decoder_layers, hidden_size, group_size, bits):
    """Estimate per-layer quantisation noise magnitude gamma_l."""
    priors, _ = build_layer_channel_priors(decoder_layers, hidden_size, group_size, bits)
    gammas = np.array([float(p.sum()) for p in priors], dtype=np.float64)
    total = gammas.sum()
    if total > EPS:
        gammas /= total
    else:
        gammas = np.ones(len(priors), dtype=np.float64) / len(priors)
    return gammas, priors


# =====================================================================
# Gradient capture — per-layer directions
# =====================================================================
class HAACGradientCapture:
    """Backward-hook based capture that stores per-layer projected
    gradient directions (not just scalar strength)."""

    def __init__(self, decoder_layers, layer_priors, projection_dim, seed, device):
        self.num_layers = L = len(decoder_layers)
        assert len(layer_priors) == L
        self.projection_dim = projection_dim
        self.sqrt_prior_shapes = []
        self.projection_mats = []
        self.layer_strengths = [0.0] * L
        self.layer_directions = [np.zeros(projection_dim, dtype=np.float64) for _ in range(L)]
        self.token_profile = None
        self.hooks = []

        for li, prior in enumerate(layer_priors):
            mass = max(float(prior.mean()), EPS)
            shape = prior / mass
            sqrt_shape = torch.tensor(np.sqrt(np.maximum(shape, EPS)),
                                      dtype=torch.float32, device=device)
            proj = torch.tensor(build_projection_matrix(prior.shape[0], projection_dim, seed + li),
                                dtype=torch.float32, device=device)
            self.sqrt_prior_shapes.append(sqrt_shape)
            self.projection_mats.append(proj)
            self.hooks.append(decoder_layers[li].register_full_backward_hook(self._make_hook(li)))

    def reset(self):
        self.layer_strengths = [0.0] * self.num_layers
        self.layer_directions = [np.zeros(self.projection_dim, dtype=np.float64)
                                 for _ in range(self.num_layers)]
        self.token_profile = None

    def close(self):
        for h in self.hooks:
            h.remove()

    def _make_hook(self, li):
        sqrt_shape = self.sqrt_prior_shapes[li]
        proj = self.projection_mats[li]

        def fn(_mod, _gi, go):
            grad = go[0] if go else None
            if grad is None:
                return
            g = grad.detach()[0].float()           # (T, h)
            wg = g * sqrt_shape.unsqueeze(0)       # weighted
            self.layer_strengths[li] = float(wg.pow(2).sum().item())
            mean_g = wg.mean(dim=0)                # (h,)
            pv = mean_g @ proj                     # (p,)
            self.layer_directions[li] = normalize_vector(
                pv.detach().cpu().numpy().astype(np.float64, copy=False)
            )
            if li == 0:
                self.token_profile = torch.linalg.vector_norm(wg, dim=1).detach().cpu().numpy()
        return fn


# =====================================================================
# Feature computation
# =====================================================================
def compute_haac_features(
    model, tokenizer, decoder_layers, capture: HAACGradientCapture,
    row: dict, max_length: int, position_bins: int,
    layer_weight: float, response_weight: float,
    position_weight: float, scalar_weight: float,
) -> HAACFeatures | None:
    enc = tokenizer(row["text"], return_tensors="pt", truncation=True,
                    max_length=max_length, add_special_tokens=True)
    ids = enc["input_ids"].to(next(model.parameters()).device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(ids.device)
    if ids.shape[1] < 4:
        return None

    capture.reset()
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, attention_mask=attn, labels=ids, use_cache=False)
    logits = out.logits.detach().float()
    loss = out.loss
    loss.backward()

    ls_arr = np.asarray(capture.layer_strengths, dtype=np.float64)
    total_s = float(ls_arr.sum())
    log_s = float(math.log1p(max(total_s, 0.0)))
    layer_ent = normalized_entropy(ls_arr)

    tp = capture.token_profile
    if tp is None:
        raise RuntimeError("Token profile not captured")
    if tp.size > 1:
        tp = tp[1:]
    tok_ent = normalized_entropy(tp.astype(np.float64, copy=False))

    lp = F.log_softmax(logits[:, :-1, :], dim=-1)
    tgt = ids[:, 1:].detach().cpu()
    tok_lp = lp.cpu().gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    mean_lp = float(tok_lp.mean().item())

    lu = float(min(ids.shape[1] / max(max_length, 1), 1.0))
    Q = float(max(log_s * layer_ent, EPS) * math.sqrt(max(tok_ent, EPS) * max(lu, EPS)))

    # aggregated feature (for summary / backward compat)
    layer_feat = normalize_vector(np.log1p(ls_arr))
    shares = ls_arr / max(total_s, EPS)
    resp_segs = [math.sqrt(max(float(shares[i]), 0.0)) * capture.layer_directions[i]
                 for i in range(capture.num_layers)]
    resp_feat = normalize_vector(np.concatenate(resp_segs, dtype=np.float64))
    pos_feat = normalize_vector(np.log1p(binned_profile(tp.astype(np.float64), position_bins)))
    scalar_feat = normalize_vector(np.asarray([log_s, layer_ent, tok_ent, lu, mean_lp, Q], dtype=np.float64))
    combined = np.concatenate([
        layer_weight * layer_feat,
        response_weight * resp_feat,
        position_weight * pos_feat,
        scalar_weight * scalar_feat,
    ])
    fv = normalize_vector(combined)

    return HAACFeatures(
        text=row["text"], source=str(row["source"]),
        candidate_id=int(row["candidate_id"]),
        token_count=int(ids.shape[1]),
        length_utilization=lu, mean_logprob=mean_lp,
        loss=float(loss.detach().float().item()),
        total_strength=total_s, log_strength=log_s,
        layer_entropy_norm=layer_ent, token_entropy_norm=tok_ent,
        quality_score=Q,
        layer_directions=[d.tolist() for d in capture.layer_directions],
        layer_strengths=ls_arr.tolist(),
        feature_vector=fv.tolist(),
    )


def score_rows(model, tokenizer, rows, *, max_length, projection_dim,
               position_bins, seed, group_size, bits,
               layer_weight, response_weight, position_weight, scalar_weight):
    dlayers = locate_decoder_layers(model)
    hs = resolve_hidden_size(model, dlayers)
    priors, prior_summary = build_layer_channel_priors(dlayers, hs, group_size, bits)
    capture = HAACGradientCapture(dlayers, priors, projection_dim, seed,
                                  next(model.parameters()).device)
    scored: list[HAACFeatures] = []
    total = len(rows)
    try:
        for idx, row in enumerate(rows):
            if (idx + 1) % 50 == 0 or idx == 0 or (idx + 1) == total:
                print(f"  Scoring {idx+1}/{total} ({(idx+1)/max(total,1)*100:.1f}%)", flush=True)
            feat = compute_haac_features(
                model, tokenizer, dlayers, capture, row,
                max_length=max_length, position_bins=position_bins,
                layer_weight=layer_weight, response_weight=response_weight,
                position_weight=position_weight, scalar_weight=scalar_weight,
            )
            if feat is not None:
                scored.append(feat)
    finally:
        capture.close()
    return scored, prior_summary


# =====================================================================
# HAAC greedy selection — adversarial layer coverage
# =====================================================================
def greedy_haac_select(
    scored: list[HAACFeatures],
    select_size: int,
    prior: float,
    layer_gammas: np.ndarray | None = None,
    spectral_lambda: float = 0.5,
) -> tuple[list[HAACFeatures], list[dict[str, Any]]]:
    """Greedy selection with per-layer logdet and adversarial (min-layer) criterion."""
    if not scored:
        raise RuntimeError("Empty candidate list")

    num_layers = len(scored[0].layer_directions)
    pdim = len(scored[0].layer_directions[0])

    if layer_gammas is None:
        layer_gammas = np.ones(num_layers, dtype=np.float64) / num_layers
    layer_gammas = np.asarray(layer_gammas, dtype=np.float64)

    # per-layer inverse matrices
    a_invs = [np.eye(pdim, dtype=np.float64) / max(prior, EPS) for _ in range(num_layers)]
    # per-layer current logdet values
    logdets = np.zeros(num_layers, dtype=np.float64)

    selected: list[HAACFeatures] = []
    trace: list[dict[str, Any]] = []
    remaining = list(scored)
    seen_ids: set[int] = set()
    seen_texts: set[str] = set()
    has_texts = any(s.text for s in scored)

    while len(selected) < min(select_size, len(scored)):
        best_cand = None
        best_score = -1.0
        best_gains = None
        best_new_logdets = None

        for cand in remaining:
            if cand.candidate_id in seen_ids:
                continue
            if has_texts and cand.text and cand.text in seen_texts:
                continue

            per_layer_gains = np.zeros(num_layers, dtype=np.float64)
            for li in range(num_layers):
                d = np.asarray(cand.layer_directions[li], dtype=np.float64)
                s_l = max(cand.layer_strengths[li], 0.0)
                if s_l < EPS:
                    per_layer_gains[li] = 0.0
                    continue
                quad = float(d @ a_invs[li] @ d)
                per_layer_gains[li] = float(math.log1p(max(s_l * quad, 0.0)))

            # weighted per-layer gains
            weighted_gains = layer_gammas * per_layer_gains
            # adversarial: take minimum weighted gain
            min_gain = float(weighted_gains.min())

            # novelty from adversarial perspective
            novelty = float(1.0 - math.exp(-max(min_gain, 0.0)))

            # spectral balance: variance of updated logdets
            new_logdets = logdets + per_layer_gains
            logdet_var = float(np.var(new_logdets))
            balance = float(math.exp(-spectral_lambda * logdet_var))

            selection_score = float(
                max(cand.quality_score, EPS) * max(novelty, EPS) * balance
            )

            if selection_score > best_score:
                best_cand = cand
                best_score = selection_score
                best_gains = per_layer_gains
                best_new_logdets = new_logdets

        if best_cand is None:
            break

        selected.append(best_cand)
        seen_ids.add(best_cand.candidate_id)
        if has_texts and best_cand.text:
            seen_texts.add(best_cand.text)

        # Woodbury update for each layer
        for li in range(num_layers):
            d = np.asarray(best_cand.layer_directions[li], dtype=np.float64)
            s_l = max(best_cand.layer_strengths[li], 0.0)
            if s_l < EPS:
                continue
            proj = a_invs[li] @ d
            quad = float(d @ proj)
            a_invs[li] -= np.outer(proj, proj) * s_l / max(1.0 + s_l * quad, EPS)

        logdets = best_new_logdets if best_new_logdets is not None else logdets

        remaining = [c for c in remaining if c.candidate_id != best_cand.candidate_id]

        trace.append({
            "step": len(selected),
            "candidate_id": best_cand.candidate_id,
            "source": best_cand.source,
            "quality_score": best_cand.quality_score,
            "min_layer_gain": float(best_gains.min()) if best_gains is not None else 0.0,
            "mean_layer_gain": float(best_gains.mean()) if best_gains is not None else 0.0,
            "logdet_var": float(np.var(logdets)),
            "selection_score": best_score,
            "token_count": best_cand.token_count,
            "text_preview": best_cand.text[:160],
        })

    return selected, trace


# =====================================================================
# Fallback: standard (PWRGC-style) greedy logdet for comparison
# =====================================================================
def greedy_logdet_select(scored: list[HAACFeatures], select_size: int, prior: float):
    """Standard single-matrix logdet selection for ablation comparison."""
    if not scored:
        raise RuntimeError("Empty candidate list")
    dim = len(scored[0].feature_vector)
    a_inv = np.eye(dim, dtype=np.float64) / max(prior, EPS)
    selected, trace = [], []
    remaining = list(scored)
    seen_ids, seen_texts = set(), set()
    has_texts = any(s.text for s in scored)

    while len(selected) < min(select_size, len(scored)):
        best_c, best_s, best_g = None, -1.0, 0.0
        for c in remaining:
            if c.candidate_id in seen_ids:
                continue
            if has_texts and c.text and c.text in seen_texts:
                continue
            fv = np.asarray(c.feature_vector, dtype=np.float64)
            quad = float(fv @ a_inv @ fv)
            gain = float(math.log1p(max(quad, 0.0)))
            novelty = float(1.0 - math.exp(-gain))
            sc = float(math.sqrt(max(c.quality_score, EPS) * max(novelty, EPS)))
            if sc > best_s:
                best_c, best_s, best_g = c, sc, gain
        if best_c is None:
            break
        selected.append(best_c)
        seen_ids.add(best_c.candidate_id)
        if has_texts and best_c.text:
            seen_texts.add(best_c.text)
        fv = np.asarray(best_c.feature_vector, dtype=np.float64)
        proj = a_inv @ fv
        a_inv -= np.outer(proj, proj) / max(1.0 + float(fv @ proj), EPS)
        remaining = [c for c in remaining if c.candidate_id != best_c.candidate_id]
        trace.append({
            "step": len(selected), "candidate_id": best_c.candidate_id,
            "source": best_c.source, "quality_score": best_c.quality_score,
            "logdet_gain": best_g, "selection_score": best_s,
            "token_count": best_c.token_count, "text_preview": best_c.text[:160],
        })
    return selected, trace


# =====================================================================
# Summary utilities
# =====================================================================
def summarize_feature_set(scored: list[HAACFeatures], prior: float) -> dict[str, Any]:
    if not scored:
        raise RuntimeError("Empty feature set")
    features = np.asarray([r.feature_vector for r in scored], dtype=np.float64)
    return {
        "num_samples": len(scored),
        "mean_quality": float(np.mean([r.quality_score for r in scored])),
        "mean_log_strength": float(np.mean([r.log_strength for r in scored])),
        "mean_layer_entropy": float(np.mean([r.layer_entropy_norm for r in scored])),
        "mean_token_entropy": float(np.mean([r.token_entropy_norm for r in scored])),
        "mean_length_utilization": float(np.mean([r.length_utilization for r in scored])),
        "mean_logprob": float(np.mean([r.mean_logprob for r in scored])),
        "normalized_logdet": float(logdet_score(features, prior) / max(features.shape[1], 1)),
        "mean_pairwise_cosine": float(mean_pairwise_cosine(features)),
        "source_entropy": float(source_entropy([r.source for r in scored])),
        "source_counts": {
            src: sum(1 for r in scored if r.source == src)
            for src in sorted({r.source for r in scored})
        },
    }


def summarize_per_layer_coverage(scored: list[HAACFeatures], prior: float) -> dict[str, Any]:
    """Per-layer logdet and coverage statistics."""
    if not scored:
        return {}
    num_layers = len(scored[0].layer_directions)
    pdim = len(scored[0].layer_directions[0])
    layer_logdets = []
    for li in range(num_layers):
        dirs = np.asarray([s.layer_directions[li] for s in scored], dtype=np.float64)
        strengths = np.asarray([s.layer_strengths[li] for s in scored], dtype=np.float64)
        weighted_dirs = dirs * np.sqrt(np.maximum(strengths, 0.0))[:, None]
        ld = logdet_score(weighted_dirs, prior)
        layer_logdets.append(ld)
    ld_arr = np.array(layer_logdets, dtype=np.float64)
    return {
        "layer_logdets": [float(v) for v in ld_arr],
        "logdet_mean": float(ld_arr.mean()),
        "logdet_var": float(ld_arr.var()),
        "logdet_min": float(ld_arr.min()),
        "logdet_max": float(ld_arr.max()),
        "logdet_min_layer": int(ld_arr.argmin()),
        "logdet_max_layer": int(ld_arr.argmax()),
    }


# =====================================================================
# I/O helpers
# =====================================================================
def load_candidates_from_cache(cache_path: Path, allowed_source_prefixes=()) -> list[dict]:
    prefixes = tuple(p for p in allowed_source_prefixes if p)
    rows, seen = [], set()
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            text = str(payload.get("text", "")).strip()
            source = str(payload.get("source", ""))
            if not text or text in seen:
                continue
            if prefixes and not any(source.startswith(p) for p in prefixes):
                continue
            seen.add(text)
            rows.append({"candidate_id": int(payload.get("candidate_id", len(rows))),
                         "text": text, "source": source})
    return rows


def load_scored_rows(path: Path) -> list[HAACFeatures]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(HAACFeatures.from_json(json.loads(line)))
    return rows
