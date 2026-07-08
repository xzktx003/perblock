#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_20260410_ROOT = SCRIPT_DIR.parent
RESEARCH_ROOT = RESEARCH_20260410_ROOT.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers


EPS = 1e-12


@dataclass(slots=True)
class SampleFeatures:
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
    layer_strengths: list[float]
    response_projection: list[float]
    position_profile: list[float]
    feature_vector: list[float]

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "SampleFeatures":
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
            layer_strengths=[float(value) for value in payload["layer_strengths"]],
            response_projection=[float(value) for value in payload["response_projection"]],
            position_profile=[float(value) for value in payload["position_profile"]],
            feature_vector=[float(value) for value in payload["feature_vector"]],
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
            "layer_strengths": self.layer_strengths,
            "response_projection": self.response_projection,
            "position_profile": self.position_profile,
            "feature_vector": self.feature_vector,
        }


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < EPS:
        return np.zeros_like(vector)
    return vector / norm


def normalized_entropy(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    positive = np.clip(values.astype(np.float64), 0.0, None)
    total = float(positive.sum())
    if total < EPS:
        return 0.0
    probs = np.clip(positive / total, EPS, None)
    entropy = float(-(probs * np.log(probs)).sum())
    return float(entropy / math.log(len(values))) if len(values) > 1 else 0.0


def effective_rank_from_matrix(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    singular_values = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
    mass = float(singular_values.sum())
    if mass < EPS:
        return 0.0
    probs = np.clip(singular_values / mass, EPS, None)
    entropy = float(-(probs * np.log(probs)).sum())
    return float(math.exp(entropy))


def logdet_score(features: np.ndarray, prior: float) -> float:
    if features.size == 0:
        return 0.0
    gram = features.T @ features
    gram += np.eye(gram.shape[0], dtype=np.float64) * max(prior, EPS)
    sign, value = np.linalg.slogdet(gram)
    return float(value) if sign > 0 else float("-inf")


def mean_pairwise_cosine(features: np.ndarray) -> float:
    if features.shape[0] < 2:
        return 1.0
    normalized = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), EPS, None)
    cosine = normalized @ normalized.T
    upper = cosine[np.triu_indices_from(cosine, k=1)]
    return float(upper.mean()) if upper.size else 1.0


def source_entropy(sources: list[str]) -> float:
    if not sources:
        return 0.0
    counts: dict[str, int] = {}
    for source in sources:
        counts[source] = counts.get(source, 0) + 1
    values = np.array(list(counts.values()), dtype=np.float64)
    return normalized_entropy(values)


def binned_profile(values: np.ndarray, bins: int) -> np.ndarray:
    if bins <= 0:
        return np.zeros(0, dtype=np.float64)
    if values.size == 0:
        return np.zeros(bins, dtype=np.float64)
    edges = np.linspace(0, values.size, bins + 1, dtype=np.int64)
    output = np.zeros(bins, dtype=np.float64)
    for idx in range(bins):
        start = int(edges[idx])
        end = int(edges[idx + 1])
        if end <= start:
            output[idx] = float(values[min(start, values.size - 1)])
        else:
            output[idx] = float(values[start:end].mean())
    return output


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_candidates_from_cache(
    cache_path: Path,
    allowed_source_prefixes: Iterable[str],
) -> list[dict[str, Any]]:
    prefixes = tuple(prefix for prefix in allowed_source_prefixes if prefix)
    rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            text = str(payload.get("text", "")).strip()
            source = str(payload.get("source", ""))
            if not text or text in seen_texts:
                continue
            if prefixes and not any(source.startswith(prefix) for prefix in prefixes):
                continue
            seen_texts.add(text)
            rows.append(
                {
                    "candidate_id": int(payload.get("candidate_id", len(rows))),
                    "text": text,
                    "source": source,
                }
            )
    return rows


def load_scored_rows(scored_path: Path) -> list[SampleFeatures]:
    rows: list[SampleFeatures] = []
    with scored_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(SampleFeatures.from_json(json.loads(line)))
    return rows


def apply_logprob_regularization(
    scored: list[SampleFeatures],
    beta: float,
    center_mode: str = "median",
    center_value: float | None = None,
) -> tuple[list[SampleFeatures], dict[str, float]]:
    if not scored or abs(beta) < EPS:
        return scored, {"beta": float(beta), "center": 0.0, "weight_mean": 1.0, "weight_min": 1.0, "weight_max": 1.0}

    mean_logprobs = np.asarray([sample.mean_logprob for sample in scored], dtype=np.float64)
    if center_value is not None:
        center = float(center_value)
    elif center_mode == "mean":
        center = float(mean_logprobs.mean())
    else:
        center = float(np.median(mean_logprobs))

    adjusted: list[SampleFeatures] = []
    weights: list[float] = []
    for sample in scored:
        weight = float(math.exp(beta * (sample.mean_logprob - center)))
        weights.append(weight)
        adjusted.append(
            SampleFeatures(
                text=sample.text,
                source=sample.source,
                candidate_id=sample.candidate_id,
                token_count=sample.token_count,
                length_utilization=sample.length_utilization,
                mean_logprob=sample.mean_logprob,
                loss=sample.loss,
                total_strength=sample.total_strength,
                log_strength=sample.log_strength,
                layer_entropy_norm=sample.layer_entropy_norm,
                token_entropy_norm=sample.token_entropy_norm,
                quality_score=float(sample.quality_score * weight),
                layer_strengths=list(sample.layer_strengths),
                response_projection=list(sample.response_projection),
                position_profile=list(sample.position_profile),
                feature_vector=list(sample.feature_vector),
            )
        )

    weight_arr = np.asarray(weights, dtype=np.float64)
    summary = {
        "beta": float(beta),
        "center": center,
        "weight_mean": float(weight_arr.mean()),
        "weight_min": float(weight_arr.min()),
        "weight_max": float(weight_arr.max()),
    }
    return adjusted, summary


def load_model_bundle(
    model_path: str,
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool = False,
    transformers_src: str | None = None,
):
    tokenizer, model = load_tokenizer_and_model(
        model_path=model_path,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    model.eval()
    return tokenizer, model


def resolve_hidden_size(model: nn.Module, decoder_layers: list[nn.Module]) -> int:
    config = getattr(model, "config", None)
    candidates = []
    if config is not None:
        candidates.extend(
            [
                getattr(config, "hidden_size", None),
                getattr(getattr(config, "text_config", None), "hidden_size", None),
                getattr(getattr(config, "language_config", None), "hidden_size", None),
            ]
        )
    for candidate in candidates:
        if isinstance(candidate, int) and candidate > 0:
            return int(candidate)

    first_layer = decoder_layers[0]
    for module in first_layer.modules():
        if isinstance(module, nn.Linear) and module.out_features > 0:
            return int(module.out_features)

    raise RuntimeError("Unable to resolve hidden_size from the model config.")


def build_projection_matrix(hidden_size: int, projection_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((hidden_size, projection_dim), dtype=np.float64)
    matrix /= math.sqrt(max(hidden_size, 1))
    return matrix


def estimate_row_quant_noise(linear: nn.Linear, group_size: int, bits: int) -> np.ndarray:
    weights = linear.weight.detach().float().cpu().numpy().astype(np.float64, copy=False)
    if weights.ndim != 2:
        raise RuntimeError("Expected a 2D linear weight matrix.")
    out_features, in_features = weights.shape
    if in_features <= 0:
        return np.zeros(out_features, dtype=np.float64)

    levels = max((2 ** (bits - 1)) - 1, 1)
    row_noise = np.zeros(out_features, dtype=np.float64)
    for start in range(0, in_features, max(group_size, 1)):
        end = min(start + max(group_size, 1), in_features)
        block = weights[:, start:end]
        max_abs = np.max(np.abs(block), axis=1)
        scales = max_abs / levels
        block_var = (scales ** 2) / 12.0
        row_noise += (block.shape[1] / in_features) * block_var
    return row_noise


def _iter_residual_output_linears(layer: nn.Module, hidden_size: int) -> list[tuple[str, nn.Linear]]:
    preferred_suffixes = ("o_proj", "down_proj", "out_proj")
    preferred: list[tuple[str, nn.Linear]] = []
    fallback: list[tuple[str, nn.Linear]] = []
    for name, module in layer.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == hidden_size:
            fallback.append((name, module))
            if name.endswith(preferred_suffixes):
                preferred.append((name, module))
    return preferred or fallback


def build_layer_channel_priors(
    decoder_layers: list[nn.Module],
    hidden_size: int,
    group_size: int,
    bits: int,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    priors: list[np.ndarray] = []
    summaries: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(decoder_layers):
        modules = _iter_residual_output_linears(layer, hidden_size)
        if not modules:
            prior = np.ones(hidden_size, dtype=np.float64)
            summaries.append(
                {
                    "layer_index": layer_index,
                    "module_names": [],
                    "prior_mean": 1.0,
                    "prior_max": 1.0,
                    "prior_min": 1.0,
                }
            )
            priors.append(prior)
            continue

        prior = np.zeros(hidden_size, dtype=np.float64)
        module_names: list[str] = []
        for name, module in modules:
            module_names.append(name)
            prior += estimate_row_quant_noise(module, group_size=group_size, bits=bits)
        prior = np.maximum(prior, EPS)
        priors.append(prior)
        summaries.append(
            {
                "layer_index": layer_index,
                "module_names": module_names,
                "prior_mean": float(prior.mean()),
                "prior_max": float(prior.max()),
                "prior_min": float(prior.min()),
            }
        )
    return priors, summaries


class ResponseGradientCapture:
    def __init__(
        self,
        decoder_layers: list[nn.Module],
        layer_priors: list[np.ndarray],
        projection_dim: int,
        seed: int,
        device: torch.device,
    ) -> None:
        if len(decoder_layers) != len(layer_priors):
            raise ValueError("decoder_layers and layer_priors must have the same length.")

        self.num_layers = len(decoder_layers)
        self.sqrt_prior_shapes: list[torch.Tensor] = []
        self.projection_mats: list[torch.Tensor] = []
        self.projection_dim = projection_dim
        self.layer_strengths: list[float] = [0.0] * self.num_layers
        self.layer_response_projections: list[np.ndarray] = [
            np.zeros(projection_dim, dtype=np.float64) for _ in range(self.num_layers)
        ]
        self.token_profile: np.ndarray | None = None
        self.hooks = []

        for layer_index, prior in enumerate(layer_priors):
            prior_mass = max(float(prior.mean()), EPS)
            prior_shape = prior / prior_mass
            sqrt_prior_shape = torch.tensor(
                np.sqrt(np.maximum(prior_shape, EPS)),
                dtype=torch.float32,
                device=device,
            )
            projection = torch.tensor(
                build_projection_matrix(prior.shape[0], projection_dim, seed + layer_index),
                dtype=torch.float32,
                device=device,
            )
            self.sqrt_prior_shapes.append(sqrt_prior_shape)
            self.projection_mats.append(projection)
            self.hooks.append(decoder_layers[layer_index].register_full_backward_hook(self._make_hook(layer_index)))

    def reset(self) -> None:
        self.layer_strengths = [0.0] * self.num_layers
        self.layer_response_projections = [
            np.zeros(self.projection_dim, dtype=np.float64) for _ in range(self.num_layers)
        ]
        self.token_profile = None

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()

    def _make_hook(self, layer_index: int):
        sqrt_prior_shape = self.sqrt_prior_shapes[layer_index]
        projection = self.projection_mats[layer_index]

        def hook_fn(_module, _grad_input, grad_output):
            gradient = grad_output[0] if grad_output else None
            if gradient is None:
                return
            sample_grad = gradient.detach()[0].float()
            weighted = sample_grad * sqrt_prior_shape.unsqueeze(0)
            self.layer_strengths[layer_index] = float(weighted.pow(2).sum().item())
            mean_grad = weighted.mean(dim=0)
            projection_vec = mean_grad @ projection
            self.layer_response_projections[layer_index] = normalize_vector(
                projection_vec.detach().cpu().numpy().astype(np.float64, copy=False)
            )
            if layer_index == 0:
                self.token_profile = torch.linalg.vector_norm(weighted, dim=1).detach().cpu().numpy()

        return hook_fn


def compute_sample_features(
    model: nn.Module,
    tokenizer,
    decoder_layers: list[nn.Module],
    capture: ResponseGradientCapture,
    row: dict[str, Any],
    max_length: int,
    position_bins: int,
    layer_weight: float,
    response_weight: float,
    position_weight: float,
    scalar_weight: float,
) -> SampleFeatures | None:
    encoded = tokenizer(
        row["text"],
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = encoded["input_ids"].to(next(model.parameters()).device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(input_ids.device)

    if input_ids.shape[1] < 4:
        return None

    capture.reset()
    model.zero_grad(set_to_none=True)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        use_cache=False,
    )
    logits = outputs.logits.detach().float()
    loss = outputs.loss
    loss.backward()

    layer_strength_arr = np.asarray(capture.layer_strengths, dtype=np.float64)
    total_strength = float(layer_strength_arr.sum())
    log_strength = float(math.log1p(max(total_strength, 0.0)))
    layer_entropy_norm = normalized_entropy(layer_strength_arr)

    token_profile = capture.token_profile
    if token_profile is None:
        raise RuntimeError("Failed to capture token-level response gradient profile.")
    if token_profile.size > 1:
        token_profile = token_profile[1:]
    token_entropy_norm = normalized_entropy(token_profile.astype(np.float64, copy=False))

    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:].detach().cpu()
    token_logprob = log_probs.cpu().gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    mean_logprob = float(token_logprob.mean().item())

    length_utilization = float(min(input_ids.shape[1] / max(max_length, 1), 1.0))
    quality_score = float(
        max(log_strength * layer_entropy_norm, EPS)
        * math.sqrt(max(token_entropy_norm, EPS) * max(length_utilization, EPS))
    )

    layer_feature = normalize_vector(np.log1p(layer_strength_arr))
    layer_shares = layer_strength_arr / max(total_strength, EPS)
    response_segments = [
        math.sqrt(max(float(layer_shares[idx]), 0.0)) * capture.layer_response_projections[idx]
        for idx in range(len(capture.layer_response_projections))
    ]
    response_feature = normalize_vector(np.concatenate(response_segments, dtype=np.float64))
    position_feature = normalize_vector(
        np.log1p(binned_profile(token_profile.astype(np.float64, copy=False), position_bins))
    )
    scalar_feature = normalize_vector(
        np.asarray(
            [
                log_strength,
                layer_entropy_norm,
                token_entropy_norm,
                length_utilization,
                mean_logprob,
                quality_score,
            ],
            dtype=np.float64,
        )
    )

    combined = np.concatenate(
        [
            layer_weight * layer_feature,
            response_weight * response_feature,
            position_weight * position_feature,
            scalar_weight * scalar_feature,
        ]
    )
    feature_vector = normalize_vector(combined)

    return SampleFeatures(
        text=row["text"],
        source=str(row["source"]),
        candidate_id=int(row["candidate_id"]),
        token_count=int(input_ids.shape[1]),
        length_utilization=length_utilization,
        mean_logprob=mean_logprob,
        loss=float(loss.detach().float().item()),
        total_strength=total_strength,
        log_strength=log_strength,
        layer_entropy_norm=layer_entropy_norm,
        token_entropy_norm=token_entropy_norm,
        quality_score=quality_score,
        layer_strengths=[float(value) for value in layer_strength_arr.tolist()],
        response_projection=[float(value) for value in response_feature.tolist()],
        position_profile=[float(value) for value in position_feature.tolist()],
        feature_vector=[float(value) for value in feature_vector.tolist()],
    )


def score_rows(
    model: nn.Module,
    tokenizer,
    rows: list[dict[str, Any]],
    max_length: int,
    projection_dim: int,
    position_bins: int,
    seed: int,
    group_size: int,
    bits: int,
    layer_weight: float,
    response_weight: float,
    position_weight: float,
    scalar_weight: float,
) -> tuple[list[SampleFeatures], list[dict[str, Any]]]:
    decoder_layers = locate_decoder_layers(model)
    hidden_size = resolve_hidden_size(model, decoder_layers)
    layer_priors, layer_prior_summary = build_layer_channel_priors(
        decoder_layers,
        hidden_size=hidden_size,
        group_size=group_size,
        bits=bits,
    )
    capture = ResponseGradientCapture(
        decoder_layers=decoder_layers,
        layer_priors=layer_priors,
        projection_dim=projection_dim,
        seed=seed,
        device=next(model.parameters()).device,
    )

    scored: list[SampleFeatures] = []
    total = len(rows)
    try:
        for index, row in enumerate(rows):
            if (index + 1) % 50 == 0 or index == 0 or (index + 1) == total:
                print(f"  Scoring sample {index + 1}/{total} ({(index + 1) / max(total, 1) * 100:.1f}%)", flush=True)
            features = compute_sample_features(
                model=model,
                tokenizer=tokenizer,
                decoder_layers=decoder_layers,
                capture=capture,
                row=row,
                max_length=max_length,
                position_bins=position_bins,
                layer_weight=layer_weight,
                response_weight=response_weight,
                position_weight=position_weight,
                scalar_weight=scalar_weight,
            )
            if features is not None:
                scored.append(features)
    finally:
        capture.close()

    return scored, layer_prior_summary


def summarize_feature_set(scored: list[SampleFeatures], prior: float) -> dict[str, Any]:
    if not scored:
        raise RuntimeError("Cannot summarize an empty feature set.")

    features = np.asarray([row.feature_vector for row in scored], dtype=np.float64)
    covariance = features.T @ features / max(features.shape[0], 1)
    diag = np.linalg.eigvalsh(covariance)
    summary = {
        "num_samples": len(scored),
        "mean_quality": float(np.mean([row.quality_score for row in scored])),
        "mean_log_strength": float(np.mean([row.log_strength for row in scored])),
        "mean_layer_entropy": float(np.mean([row.layer_entropy_norm for row in scored])),
        "mean_token_entropy": float(np.mean([row.token_entropy_norm for row in scored])),
        "mean_length_utilization": float(np.mean([row.length_utilization for row in scored])),
        "mean_logprob": float(np.mean([row.mean_logprob for row in scored])),
        "normalized_logdet": float(logdet_score(features, prior) / max(features.shape[1], 1)),
        "effective_rank": float(effective_rank_from_matrix(features)),
        "min_eigenvalue": float(max(diag[0], 0.0)) if diag.size else 0.0,
        "mean_pairwise_cosine": float(mean_pairwise_cosine(features)),
        "source_entropy": float(source_entropy([row.source for row in scored])),
        "source_counts": {
            source: sum(1 for row in scored if row.source == source)
            for source in sorted({row.source for row in scored})
        },
    }
    return summary


def greedy_logdet_select(
    scored: list[SampleFeatures],
    select_size: int,
    prior: float,
) -> tuple[list[SampleFeatures], list[dict[str, Any]]]:
    if not scored:
        raise RuntimeError("No candidates available for selection.")

    dim = len(scored[0].feature_vector)
    a_inv = np.eye(dim, dtype=np.float64) / max(prior, EPS)
    selected: list[SampleFeatures] = []
    trace: list[dict[str, Any]] = []
    remaining = list(scored)
    seen_ids: set[int] = set()
    # Use text dedup only when texts are populated (non-empty)
    has_texts = any(s.text for s in scored)
    seen_texts: set[str] = set()

    while len(selected) < min(select_size, len(scored)):
        best_candidate: SampleFeatures | None = None
        best_gain = 0.0
        best_score = -1.0
        for candidate in remaining:
            if candidate.candidate_id in seen_ids:
                continue
            if has_texts and candidate.text and candidate.text in seen_texts:
                continue
            feature = np.asarray(candidate.feature_vector, dtype=np.float64)
            quad = float(feature @ a_inv @ feature)
            gain = float(math.log1p(max(quad, 0.0)))
            novelty = float(1.0 - math.exp(-gain))
            selection_score = float(math.sqrt(max(candidate.quality_score, EPS) * max(novelty, EPS)))
            if selection_score > best_score:
                best_candidate = candidate
                best_gain = gain
                best_score = selection_score

        if best_candidate is None:
            break

        selected.append(best_candidate)
        seen_ids.add(best_candidate.candidate_id)
        if has_texts and best_candidate.text:
            seen_texts.add(best_candidate.text)
        trace.append(
            {
                "step": len(selected),
                "candidate_id": best_candidate.candidate_id,
                "source": best_candidate.source,
                "quality_score": best_candidate.quality_score,
                "logdet_gain": best_gain,
                "selection_score": best_score,
                "token_count": best_candidate.token_count,
                "text_preview": best_candidate.text[:160],
            }
        )

        feature = np.asarray(best_candidate.feature_vector, dtype=np.float64)
        proj = a_inv @ feature
        quad = float(feature @ proj)
        a_inv -= np.outer(proj, proj) / max(1.0 + quad, EPS)
        remaining = [candidate for candidate in remaining if candidate.candidate_id != best_candidate.candidate_id]

    return selected, trace


def summarize_layer_priors(layer_prior_summary: list[dict[str, Any]]) -> dict[str, Any]:
    layer_means = [item["prior_mean"] for item in layer_prior_summary]
    top_layers = sorted(layer_prior_summary, key=lambda item: item["prior_mean"], reverse=True)[:8]
    return {
        "num_layers": len(layer_prior_summary),
        "mean_prior_mean": float(np.mean(layer_means)) if layer_means else 0.0,
        "max_prior_mean": float(np.max(layer_means)) if layer_means else 0.0,
        "min_prior_mean": float(np.min(layer_means)) if layer_means else 0.0,
        "top_risk_layers": top_layers,
    }