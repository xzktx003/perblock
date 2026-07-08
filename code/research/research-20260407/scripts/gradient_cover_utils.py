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
RESEARCH_20260407_ROOT = SCRIPT_DIR.parent
RESEARCH_ROOT = RESEARCH_20260407_ROOT.parent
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
    gep: float
    quality_score: float
    layer_strengths: list[float]
    position_profile: list[float]
    hidden_projection: list[float]
    feature_vector: list[float]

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
            "gep": self.gep,
            "quality_score": self.quality_score,
            "layer_strengths": self.layer_strengths,
            "position_profile": self.position_profile,
            "hidden_projection": self.hidden_projection,
            "feature_vector": self.feature_vector,
        }


def parse_dataset_specs(dataset_specs: Iterable[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for item in dataset_specs:
        if ":" not in item:
            raise ValueError(f"Invalid dataset spec '{item}'. Expected name:path.")
        name, path = item.split(":", 1)
        parsed.append((name.strip(), Path(path).expanduser().resolve()))
    return parsed


def load_rows(dataset_specs: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    next_id = 0
    seen_texts: set[str] = set()
    for source, path in parse_dataset_specs(dataset_specs):
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                text = str(payload.get("text", "")).strip()
                if not text or text in seen_texts:
                    continue
                seen_texts.add(text)
                rows.append(
                    {
                        "candidate_id": next_id,
                        "text": text,
                        "source": payload.get("source", source),
                        "payload": payload,
                    }
                )
                next_id += 1
    return rows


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


def _register_first_layer_capture(first_layer: nn.Module) -> tuple[dict[str, torch.Tensor | None], Any]:
    state: dict[str, torch.Tensor | None] = {"hidden": None}

    def capture(_module, input_args, input_kwargs, _output):
        hidden = None
        if isinstance(input_kwargs, dict):
            hidden = input_kwargs.get("hidden_states")
        if hidden is None and input_args:
            hidden = input_args[0]
        if isinstance(hidden, tuple) and hidden:
            hidden = hidden[0]
        if isinstance(hidden, torch.Tensor):
            hidden.retain_grad()
            state["hidden"] = hidden

    hook = first_layer.register_forward_hook(capture, with_kwargs=True)
    return state, hook


def _register_layer_strength_hooks(decoder_layers: list[nn.Module]) -> tuple[list[float], list[Any]]:
    layer_strengths: list[float] = [0.0] * len(decoder_layers)
    hooks = []

    def make_hook(index: int):
        def hook_fn(_module, _grad_input, grad_output):
            gradient = grad_output[0]
            if gradient is not None:
                layer_strengths[index] = float(gradient.detach().float().pow(2).sum().item())

        return hook_fn

    for index, layer in enumerate(decoder_layers):
        hooks.append(layer.register_full_backward_hook(make_hook(index)))
    return layer_strengths, hooks


def build_projection_matrix(hidden_size: int, projection_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((hidden_size, projection_dim), dtype=np.float64)
    matrix /= math.sqrt(max(hidden_size, 1))
    return matrix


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
        if isinstance(module, nn.Linear) and module.in_features > 0:
            return int(module.in_features)

    for parameter in first_layer.parameters():
        if parameter.ndim >= 2 and parameter.shape[-1] > 0:
            return int(parameter.shape[-1])

    raise RuntimeError("Unable to resolve hidden_size from model config or first decoder layer.")


def compute_sample_features(
    model: nn.Module,
    tokenizer,
    decoder_layers: list[nn.Module],
    projection_matrix: np.ndarray,
    row: dict[str, Any],
    max_length: int,
    position_bins: int,
    layer_weight: float,
    hidden_weight: float,
    position_weight: float,
    scalar_weight: float,
) -> SampleFeatures | None:
    first_layer = decoder_layers[0]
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

    hidden_state, first_hook = _register_first_layer_capture(first_layer)
    layer_strengths, layer_hooks = _register_layer_strength_hooks(decoder_layers)

    try:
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
    finally:
        first_hook.remove()
        for hook in layer_hooks:
            hook.remove()

    captured = hidden_state["hidden"]
    if captured is None or captured.grad is None:
        raise RuntimeError("Failed to capture first-layer input gradients.")

    hidden_grad = captured.grad.detach()[0].float().cpu().numpy()
    token_profile = np.linalg.norm(hidden_grad, axis=1)
    if token_profile.size > 1:
        token_profile = token_profile[1:]

    total_strength = float(sum(layer_strengths))
    log_strength = float(math.log1p(max(total_strength, 0.0)))
    layer_strength_arr = np.asarray(layer_strengths, dtype=np.float64)
    layer_entropy_norm = normalized_entropy(layer_strength_arr)
    token_entropy_norm = normalized_entropy(token_profile)
    gep = float(log_strength * layer_entropy_norm)

    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:].detach().cpu()
    token_logprob = log_probs.cpu().gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    mean_logprob = float(token_logprob.mean().item())

    length_utilization = float(min(input_ids.shape[1] / max(max_length, 1), 1.0))
    quality_score = float(
        max(gep, EPS) * math.sqrt(max(token_entropy_norm, EPS) * max(length_utilization, EPS))
    )

    layer_feature = normalize_vector(np.log1p(layer_strength_arr))
    hidden_mean = hidden_grad.mean(axis=0).astype(np.float64)
    hidden_projection = normalize_vector(hidden_mean @ projection_matrix)
    position_feature = normalize_vector(np.log1p(binned_profile(token_profile.astype(np.float64), position_bins)))
    scalar_feature = np.asarray(
        [
            log_strength,
            layer_entropy_norm,
            token_entropy_norm,
            length_utilization,
            quality_score,
        ],
        dtype=np.float64,
    )
    scalar_feature = normalize_vector(scalar_feature)

    combined = np.concatenate(
        [
            layer_weight * layer_feature,
            hidden_weight * hidden_projection,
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
        gep=gep,
        quality_score=quality_score,
        layer_strengths=[float(value) for value in layer_strengths],
        position_profile=[float(value) for value in position_feature.tolist()],
        hidden_projection=[float(value) for value in hidden_projection.tolist()],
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
    layer_weight: float,
    hidden_weight: float,
    position_weight: float,
    scalar_weight: float,
) -> list[SampleFeatures]:
    decoder_layers = locate_decoder_layers(model)
    hidden_size = resolve_hidden_size(model, decoder_layers)
    projection = build_projection_matrix(hidden_size, projection_dim, seed)

    scored: list[SampleFeatures] = []
    total = len(rows)
    for i, row in enumerate(rows):
        if (i + 1) % 100 == 0 or i == 0 or (i + 1) == total:
            print(f"  Scoring sample {i+1}/{total} ({(i+1)/total*100:.1f}%)", flush=True)
        features = compute_sample_features(
            model=model,
            tokenizer=tokenizer,
            decoder_layers=decoder_layers,
            projection_matrix=projection,
            row=row,
            max_length=max_length,
            position_bins=position_bins,
            layer_weight=layer_weight,
            hidden_weight=hidden_weight,
            position_weight=position_weight,
            scalar_weight=scalar_weight,
        )
        if features is not None:
            scored.append(features)
    return scored


def compute_reference_stats(scored: list[SampleFeatures]) -> dict[str, Any]:
    features = np.asarray([row.feature_vector for row in scored], dtype=np.float64)
    if features.size == 0:
        raise RuntimeError("Cannot compute reference stats from an empty feature set.")
    centroid = normalize_vector(features.mean(axis=0))
    covariance = features.T @ features / max(features.shape[0], 1)
    return {
        "centroid": centroid,
        "covariance": covariance,
    }


def summarize_feature_set(
    scored: list[SampleFeatures],
    prior: float,
    reference_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not scored:
        raise RuntimeError("Cannot summarize an empty feature set.")

    features = np.asarray([row.feature_vector for row in scored], dtype=np.float64)
    centroid = normalize_vector(features.mean(axis=0))
    covariance = features.T @ features / max(features.shape[0], 1)
    diag = np.linalg.eigvalsh(covariance)

    summary = {
        "num_samples": len(scored),
        "mean_quality": float(np.mean([row.quality_score for row in scored])),
        "mean_gep": float(np.mean([row.gep for row in scored])),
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

    if reference_stats is not None:
        ref_centroid = reference_stats["centroid"]
        ref_covariance = reference_stats["covariance"]
        centroid_cosine = float(np.dot(centroid, ref_centroid))
        covariance_gap = float(
            np.linalg.norm(covariance - ref_covariance, ord="fro")
            / max(np.linalg.norm(ref_covariance, ord="fro"), EPS)
        )
        summary["proxy_alignment_cosine"] = centroid_cosine
        summary["proxy_covariance_gap"] = covariance_gap
        summary["proxy_generalization_score"] = float(
            summary["normalized_logdet"]
            * max(centroid_cosine, 0.0)
            * max(summary["mean_length_utilization"], EPS) ** 0.5
        )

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
    seen_texts: set[str] = set()

    while len(selected) < min(select_size, len(scored)):
        best_candidate: SampleFeatures | None = None
        best_quad = 0.0
        best_gain = 0.0
        best_score = -1.0
        for candidate in remaining:
            if candidate.text in seen_texts:
                continue
            feature = np.asarray(candidate.feature_vector, dtype=np.float64)
            quad = float(feature @ a_inv @ feature)
            gain = float(math.log1p(max(quad, 0.0)))
            novelty = float(1.0 - math.exp(-gain))
            selection_score = float(math.sqrt(max(candidate.quality_score, EPS) * max(novelty, EPS)))
            if selection_score > best_score:
                best_candidate = candidate
                best_quad = quad
                best_gain = gain
                best_score = selection_score

        if best_candidate is None:
            break

        selected.append(best_candidate)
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
        projection = a_inv @ feature
        denom = 1.0 + best_quad
        a_inv = a_inv - np.outer(projection, projection) / max(denom, EPS)
        remaining = [candidate for candidate in remaining if candidate.candidate_id != best_candidate.candidate_id]

    return selected, trace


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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
