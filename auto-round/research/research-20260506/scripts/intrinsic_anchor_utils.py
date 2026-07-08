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


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers


EPS = 1e-12
LINEAR_SPECS = (
    {"name": "q_proj", "suffix": "q_proj.weight", "hidden_axis": 1},
    {"name": "k_proj", "suffix": "k_proj.weight", "hidden_axis": 1},
    {"name": "v_proj", "suffix": "v_proj.weight", "hidden_axis": 1},
    {"name": "o_proj", "suffix": "o_proj.weight", "hidden_axis": 1},
    {"name": "gate_proj", "suffix": "gate_proj.weight", "hidden_axis": 1},
    {"name": "up_proj", "suffix": "up_proj.weight", "hidden_axis": 1},
    {"name": "down_proj", "suffix": "down_proj.weight", "hidden_axis": 0},
)


@dataclass(slots=True)
class BlockProfile:
    block_matrix: np.ndarray
    block_linear_matrix: np.ndarray
    block_weights: np.ndarray
    mean_logprob: float
    loss: float
    token_count: int


@dataclass(slots=True)
class IntrinsicAnchor:
    block_matrix: np.ndarray
    block_linear_matrix: np.ndarray
    block_weights: np.ndarray
    block_weight_share: np.ndarray
    hidden_size: int
    num_blocks: int
    linear_names: list[str]
    topk: int

    def to_json(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_blocks": self.num_blocks,
            "linear_names": self.linear_names,
            "topk": self.topk,
            "block_weights": self.block_weights.tolist(),
            "block_weight_share": self.block_weight_share.tolist(),
            "block_linear_matrix": self.block_linear_matrix.tolist(),
        }


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def extract_text(row: dict[str, Any]) -> str:
    for key in ("text", "content", "document", "raw_content"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise RuntimeError("Row does not contain a usable text field.")


def format_preview(text: str, max_chars: int = 160) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    numerator = float(np.dot(left, right))
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= EPS:
        return 0.0
    return float(numerator / denominator)


def topk_overlap(left: np.ndarray, right: np.ndarray, topk: int) -> float:
    if topk <= 0 or left.size == 0 or right.size == 0:
        return 0.0
    k = min(topk, left.size, right.size)
    left_indices = np.argpartition(left, -k)[-k:]
    right_indices = np.argpartition(right, -k)[-k:]
    overlap = len(set(int(index) for index in left_indices.tolist()) & set(int(index) for index in right_indices.tolist()))
    return float(overlap / k)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= EPS:
        return np.zeros_like(vector)
    return vector / norm


def resolve_decoder_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidate_owners: list[torch.nn.Module] = [model]
    for attr_name in ("model", "base_model", "language_model", "module"):
        candidate = getattr(model, attr_name, None)
        if isinstance(candidate, torch.nn.Module):
            candidate_owners.append(candidate)
            nested_model = getattr(candidate, "model", None)
            if isinstance(nested_model, torch.nn.Module):
                candidate_owners.append(nested_model)

    seen: set[int] = set()
    for owner in candidate_owners:
        owner_id = id(owner)
        if owner_id in seen:
            continue
        seen.add(owner_id)
        try:
            return locate_decoder_layers(owner)
        except RuntimeError:
            continue
    raise RuntimeError("Unable to locate decoder layers from the loaded model.")


def load_model_and_tokenizer(
    model_path: str,
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool = False,
    transformers_src: str | None = None,
) -> tuple[Any, torch.nn.Module, list[torch.nn.Module]]:
    tokenizer, model = load_tokenizer_and_model(
        model_path=model_path,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    model.config.use_cache = False
    model.eval()
    blocks = resolve_decoder_blocks(model)
    return tokenizer, model, blocks


def resolve_linear_handles(blocks: list[torch.nn.Module]) -> tuple[list[list[dict[str, Any]]], int]:
    hidden_size: int | None = None
    block_handles: list[list[dict[str, Any]]] = []

    for block_index, block in enumerate(blocks):
        named_parameters = list(block.named_parameters())
        current_block: list[dict[str, Any]] = []
        for linear_spec in LINEAR_SPECS:
            matched_name = None
            matched_param = None
            for name, parameter in named_parameters:
                if name.endswith(linear_spec["suffix"]):
                    matched_name = name
                    matched_param = parameter
                    break
            if matched_name is None or matched_param is None:
                raise KeyError(f"Layer {block_index} is missing parameter suffix {linear_spec['suffix']}")

            current_hidden = int(matched_param.shape[linear_spec["hidden_axis"]])
            if hidden_size is None:
                hidden_size = current_hidden
            elif hidden_size != current_hidden:
                raise RuntimeError(
                    f"Inconsistent hidden size detected: expected {hidden_size}, got {current_hidden} at {matched_name}"
                )
            current_block.append(
                {
                    "spec": linear_spec,
                    "name": matched_name,
                    "parameter": matched_param,
                }
            )
        block_handles.append(current_block)

    if hidden_size is None:
        raise RuntimeError("Failed to infer hidden size from linear handles")
    return block_handles, hidden_size


def _estimate_hidden_axis_noise(weight: np.ndarray, hidden_axis: int, group_size: int, bits: int) -> np.ndarray:
    if weight.ndim != 2:
        raise RuntimeError("Expected a 2D weight matrix.")
    out_features, in_features = weight.shape
    levels = max((2 ** (bits - 1)) - 1, 1)
    step = max(group_size, 1)

    if hidden_axis == 0:
        row_noise = np.zeros(out_features, dtype=np.float64)
        for start in range(0, in_features, step):
            end = min(start + step, in_features)
            block = weight[:, start:end]
            max_abs = np.max(np.abs(block), axis=1)
            scales = max_abs / levels
            block_var = (scales ** 2) / 12.0
            row_noise += (block.shape[1] / max(in_features, 1)) * block_var
        return np.maximum(row_noise, EPS)

    if hidden_axis != 1:
        raise RuntimeError(f"Unsupported hidden_axis {hidden_axis}")

    column_noise = np.zeros((out_features, in_features), dtype=np.float64)
    for start in range(0, in_features, step):
        end = min(start + step, in_features)
        block = weight[:, start:end]
        max_abs = np.max(np.abs(block), axis=1)
        scales = max_abs / levels
        block_var = (scales ** 2) / 12.0
        column_noise[:, start:end] = block_var[:, None]
    return np.maximum(column_noise.mean(axis=0), EPS)


def build_intrinsic_anchor(
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    group_size: int = 128,
    bits: int = 4,
    topk: int = 512,
) -> IntrinsicAnchor:
    block_vectors: list[np.ndarray] = []
    block_linear_matrix: list[np.ndarray] = []
    block_weights: list[float] = []

    for layer_handles in block_handles:
        reduced_vectors: list[np.ndarray] = []
        linear_strengths: list[float] = []
        for handle in layer_handles:
            parameter = handle["parameter"].detach().float().cpu().numpy().astype(np.float64, copy=False)
            reduced = _estimate_hidden_axis_noise(
                parameter,
                hidden_axis=handle["spec"]["hidden_axis"],
                group_size=group_size,
                bits=bits,
            )
            if reduced.ndim != 1 or reduced.shape[0] != hidden_size:
                raise RuntimeError(
                    f"Unexpected intrinsic reduced shape {reduced.shape} for {handle['name']}; hidden_size={hidden_size}"
                )
            reduced = np.log1p(reduced).astype(np.float32)
            reduced_vectors.append(reduced)
            linear_strengths.append(float(reduced.mean()))
        block_vector = np.concatenate(reduced_vectors, axis=0)
        block_vectors.append(block_vector)
        block_linear_matrix.append(np.asarray(linear_strengths, dtype=np.float32))
        block_weights.append(float(np.linalg.norm(block_vector)))

    block_matrix = np.stack(block_vectors, axis=0)
    block_linear = np.stack(block_linear_matrix, axis=0)
    weights = np.asarray(block_weights, dtype=np.float32)
    shares = weights / max(float(weights.sum()), EPS)

    return IntrinsicAnchor(
        block_matrix=block_matrix,
        block_linear_matrix=block_linear,
        block_weights=weights,
        block_weight_share=shares,
        hidden_size=hidden_size,
        num_blocks=int(block_matrix.shape[0]),
        linear_names=[spec["name"] for spec in LINEAR_SPECS],
        topk=topk,
    )


def encode_text(tokenizer: Any, text: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=True)
    return encoded["input_ids"], encoded.get("attention_mask")


def extract_block_profile(
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    block_vectors: list[np.ndarray] = []
    block_linear_matrix: list[np.ndarray] = []
    block_strengths: list[float] = []

    for layer_handles in block_handles:
        reduced_vectors: list[np.ndarray] = []
        linear_strengths: list[float] = []
        for handle in layer_handles:
            parameter = handle["parameter"]
            if parameter.grad is None:
                raise RuntimeError(f"Missing gradient for {handle['name']}")
            grad = parameter.grad.detach().float().abs()
            reduce_dim = 1 - handle["spec"]["hidden_axis"]
            reduced = grad.mean(dim=reduce_dim).cpu().numpy().astype(np.float32)
            if reduced.ndim != 1 or reduced.shape[0] != hidden_size:
                raise RuntimeError(
                    f"Unexpected gradient reduced shape {reduced.shape} for {handle['name']}; hidden_size={hidden_size}"
                )
            reduced = np.log1p(reduced)
            reduced_vectors.append(reduced)
            linear_strengths.append(float(reduced.mean()))
        block_vector = np.concatenate(reduced_vectors, axis=0)
        block_vectors.append(block_vector)
        block_linear_matrix.append(np.asarray(linear_strengths, dtype=np.float32))
        block_strengths.append(float(np.linalg.norm(block_vector)))

    return (
        np.stack(block_vectors, axis=0),
        np.stack(block_linear_matrix, axis=0),
        np.asarray(block_strengths, dtype=np.float32),
    )


def compute_block_profile(
    tokenizer: Any,
    model: torch.nn.Module,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    text: str,
    max_length: int,
    device: str,
) -> BlockProfile | None:
    input_ids, attention_mask = encode_text(tokenizer, text, max_length=max_length)
    return compute_block_profile_from_tensors(
        model=model,
        block_handles=block_handles,
        hidden_size=hidden_size,
        input_ids=input_ids,
        attention_mask=attention_mask,
        device=device,
    )


def compute_block_profile_from_tensors(
    model: torch.nn.Module,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    device: str,
) -> BlockProfile | None:
    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if input_ids.shape[-1] < 4:
        return None

    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
    loss = outputs.loss
    loss.backward()

    block_matrix, block_linear_matrix, block_weights = extract_block_profile(block_handles, hidden_size)
    mean_logprob = -float(loss.detach().float().item())
    return BlockProfile(
        block_matrix=block_matrix,
        block_linear_matrix=block_linear_matrix,
        block_weights=block_weights,
        mean_logprob=mean_logprob,
        loss=float(loss.detach().float().item()),
        token_count=int(input_ids.shape[-1]),
    )


def compute_block_profile_from_ids(
    model: torch.nn.Module,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> BlockProfile | None:
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.shape[-1] < 4:
        return None

    if attention_mask is not None and attention_mask.dim() == 1:
        attention_mask = attention_mask.unsqueeze(0)

    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
    loss = outputs.loss
    loss.backward()

    block_matrix, block_linear_matrix, block_weights = extract_block_profile(block_handles, hidden_size)
    mean_logprob = -float(loss.detach().float().item())
    return BlockProfile(
        block_matrix=block_matrix,
        block_linear_matrix=block_linear_matrix,
        block_weights=block_weights,
        mean_logprob=mean_logprob,
        loss=float(loss.detach().float().item()),
        token_count=int(input_ids.shape[-1]),
    )


def score_block_profile(profile: BlockProfile, anchor: IntrinsicAnchor) -> dict[str, Any]:
    block_cosines = np.asarray(
        [cosine_similarity(profile.block_matrix[index], anchor.block_matrix[index]) for index in range(anchor.num_blocks)],
        dtype=np.float64,
    )
    block_topk = np.asarray(
        [topk_overlap(profile.block_matrix[index], anchor.block_matrix[index], anchor.topk) for index in range(anchor.num_blocks)],
        dtype=np.float64,
    )
    block_strength_cosine = cosine_similarity(profile.block_weights.astype(np.float64), anchor.block_weights.astype(np.float64))
    weighted_cosine = float(np.sum(block_cosines * anchor.block_weight_share.astype(np.float64)))
    weighted_topk = float(np.sum(block_topk * anchor.block_weight_share.astype(np.float64)))
    mean_abs_linear_delta = float(np.abs(profile.block_linear_matrix.astype(np.float64) - anchor.block_linear_matrix.astype(np.float64)).mean())

    return {
        "intrinsic_weighted_cosine": weighted_cosine,
        "intrinsic_mean_cosine": float(block_cosines.mean()),
        "intrinsic_min_block_cosine": float(block_cosines.min()),
        "intrinsic_weighted_topk_overlap": weighted_topk,
        "intrinsic_mean_topk_overlap": float(block_topk.mean()),
        "intrinsic_block_strength_cosine": float(block_strength_cosine),
        "intrinsic_mean_abs_linear_delta": mean_abs_linear_delta,
        "intrinsic_block_cosines": [float(value) for value in block_cosines.tolist()],
        "intrinsic_block_topk_overlap": [float(value) for value in block_topk.tolist()],
        "mean_logprob": profile.mean_logprob,
        "loss": profile.loss,
        "token_count": profile.token_count,
    }


def compose_intrinsic_anchor_score(
    score_payload: dict[str, Any],
    max_length: int,
    length_floor_ratio: float = 0.625,
) -> dict[str, float]:
    length_utilization = min(float(score_payload["token_count"]) / max(max_length, 1), 1.0)
    if length_utilization >= length_floor_ratio:
        length_gate = 1.0
    else:
        length_gate = math.sqrt(max(length_utilization / max(length_floor_ratio, EPS), EPS))
    anchor_score = (
        float(score_payload["intrinsic_weighted_topk_overlap"])
        * float(score_payload["intrinsic_block_strength_cosine"])
        * length_gate
    )
    return {
        "length_utilization": float(length_utilization),
        "length_gate": float(length_gate),
        "intrinsic_anchor_score": float(anchor_score),
    }


def select_evenly_spaced(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return rows[:]
    positions = np.linspace(0, len(rows) - 1, num=limit, dtype=int)
    return [rows[int(index)] for index in positions.tolist()]


def pearson_correlation(values_a: list[float], values_b: list[float]) -> float | None:
    if len(values_a) < 2 or len(values_b) < 2:
        return None
    left = np.asarray(values_a, dtype=np.float64)
    right = np.asarray(values_b, dtype=np.float64)
    if float(left.std()) <= EPS or float(right.std()) <= EPS:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    index = 0
    while index < len(values):
        start = index
        current = values[order[index]]
        while index < len(values) and values[order[index]] == current:
            index += 1
        mean_rank = (start + index - 1) / 2.0 + 1.0
        ranks[order[start:index]] = mean_rank
    return ranks


def spearman_correlation(values_a: list[float], values_b: list[float]) -> float | None:
    if len(values_a) < 2 or len(values_b) < 2:
        return None
    left = np.asarray(values_a, dtype=np.float64)
    right = np.asarray(values_b, dtype=np.float64)
    if float(left.std()) <= EPS or float(right.std()) <= EPS:
        return None
    left_rank = rankdata(left)
    right_rank = rankdata(right)
    return pearson_correlation(left_rank.tolist(), right_rank.tolist())