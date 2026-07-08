#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


EPS = 1e-12


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= EPS:
        return 0.0
    value = float(np.dot(a, b) / denom)
    return max(min(value, 1.0), -1.0)


def select_start_token(tokenizer) -> int:
    for token_id in [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]:
        if token_id is not None:
            return int(token_id)
    raise RuntimeError("Tokenizer does not define a usable start token.")


def block_token_ids(tokenizer) -> list[int]:
    return sorted({int(token_id) for token_id in tokenizer.all_special_ids if token_id is not None})


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = cumulative_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


@torch.inference_mode()
def sample_prefix(
    model,
    start_token_id: int,
    prefix_len: int,
    top_k: int,
    top_p: float,
    temperature: float,
    blocked_token_ids: list[int],
) -> list[int]:
    device = next(model.parameters()).device
    input_ids = torch.tensor([[start_token_id]], device=device)
    generated: list[int] = []
    past_key_values = None
    for _ in range(prefix_len):
        outputs = model(input_ids=input_ids, use_cache=True, past_key_values=past_key_values)
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
        if blocked_token_ids:
            logits[:, blocked_token_ids] = float("-inf")
        logits = logits / max(temperature, 1e-6)
        if top_k > 0:
            values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
            threshold = values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
        logits = top_p_filter(logits, top_p)
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated.append(int(next_token.item()))
        input_ids = next_token
    return generated


def locate_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidates = [
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ]
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return list(layers)
    raise RuntimeError("Unable to locate decoder layers.")


@dataclass
class ChunkMetrics:
    prefix_length: int
    total_strength: float
    log_strength: float
    decay_rate: float
    entropy_ratio: float
    effective_blocks_ratio: float
    shape_vector: np.ndarray
    response_vector: np.ndarray


@dataclass
class ReferenceChunkStats:
    chunk_end: int
    shape_center: np.ndarray
    log_strength_mean: float
    log_strength_std: float
    decay_mean: float
    decay_std: float
    effective_blocks_ratio_mean: float
    effective_blocks_ratio_std: float
    entropy_ratio_mean: float
    entropy_ratio_std: float


@dataclass
class TrajectoryReference:
    chunk_size: int
    num_blocks: int
    loss_mode: str
    chunks: dict[int, ReferenceChunkStats]

    @classmethod
    def from_path(cls, path: str | Path) -> "TrajectoryReference":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks: dict[int, ReferenceChunkStats] = {}
        for row in payload["chunks"]:
            chunk_end = int(row["chunk_end"])
            chunks[chunk_end] = ReferenceChunkStats(
                chunk_end=chunk_end,
                shape_center=np.asarray(row["shape_center"], dtype=np.float64),
                log_strength_mean=float(row["log_strength_mean"]),
                log_strength_std=max(float(row["log_strength_std"]), 1e-6),
                decay_mean=float(row["decay_mean"]),
                decay_std=max(float(row["decay_std"]), 1e-6),
                effective_blocks_ratio_mean=float(row["effective_blocks_ratio_mean"]),
                effective_blocks_ratio_std=max(float(row["effective_blocks_ratio_std"]), 1e-6),
                entropy_ratio_mean=float(row["entropy_ratio_mean"]),
                entropy_ratio_std=max(float(row["entropy_ratio_std"]), 1e-6),
            )
        return cls(
            chunk_size=int(payload["chunk_size"]),
            num_blocks=int(payload["num_blocks"]),
            loss_mode=str(payload.get("loss_mode", "prefix")),
            chunks=chunks,
        )

    def stats_for_prefix(self, prefix_length: int) -> ReferenceChunkStats:
        if prefix_length not in self.chunks:
            raise KeyError(f"No reference trajectory stats for prefix_length={prefix_length}")
        return self.chunks[prefix_length]


def normalized_entropy(probs: np.ndarray) -> float:
    total = float(probs.sum())
    if total <= EPS:
        return 0.0
    normalized = np.clip(probs / total, EPS, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(entropy / math.log(len(normalized)))


def effective_blocks_ratio(probs: np.ndarray) -> float:
    total = float(probs.sum())
    if total <= EPS:
        return 0.0
    normalized = np.clip(probs / total, EPS, None)
    entropy = -float(np.sum(normalized * np.log(normalized)))
    return float(math.exp(entropy) / len(normalized))


class AllBlockTrajectoryScorer:
    def __init__(self, model: torch.nn.Module, chunk_size: int, loss_mode: str = "prefix"):
        self.model = model
        self.chunk_size = chunk_size
        if loss_mode not in {"prefix", "chunk"}:
            raise ValueError(f"Unsupported loss_mode={loss_mode}")
        self.loss_mode = loss_mode
        self.blocks = locate_decoder_layers(model)
        self.hook_state: dict[int, torch.Tensor | None] = {index: None for index in range(len(self.blocks))}
        self.hooks: list[Any] = []
        for block_index, block in enumerate(self.blocks):
            self.hooks.append(block.register_forward_hook(self._make_hook(block_index), with_kwargs=True))

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()

    def _make_hook(self, block_index: int):
        def capture_block_input(_module, input_args, input_kwargs, _output):
            hidden = input_kwargs.get("hidden_states")
            if hidden is None and input_args:
                hidden = input_args[0]
            if isinstance(hidden, torch.Tensor):
                if hidden.requires_grad:
                    hidden.retain_grad()
                self.hook_state[block_index] = hidden

        return capture_block_input

    def compute_prefix_metrics(self, token_ids: list[int]) -> ChunkMetrics:
        if len(token_ids) < 2:
            raise RuntimeError("Need at least two tokens to compute prefix metrics.")
        if len(token_ids) < self.chunk_size:
            raise RuntimeError(
                f"Prefix length {len(token_ids)} is shorter than chunk_size={self.chunk_size}."
            )

        device = next(self.model.parameters()).device
        input_ids = torch.tensor([token_ids], device=device)
        labels = input_ids.clone()
        if self.loss_mode == "chunk":
            chunk_cut = max(len(token_ids) - self.chunk_size, 1)
            labels[:, :chunk_cut] = -100

        self.model.zero_grad(set_to_none=True)
        for block_index in range(len(self.blocks)):
            self.hook_state[block_index] = None

        with torch.enable_grad():
            outputs = self.model(input_ids=input_ids, labels=labels, use_cache=False)
            outputs.loss.backward()

        strengths: list[float] = []
        for block_index in range(len(self.blocks)):
            hidden_states = self.hook_state[block_index]
            if hidden_states is None or hidden_states.grad is None:
                raise RuntimeError(f"Missing block gradient for block {block_index}")
            grad = hidden_states.grad.detach()[0].float()
            strengths.append(float(grad.pow(2).sum().item()))

        response = np.asarray(strengths, dtype=np.float64)
        total_strength = float(response.sum())
        normalized_response = response / max(total_strength, EPS)
        log_response = np.log(np.clip(response, EPS, None))
        centered_shape = log_response - log_response.mean()
        shape_vector = centered_shape / max(np.linalg.norm(centered_shape), EPS)
        layers = np.arange(len(response), dtype=np.float64)
        slope = float(np.polyfit(layers, log_response, deg=1)[0]) if len(response) > 1 else 0.0
        return ChunkMetrics(
            prefix_length=len(token_ids),
            total_strength=total_strength,
            log_strength=float(math.log(max(total_strength, EPS))),
            decay_rate=float(-slope),
            entropy_ratio=normalized_entropy(normalized_response),
            effective_blocks_ratio=effective_blocks_ratio(normalized_response),
            shape_vector=shape_vector,
            response_vector=response,
        )


def trajectory_pool_center_potential(
    metrics: ChunkMetrics,
    ref_stats: ReferenceChunkStats,
) -> tuple[float, dict[str, float]]:
    cosine_to_center = cosine_similarity(metrics.shape_vector, ref_stats.shape_center)
    shape_match = 0.5 * (1.0 + cosine_to_center)
    strength_match = float(
        math.exp(-abs(metrics.log_strength - ref_stats.log_strength_mean) / max(ref_stats.log_strength_std, 1e-6))
    )
    decay_match = float(
        math.exp(-abs(metrics.decay_rate - ref_stats.decay_mean) / max(ref_stats.decay_std, 1e-6))
    )
    coverage_match = float(
        math.exp(
            -abs(metrics.effective_blocks_ratio - ref_stats.effective_blocks_ratio_mean)
            / max(ref_stats.effective_blocks_ratio_std, 1e-6)
        )
    )
    entropy_match = float(
        math.exp(
            -abs(metrics.entropy_ratio - ref_stats.entropy_ratio_mean) / max(ref_stats.entropy_ratio_std, 1e-6)
        )
    )
    core_match = float(math.sqrt(max(shape_match * strength_match, EPS)))
    potential = float(2.0 * core_match - 1.0)
    return potential, {
        "cosine_to_center": float(cosine_to_center),
        "shape_match": float(shape_match),
        "strength_match": float(strength_match),
        "core_match": float(core_match),
        "decay_match": float(decay_match),
        "coverage_match": float(coverage_match),
        "entropy_match": float(entropy_match),
        "current_potential": float(potential),
        "log_strength": float(metrics.log_strength),
        "decay_rate": float(metrics.decay_rate),
        "effective_blocks_ratio": float(metrics.effective_blocks_ratio),
        "entropy_ratio": float(metrics.entropy_ratio),
    }


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows