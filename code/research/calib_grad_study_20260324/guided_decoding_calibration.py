#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Token-level guided decoding with chunk-level all-block reranking.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--out-file", required=True, help="Output jsonl path.")
    parser.add_argument("--strategy", default="poe_full", choices=["lm_only", "poe_shape", "poe_shape_strength", "poe_full"], help="Guidance strategy.")
    parser.add_argument("--num-sequences", type=int, default=128, help="Number of exact-length sequences to keep.")
    parser.add_argument("--target-length", type=int, default=512, help="Exact number of non-special tokens per sequence.")
    parser.add_argument("--chunk-size", type=int, default=64, help="Chunk size for local reranking.")
    parser.add_argument("--num-beams", type=int, default=3, help="Beam width.")
    parser.add_argument("--prefix-min", type=int, default=4, help="Minimum sampled prefix length.")
    parser.add_argument("--prefix-max", type=int, default=8, help="Maximum sampled prefix length.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling for random prefix stage.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling for random prefix stage.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for random prefix stage.")
    parser.add_argument("--max-attempts", type=int, default=4096, help="Maximum generation attempts.")
    parser.add_argument("--bootstrap-file", default=None, help="Existing bootstrap prior json path.")
    parser.add_argument("--bootstrap-out", default=None, help="Output path for bootstrap prior json.")
    parser.add_argument("--bootstrap-sequences", type=int, default=24, help="Number of short bootstrap sequences.")
    parser.add_argument("--bootstrap-length", type=int, default=192, help="Bootstrap sequence length.")
    parser.add_argument("--guidance-scale", type=float, default=0.8, help="Global scale for chunk guidance bonus.")
    parser.add_argument("--shape-kappa", type=float, default=3.0, help="Von-Mises-Fisher concentration for shape term.")
    parser.add_argument("--shape-weight", type=float, default=1.0, help="Weight for shape term.")
    parser.add_argument("--strength-weight", type=float, default=0.4, help="Weight for strength term.")
    parser.add_argument("--decay-weight", type=float, default=0.35, help="Weight for slow-decay term.")
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Penalty applied to previously used tokens during beam expansion.")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6, help="Block repeated ngrams of this size during beam expansion.")
    parser.add_argument("--seed", type=int, default=20260324, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"], help="Model loading dtype.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def select_start_token(tokenizer: AutoTokenizer) -> int:
    for token_id in [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]:
        if token_id is not None:
            return int(token_id)
    raise RuntimeError("Tokenizer does not define a usable start token.")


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
    tokenizer: AutoTokenizer,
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
    total_strength: float
    cosine_to_center: float
    decay_rate: float
    log_strength: float
    shape_vector: np.ndarray
    response_vector: np.ndarray


class AllBlockGuidanceScorer:
    def __init__(self, model: torch.nn.Module, chunk_size: int):
        self.model = model
        self.chunk_size = chunk_size
        self.blocks = locate_decoder_layers(model)
        self.hook_state: dict[int, torch.Tensor | None] = {index: None for index in range(len(self.blocks))}
        self.hooks: list[Any] = []
        for block_index, block in enumerate(self.blocks):
            self.hooks.append(block.register_forward_hook(self._make_hook(block_index), with_kwargs=True))
        self.reference_center: np.ndarray | None = None
        self.log_strength_mean = 0.0
        self.log_strength_std = 1.0
        self.decay_mean = 0.0
        self.decay_std = 1.0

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

    def set_reference_stats(self, stats: dict[str, Any]) -> None:
        self.reference_center = np.asarray(stats["shape_center"], dtype=np.float64)
        self.log_strength_mean = float(stats["log_strength_mean"])
        self.log_strength_std = max(float(stats["log_strength_std"]), 1e-6)
        self.decay_mean = float(stats["decay_mean"])
        self.decay_std = max(float(stats["decay_std"]), 1e-6)

    def build_reference_stats(self, token_sequences: list[list[int]]) -> dict[str, Any]:
        shape_rows: list[np.ndarray] = []
        log_strength_rows: list[float] = []
        decay_rows: list[float] = []
        for token_ids in token_sequences:
            chunk_metrics = self.sequence_chunk_metrics(token_ids)
            for metrics in chunk_metrics:
                shape_rows.append(metrics.shape_vector)
                log_strength_rows.append(metrics.log_strength)
                decay_rows.append(metrics.decay_rate)
        if not shape_rows:
            raise RuntimeError("Bootstrap stage did not produce any chunk metrics.")
        shape_matrix = np.stack(shape_rows, axis=0)
        center = shape_matrix.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-12)
        stats = {
            "num_chunk_records": len(shape_rows),
            "shape_center": center.tolist(),
            "log_strength_mean": float(np.mean(log_strength_rows)),
            "log_strength_std": float(np.std(log_strength_rows) + 1e-6),
            "decay_mean": float(np.mean(decay_rows)),
            "decay_std": float(np.std(decay_rows) + 1e-6),
        }
        self.set_reference_stats(stats)
        return stats

    def sequence_chunk_metrics(self, token_ids: list[int]) -> list[ChunkMetrics]:
        rows: list[ChunkMetrics] = []
        initial = self.chunk_size
        for end in range(initial, len(token_ids) + 1, self.chunk_size):
            rows.append(self.compute_chunk_metrics(token_ids[:end]))
        return rows

    def compute_chunk_metrics(self, token_ids: list[int]) -> ChunkMetrics:
        if len(token_ids) < 2:
            raise RuntimeError("Need at least two tokens to compute chunk metrics.")

        device = next(self.model.parameters()).device
        input_ids = torch.tensor([token_ids], device=device)
        labels = input_ids.clone()
        chunk_cut = max(len(token_ids) - self.chunk_size, 1)
        labels[:, :chunk_cut] = -100

        self.model.zero_grad(set_to_none=True)
        for block_index in range(len(self.blocks)):
            self.hook_state[block_index] = None

        with torch.enable_grad():
            outputs = self.model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = outputs.loss
            loss.backward()

        strengths: list[float] = []
        for block_index in range(len(self.blocks)):
            hidden_states = self.hook_state[block_index]
            if hidden_states is None or hidden_states.grad is None:
                raise RuntimeError(f"Missing block gradient for block {block_index}")
            grad = hidden_states.grad.detach()[0].float()
            strengths.append(float(grad.pow(2).sum().item()))

        response = np.asarray(strengths, dtype=np.float64)
        total_strength = float(response.sum())
        log_response = np.log(np.clip(response, 1e-12, None))
        centered = log_response - log_response.mean()
        shape_vector = centered / max(np.linalg.norm(centered), 1e-12)
        layers = np.arange(len(response), dtype=np.float64)
        slope = float(np.polyfit(layers, log_response, deg=1)[0]) if len(response) > 1 else 0.0
        decay_rate = float(-slope)
        cosine_to_center = 0.0
        if self.reference_center is not None:
            cosine_to_center = float(np.dot(shape_vector, self.reference_center))
            cosine_to_center = max(min(cosine_to_center, 1.0), -1.0)
        return ChunkMetrics(
            total_strength=total_strength,
            cosine_to_center=cosine_to_center,
            decay_rate=decay_rate,
            log_strength=float(math.log(max(total_strength, 1e-12))),
            shape_vector=shape_vector,
            response_vector=response,
        )

    def log_normal_logpdf(self, value: float, mean: float, std: float) -> float:
        var = std * std
        return -0.5 * (math.log(2.0 * math.pi * var) + ((value - mean) ** 2) / max(var, 1e-12))

    def guidance_bonus(
        self,
        token_ids: list[int],
        strategy: str,
        guidance_scale: float,
        shape_kappa: float,
        shape_weight: float,
        strength_weight: float,
        decay_weight: float,
    ) -> tuple[float, dict[str, float]]:
        metrics = self.compute_chunk_metrics(token_ids)
        if strategy == "lm_only":
            return 0.0, {
                "cosine_to_center": metrics.cosine_to_center,
                "total_strength": metrics.total_strength,
                "log_strength": metrics.log_strength,
                "decay_rate": metrics.decay_rate,
                "chunk_guidance_bonus": 0.0,
            }

        shape_term = shape_kappa * metrics.cosine_to_center
        strength_term = self.log_normal_logpdf(metrics.log_strength, self.log_strength_mean, self.log_strength_std)
        decay_term = self.log_normal_logpdf(metrics.decay_rate, self.decay_mean, self.decay_std)

        if strategy == "poe_shape":
            log_bonus = shape_weight * shape_term
        elif strategy == "poe_shape_strength":
            log_bonus = shape_weight * shape_term + strength_weight * strength_term
        else:
            log_bonus = (
                shape_weight * shape_term
                + strength_weight * strength_term
                + decay_weight * decay_term
            )
        log_bonus *= guidance_scale
        return float(log_bonus), {
            "cosine_to_center": metrics.cosine_to_center,
            "total_strength": metrics.total_strength,
            "log_strength": metrics.log_strength,
            "decay_rate": metrics.decay_rate,
            "shape_term": float(shape_term),
            "strength_term": float(strength_term),
            "decay_term": float(decay_term),
            "chunk_guidance_bonus": float(log_bonus),
        }


class LinearInputTracker:
    def __init__(self, model: torch.nn.Module):
        self.hooks: list[Any] = []
        for module in model.modules():
            if isinstance(module, nn.Linear):
                self.hooks.append(module.register_forward_pre_hook(self._capture_input))

    def _capture_input(self, module: nn.Linear, input_args: tuple[Any, ...]) -> None:
        if input_args:
            tensor = input_args[0]
            if isinstance(tensor, torch.Tensor):
                module.input = tensor.detach()

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()


class ChunkGuidedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        scorer: AllBlockGuidanceScorer,
        initial_length: int,
        chunk_size: int,
        blocked_token_ids: list[int],
        strategy: str,
        guidance_scale: float,
        shape_kappa: float,
        shape_weight: float,
        strength_weight: float,
        decay_weight: float,
    ):
        self.scorer = scorer
        self.initial_length = initial_length
        self.chunk_size = chunk_size
        self.blocked_token_ids = blocked_token_ids
        self.strategy = strategy
        self.guidance_scale = guidance_scale
        self.shape_kappa = shape_kappa
        self.shape_weight = shape_weight
        self.strength_weight = strength_weight
        self.decay_weight = decay_weight

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.blocked_token_ids:
            scores[:, self.blocked_token_ids] = float("-inf")
        generated = input_ids.shape[1] - self.initial_length
        if generated <= 0 or generated % self.chunk_size != 0:
            return scores
        row_bonuses: list[float] = []
        for row_index in range(input_ids.shape[0]):
            token_ids = input_ids[row_index].tolist()
            bonus, _ = self.scorer.guidance_bonus(
                token_ids=token_ids,
                strategy=self.strategy,
                guidance_scale=self.guidance_scale,
                shape_kappa=self.shape_kappa,
                shape_weight=self.shape_weight,
                strength_weight=self.strength_weight,
                decay_weight=self.decay_weight,
            )
            row_bonuses.append(bonus)
        bonus_tensor = torch.tensor(row_bonuses, device=scores.device, dtype=scores.dtype).unsqueeze(-1)
        return scores + bonus_tensor


@dataclass
class BeamState:
    token_ids: list[int]
    score: float
    past_key_values: Any
    next_logits: torch.Tensor


@torch.inference_mode()
def prepare_beam_prefix(model, prefix_ids: list[int]) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([prefix_ids], device=device)
    outputs = model(input_ids=input_ids, use_cache=True)
    return BeamState(
        token_ids=prefix_ids[:],
        score=0.0,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
    )


@torch.inference_mode()
def advance_beam(model, beam: BeamState, token_id: int) -> BeamState:
    device = next(model.parameters()).device
    input_ids = torch.tensor([[token_id]], device=device)
    outputs = model(input_ids=input_ids, past_key_values=beam.past_key_values, use_cache=True)
    return BeamState(
        token_ids=beam.token_ids + [token_id],
        score=beam.score,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
    )


def rerank_beams_with_guidance(
    beams: list[BeamState],
    scorer: AllBlockGuidanceScorer,
    strategy: str,
    guidance_scale: float,
    shape_kappa: float,
    shape_weight: float,
    strength_weight: float,
    decay_weight: float,
) -> list[BeamState]:
    rescored: list[BeamState] = []
    for beam in beams:
        bonus, _ = scorer.guidance_bonus(
            token_ids=beam.token_ids,
            strategy=strategy,
            guidance_scale=guidance_scale,
            shape_kappa=shape_kappa,
            shape_weight=shape_weight,
            strength_weight=strength_weight,
            decay_weight=decay_weight,
        )
        rescored.append(
            BeamState(
                token_ids=beam.token_ids,
                score=beam.score + bonus,
                past_key_values=beam.past_key_values,
                next_logits=beam.next_logits,
            )
        )
    rescored.sort(key=lambda row: row.score, reverse=True)
    return rescored


def banned_ngram_tokens(token_ids: list[int], ngram_size: int) -> set[int]:
    if ngram_size <= 0 or len(token_ids) + 1 < ngram_size:
        return set()
    prefix = tuple(token_ids[-(ngram_size - 1) :]) if ngram_size > 1 else tuple()
    seen: dict[tuple[int, ...], set[int]] = {}
    for start in range(len(token_ids) - ngram_size + 1):
        ngram = token_ids[start : start + ngram_size]
        key = tuple(ngram[:-1]) if ngram_size > 1 else tuple()
        seen.setdefault(key, set()).add(int(ngram[-1]))
    return seen.get(prefix, set())


def manual_chunk_beam_search(
    model,
    prefix_ids: list[int],
    target_length: int,
    num_beams: int,
    chunk_size: int,
    blocked_token_ids: list[int],
    scorer: AllBlockGuidanceScorer,
    strategy: str,
    guidance_scale: float,
    shape_kappa: float,
    shape_weight: float,
    strength_weight: float,
    decay_weight: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> BeamState:
    beams = [prepare_beam_prefix(model, prefix_ids)]
    initial_length = len(prefix_ids)
    while len(beams[0].token_ids) < target_length:
        candidates: list[tuple[BeamState, int, float]] = []
        for beam in beams:
            logits = beam.next_logits.clone()
            if blocked_token_ids:
                logits[blocked_token_ids] = float("-inf")
            if repetition_penalty > 1.0 and beam.token_ids:
                seen_token_ids = sorted(set(beam.token_ids))
                logits[seen_token_ids] = logits[seen_token_ids] / repetition_penalty
            banned_tokens = banned_ngram_tokens(beam.token_ids, no_repeat_ngram_size)
            if banned_tokens:
                logits[list(banned_tokens)] = float("-inf")
            log_probs = F.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, k=num_beams)
            for log_prob, token_id in zip(top_log_probs.tolist(), top_indices.tolist()):
                candidates.append((beam, int(token_id), float(beam.score + log_prob)))
        candidates.sort(key=lambda row: row[2], reverse=True)
        selected = candidates[:num_beams]
        new_beams: list[BeamState] = []
        for parent_beam, token_id, score in selected:
            child = advance_beam(model, parent_beam, token_id)
            child.score = score
            new_beams.append(child)
        generated_tokens = len(new_beams[0].token_ids) - initial_length
        if generated_tokens > 0 and generated_tokens % chunk_size == 0:
            new_beams = rerank_beams_with_guidance(
                beams=new_beams,
                scorer=scorer,
                strategy=strategy,
                guidance_scale=guidance_scale,
                shape_kappa=shape_kappa,
                shape_weight=shape_weight,
                strength_weight=strength_weight,
                decay_weight=decay_weight,
            )
        else:
            new_beams.sort(key=lambda row: row.score, reverse=True)
        beams = new_beams[:num_beams]
    return beams[0]


@torch.inference_mode()
def greedy_complete(model, prefix_ids: list[int], target_length: int, blocked_token_ids: list[int]) -> list[int]:
    beam = prepare_beam_prefix(model, prefix_ids)
    while len(beam.token_ids) < target_length:
        logits = beam.next_logits.clone()
        if blocked_token_ids:
            logits[blocked_token_ids] = float("-inf")
        token_id = int(torch.argmax(logits).item())
        beam = advance_beam(model, beam, token_id)
    return beam.token_ids


@torch.inference_mode()
def compute_sequence_logprob(model, token_ids: list[int]) -> float:
    device = next(model.parameters()).device
    input_ids = torch.tensor([token_ids], device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1)
    target_ids = input_ids[:, 1:]
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)[0]
    if token_log_probs.numel() == 0:
        return 0.0
    return float(token_log_probs.mean().item())


def generate_bootstrap_sequences(
    model,
    tokenizer: AutoTokenizer,
    scorer: AllBlockGuidanceScorer,
    start_token_id: int,
    blocked_token_ids: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    bootstrap_sequences: list[list[int]] = []
    attempts = 0
    while len(bootstrap_sequences) < args.bootstrap_sequences and attempts < args.bootstrap_sequences * 6:
        attempts += 1
        prefix_len = random.randint(args.prefix_min, args.prefix_max)
        prefix_ids = sample_prefix(
            model=model,
            tokenizer=tokenizer,
            start_token_id=start_token_id,
            prefix_len=prefix_len,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            blocked_token_ids=blocked_token_ids,
        )
        token_ids = greedy_complete(
            model=model,
            prefix_ids=prefix_ids,
            target_length=args.bootstrap_length,
            blocked_token_ids=blocked_token_ids,
        )
        if len(token_ids) == args.bootstrap_length:
            bootstrap_sequences.append(token_ids)
    if len(bootstrap_sequences) < args.bootstrap_sequences:
        raise RuntimeError("Unable to build enough bootstrap sequences for guidance prior.")
    stats = scorer.build_reference_stats(bootstrap_sequences)
    stats["bootstrap_sequences"] = args.bootstrap_sequences
    stats["bootstrap_length"] = args.bootstrap_length
    stats["chunk_size"] = args.chunk_size
    return stats


def summarize_chunk_records(chunk_records: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "cosine_to_center",
        "total_strength",
        "log_strength",
        "decay_rate",
        "chunk_guidance_bonus",
    ]
    return {
        f"mean_{key}": float(np.mean([row[key] for row in chunk_records])) if chunk_records else 0.0
        for key in keys
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dtype = get_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    start_token_id = select_start_token(tokenizer)
    blocked_token_ids = sorted({token_id for token_id in tokenizer.all_special_ids if token_id is not None})
    scorer = AllBlockGuidanceScorer(model=model, chunk_size=args.chunk_size)

    try:
        if args.bootstrap_file:
            bootstrap_stats = json.loads(Path(args.bootstrap_file).read_text(encoding="utf-8"))
            scorer.set_reference_stats(bootstrap_stats)
        elif args.strategy == "lm_only":
            bootstrap_stats = {
                "num_chunk_records": 0,
                "shape_center": [0.0 for _ in range(len(scorer.blocks))],
                "log_strength_mean": 0.0,
                "log_strength_std": 1.0,
                "decay_mean": 0.0,
                "decay_std": 1.0,
            }
            scorer.set_reference_stats(bootstrap_stats)
        else:
            bootstrap_stats = generate_bootstrap_sequences(
                model=model,
                tokenizer=tokenizer,
                scorer=scorer,
                start_token_id=start_token_id,
                blocked_token_ids=blocked_token_ids,
                args=args,
            )
            if args.bootstrap_out:
                Path(args.bootstrap_out).write_text(json.dumps(bootstrap_stats, indent=2, ensure_ascii=False), encoding="utf-8")

        accepted: list[dict[str, Any]] = []
        seen_sequences: set[tuple[int, ...]] = set()
        attempts = 0
        total_start = time.time()

        while len(accepted) < args.num_sequences and attempts < args.max_attempts:
            attempts += 1
            prefix_len = random.randint(args.prefix_min, args.prefix_max)
            prefix_ids = sample_prefix(
                model=model,
                tokenizer=tokenizer,
                start_token_id=start_token_id,
                prefix_len=prefix_len,
                top_k=args.top_k,
                top_p=args.top_p,
                temperature=args.temperature,
                blocked_token_ids=blocked_token_ids,
            )
            remaining = args.target_length - len(prefix_ids)
            if remaining <= 0:
                continue
            best_beam = manual_chunk_beam_search(
                model=model,
                prefix_ids=prefix_ids,
                target_length=args.target_length,
                num_beams=args.num_beams,
                chunk_size=args.chunk_size,
                blocked_token_ids=blocked_token_ids,
                scorer=scorer,
                strategy=args.strategy,
                guidance_scale=args.guidance_scale,
                shape_kappa=args.shape_kappa,
                shape_weight=args.shape_weight,
                strength_weight=args.strength_weight,
                decay_weight=args.decay_weight,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
            token_ids = best_beam.token_ids
            if len(token_ids) != args.target_length:
                continue
            key = tuple(token_ids)
            if key in seen_sequences:
                continue

            text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            retokenized = tokenizer(text, add_special_tokens=False).input_ids
            if len(retokenized) != args.target_length:
                continue
            if tuple(retokenized) in seen_sequences:
                continue

            sequence_logprob_mean = compute_sequence_logprob(model, retokenized)
            chunk_records: list[dict[str, float]] = []
            for end in range(args.chunk_size, len(retokenized) + 1, args.chunk_size):
                _, chunk_payload = scorer.guidance_bonus(
                    token_ids=retokenized[:end],
                    strategy=args.strategy,
                    guidance_scale=args.guidance_scale,
                    shape_kappa=args.shape_kappa,
                    shape_weight=args.shape_weight,
                    strength_weight=args.strength_weight,
                    decay_weight=args.decay_weight,
                )
                chunk_payload["chunk_end"] = float(end)
                chunk_records.append(chunk_payload)

            seen_sequences.add(tuple(retokenized))
            accepted.append(
                {
                    "index": len(accepted),
                    "strategy": args.strategy,
                    "text": text,
                    "token_ids": retokenized,
                    "num_tokens": len(retokenized),
                    "prefix_length": prefix_len,
                    "num_beams": args.num_beams,
                    "sequence_logprob_mean": sequence_logprob_mean,
                    "chunk_records": chunk_records,
                    "chunk_summary": summarize_chunk_records(chunk_records),
                    "attempt": attempts,
                }
            )
            if len(accepted) % 8 == 0:
                elapsed = time.time() - total_start
                print(f"accepted {len(accepted)}/{args.num_sequences} sequences after {attempts} attempts in {elapsed:.1f}s", flush=True)

        if len(accepted) < args.num_sequences:
            raise RuntimeError(f"Only generated {len(accepted)} valid sequences after {attempts} attempts.")

        with out_file.open("w", encoding="utf-8") as handle:
            for row in accepted:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        mean_logprob = float(np.mean([row["sequence_logprob_mean"] for row in accepted]))
        mean_chunk_bonus = float(
            np.mean([
                row["chunk_summary"]["mean_chunk_guidance_bonus"]
                for row in accepted
            ])
        )
        meta = {
            "model": args.model,
            "strategy": args.strategy,
            "num_sequences": len(accepted),
            "target_length": args.target_length,
            "chunk_size": args.chunk_size,
            "num_beams": args.num_beams,
            "seed": args.seed,
            "attempts": attempts,
            "mean_sequence_logprob": mean_logprob,
            "mean_chunk_guidance_bonus": mean_chunk_bonus,
            "elapsed_seconds": float(time.time() - total_start),
            "bootstrap": bootstrap_stats,
            "guidance": {
                "scale": args.guidance_scale,
                "shape_kappa": args.shape_kappa,
                "shape_weight": args.shape_weight,
                "strength_weight": args.strength_weight,
                "decay_weight": args.decay_weight,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
            },
        }
        out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        scorer.close()


if __name__ == "__main__":
    main()