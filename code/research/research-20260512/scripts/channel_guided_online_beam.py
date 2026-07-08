#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers


DEFAULT_MODEL = "/data01/home/chenzx/model/Qwen3-8B"
DEFAULT_ANALYSIS_JSON = "research/research-20260511/results/analysis.json"
BLOCK_OUTPUT_NAME = "__block_output__"
LINEAR_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LINEAR_CAPTURE_KIND = {
    "q_proj": "input",
    "k_proj": "input",
    "v_proj": "input",
    "o_proj": "input",
    "gate_proj": "input",
    "up_proj": "input",
    "down_proj": "output",
    BLOCK_OUTPUT_NAME: "output",
}
EPS = 1e-8


@dataclass(slots=True)
class TargetChannel:
    global_index: int
    block_index: int
    linear_name: str
    channel_index: int
    label: str
    observed_mass: float
    good_weight: float = 0.0
    bad_weight: float = 0.0


@dataclass(slots=True)
class TargetSpec:
    channels: list[TargetChannel]
    good_indices: list[int]
    bad_indices: list[int]
    good_weights: np.ndarray
    bad_weights: np.ndarray
    channel_block_indices: np.ndarray
    block_weight_vector: np.ndarray
    module_to_targets: dict[tuple[int, str], list[tuple[int, int]]]

    def to_json(self) -> dict[str, Any]:
        return {
            "num_channels": len(self.channels),
            "good_channels": [self.channels[index].label for index in self.good_indices],
            "bad_channels": [self.channels[index].label for index in self.bad_indices],
            "channels": [
                {
                    "label": channel.label,
                    "block_index": channel.block_index,
                    "linear_name": channel.linear_name,
                    "channel_index": channel.channel_index,
                    "observed_mass": channel.observed_mass,
                    "good_weight": channel.good_weight,
                    "bad_weight": channel.bad_weight,
                }
                for channel in self.channels
            ],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a calibration set with channel-guided online beam search based on 20260511 channel findings."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Floating-point base model path.")
    parser.add_argument("--analysis-json", default=DEFAULT_ANALYSIS_JSON, help="20260511 analysis summary JSON.")
    parser.add_argument(
        "--channel-profile-npz",
        default=None,
        help="Optional channel_profiles.npz used to derive suppression channels. Defaults to analysis-json sibling.",
    )
    parser.add_argument("--out-file", required=True, help="Output packed JSONL path used by quantization.")
    parser.add_argument("--beam-width", type=int, default=224, help="Active beams kept after each round.")
    parser.add_argument("--final-select", type=int, default=128, help="Final selected sample count.")
    parser.add_argument("--branch-topk", type=int, default=4, help="Top-k next-token branches expanded per beam each round.")
    parser.add_argument("--target-length", type=int, default=512, help="Target non-special token count per sample.")
    parser.add_argument("--chunk-size", type=int, default=32, help="Chunk size used for online beam-search control points.")
    parser.add_argument("--gen-batch-size", type=int, default=16, help="Batch size for branch scoring and greedy chunk completion.")
    parser.add_argument("--good-topk", type=int, default=12, help="How many observed beneficial channels to keep.")
    parser.add_argument("--bad-topk", type=int, default=12, help="How many observed harmful channels to keep.")
    parser.add_argument("--good-scale", type=float, default=1.0, help="Scale on beneficial-channel evidence in the signed block-balance metric.")
    parser.add_argument("--bad-scale", type=float, default=1.0, help="Scale on harmful-channel evidence in the signed block-balance metric.")
    parser.add_argument("--guidance-scale", type=float, default=0.85, help="Scale applied to the standardized round guidance bonus.")
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6)
    parser.add_argument("--min-mean-logprob", type=float, default=-4.5, help="Discard final candidates below this average token log-probability.")
    parser.add_argument("--novelty-weight", type=float, default=0.10, help="Small diversity weight used only in final greedy selection.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def maybe_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Required artifact not found: {resolved}")
    return resolved


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= EPS or not np.isfinite(norm):
        return np.zeros_like(vector)
    return vector / norm


def block_special_tokens(logits: torch.Tensor, tokenizer: Any, allow_bos: bool = False) -> torch.Tensor:
    blocked_ids: list[int] = []
    for token_id in tokenizer.all_special_ids:
        if token_id is None:
            continue
        if allow_bos and token_id == tokenizer.bos_token_id:
            continue
        blocked_ids.append(int(token_id))
    if blocked_ids:
        logits[:, blocked_ids] = float("-inf")
    return logits


def select_start_token(tokenizer: Any) -> int:
    for token_id in (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id):
        if token_id is not None:
            return int(token_id)
    return 0


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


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


def load_model_and_blocks(
    model_path: str,
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool,
    transformers_src: str | None,
) -> tuple[Any, torch.nn.Module, list[torch.nn.Module]]:
    tokenizer, model = load_tokenizer_and_model(
        model_path=model_path,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    model.eval()
    model.config.use_cache = False
    return tokenizer, model, resolve_decoder_blocks(model)


def derive_bad_channels(
    payload: dict[str, Any],
    channel_profile_npz: str | Path,
    bad_topk: int,
) -> list[dict[str, Any]]:
    if bad_topk <= 0:
        return []

    arrays = np.load(maybe_path(channel_profile_npz))
    shape_anchor_key = "wikitext2__mean_block_matrix"
    if shape_anchor_key not in arrays.files:
        raise KeyError(f"Missing {shape_anchor_key} in {channel_profile_npz}")
    shape_anchor = arrays[shape_anchor_key].astype(np.float64)

    quality = payload.get("quality", {})
    domain_weights: dict[str, float] = {}
    for dataset_name, stats in quality.items():
        if dataset_name == "wikitext2":
            continue
        delta = float(stats.get("delta_vs_wikitext2", 0.0))
        if delta < 0:
            domain_weights[dataset_name] = -delta
    if not domain_weights:
        domain_weights = {
            dataset_name: 1.0
            for dataset_name in quality
            if dataset_name != "wikitext2" and f"{dataset_name}__mean_block_matrix" in arrays.files
        }
    weight_total = sum(domain_weights.values())
    if weight_total <= EPS:
        return []

    low_quality_matrix = np.zeros_like(shape_anchor, dtype=np.float64)
    for dataset_name, weight in domain_weights.items():
        key = f"{dataset_name}__mean_block_matrix"
        if key not in arrays.files:
            continue
        matrix = arrays[key].astype(np.float64)
        low_quality_matrix += (weight / weight_total) * matrix

    channels_per_linear, remainder = divmod(shape_anchor.shape[1], len(LINEAR_NAMES))
    if remainder != 0:
        raise RuntimeError(
            f"Unexpected block matrix width {shape_anchor.shape[1]} for {len(LINEAR_NAMES)} linear groups"
        )

    linear_weights = np.zeros((shape_anchor.shape[0], len(LINEAR_NAMES)), dtype=np.float64)
    for item in payload.get("top_suppression_pairs", []):
        block_index = int(item["block_index"])
        linear_index = int(item["linear_index"])
        if 0 <= block_index < linear_weights.shape[0] and 0 <= linear_index < linear_weights.shape[1]:
            linear_weights[block_index, linear_index] += float(item["score"])
    if not np.any(linear_weights > 0):
        return []

    bad_matrix = low_quality_matrix * np.repeat(linear_weights, channels_per_linear, axis=1)
    flat_scores = bad_matrix.reshape(-1)
    positive_indices = np.flatnonzero(flat_scores > 0)
    if positive_indices.size == 0:
        return []
    topk = min(bad_topk, int(positive_indices.size))
    candidate_indices = positive_indices[np.argpartition(flat_scores[positive_indices], -topk)[-topk:]]
    ranked_indices = candidate_indices[np.argsort(flat_scores[candidate_indices])[::-1]]

    rows: list[dict[str, Any]] = []
    for flat_index in ranked_indices.tolist():
        block_index, global_channel_index = np.unravel_index(flat_index, bad_matrix.shape)
        linear_index, channel_index = divmod(int(global_channel_index), channels_per_linear)
        linear_name = LINEAR_NAMES[linear_index]
        rows.append(
            {
                "block_index": int(block_index),
                "linear_name": linear_name,
                "channel_index": int(channel_index),
                "label": f"B{block_index + 1:02d}.{linear_name}[{channel_index}]",
                "observed_mass": float(low_quality_matrix[block_index, global_channel_index]),
                "score": float(bad_matrix[block_index, global_channel_index]),
            }
        )
    return rows


def build_target_spec(
    analysis_json: str | Path,
    good_topk: int,
    bad_topk: int,
    channel_profile_npz: str | Path | None,
) -> TargetSpec:
    payload = read_json(analysis_json)
    if channel_profile_npz is None:
        channel_profile_npz = Path(analysis_json).with_name("channel_profiles.npz")
    merged: dict[tuple[int, str, int], TargetChannel] = {}

    def upsert(record: dict[str, Any], weight_key: str) -> None:
        linear_name = str(record.get("linear_name") or LINEAR_NAMES[int(record["linear_index"])] )
        key = (int(record["block_index"]), linear_name, int(record["channel_index"]))
        if key not in merged:
            merged[key] = TargetChannel(
                global_index=-1,
                block_index=int(record["block_index"]),
                linear_name=linear_name,
                channel_index=int(record["channel_index"]),
                label=str(record["label"]),
                observed_mass=float(record.get("observed_mass", record.get("reference_mass", 0.0))),
            )
        setattr(merged[key], weight_key, float(getattr(merged[key], weight_key) + float(record["score"])))

    for item in payload.get("top_gsm8k_boost_channels", [])[:good_topk]:
        upsert(item, "good_weight")
    for item in derive_bad_channels(payload, channel_profile_npz, bad_topk):
        upsert(item, "bad_weight")

    channels = sorted(merged.values(), key=lambda row: (row.block_index, row.linear_name, row.channel_index))
    if not channels:
        raise RuntimeError("No target channels were loaded from analysis.json")

    good_sum = sum(channel.good_weight for channel in channels)
    bad_sum = sum(channel.bad_weight for channel in channels)

    good_indices: list[int] = []
    bad_indices: list[int] = []
    good_weights = np.zeros(len(channels), dtype=np.float64)
    bad_weights = np.zeros(len(channels), dtype=np.float64)
    channel_block_indices = np.zeros(len(channels), dtype=np.int64)
    module_to_targets: dict[tuple[int, str], list[tuple[int, int]]] = {}

    for global_index, channel in enumerate(channels):
        channel.global_index = global_index
        channel_block_indices[global_index] = channel.block_index
        if channel.good_weight > 0:
            good_indices.append(global_index)
            good_weights[global_index] = channel.good_weight / max(good_sum, EPS)
        if channel.bad_weight > 0:
            bad_indices.append(global_index)
            bad_weights[global_index] = channel.bad_weight / max(bad_sum, EPS)
        module_to_targets.setdefault((channel.block_index, channel.linear_name), []).append((global_index, channel.channel_index))

    block_count = max(channel.block_index for channel in channels) + 1
    block_weight_vector = np.zeros(block_count, dtype=np.float64)
    for channel in channels:
        block_weight_vector[channel.block_index] += channel.good_weight + channel.bad_weight
    block_total = float(block_weight_vector.sum())
    if block_total <= EPS:
        raise RuntimeError("Observed block weights are not positive.")
    block_weight_vector /= block_total

    return TargetSpec(
        channels=channels,
        good_indices=good_indices,
        bad_indices=bad_indices,
        good_weights=good_weights,
        bad_weights=bad_weights,
        channel_block_indices=channel_block_indices,
        block_weight_vector=block_weight_vector,
        module_to_targets=module_to_targets,
    )


def resolve_target_modules(
    blocks: list[torch.nn.Module],
    target_spec: TargetSpec,
) -> dict[tuple[int, str], nn.Module]:
    resolved: dict[tuple[int, str], nn.Module] = {}
    for module_key in target_spec.module_to_targets:
        block_index, linear_name = module_key
        block = blocks[block_index]
        if linear_name == BLOCK_OUTPUT_NAME:
            resolved[module_key] = block
            continue
        match: nn.Module | None = None
        for name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name == linear_name or name.endswith(f".{linear_name}"):
                match = module
                break
        if match is None:
            raise KeyError(f"Unable to resolve module {linear_name} in block {block_index + 1}")
        resolved[module_key] = match
    return resolved


class TargetActivationTracker:
    def __init__(self, module_map: dict[tuple[int, str], nn.Module], target_spec: TargetSpec):
        self.module_map = module_map
        self.target_spec = target_spec
        self.last_token_only = True
        self.current: dict[tuple[int, str], torch.Tensor] = {}
        self.hooks: list[Any] = []
        self.index_cache: dict[tuple[tuple[int, str], torch.device], torch.Tensor] = {}
        for module_key, module in module_map.items():
            capture_kind = LINEAR_CAPTURE_KIND[module_key[1]]
            if capture_kind == "input":
                self.hooks.append(module.register_forward_pre_hook(self._make_input_hook(module_key)))
            else:
                self.hooks.append(module.register_forward_hook(self._make_output_hook(module_key)))

    def _indices_for(self, module_key: tuple[int, str], device: torch.device) -> torch.Tensor:
        cache_key = (module_key, device)
        cached = self.index_cache.get(cache_key)
        if cached is not None:
            return cached
        local_pairs = self.target_spec.module_to_targets[module_key]
        index_tensor = torch.tensor([channel_index for _, channel_index in local_pairs], dtype=torch.long, device=device)
        self.index_cache[cache_key] = index_tensor
        return index_tensor

    def _reduce(self, module_key: tuple[int, str], tensor: torch.Tensor) -> torch.Tensor:
        indices = self._indices_for(module_key, tensor.device)
        data = tensor.detach().float().abs()
        if data.dim() == 3:
            if self.last_token_only:
                data = data[:, -1, :]
            else:
                data = data.mean(dim=1)
        elif data.dim() != 2:
            raise RuntimeError(f"Unsupported captured tensor rank {data.dim()} for {module_key}")
        data = torch.log1p(data.index_select(dim=-1, index=indices))
        return data

    def _make_input_hook(self, module_key: tuple[int, str]):
        def hook(module: nn.Module, input_args: tuple[Any, ...]) -> None:
            if not input_args:
                return
            tensor = input_args[0]
            if isinstance(tensor, torch.Tensor):
                self.current[module_key] = self._reduce(module_key, tensor)

        return hook

    def _make_output_hook(self, module_key: tuple[int, str]):
        def hook(module: nn.Module, input_args: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self.current[module_key] = self._reduce(module_key, tensor)

        return hook

    def reset(self, last_token_only: bool) -> None:
        self.last_token_only = last_token_only
        self.current = {}

    def collect(self, batch_size: int, device: torch.device) -> torch.Tensor:
        matrix = torch.zeros((batch_size, len(self.target_spec.channels)), dtype=torch.float32, device=device)
        for module_key, values in self.current.items():
            for local_index, (global_index, _) in enumerate(self.target_spec.module_to_targets[module_key]):
                matrix[:, global_index] = values[:, local_index]
        return matrix

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()


def compute_mass_terms(
    target_matrix: torch.Tensor,
    target_spec: TargetSpec,
    good_scale: float,
    bad_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    activation = target_matrix.clamp_min(0.0)
    good_weights = torch.tensor(target_spec.good_weights, dtype=activation.dtype, device=activation.device)
    bad_weights = torch.tensor(target_spec.bad_weights, dtype=activation.dtype, device=activation.device)
    channel_blocks = torch.tensor(target_spec.channel_block_indices, dtype=torch.long, device=activation.device)
    block_weights = torch.tensor(target_spec.block_weight_vector, dtype=activation.dtype, device=activation.device)

    good_contrib = activation * good_weights.unsqueeze(0)
    bad_contrib = activation * bad_weights.unsqueeze(0)

    block_count = int(block_weights.shape[0])
    good_block = torch.zeros((activation.shape[0], block_count), dtype=activation.dtype, device=activation.device)
    bad_block = torch.zeros_like(good_block)
    good_block.index_add_(1, channel_blocks, good_contrib)
    bad_block.index_add_(1, channel_blocks, bad_contrib)

    good_term = (good_block * block_weights.unsqueeze(0)).sum(dim=-1)
    bad_term = -(bad_block * block_weights.unsqueeze(0)).sum(dim=-1)
    block_balance = (good_scale * good_block - bad_scale * bad_block) / (good_scale * good_block + bad_scale * bad_block + EPS)
    metric = (block_balance * block_weights.unsqueeze(0)).sum(dim=-1)
    return activation, good_term, bad_term, metric


def mean_logprob_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] <= 1:
        return torch.zeros((logits.shape[0],), dtype=torch.float32, device=logits.device)
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target_ids = input_ids[:, 1:].unsqueeze(-1)
    gathered = log_probs.gather(dim=-1, index=target_ids).squeeze(-1)
    return gathered.mean(dim=-1)


@torch.no_grad()
def compute_topk_initial_tokens(model, tokenizer, k: int, device: torch.device) -> list[int]:
    bos = select_start_token(tokenizer)
    input_ids = torch.tensor([[bos]], dtype=torch.long, device=device)
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer, allow_bos=False)
    topk = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1)
    return [int(token_id) for token_id in topk.indices[0].tolist()]


@torch.no_grad()
def expand_beams_with_topk(
    model,
    tokenizer,
    beams: list[dict[str, Any]],
    branch_topk: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    expanded: list[dict[str, Any]] = []
    for batch_start in range(0, len(beams), batch_size):
        batch = beams[batch_start : batch_start + batch_size]
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        outputs = model(input_ids=input_ids, use_cache=False)
        logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer, allow_bos=False)
        log_probs = F.log_softmax(logits, dim=-1)
        topk = torch.topk(log_probs, k=min(branch_topk, logits.shape[-1]), dim=-1)
        for row_index, beam in enumerate(batch):
            for branch_rank in range(topk.indices.shape[1]):
                token_id = int(topk.indices[row_index, branch_rank].item())
                next_logprob = float(topk.values[row_index, branch_rank].item())
                next_tensor = torch.tensor([[token_id]], dtype=torch.long)
                branched_ids = torch.cat([beam["input_ids"], next_tensor], dim=1)
                expanded.append(
                    {
                        "input_ids": branched_ids,
                        "seed_rank": beam["seed_rank"],
                        "branch_rank": branch_rank,
                        "branch_token_id": token_id,
                        "cumulative_logprob": float(beam["cumulative_logprob"] + next_logprob),
                        "search_score": float(beam["search_score"] + next_logprob),
                        "history": list(beam.get("history", [])),
                    }
                )
    return expanded


@torch.no_grad()
def score_branch_guidance(
    model,
    tracker: TargetActivationTracker,
    target_spec: TargetSpec,
    branches: list[dict[str, Any]],
    batch_size: int,
    good_scale: float,
    bad_scale: float,
    guidance_scale: float,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    raw_metrics: list[float] = []
    for batch_start in range(0, len(branches), batch_size):
        batch = branches[batch_start : batch_start + batch_size]
        tracker.reset(last_token_only=True)
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        _ = model(input_ids=input_ids, use_cache=False)
        target_matrix = tracker.collect(batch_size=input_ids.shape[0], device=device)
        _, good_term, bad_term, metric = compute_mass_terms(
            target_matrix=target_matrix,
            target_spec=target_spec,
            good_scale=good_scale,
            bad_scale=bad_scale,
        )
        for row_index, beam in enumerate(batch):
            beam["round_good_term"] = float(good_term[row_index].item())
            beam["round_bad_term"] = float(bad_term[row_index].item())
            beam["round_metric_raw"] = float(metric[row_index].item())
            raw_metrics.append(beam["round_metric_raw"])

    metric_array = np.asarray(raw_metrics, dtype=np.float64)
    metric_mean = float(metric_array.mean()) if metric_array.size else 0.0
    metric_std = float(metric_array.std()) if metric_array.size else 1.0
    metric_std = max(metric_std, 1e-6)
    for beam in branches:
        standardized = (beam["round_metric_raw"] - metric_mean) / metric_std
        guided_bonus = float(guidance_scale * standardized)
        beam["guided_bonus"] = guided_bonus
        beam["search_score"] = float(beam["search_score"] + guided_bonus)
        beam["round_metric_z"] = float(standardized)
    return branches


@torch.no_grad()
def greedy_complete_chunks(
    model,
    tokenizer,
    beams: list[dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> list[dict[str, Any]]:
    if max_new_tokens <= 0:
        return beams

    device = next(model.parameters()).device
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    bad_words_ids = [[int(token_id)] for token_id in tokenizer.all_special_ids if token_id is not None]
    completed: list[dict[str, Any]] = []
    for batch_start in range(0, len(beams), batch_size):
        batch = beams[batch_start : batch_start + batch_size]
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=pad_token_id,
            eos_token_id=None,
            bad_words_ids=bad_words_ids or None,
        )
        for row_index, beam in enumerate(batch):
            round_record = {
                "branch_token_id": beam["branch_token_id"],
                "branch_rank": beam["branch_rank"],
                "good_term": beam["round_good_term"],
                "bad_term": beam["round_bad_term"],
                "metric_raw": beam["round_metric_raw"],
                "metric_z": beam["round_metric_z"],
                "guided_bonus": beam["guided_bonus"],
                "search_score": beam["search_score"],
            }
            completed.append(
                {
                    **beam,
                    "input_ids": generated[row_index : row_index + 1].cpu(),
                    "history": beam["history"] + [round_record],
                }
            )
    return completed


def autoround_filter_passes(tokenizer: Any, text: str, seqlen: int) -> bool:
    input_ids = tokenizer(text, truncation=True, max_length=seqlen).input_ids
    if len(input_ids) < seqlen:
        return False
    if len(input_ids) > 1 and input_ids.count(input_ids[-1]) > seqlen // 2:
        return False
    return True


def deduplicate_ranked_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_texts: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        text = candidate["text"]
        if text in seen_texts:
            continue
        seen_texts.add(text)
        deduped.append(candidate)
    return deduped


def greedy_final_select(candidates: list[dict[str, Any]], select_size: int, novelty_weight: float) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    remaining = candidates[:]
    while remaining and len(selected) < select_size:
        best_index = None
        best_value = None
        for index, candidate in enumerate(remaining):
            base_score = float(candidate["final_metric"])
            if not selected:
                total_value = base_score
            else:
                signature = np.asarray(candidate["signature_vector"], dtype=np.float64)
                max_similarity = max(
                    float(np.dot(signature, np.asarray(item["signature_vector"], dtype=np.float64)))
                    for item in selected
                )
                novelty = max(0.0, 1.0 - max_similarity)
                total_value = base_score * ((1.0 - novelty_weight) + novelty_weight * novelty)
            if best_value is None or total_value > best_value:
                best_index = index
                best_value = total_value
        if best_index is None:
            break
        selected.append(remaining.pop(best_index))
    return selected


@torch.no_grad()
def finalize_candidates(
    model,
    tokenizer,
    tracker: TargetActivationTracker,
    target_spec: TargetSpec,
    beams: list[dict[str, Any]],
    batch_size: int,
    good_scale: float,
    bad_scale: float,
    min_mean_logprob: float,
    target_length: int,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    finalized: list[dict[str, Any]] = []
    for batch_start in range(0, len(beams), batch_size):
        batch = beams[batch_start : batch_start + batch_size]
        tracker.reset(last_token_only=False)
        input_ids = torch.cat([beam["input_ids"] for beam in batch], dim=0).to(device)
        outputs = model(input_ids=input_ids, use_cache=False)
        target_matrix = tracker.collect(batch_size=input_ids.shape[0], device=device)
        activation, good_term, bad_term, metric = compute_mass_terms(
            target_matrix=target_matrix,
            target_spec=target_spec,
            good_scale=good_scale,
            bad_scale=bad_scale,
        )
        mean_logprob = mean_logprob_from_logits(outputs.logits, input_ids)
        for row_index, beam in enumerate(batch):
            token_ids = beam["input_ids"][0].tolist()
            text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            if not text:
                continue
            if not autoround_filter_passes(tokenizer, text, target_length):
                continue
            row_mean_logprob = float(mean_logprob[row_index].item())
            if row_mean_logprob < min_mean_logprob:
                continue
            activation_vector = activation[row_index].detach().cpu().numpy().astype(np.float64)
            beam_payload = {key: value for key, value in beam.items() if key != "input_ids"}
            finalized.append(
                {
                    **beam_payload,
                    "text": text,
                    "token_ids": token_ids,
                    "final_good_term": float(good_term[row_index].item()),
                    "final_bad_term": float(bad_term[row_index].item()),
                    "final_metric": float(metric[row_index].item()),
                    "mean_logprob": row_mean_logprob,
                    "signature_vector": normalize_vector(activation_vector).tolist(),
                    "target_activation_vector": activation_vector.tolist(),
                }
            )
    return finalized


def main() -> None:
    args = parse_args()
    if args.final_select > args.beam_width:
        raise ValueError("final-select must be <= beam-width for this chunked beam-search implementation.")

    out_path = Path(args.out_file)
    ensure_dir(out_path.parent)

    target_spec = build_target_spec(
        args.analysis_json,
        args.good_topk,
        args.bad_topk,
        args.channel_profile_npz,
    )
    tokenizer, model, blocks = load_model_and_blocks(
        model_path=args.model,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    module_map = resolve_target_modules(blocks, target_spec)
    tracker = TargetActivationTracker(module_map=module_map, target_spec=target_spec)

    try:
        device = next(model.parameters()).device
        initial_tokens = compute_topk_initial_tokens(model, tokenizer, args.beam_width, device)
        bos = select_start_token(tokenizer)
        beams: list[dict[str, Any]] = [
            {
                "input_ids": torch.tensor([[bos, token_id]], dtype=torch.long),
                "seed_rank": seed_rank,
                "cumulative_logprob": 0.0,
                "search_score": 0.0,
                "history": [],
            }
            for seed_rank, token_id in enumerate(initial_tokens)
        ]

        num_rounds = math.ceil((args.target_length - 1) / args.chunk_size)
        print(
            f"Model={args.model} beams={args.beam_width} final={args.final_select} "
            f"branch_topk={args.branch_topk} rounds={num_rounds} chunk={args.chunk_size}",
            flush=True,
        )
        print(
            f"target channels: good={len(target_spec.good_indices)} bad={len(target_spec.bad_indices)} "
            f"total={len(target_spec.channels)}",
            flush=True,
        )
        start_time = time.time()

        for round_index in range(num_rounds):
            current_len = beams[0]["input_ids"].shape[1] - 1
            remaining_tokens = args.target_length - current_len
            if remaining_tokens <= 0:
                break
            chunk_tokens = min(args.chunk_size, remaining_tokens)
            branch_first = args.branch_topk
            print(
                f"round {round_index + 1}/{num_rounds}: active={len(beams)} current_len={current_len} chunk={chunk_tokens}",
                flush=True,
            )

            expanded = expand_beams_with_topk(
                model=model,
                tokenizer=tokenizer,
                beams=beams,
                branch_topk=branch_first,
                batch_size=args.gen_batch_size,
            )
            score_branch_guidance(
                model=model,
                tracker=tracker,
                target_spec=target_spec,
                branches=expanded,
                batch_size=args.gen_batch_size,
                good_scale=args.good_scale,
                bad_scale=args.bad_scale,
                guidance_scale=args.guidance_scale,
            )
            expanded.sort(
                key=lambda row: (
                    row["search_score"],
                    row["round_metric_raw"],
                    row["cumulative_logprob"],
                ),
                reverse=True,
            )
            selected = expanded[: args.beam_width]
            beams = greedy_complete_chunks(
                model=model,
                tokenizer=tokenizer,
                beams=selected,
                max_new_tokens=max(chunk_tokens - 1, 0),
                batch_size=args.gen_batch_size,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
            print(
                f"  kept {len(beams)} beams | best={beams[0]['search_score']:.4f} median={beams[len(beams)//2]['search_score']:.4f}",
                flush=True,
            )
            torch.cuda.empty_cache()

        final_records = finalize_candidates(
            model=model,
            tokenizer=tokenizer,
            tracker=tracker,
            target_spec=target_spec,
            beams=beams,
            batch_size=args.gen_batch_size,
            good_scale=args.good_scale,
            bad_scale=args.bad_scale,
            min_mean_logprob=args.min_mean_logprob,
            target_length=args.target_length,
        )
        final_records = deduplicate_ranked_candidates(
            sorted(
                final_records,
                key=lambda row: (
                    row["final_metric"],
                    row["search_score"],
                    row["mean_logprob"],
                ),
                reverse=True,
            )
        )
        selected_rows = greedy_final_select(final_records, args.final_select, args.novelty_weight)
        if len(selected_rows) < args.final_select:
            raise RuntimeError(f"Only {len(selected_rows)} valid unique candidates remained, expected {args.final_select}.")

        packed_rows = [{"text": row["text"]} for row in selected_rows]
        write_jsonl(out_path, packed_rows)
        write_jsonl(Path(str(out_path) + ".scored.jsonl"), final_records)

        summary = {
            "method": "channel_guided_online_beam_signed_block_balance",
            "model": args.model,
            "beam_width": args.beam_width,
            "final_select": args.final_select,
            "branch_topk": args.branch_topk,
            "target_length": args.target_length,
            "chunk_size": args.chunk_size,
            "good_scale": args.good_scale,
            "bad_scale": args.bad_scale,
            "guidance_scale": args.guidance_scale,
            "min_mean_logprob": args.min_mean_logprob,
            "novelty_weight": args.novelty_weight,
            "good_topk": args.good_topk,
            "bad_topk": args.bad_topk,
            "num_rounds": num_rounds,
            "num_valid_final_records": len(final_records),
            "elapsed_seconds": float(time.time() - start_time),
            "selected_summary": {
                "mean_final_metric": float(np.mean([row["final_metric"] for row in selected_rows])),
                "mean_good_term": float(np.mean([row["final_good_term"] for row in selected_rows])),
                "mean_bad_term": float(np.mean([row["final_bad_term"] for row in selected_rows])),
                "mean_search_score": float(np.mean([row["search_score"] for row in selected_rows])),
                "mean_logprob": float(np.mean([row["mean_logprob"] for row in selected_rows])),
            },
            "target_spec": target_spec.to_json(),
            "selected_rows": [
                {
                    "index": index,
                    "final_metric": row["final_metric"],
                    "final_good_term": row["final_good_term"],
                    "final_bad_term": row["final_bad_term"],
                    "search_score": row["search_score"],
                    "mean_logprob": row["mean_logprob"],
                    "text_preview": row["text"][:180],
                }
                for index, row in enumerate(selected_rows)
            ],
        }
        write_json(Path(str(out_path) + ".meta.json"), summary)
        print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False))
    finally:
        tracker.close()


if __name__ == "__main__":
    main()