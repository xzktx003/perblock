#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from transformers import AutoTokenizer


DISPLAY_NAMES = {
    "wikitext2": "WikiText2",
    "gsm8k_high": "GSM8K-High",
    "gsm8k_mid": "GSM8K-Mid",
    "gsm8k_low": "GSM8K-Low",
    "webfine_edu_high": "WebFine-Edu-High",
    "webfine_edu_mid": "WebFine-Edu-Mid",
    "webfine_edu_low": "WebFine-Edu-Low",
}

DATASET_ORDER = [
    "wikitext2",
    "gsm8k_high",
    "gsm8k_mid",
    "gsm8k_low",
    "webfine_edu_high",
    "webfine_edu_mid",
    "webfine_edu_low",
]
QUANT_DATASETS = [name for name in DATASET_ORDER if name != "wikitext2"]
LINEAR_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SOURCE_BUCKETS = {
    "gsm8k": ["gsm8k_high", "gsm8k_mid", "gsm8k_low"],
    "webfine_edu": ["webfine_edu_high", "webfine_edu_mid", "webfine_edu_low"],
}
TEXT_FOCUS_DATASETS = ["wikitext2", "gsm8k_high", "gsm8k_low", "webfine_edu_high", "webfine_edu_low"]
WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
ALPHA_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+")
MATH_PATTERN = re.compile(r"####|<<|=|\bhow many\b|\bwhat is\b|\bcalculate\b|\bsolve\b", re.IGNORECASE)
LISTLIKE_PATTERN = re.compile(r"(^|\n)([-*]|\d+\.)\s|\n.{0,40}:\s", re.IGNORECASE)
STOPWORDS = {
    "about", "after", "again", "against", "because", "before", "being", "between", "could", "every",
    "first", "found", "from", "have", "into", "later", "other", "people", "should", "their", "there",
    "these", "those", "through", "under", "until", "where", "which", "while", "would", "your", "with",
    "that", "this", "they", "them", "than", "were", "when", "what", "then", "some", "such", "many",
    "more", "most", "only", "over", "also", "upon", "like", "just", "each", "does", "been", "has",
    "had", "will", "shall", "here", "whose", "using", "used", "make", "made", "very", "much", "well",
    "into", "across", "around", "inside", "outside", "after", "before", "under", "over", "once", "twice",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-analyze 20260424 similarity buckets with channel-level gradient benefit attribution."
    )
    parser.add_argument("--source-root", default="research/research-20260424", help="Source experiment root.")
    parser.add_argument("--out-root", default="research/research-20260511", help="Output root.")
    parser.add_argument("--base-model", default="/data01/home/chenzx/model/Qwen3-8B", help="Model path used for gradient extraction.")
    parser.add_argument("--tokenizer-model", default=None, help="Optional tokenizer model path for text metrics.")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum sequence length.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model dtype passed to the original loader.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code for model/tokenizer loading.")
    parser.add_argument("--transformers-src", default=None, help="Optional local transformers checkout.")
    parser.add_argument("--tfidf-max-features", type=int, default=8192, help="Max features for TF-IDF semantic centroids.")
    parser.add_argument("--top-pairs", type=int, default=10, help="How many block-linear pairs to keep in summaries.")
    parser.add_argument("--top-channels", type=int, default=12, help="How many individual channels to keep in summaries.")
    parser.add_argument("--force-recompute", action="store_true", help="Ignore cached channel profiles and recompute them.")
    return parser.parse_args()


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip_table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def extract_markdown_table(markdown: str, heading: str) -> list[dict[str, str]]:
    lines = markdown.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != heading:
            continue
        table_lines: list[str] = []
        cursor = index + 1
        while cursor < len(lines) and not lines[cursor].startswith("|"):
            cursor += 1
        while cursor < len(lines) and lines[cursor].startswith("|"):
            table_lines.append(lines[cursor])
            cursor += 1
        if len(table_lines) < 2:
            raise ValueError(f"No markdown table found after heading: {heading}")
        headers = strip_table_cells(table_lines[0])
        rows: list[dict[str, str]] = []
        for raw_line in table_lines[2:]:
            values = strip_table_cells(raw_line)
            rows.append(dict(zip(headers, values, strict=True)))
        return rows
    raise ValueError(f"Heading not found: {heading}")


def parse_float(text: str) -> float | None:
    text = text.strip()
    if text in {"", "-"}:
        return None
    return float(text)


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def safe_div(numerator: float, denominator: float) -> float:
    if abs(denominator) <= 1e-12:
        return 0.0
    return float(numerator / denominator)


def entropy_from_values(values: np.ndarray) -> float:
    total = float(np.sum(values))
    if total <= 0:
        return 0.0
    probs = values / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def normalized_entropy(values: np.ndarray) -> float:
    if values.size <= 1:
        return 0.0
    maximum = math.log(values.size)
    if maximum <= 1e-12:
        return 0.0
    return float(entropy_from_values(values) / maximum)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def preview(text: str, limit: int = 220) -> str:
    squashed = " ".join(text.split())
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 3] + "..."


def word_tokens(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower())


def alpha_tokens(text: str) -> list[str]:
    return ALPHA_PATTERN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [token for token in alpha_tokens(text) if token not in STOPWORDS and len(token) >= 3]


def sentence_count(text: str) -> int:
    return max(len([segment for segment in SENTENCE_SPLIT_PATTERN.split(text) if segment.strip()]), 1)


def bigram_distinct_ratio(tokens: list[Any]) -> float:
    if len(tokens) < 2:
        return 0.0
    bigrams = list(zip(tokens[:-1], tokens[1:]))
    return safe_div(len(set(bigrams)), len(bigrams))


def top_distinctive_tokens(base: Counter[str], target: Counter[str], topn: int = 8) -> list[str]:
    base_total = sum(base.values()) or 1
    target_total = sum(target.values()) or 1
    alpha = 0.5
    base_vocab = max(len(base), 1)
    target_vocab = max(len(target), 1)
    scored: list[tuple[float, str]] = []
    for token, count in target.items():
        if count < 2:
            continue
        target_prob = (count + alpha) / (target_total + alpha * target_vocab)
        base_prob = (base.get(token, 0) + alpha) / (base_total + alpha * base_vocab)
        scored.append((math.log(target_prob / base_prob), token))
    scored.sort(reverse=True)
    return [token for _, token in scored[:topn]]


def load_quality_rows(report_path: Path) -> dict[str, dict[str, float]]:
    markdown = report_path.read_text(encoding="utf-8")
    rows = extract_markdown_table(markdown, "## 6. 全部任务综合结果")
    parsed: dict[str, dict[str, float]] = {}
    for row in rows:
        dataset_key = next((key for key, value in DISPLAY_NAMES.items() if value == row["Model"]), None)
        if dataset_key is None:
            continue
        parsed[dataset_key] = {
            "combined_mean": parse_float(row["Combined Mean"]) or 0.0,
            "delta_vs_wikitext2": parse_float(row["Delta vs WikiText2"]) or 0.0,
            "mean_abs_gap_to_wikitext2": parse_float(row["Mean Abs Gap vs WikiText2"]) or 0.0,
        }
    return parsed


def load_helper_module() -> Any:
    helper_path = workspace_root() / "research" / "research-20260424" / "scripts" / "build_calibration_sets.py"
    spec = importlib.util.spec_from_file_location("research_20260424_build", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load helper module from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("research_20260424_build", module)
    spec.loader.exec_module(module)
    return module


def load_reference_anchor(anchor_path: Path) -> dict[str, np.ndarray]:
    payload = np.load(anchor_path)
    return {
        "mean_block_matrix": payload["mean_block_matrix"].astype(np.float64),
        "mean_block_linear_matrix": payload["mean_block_linear_matrix"].astype(np.float64),
        "block_weights": payload["block_weights"].astype(np.float64),
        "block_weight_share": payload["block_weight_share"].astype(np.float64),
    }


def flatten_mass(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    total = float(np.sum(flat))
    if total <= epsilon:
        return np.zeros_like(flat)
    return flat / total


def pair_mass_from_channel_tensor(channel_tensor: np.ndarray) -> np.ndarray:
    pair_mass = np.sum(channel_tensor, axis=2)
    total = float(np.sum(pair_mass))
    if total <= 1e-12:
        return np.zeros_like(pair_mass)
    return pair_mass / total


def tensor_from_block_matrix(block_matrix: np.ndarray, hidden_size: int) -> np.ndarray:
    return np.asarray(block_matrix, dtype=np.float64).reshape(block_matrix.shape[0], len(LINEAR_NAMES), hidden_size)


def dataset_rows_from_manifest(manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for dataset_name in DATASET_ORDER:
        path = Path(manifest["datasets"][dataset_name]["path"])
        rows[dataset_name] = read_jsonl(path)
    return rows


def compute_dataset_profile(
    dataset_name: str,
    rows: list[dict[str, Any]],
    helper: Any,
    args: argparse.Namespace,
    tokenizer: Any,
    model: Any,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
) -> dict[str, Any]:
    block_sum: np.ndarray | None = None
    linear_sum: np.ndarray | None = None
    sample_total_strengths: list[float] = []
    sample_block_entropies: list[float] = []
    token_counts: list[int] = []
    losses: list[float] = []
    valid_rows = 0

    for row in rows:
        input_ids, attention_mask = helper.encode_text(tokenizer, row["text"], args.max_length)
        input_ids = input_ids.to(args.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(args.device)
        if input_ids.shape[-1] < 2:
            continue

        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
        loss = outputs.loss
        loss.backward()

        block_matrix, block_linear_matrix, block_strengths = helper.extract_block_profile(block_handles, hidden_size)
        if block_sum is None:
            block_sum = block_matrix.astype(np.float64)
            linear_sum = block_linear_matrix.astype(np.float64)
        else:
            block_sum += block_matrix
            linear_sum += block_linear_matrix

        sample_total_strengths.append(float(np.sum(block_strengths)))
        sample_block_entropies.append(normalized_entropy(block_strengths.astype(np.float64)))
        token_counts.append(int(input_ids.shape[-1]))
        losses.append(float(loss.detach().float().item()))
        valid_rows += 1

    if block_sum is None or linear_sum is None or valid_rows == 0:
        raise RuntimeError(f"No valid gradient rows produced for {dataset_name}")

    mean_block_matrix = block_sum / float(valid_rows)
    mean_block_linear_matrix = linear_sum / float(valid_rows)
    return {
        "dataset": dataset_name,
        "num_samples": valid_rows,
        "mean_block_matrix": mean_block_matrix,
        "mean_block_linear_matrix": mean_block_linear_matrix,
        "sample_total_strength_mean": mean(sample_total_strengths),
        "sample_block_entropy_mean": mean(sample_block_entropies),
        "mean_token_count": mean([float(value) for value in token_counts]),
        "mean_loss": mean(losses),
    }


def load_or_compute_profiles(
    args: argparse.Namespace,
    helper: Any,
    manifest: dict[str, Any],
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    results_root: Path,
) -> tuple[dict[str, dict[str, Any]], AutoTokenizer | Any]:
    cache_npz = results_root / "channel_profiles.npz"
    cache_json = results_root / "channel_profiles.json"
    reference_anchor = load_reference_anchor(Path(manifest["candidate_runs"]["gsm8k"]["scores_path"]).parent / "wikitext2_reference_anchor.npz")
    hidden_size = int(manifest["reference_anchor"]["hidden_size"])

    if cache_npz.exists() and cache_json.exists() and not args.force_recompute:
        meta = read_json(cache_json)
        npz = np.load(cache_npz)
        profiles: dict[str, dict[str, Any]] = {}
        for dataset_name in DATASET_ORDER:
            profiles[dataset_name] = {
                "dataset": dataset_name,
                "num_samples": int(meta[dataset_name]["num_samples"]),
                "mean_block_matrix": npz[f"{dataset_name}__mean_block_matrix"].astype(np.float64),
                "mean_block_linear_matrix": npz[f"{dataset_name}__mean_block_linear_matrix"].astype(np.float64),
                "sample_total_strength_mean": float(meta[dataset_name]["sample_total_strength_mean"]),
                "sample_block_entropy_mean": float(meta[dataset_name]["sample_block_entropy_mean"]),
                "mean_token_count": float(meta[dataset_name]["mean_token_count"]),
                "mean_loss": float(meta[dataset_name]["mean_loss"]),
            }
        tokenizer_model = args.tokenizer_model or args.base_model
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=args.trust_remote_code)
        return profiles, tokenizer

    tokenizer, model, blocks = helper.load_model_and_tokenizer(args)
    block_handles, actual_hidden_size = helper.resolve_linear_handles(blocks)
    if int(actual_hidden_size) != hidden_size:
        raise RuntimeError(f"Hidden size mismatch: manifest={hidden_size}, model={actual_hidden_size}")

    profiles: dict[str, dict[str, Any]] = {
        "wikitext2": {
            "dataset": "wikitext2",
            "num_samples": int(manifest["reference_anchor"]["num_samples"]),
            "mean_block_matrix": reference_anchor["mean_block_matrix"],
            "mean_block_linear_matrix": reference_anchor["mean_block_linear_matrix"],
            "sample_total_strength_mean": float(np.sum(reference_anchor["block_weights"])),
            "sample_block_entropy_mean": float(normalized_entropy(reference_anchor["block_weights"])),
            "mean_token_count": float(manifest["reference_anchor"]["mean_token_count"]),
            "mean_loss": float(manifest["reference_anchor"]["mean_loss"]),
        }
    }

    for dataset_name in QUANT_DATASETS:
        profiles[dataset_name] = compute_dataset_profile(
            dataset_name=dataset_name,
            rows=rows_by_dataset[dataset_name],
            helper=helper,
            args=args,
            tokenizer=tokenizer,
            model=model,
            block_handles=block_handles,
            hidden_size=hidden_size,
        )

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, float | int]] = {}
    for dataset_name, profile in profiles.items():
        arrays[f"{dataset_name}__mean_block_matrix"] = np.asarray(profile["mean_block_matrix"], dtype=np.float32)
        arrays[f"{dataset_name}__mean_block_linear_matrix"] = np.asarray(profile["mean_block_linear_matrix"], dtype=np.float32)
        meta[dataset_name] = {
            "num_samples": int(profile["num_samples"]),
            "sample_total_strength_mean": float(profile["sample_total_strength_mean"]),
            "sample_block_entropy_mean": float(profile["sample_block_entropy_mean"]),
            "mean_token_count": float(profile["mean_token_count"]),
            "mean_loss": float(profile["mean_loss"]),
        }
    np.savez_compressed(cache_npz, **arrays)
    write_json(cache_json, meta)
    return profiles, tokenizer


def attach_profile_views(profiles: dict[str, dict[str, Any]], hidden_size: int) -> None:
    for profile in profiles.values():
        block_matrix = np.asarray(profile["mean_block_matrix"], dtype=np.float64)
        channel_tensor = tensor_from_block_matrix(block_matrix, hidden_size)
        profile["channel_tensor"] = channel_tensor
        profile["flat_mass"] = flatten_mass(channel_tensor)
        profile["pair_mass"] = pair_mass_from_channel_tensor(channel_tensor)
        profile["block_mass"] = flatten_mass(np.linalg.norm(block_matrix, axis=1))
        profile["channel_entropy"] = float(normalized_entropy(profile["flat_mass"]))
        profile["pair_entropy"] = float(normalized_entropy(profile["pair_mass"].reshape(-1)))


def pearson_with_target(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    target_centered = target - np.mean(target)
    target_norm = float(np.linalg.norm(target_centered))
    if target_norm <= 1e-12:
        return np.zeros(matrix.shape[1], dtype=np.float64)
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    numerator = np.sum(centered * target_centered[:, None], axis=0)
    denominator = norms * target_norm
    result = np.zeros(matrix.shape[1], dtype=np.float64)
    valid = denominator > 1e-12
    result[valid] = numerator[valid] / denominator[valid]
    return result


def channel_analysis(
    profiles: dict[str, dict[str, Any]],
    quality_rows: dict[str, dict[str, float]],
    hidden_size: int,
) -> dict[str, Any]:
    reference = profiles["wikitext2"]
    reference_mass = np.asarray(reference["flat_mass"], dtype=np.float64)
    reference_pair_mass = np.asarray(reference["pair_mass"], dtype=np.float64)
    epsilon = 1e-12

    quality = np.asarray([quality_rows[name]["combined_mean"] for name in QUANT_DATASETS], dtype=np.float64)
    dataset_masses = np.stack([np.asarray(profiles[name]["flat_mass"], dtype=np.float64) for name in QUANT_DATASETS], axis=0)
    log_ratio = np.log(dataset_masses + epsilon) - np.log(reference_mass[None, :] + epsilon)
    closeness = -np.abs(log_ratio)

    alignment_corr = pearson_with_target(closeness, quality)
    activation_corr = pearson_with_target(log_ratio, quality)
    alignment_importance = reference_mass * np.clip(alignment_corr, 0.0, None)
    boost_importance = reference_mass * np.clip(activation_corr, 0.0, None)
    suppression_importance = reference_mass * np.clip(-activation_corr, 0.0, None)

    pair_shape = (reference["channel_tensor"].shape[0], len(LINEAR_NAMES), hidden_size)
    pair_alignment = alignment_importance.reshape(pair_shape).sum(axis=2)
    pair_boost = boost_importance.reshape(pair_shape).sum(axis=2)
    pair_suppression = suppression_importance.reshape(pair_shape).sum(axis=2)

    source_modes: dict[str, dict[str, Any]] = {}
    for source_name, dataset_names in SOURCE_BUCKETS.items():
        source_quality = np.asarray([quality_rows[name]["combined_mean"] for name in dataset_names], dtype=np.float64)
        source_mass = np.stack([np.asarray(profiles[name]["flat_mass"], dtype=np.float64) for name in dataset_names], axis=0)
        source_log_ratio = np.log(source_mass + epsilon) - np.log(reference_mass[None, :] + epsilon)
        source_closeness = -np.abs(source_log_ratio)
        source_alignment_corr = pearson_with_target(source_closeness, source_quality)
        source_activation_corr = pearson_with_target(source_log_ratio, source_quality)
        source_alignment_importance = reference_mass * np.clip(source_alignment_corr, 0.0, None)
        source_boost_importance = reference_mass * np.clip(source_activation_corr, 0.0, None)
        source_suppression_importance = reference_mass * np.clip(-source_activation_corr, 0.0, None)
        source_modes[source_name] = {
            "alignment_importance": source_alignment_importance.reshape(pair_shape).sum(axis=2),
            "boost_importance": source_boost_importance.reshape(pair_shape).sum(axis=2),
            "suppression_importance": source_suppression_importance.reshape(pair_shape).sum(axis=2),
            "alignment_importance_channel": source_alignment_importance,
            "boost_importance_channel": source_boost_importance,
            "suppression_importance_channel": source_suppression_importance,
            "activation_corr": source_activation_corr.reshape(pair_shape),
            "alignment_corr": source_alignment_corr.reshape(pair_shape),
        }

    return {
        "reference_mass": reference_mass,
        "reference_pair_mass": reference_pair_mass,
        "log_ratio": log_ratio,
        "closeness": closeness,
        "alignment_corr": alignment_corr,
        "activation_corr": activation_corr,
        "alignment_importance": alignment_importance,
        "boost_importance": boost_importance,
        "suppression_importance": suppression_importance,
        "pair_alignment": pair_alignment,
        "pair_boost": pair_boost,
        "pair_suppression": pair_suppression,
        "source_modes": source_modes,
    }


def pair_label(block_index: int, linear_index: int) -> str:
    return f"B{block_index + 1:02d}.{LINEAR_NAMES[linear_index]}"


def channel_label(flat_index: int, hidden_size: int) -> str:
    block_index, residual = divmod(flat_index, len(LINEAR_NAMES) * hidden_size)
    linear_index, channel_index = divmod(residual, hidden_size)
    return f"B{block_index + 1:02d}.{LINEAR_NAMES[linear_index]}[{channel_index}]"


def top_pair_records(matrix: np.ndarray, topk: int) -> list[dict[str, Any]]:
    flat = matrix.reshape(-1)
    if flat.size == 0:
        return []
    topk = min(topk, flat.size)
    indices = np.argpartition(-flat, topk - 1)[:topk]
    indices = indices[np.argsort(-flat[indices])]
    records: list[dict[str, Any]] = []
    for flat_index in indices.tolist():
        block_index, linear_index = divmod(flat_index, len(LINEAR_NAMES))
        records.append(
            {
                "block_index": block_index,
                "linear_index": linear_index,
                "label": pair_label(block_index, linear_index),
                "score": float(flat[flat_index]),
            }
        )
    return records


def top_channel_records(scores: np.ndarray, reference_mass: np.ndarray, hidden_size: int, topk: int) -> list[dict[str, Any]]:
    if scores.size == 0:
        return []
    topk = min(topk, scores.size)
    indices = np.argpartition(-scores, topk - 1)[:topk]
    indices = indices[np.argsort(-scores[indices])]
    records: list[dict[str, Any]] = []
    for index in indices.tolist():
        block_index, residual = divmod(index, len(LINEAR_NAMES) * hidden_size)
        linear_index, channel_index = divmod(residual, hidden_size)
        records.append(
            {
                "flat_index": index,
                "block_index": block_index,
                "linear_index": linear_index,
                "channel_index": channel_index,
                "label": channel_label(index, hidden_size),
                "score": float(scores[index]),
                "reference_mass": float(reference_mass[index]),
            }
        )
    return records


def family_mass_share(matrix: np.ndarray) -> dict[str, float]:
    family = np.sum(matrix, axis=0)
    total = float(np.sum(family))
    if total <= 1e-12:
        return {name: 0.0 for name in LINEAR_NAMES}
    return {name: float(value / total) for name, value in zip(LINEAR_NAMES, family.tolist(), strict=True)}


def block_mass_share(matrix: np.ndarray, topk: int = 6) -> list[dict[str, Any]]:
    scores = np.sum(matrix, axis=1)
    total = float(np.sum(scores))
    if total <= 1e-12:
        return []
    indices = np.argpartition(-scores, min(topk, scores.size) - 1)[: min(topk, scores.size)]
    indices = indices[np.argsort(-scores[indices])]
    return [{"block": int(index + 1), "share": float(scores[index] / total)} for index in indices.tolist()]


def bucket_summary_rows(
    manifest: dict[str, Any],
    profiles: dict[str, dict[str, Any]],
    quality_rows: dict[str, dict[str, float]],
    top_alignment_pairs: list[dict[str, Any]],
    top_gsm8k_boost_pairs: list[dict[str, Any]],
) -> list[list[str]]:
    reference = profiles["wikitext2"]
    reference_pair_mass = np.asarray(reference["pair_mass"], dtype=np.float64)
    alignment_indices = [(item["block_index"], item["linear_index"]) for item in top_alignment_pairs]
    boost_indices = [(item["block_index"], item["linear_index"]) for item in top_gsm8k_boost_pairs]

    rows: list[list[str]] = []
    for dataset_name in QUANT_DATASETS:
        profile = profiles[dataset_name]
        dataset_pair_mass = np.asarray(profile["pair_mass"], dtype=np.float64)
        alignment_score = mean(
            [
                float(-abs(math.log((dataset_pair_mass[b, l] + 1e-12) / (reference_pair_mass[b, l] + 1e-12))))
                for b, l in alignment_indices
            ]
        )
        boost_score = mean(
            [
                float(math.log((dataset_pair_mass[b, l] + 1e-12) / (reference_pair_mass[b, l] + 1e-12)))
                for b, l in boost_indices
            ]
        )
        rows.append(
            [
                DISPLAY_NAMES[dataset_name],
                f"{quality_rows[dataset_name]['combined_mean']:.4f}",
                f"{manifest['datasets'][dataset_name]['weighted_mean_cosine_mean']:.4f}",
                f"{cosine_similarity(profile['flat_mass'], reference['flat_mass']):.4f}",
                f"{profile['sample_total_strength_mean']:.4f}",
                f"{profile['channel_entropy']:.4f}",
                f"{alignment_score:.4f}",
                f"{boost_score:.4f}",
            ]
        )
    return rows


def token_counter(rows: list[dict[str, Any]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(content_tokens(row["text"]))
    return counter


def build_semantic_metrics(dataset_rows: dict[str, list[dict[str, Any]]], max_features: int) -> dict[str, dict[str, float]]:
    corpus = [row["text"] for dataset in TEXT_FOCUS_DATASETS for row in dataset_rows[dataset]]
    if not corpus:
        return {name: {"semantic_cosine_to_wikitext2": 0.0, "semantic_dispersion": 0.0} for name in TEXT_FOCUS_DATASETS}
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), stop_words="english", min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for dataset_name in TEXT_FOCUS_DATASETS:
        next_cursor = cursor + len(dataset_rows[dataset_name])
        offsets[dataset_name] = (cursor, next_cursor)
        cursor = next_cursor

    centroids: dict[str, np.ndarray] = {}
    for dataset_name in TEXT_FOCUS_DATASETS:
        start, end = offsets[dataset_name]
        centroids[dataset_name] = np.asarray(matrix[start:end].mean(axis=0)).reshape(-1)

    wiki_centroid = centroids["wikitext2"]
    results: dict[str, dict[str, float]] = {}
    for dataset_name in TEXT_FOCUS_DATASETS:
        start, end = offsets[dataset_name]
        sample_dense = matrix[start:end].toarray()
        centroid = centroids[dataset_name]
        sample_cosines = [cosine_similarity(row, centroid) for row in sample_dense] if sample_dense.size else [0.0]
        results[dataset_name] = {
            "semantic_cosine_to_wikitext2": float(cosine_similarity(centroid, wiki_centroid)),
            "semantic_dispersion": float(1.0 - mean(sample_cosines)),
        }
    return results


def compute_text_metrics(dataset_name: str, rows: list[dict[str, Any]], tokenizer: AutoTokenizer | None) -> dict[str, Any]:
    texts = [row["text"] for row in rows]
    words_per_doc = [len(word_tokens(text)) for text in texts]
    alpha_words_per_doc = [len(alpha_tokens(text)) for text in texts]
    sentence_counts = [sentence_count(text) for text in texts]
    digits_per_char = [safe_div(sum(char.isdigit() for char in text), len(text)) for text in texts]
    punctuation_per_char = [safe_div(sum((not char.isalnum()) and (not char.isspace()) for char in text), len(text)) for text in texts]
    question_ratio = mean([1.0 if "?" in text else 0.0 for text in texts])
    math_ratio = mean([1.0 if MATH_PATTERN.search(text) else 0.0 for text in texts])
    listlike_ratio = mean([1.0 if LISTLIKE_PATTERN.search(text) else 0.0 for text in texts])

    all_word_tokens = [token for text in texts for token in word_tokens(text)]
    all_alpha_tokens = [token for text in texts for token in alpha_tokens(text)]
    all_content_tokens = [token for text in texts for token in content_tokens(text)]
    word_counter = Counter(all_word_tokens)
    content_counter = Counter(all_content_tokens)

    lexical_density = safe_div(len(all_content_tokens), len(all_alpha_tokens))
    content_entropy = normalized_entropy(np.asarray(list(content_counter.values()), dtype=np.float64))
    subword_lengths: list[int] = []
    all_subword_ids: list[int] = []
    if tokenizer is not None:
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            subword_lengths.append(len(token_ids))
            all_subword_ids.extend(token_ids)

    return {
        "dataset": dataset_name,
        "display_name": DISPLAY_NAMES.get(dataset_name, dataset_name),
        "mean_words": mean([float(value) for value in words_per_doc]),
        "mean_alpha_words": mean([float(value) for value in alpha_words_per_doc]),
        "mean_sentences": mean([float(value) for value in sentence_counts]),
        "mean_sentence_length": safe_div(sum(words_per_doc), max(sum(sentence_counts), 1)),
        "digit_char_share": mean(digits_per_char),
        "punctuation_char_share": mean(punctuation_per_char),
        "question_ratio": question_ratio,
        "math_ratio": math_ratio,
        "listlike_ratio": listlike_ratio,
        "lexical_density": lexical_density,
        "content_entropy": content_entropy,
        "subword_per_word": safe_div(sum(subword_lengths), max(sum(words_per_doc), 1)) if subword_lengths else 0.0,
        "subword_distinct2": bigram_distinct_ratio(all_subword_ids) if all_subword_ids else 0.0,
        "content_counter": dict(content_counter.most_common(200)),
    }


def build_text_metrics(dataset_rows: dict[str, list[dict[str, Any]]], tokenizer: AutoTokenizer | None, max_features: int) -> dict[str, dict[str, Any]]:
    semantic_metrics = build_semantic_metrics(dataset_rows, max_features)
    text_metrics: dict[str, dict[str, Any]] = {}
    for dataset_name in TEXT_FOCUS_DATASETS:
        text_metrics[dataset_name] = compute_text_metrics(dataset_name, dataset_rows[dataset_name], tokenizer)
        text_metrics[dataset_name].update(semantic_metrics[dataset_name])
    return text_metrics


def distinctive_tokens_by_dataset(dataset_rows: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    wiki_counter = token_counter(dataset_rows["wikitext2"])
    result: dict[str, list[str]] = {}
    for dataset_name in TEXT_FOCUS_DATASETS:
        if dataset_name == "wikitext2":
            continue
        result[dataset_name] = top_distinctive_tokens(wiki_counter, token_counter(dataset_rows[dataset_name]))
    return result


def plot_pair_heatmaps(analysis: dict[str, Any], out_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=180, sharey=True)
    panels = [
        (analysis["pair_alignment"], "Alignment-Sensitive Pair Mass", "YlGnBu"),
        (analysis["pair_boost"], "Boost Pair Mass", "YlOrRd"),
        (analysis["pair_suppression"], "Suppression Pair Mass", "PuBuGn"),
    ]
    for axis, (values, title, cmap) in zip(axes, panels, strict=True):
        image = axis.imshow(values, aspect="auto", cmap=cmap)
        axis.set_title(title)
        axis.set_xlabel("Linear Family")
        axis.set_xticks(np.arange(len(LINEAR_NAMES)), LINEAR_NAMES, rotation=35, ha="right")
        axis.grid(False)
        figure.colorbar(image, ax=axis, shrink=0.82)
    axes[0].set_ylabel("Decoder Block")
    axes[0].set_yticks(np.arange(36), [str(index + 1) for index in range(36)])
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_source_mode_heatmaps(analysis: dict[str, Any], out_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 5), dpi=180, sharey=True)
    panels = [
        (analysis["source_modes"]["gsm8k"]["boost_importance"], "GSM8K Internal Boost Pairs", "OrRd"),
        (analysis["source_modes"]["webfine_edu"]["alignment_importance"], "WebFine-Edu Internal Alignment Pairs", "GnBu"),
    ]
    for axis, (values, title, cmap) in zip(axes, panels, strict=True):
        image = axis.imshow(values, aspect="auto", cmap=cmap)
        axis.set_title(title)
        axis.set_xlabel("Linear Family")
        axis.set_xticks(np.arange(len(LINEAR_NAMES)), LINEAR_NAMES, rotation=35, ha="right")
        figure.colorbar(image, ax=axis, shrink=0.82)
    axes[0].set_ylabel("Decoder Block")
    axes[0].set_yticks(np.arange(36), [str(index + 1) for index in range(36)])
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_text_heatmap(text_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    columns = [
        ("semantic_cosine_to_wikitext2", "Semantic↔Wiki"),
        ("content_entropy", "Content Entropy"),
        ("subword_per_word", "Subword/Word"),
        ("subword_distinct2", "Subword Distinct-2"),
        ("math_ratio", "Math Ratio"),
        ("listlike_ratio", "List Ratio"),
    ]
    raw = np.asarray([[text_metrics[name][key] for key, _ in columns] for name in TEXT_FOCUS_DATASETS], dtype=np.float64)
    scaled = MinMaxScaler().fit_transform(raw)
    figure, axis = plt.subplots(figsize=(9.2, 4.6), dpi=180)
    image = axis.imshow(scaled, aspect="auto", cmap="YlGnBu")
    axis.set_xticks(np.arange(len(columns)), [label for _, label in columns], rotation=25, ha="right")
    axis.set_yticks(np.arange(len(TEXT_FOCUS_DATASETS)), [DISPLAY_NAMES[name] for name in TEXT_FOCUS_DATASETS])
    for row_index in range(scaled.shape[0]):
        for column_index in range(scaled.shape[1]):
            axis.text(column_index, row_index, f"{raw[row_index, column_index]:.3f}", ha="center", va="center", fontsize=7)
    axis.set_title("Supplementary Text Metrics for Channel-Impact Interpretation")
    figure.colorbar(image, ax=axis, shrink=0.82, label="Min-Max scaled")
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    separator = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def pair_table_rows(records: list[dict[str, Any]], pair_matrix: np.ndarray, reference_pair_mass: np.ndarray) -> list[list[str]]:
    total = float(np.sum(pair_matrix)) or 1.0
    rows: list[list[str]] = []
    for item in records:
        block_index = item["block_index"]
        linear_index = item["linear_index"]
        rows.append(
            [
                item["label"],
                f"{item['score']:.6e}",
                f"{pair_matrix[block_index, linear_index] / total:.4f}",
                f"{reference_pair_mass[block_index, linear_index]:.4f}",
            ]
        )
    return rows


def per_block_top_rows(channel_scores: np.ndarray, hidden_size: int, topk: int) -> list[dict[str, Any]]:
    score_tensor = np.asarray(channel_scores, dtype=np.float64).reshape(36, len(LINEAR_NAMES), hidden_size)
    result: list[dict[str, Any]] = []
    for block_index in range(score_tensor.shape[0]):
        flat = score_tensor[block_index].reshape(-1)
        keep = min(topk, flat.size)
        indices = np.argpartition(-flat, keep - 1)[:keep]
        indices = indices[np.argsort(-flat[indices])]
        rows: list[dict[str, Any]] = []
        for local_index in indices.tolist():
            linear_index, channel_index = divmod(local_index, hidden_size)
            rows.append(
                {
                    "block_index": block_index,
                    "linear_index": linear_index,
                    "channel_index": channel_index,
                    "label": f"{LINEAR_NAMES[linear_index]}[{channel_index}]",
                    "score": float(flat[local_index]),
                }
            )
        result.append(
            {
                "block_index": block_index,
                "top_rows": rows,
            }
        )
    return result


def channel_table_rows(records: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [item["label"], f"{item['score']:.6e}", f"{item['reference_mass']:.6e}"]
        for item in records
    ]


def per_block_table_rows(
    alignment_rows: list[dict[str, Any]],
    boost_rows: list[dict[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for align_item, boost_item in zip(alignment_rows, boost_rows, strict=True):
        top_align = align_item["top_rows"][0]
        top_boost = boost_item["top_rows"][0]
        rows.append(
            [
                f"B{align_item['block_index'] + 1:02d}",
                top_align["label"],
                f"{top_align['score']:.6e}",
                top_boost["label"],
                f"{top_boost['score']:.6e}",
            ]
        )
    return rows


def text_table_rows(text_metrics: dict[str, dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset_name in TEXT_FOCUS_DATASETS:
        item = text_metrics[dataset_name]
        rows.append(
            [
                item["display_name"],
                f"{item['semantic_cosine_to_wikitext2']:.4f}",
                f"{item['content_entropy']:.4f}",
                f"{item['subword_per_word']:.4f}",
                f"{item['subword_distinct2']:.4f}",
                f"{item['math_ratio']:.4f}",
                f"{item['listlike_ratio']:.4f}",
            ]
        )
    return rows


def plot_block_row_overview(per_block_rows: list[dict[str, Any]], title: str, out_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(14.5, 5), dpi=180)
    palette = plt.get_cmap("tab10")
    max_score = max((row["score"] for item in per_block_rows for row in item["top_rows"]), default=1.0)
    for item in per_block_rows:
        x_value = item["block_index"] + 1
        for rank, row in enumerate(item["top_rows"][:3]):
            size = 30 + 190 * safe_div(row["score"], max_score)
            axis.scatter(
                x_value,
                row["channel_index"],
                s=size,
                color=palette(row["linear_index"]),
                alpha=0.80 - rank * 0.18,
                edgecolors="none",
            )
    axis.set_title(title)
    axis.set_xlabel("Decoder Block")
    axis.set_ylabel("Row Index")
    axis.set_xticks(np.arange(1, 37, 2))
    axis.grid(alpha=0.18)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=palette(index), label=name)
        for index, name in enumerate(LINEAR_NAMES)
    ]
    axis.legend(handles=legend_handles, frameon=False, ncol=4, fontsize=8, loc="upper right")
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_per_block_row_details(
    profiles: dict[str, dict[str, Any]],
    analysis: dict[str, Any],
    alignment_rows: list[dict[str, Any]],
    boost_rows: list[dict[str, Any]],
    hidden_size: int,
    out_dir: Path,
) -> None:
    ensure_dir(out_dir)
    dataset_order = ["wikitext2", "gsm8k_high", "gsm8k_low", "webfine_edu_high", "webfine_edu_low"]
    dataset_labels = [DISPLAY_NAMES[name] for name in dataset_order]
    channel_mass_by_dataset = {
        name: np.asarray(profiles[name]["flat_mass"], dtype=np.float64).reshape(36, len(LINEAR_NAMES), hidden_size)
        for name in dataset_order
    }
    alignment_tensor = np.asarray(analysis["alignment_importance"], dtype=np.float64).reshape(36, len(LINEAR_NAMES), hidden_size)
    boost_tensor = np.asarray(analysis["source_modes"]["gsm8k"]["boost_importance_channel"], dtype=np.float64).reshape(36, len(LINEAR_NAMES), hidden_size)
    reference_mass = channel_mass_by_dataset["wikitext2"]

    for block_index in range(36):
        align_top = alignment_rows[block_index]["top_rows"][:6]
        boost_top = boost_rows[block_index]["top_rows"][:6]
        selected = align_top + [item for item in boost_top if item["label"] not in {row["label"] for row in align_top}]
        selected = selected[:10]

        figure, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=180)

        axes[0].barh(
            np.arange(len(align_top)),
            [item["score"] for item in align_top],
            color=[plt.get_cmap("tab10")(item["linear_index"]) for item in align_top],
        )
        axes[0].set_yticks(np.arange(len(align_top)), [item["label"] for item in align_top])
        axes[0].invert_yaxis()
        axes[0].set_title(f"B{block_index + 1:02d} Top Alignment Rows")
        axes[0].set_xlabel("Benefit Score")

        axes[1].barh(
            np.arange(len(boost_top)),
            [item["score"] for item in boost_top],
            color=[plt.get_cmap("tab10")(item["linear_index"]) for item in boost_top],
        )
        axes[1].set_yticks(np.arange(len(boost_top)), [item["label"] for item in boost_top])
        axes[1].invert_yaxis()
        axes[1].set_title(f"B{block_index + 1:02d} Top GSM8K Boost Rows")
        axes[1].set_xlabel("Benefit Score")

        heatmap = np.zeros((len(selected), len(dataset_order)), dtype=np.float64)
        heatmap_labels: list[str] = []
        for row_index, item in enumerate(selected):
            linear_index = item["linear_index"]
            channel_index = item["channel_index"]
            heatmap_labels.append(item["label"])
            reference_value = reference_mass[block_index, linear_index, channel_index]
            for dataset_index, dataset_name in enumerate(dataset_order):
                current = channel_mass_by_dataset[dataset_name][block_index, linear_index, channel_index]
                if dataset_name == "wikitext2":
                    heatmap[row_index, dataset_index] = 0.0
                else:
                    heatmap[row_index, dataset_index] = math.log((current + 1e-12) / (reference_value + 1e-12))

        image = axes[2].imshow(heatmap, aspect="auto", cmap="coolwarm")
        axes[2].set_title(f"B{block_index + 1:02d} Row Log-Ratio vs Wiki")
        axes[2].set_xticks(np.arange(len(dataset_order)), dataset_labels, rotation=25, ha="right")
        axes[2].set_yticks(np.arange(len(heatmap_labels)), heatmap_labels)
        for row_index in range(heatmap.shape[0]):
            for dataset_index in range(heatmap.shape[1]):
                axes[2].text(dataset_index, row_index, f"{heatmap[row_index, dataset_index]:.2f}", ha="center", va="center", fontsize=7)
        figure.colorbar(image, ax=axes[2], shrink=0.82, label="log(dataset / wiki)")

        figure.suptitle(
            f"Per-block important rows for B{block_index + 1:02d}",
            fontsize=13,
        )
        figure.tight_layout(rect=[0, 0, 1, 0.96])
        figure.savefig(out_dir / f"block_{block_index + 1:02d}_important_rows.png", bbox_inches="tight")
        plt.close(figure)


def render_report(
    out_root: Path,
    manifest: dict[str, Any],
    profiles: dict[str, dict[str, Any]],
    quality_rows: dict[str, dict[str, float]],
    analysis: dict[str, Any],
    text_metrics: dict[str, dict[str, Any]],
    distinctive_tokens: dict[str, list[str]],
    top_alignment_pairs: list[dict[str, Any]],
    top_global_boost_pairs: list[dict[str, Any]],
    top_gsm8k_boost_pairs: list[dict[str, Any]],
    top_suppression_pairs: list[dict[str, Any]],
    top_alignment_channels: list[dict[str, Any]],
    top_gsm8k_boost_channels: list[dict[str, Any]],
    per_block_alignment_rows: list[dict[str, Any]],
    per_block_gsm8k_boost_rows: list[dict[str, Any]],
) -> str:
    reference_pair_mass = np.asarray(analysis["reference_pair_mass"], dtype=np.float64)
    global_alignment_family = family_mass_share(analysis["pair_alignment"])
    global_boost_family = family_mass_share(analysis["pair_boost"])
    global_suppression_family = family_mass_share(analysis["pair_suppression"])
    gsm8k_boost_family = family_mass_share(analysis["source_modes"]["gsm8k"]["boost_importance"])
    webfine_alignment_family = family_mass_share(analysis["source_modes"]["webfine_edu"]["alignment_importance"])
    gsm8k_blocks = block_mass_share(analysis["source_modes"]["gsm8k"]["boost_importance"])
    webfine_blocks = block_mass_share(analysis["source_modes"]["webfine_edu"]["alignment_importance"])

    rows = bucket_summary_rows(manifest, profiles, quality_rows, top_alignment_pairs, top_gsm8k_boost_pairs)
    gsm8k_low = quality_rows["gsm8k_low"]["combined_mean"]
    gsm8k_high = quality_rows["gsm8k_high"]["combined_mean"]
    webfine_high = quality_rows["webfine_edu_high"]["combined_mean"]
    webfine_low = quality_rows["webfine_edu_low"]["combined_mean"]
    gsm8k_block_text = ", ".join([f"B{item['block']:02d} ({item['share']:.3f})" for item in gsm8k_blocks[:3]])
    webfine_block_text = ", ".join([f"B{item['block']:02d} ({item['share']:.3f})" for item in webfine_blocks[:3]])

    lines: list[str] = []
    lines.append("# 20260511 基于 20260424 相似度的通道级梯度获益分析")
    lines.append("")
    lines.append("## 1. 目标")
    lines.append("- 以 20260424 的相似度分桶为起点，重新回答真正的问题：哪些 block-linear-hidden 通道上的梯度强弱差异，最能解释量化好坏。")
    lines.append("- 语义丰富度、内容熵、子词碎片率等文本指标只作为补充，用来解释为什么某类生成样本更容易把这些有益通道激活出来。")
    lines.append("- 分析对象仍然是 Qwen3-8B 在 WikiText2 参考锚点下的 6 个量化桶：GSM8K 与 WebFine-Edu 的 high/mid/low。")
    lines.append("")
    lines.append("## 2. 方法")
    lines.append("- 保留 20260424 的排序规则：每个样本先按 per-block 的 7-linear hidden 向量与 WikiText2 anchor 做 weighted mean cosine 打分，再切 high/mid/low。")
    lines.append("- 对最终进入量化的 6 个 bucket 和 WikiText2 本身，重新提取 mean(abs(weight_grad)) 的 block-linear-channel 张量，得到通道级平均梯度强度。")
    lines.append("- 以 WikiText2 通道质量分布为参考，分别计算两类得分：")
    lines.append("- 对齐型通道：bucket 越接近 WikiText2，该通道对应的量化结果越好。")
    lines.append("- 刺激型通道：bucket 在该通道上相对 WikiText2 更强时，量化结果反而更好。")
    lines.append("")
    lines.append("## 3. 核心结论")
    lines.append(
        f"- 这次的主轴不是‘语义像不像’，而是‘通道强度怎么变’。全局看，最重要的是一批对齐型通道：它们主要集中在 {top_alignment_pairs[0]['label']}、{top_alignment_pairs[1]['label']}、{top_alignment_pairs[2]['label']} 这些 pair 上，说明量化更依赖这些通道保持和 WikiText2 相近的梯度分配。"
    )
    lines.append(
        f"- WebFine-Edu-High 之所以接近 WikiText2，并不是因为总强度最高，而是它更稳地保住了这些对齐型通道。对应地，它的 Combined Mean 为 {webfine_high:.4f}，而 WebFine-Edu-Low 退到 {webfine_low:.4f}。"
    )
    lines.append(
        f"- GSM8K 内部则出现另一条路径：低相似桶 GSM8K-Low 虽然整体更偏离 anchor，但会额外抬高一批刺激型通道，主要落在 {top_gsm8k_boost_pairs[0]['label']}、{top_gsm8k_boost_pairs[1]['label']}、{top_gsm8k_boost_pairs[2]['label']}。这让它的 Combined Mean 从 GSM8K-High 的 {gsm8k_high:.4f} 提到 {gsm8k_low:.4f}。"
    )
    lines.append(
        f"- 也就是说，量化并不是简单偏好‘梯度越强越好’或‘越像参考越好’。更准确的说法是：不同通道的梯度强弱有不同角色，一部分通道需要贴住参考锚点，另一部分通道在特定源域里适度增强反而有益。"
    )
    lines.append("")
    lines.append("## 4. Bucket 级概览")
    lines.append(
        build_markdown_table(
            [
                "Subset",
                "Combined Mean",
                "20260424 Similarity",
                "Channel Mass Cosine↔Wiki",
                "Mean Total Strength",
                "Channel Entropy",
                "Top Alignment Pair Score",
                "Top Boost Pair Overdrive",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append("- Channel Mass Cosine↔Wiki 直接看 bucket 的通道质量分布和 WikiText2 的夹角，相比 20260424 的 block 级 similarity，它更接近这次要讨论的‘通道强度形状’。")
    lines.append("- Top Alignment Pair Score 越高，说明这个 bucket 在最关键的对齐型 pair 上越接近参考。")
    lines.append("- Top Boost Pair Overdrive 越高，说明这个 bucket 在刺激型 pair 上越愿意比参考更强。")
    lines.append("")
    lines.append("## 5. 最有益的通道与 pair")
    lines.append("### 5.1 全局对齐型 pair")
    lines.append(
        build_markdown_table(
            ["Pair", "Benefit Score", "Share Within Alignment Mass", "Reference Pair Mass"],
            pair_table_rows(top_alignment_pairs, analysis["pair_alignment"], reference_pair_mass),
        )
    )
    lines.append("")
    lines.append("### 5.2 全局刺激型 pair")
    lines.append(
        build_markdown_table(
            ["Pair", "Benefit Score", "Share Within Boost Mass", "Reference Pair Mass"],
            pair_table_rows(top_global_boost_pairs, analysis["pair_boost"], reference_pair_mass),
        )
    )
    lines.append("")
    lines.append("### 5.3 过强会伤害量化的 pair")
    lines.append(
        build_markdown_table(
            ["Pair", "Benefit Score", "Share Within Suppression Mass", "Reference Pair Mass"],
            pair_table_rows(top_suppression_pairs, analysis["pair_suppression"], reference_pair_mass),
        )
    )
    lines.append("")
    lines.append(
        f"- 按线性层家族汇总，全局对齐型质量主要落在 {max(global_alignment_family, key=global_alignment_family.get)} ({max(global_alignment_family.values()):.3f})，说明这一家族里保住 anchor 通道最重要。"
    )
    lines.append(
        f"- 按线性层家族汇总，全局刺激型质量最偏向 {max(global_boost_family, key=global_boost_family.get)} ({max(global_boost_family.values()):.3f})，这类通道更像‘额外驱动器’。"
    )
    lines.append(
        f"- 需要压制的风险通道主要落在 {max(global_suppression_family, key=global_suppression_family.get)} ({max(global_suppression_family.values()):.3f})，说明这些位置一旦过强，量化误差更容易被放大。"
    )
    lines.append("")
    lines.append("### 5.4 代表性单通道")
    lines.append("#### 对齐型单通道")
    lines.append(build_markdown_table(["Channel", "Benefit Score", "Reference Mass"], channel_table_rows(top_alignment_channels)))
    lines.append("")
    lines.append("#### 刺激型单通道")
    lines.append(build_markdown_table(["Channel", "Benefit Score", "Reference Mass"], channel_table_rows(top_gsm8k_boost_channels)))
    lines.append("")
    lines.append("### 5.5 Per-block 重要行总表")
    lines.append(
        build_markdown_table(
            ["Block", "Top Alignment Row", "Alignment Score", "Top GSM8K Boost Row", "Boost Score"],
            per_block_table_rows(per_block_alignment_rows, per_block_gsm8k_boost_rows),
        )
    )
    lines.append("")
    lines.append("## 6. 源域差异")
    lines.append(
        f"- GSM8K 内部最重要的增益家族是 {max(gsm8k_boost_family, key=gsm8k_boost_family.get)} ({max(gsm8k_boost_family.values()):.3f})，最活跃的 block 段是 {gsm8k_block_text}。这说明 GSM8K-Low 的优势来自少数通道簇的额外加压，而不是全局更平均。"
    )
    lines.append(
        f"- WebFine-Edu 内部最重要的对齐家族是 {max(webfine_alignment_family, key=webfine_alignment_family.get)} ({max(webfine_alignment_family.values()):.3f})，关键 block 段集中在 {webfine_block_text}。这和它接近 WikiText2 的 prose 风格一致。"
    )
    lines.append("- 因而 20260424 的 similarity 不能直接当成最终目标，但它提供了一个非常好的锚点：哪些通道应该守住参考分布，哪些通道可以在源域内有意识地增强。")
    lines.append("")
    lines.append("## 7. 语义与丰富度只是补充解释")
    lines.append(
        build_markdown_table(
            ["Subset", "Semantic↔Wiki", "Content Entropy", "Subword/Word", "Subword Distinct-2", "Math Ratio", "List Ratio"],
            text_table_rows(text_metrics),
        )
    )
    lines.append("")
    lines.append(
        f"- WebFine-Edu-High 的 semantic centroid cosine 为 {text_metrics['webfine_edu_high']['semantic_cosine_to_wikitext2']:.4f}，明显高于 WebFine-Edu-Low 的 {text_metrics['webfine_edu_low']['semantic_cosine_to_wikitext2']:.4f}。这解释了它为什么更容易保住对齐型通道，而不是说明语义相似本身就是主目标。"
    )
    lines.append(
        f"- GSM8K-Low 的 math ratio 为 {text_metrics['gsm8k_low']['math_ratio']:.4f}，subword/word 为 {text_metrics['gsm8k_low']['subword_per_word']:.4f}，都高于 GSM8K-High。它的作用不是变得更像参考域，而是更容易把刺激型通道打亮。"
    )
    lines.append(
        f"- 从代表 token 看，GSM8K-Low 相对 WikiText2 更突出 {', '.join(distinctive_tokens.get('gsm8k_low', [])[:6])}；WebFine-Edu-High 相对 WikiText2 更突出 {', '.join(distinctive_tokens.get('webfine_edu_high', [])[:6])}。前者更像密集公式和实体计数，后者更像连续叙述。"
    )
    lines.append("")
    lines.append("## 8. 回答原问题")
    lines.append("- 可以用 20260424 的相似度找到‘最利于量化的通道’，但方式不是继续比较整桶的 cosine，而是把 similarity 当作参考锚点，再下钻到 block-linear-hidden 通道。")
    lines.append("- 真正有用的结论是三层：")
    lines.append("- 第一层，存在一批对齐型通道，它们越接近 WikiText2，量化越稳。")
    lines.append("- 第二层，也存在一批刺激型通道，某些源域在这些位置上更强，反而能补偿整体相似度不足。")
    lines.append("- 第三层，语义丰富度与 token 形态并不是目标函数，只是解释为什么某类生成样本会自然覆盖到这些通道。")
    lines.append("")
    lines.append("## 9. 产物")
    lines.append("- 图 1: pair_impact_heatmaps.png，展示全局对齐型 / 刺激型 / 抑制型 pair 的质量分布。")
    lines.append("- 图 2: source_mode_heatmaps.png，展示 GSM8K 内部的刺激型 pair 和 WebFine-Edu 内部的对齐型 pair。")
    lines.append("- 图 3: text_support_heatmap.png，作为文本补充解释。")
    lines.append("- 图 4: per_block_alignment_rows_overview.png，概览 36 个 block 各自最关键的对齐型 rows。")
    lines.append("- 图 5: per_block_gsm8k_boost_rows_overview.png，概览 36 个 block 各自最关键的刺激型 rows。")
    lines.append("- 图 6: figures/per_block_rows/block_XX_important_rows.png，逐层展示 top rows 与各 bucket 的相对强弱。")
    lines.append("")
    return "\n".join(lines) + "\n"


def save_analysis_payload(
    out_path: Path,
    profiles: dict[str, dict[str, Any]],
    quality_rows: dict[str, dict[str, float]],
    analysis: dict[str, Any],
    top_alignment_pairs: list[dict[str, Any]],
    top_global_boost_pairs: list[dict[str, Any]],
    top_gsm8k_boost_pairs: list[dict[str, Any]],
    top_suppression_pairs: list[dict[str, Any]],
    top_alignment_channels: list[dict[str, Any]],
    top_gsm8k_boost_channels: list[dict[str, Any]],
    text_metrics: dict[str, dict[str, Any]],
) -> None:
    payload: dict[str, Any] = {
        "quality": quality_rows,
        "dataset_profiles": {},
        "top_alignment_pairs": top_alignment_pairs,
        "top_global_boost_pairs": top_global_boost_pairs,
        "top_gsm8k_boost_pairs": top_gsm8k_boost_pairs,
        "top_suppression_pairs": top_suppression_pairs,
        "top_alignment_channels": top_alignment_channels,
        "top_gsm8k_boost_channels": top_gsm8k_boost_channels,
        "linear_family_share": {
            "global_alignment": family_mass_share(analysis["pair_alignment"]),
            "global_boost": family_mass_share(analysis["pair_boost"]),
            "global_suppression": family_mass_share(analysis["pair_suppression"]),
            "gsm8k_boost": family_mass_share(analysis["source_modes"]["gsm8k"]["boost_importance"]),
            "webfine_alignment": family_mass_share(analysis["source_modes"]["webfine_edu"]["alignment_importance"]),
        },
        "text_metrics": {
            name: {
                key: value
                for key, value in item.items()
                if key != "content_counter"
            }
            for name, item in text_metrics.items()
        },
    }
    for dataset_name, profile in profiles.items():
        payload["dataset_profiles"][dataset_name] = {
            "num_samples": int(profile["num_samples"]),
            "sample_total_strength_mean": float(profile["sample_total_strength_mean"]),
            "sample_block_entropy_mean": float(profile["sample_block_entropy_mean"]),
            "mean_token_count": float(profile["mean_token_count"]),
            "mean_loss": float(profile["mean_loss"]),
            "channel_entropy": float(profile["channel_entropy"]),
            "pair_entropy": float(profile["pair_entropy"]),
            "channel_mass_cosine_to_wikitext2": float(cosine_similarity(profile["flat_mass"], profiles["wikitext2"]["flat_mass"])),
        }
    write_json(out_path, payload)


def main() -> None:
    args = parse_args()
    source_root = workspace_root() / args.source_root
    out_root = workspace_root() / args.out_root
    figures_root = out_root / "figures"
    results_root = out_root / "results"
    ensure_dir(figures_root)
    ensure_dir(results_root)

    helper = load_helper_module()
    manifest = read_json(source_root / "data" / "calibration_manifest.json")
    quality_rows = load_quality_rows(source_root / "REPORT.md")
    rows_by_dataset = dataset_rows_from_manifest(manifest)

    profiles, tokenizer = load_or_compute_profiles(args, helper, manifest, rows_by_dataset, results_root)
    hidden_size = int(manifest["reference_anchor"]["hidden_size"])
    attach_profile_views(profiles, hidden_size)

    analysis = channel_analysis(profiles, quality_rows, hidden_size)
    text_metrics = build_text_metrics(rows_by_dataset, tokenizer, args.tfidf_max_features)
    distinctive_tokens = distinctive_tokens_by_dataset(rows_by_dataset)

    top_alignment_pairs = top_pair_records(analysis["pair_alignment"], args.top_pairs)
    top_global_boost_pairs = top_pair_records(analysis["pair_boost"], args.top_pairs)
    top_gsm8k_boost_pairs = top_pair_records(analysis["source_modes"]["gsm8k"]["boost_importance"], args.top_pairs)
    top_suppression_pairs = top_pair_records(analysis["pair_suppression"], args.top_pairs)
    top_alignment_channels = top_channel_records(analysis["alignment_importance"], analysis["reference_mass"], hidden_size, args.top_channels)
    top_gsm8k_boost_channels = top_channel_records(
        analysis["source_modes"]["gsm8k"]["boost_importance_channel"],
        analysis["reference_mass"],
        hidden_size,
        args.top_channels,
    )
    per_block_alignment_rows = per_block_top_rows(analysis["alignment_importance"], hidden_size, topk=6)
    per_block_gsm8k_boost_rows = per_block_top_rows(analysis["source_modes"]["gsm8k"]["boost_importance_channel"], hidden_size, topk=6)

    plot_pair_heatmaps(analysis, figures_root / "pair_impact_heatmaps.png")
    plot_source_mode_heatmaps(analysis, figures_root / "source_mode_heatmaps.png")
    plot_text_heatmap(text_metrics, figures_root / "text_support_heatmap.png")
    plot_block_row_overview(per_block_alignment_rows, "Per-block Top Alignment Rows", figures_root / "per_block_alignment_rows_overview.png")
    plot_block_row_overview(per_block_gsm8k_boost_rows, "Per-block Top GSM8K Boost Rows", figures_root / "per_block_gsm8k_boost_rows_overview.png")
    plot_per_block_row_details(
        profiles=profiles,
        analysis=analysis,
        alignment_rows=per_block_alignment_rows,
        boost_rows=per_block_gsm8k_boost_rows,
        hidden_size=hidden_size,
        out_dir=figures_root / "per_block_rows",
    )

    report = render_report(
        out_root=out_root,
        manifest=manifest,
        profiles=profiles,
        quality_rows=quality_rows,
        analysis=analysis,
        text_metrics=text_metrics,
        distinctive_tokens=distinctive_tokens,
        top_alignment_pairs=top_alignment_pairs,
        top_global_boost_pairs=top_global_boost_pairs,
        top_gsm8k_boost_pairs=top_gsm8k_boost_pairs,
        top_suppression_pairs=top_suppression_pairs,
        top_alignment_channels=top_alignment_channels,
        top_gsm8k_boost_channels=top_gsm8k_boost_channels,
        per_block_alignment_rows=per_block_alignment_rows,
        per_block_gsm8k_boost_rows=per_block_gsm8k_boost_rows,
    )
    (out_root / "REPORT.md").write_text(report, encoding="utf-8")

    save_analysis_payload(
        results_root / "analysis.json",
        profiles=profiles,
        quality_rows=quality_rows,
        analysis=analysis,
        top_alignment_pairs=top_alignment_pairs,
        top_global_boost_pairs=top_global_boost_pairs,
        top_gsm8k_boost_pairs=top_gsm8k_boost_pairs,
        top_suppression_pairs=top_suppression_pairs,
        top_alignment_channels=top_alignment_channels,
        top_gsm8k_boost_channels=top_gsm8k_boost_channels,
        text_metrics=text_metrics,
    )


if __name__ == "__main__":
    main()