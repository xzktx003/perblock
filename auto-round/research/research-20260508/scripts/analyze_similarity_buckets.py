#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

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

DISPLAY_TO_KEY = {value: key for key, value in DISPLAY_NAMES.items()}
LINEAR_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SELECTION_BUCKETS = ["high", "mid", "low"]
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
    parser = argparse.ArgumentParser(description="Analyze 20260424 similarity buckets with gradient and text metrics.")
    parser.add_argument(
        "--source-root",
        default="research/research-20260424",
        help="Source experiment root containing REPORT, data, results, and figures.",
    )
    parser.add_argument(
        "--out-root",
        default="research/research-20260508",
        help="Output directory for analysis artifacts.",
    )
    parser.add_argument(
        "--tokenizer-model",
        default="/data01/home/chenzx/model/Qwen3-8B",
        help="Tokenizer used for subword-level metrics.",
    )
    parser.add_argument(
        "--bucket-size",
        type=int,
        default=128,
        help="Bucket size used by the original selection script.",
    )
    parser.add_argument(
        "--tfidf-max-features",
        type=int,
        default=8192,
        help="Max features for TF-IDF semantic centroids.",
    )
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
    if text in {"-", ""}:
        return None
    return float(text)


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=0))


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
    max_entropy = math.log(values.size)
    if max_entropy <= 1e-12:
        return 0.0
    return entropy_from_values(values) / max_entropy


def gini(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return 0.0
    if np.allclose(array, 0.0):
        return 0.0
    array = np.sort(np.clip(array, 0.0, None))
    n = array.size
    cumulative = np.cumsum(array)
    return float((n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n)


def topk_mass(values: np.ndarray, k: int) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    total = float(np.sum(array))
    if total <= 0:
        return 0.0
    if k <= 0:
        return 0.0
    return float(np.sum(np.sort(array)[-k:]) / total)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    cursor = 0
    while cursor < values.size:
        next_cursor = cursor + 1
        while next_cursor < values.size and values[order[next_cursor]] == values[order[cursor]]:
            next_cursor += 1
        average_rank = 0.5 * (cursor + next_cursor - 1) + 1.0
        ranks[order[cursor:next_cursor]] = average_rank
        cursor = next_cursor
    return ranks


def spearman_corr(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    xr = average_ranks(np.asarray(x, dtype=np.float64))
    yr = average_ranks(np.asarray(y, dtype=np.float64))
    x_centered = xr - np.mean(xr)
    y_centered = yr - np.mean(yr)
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(x_centered, y_centered) / denominator)


def summarize_numeric(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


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


def representative_record(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not rows:
        return None
    target = mean([float(row[key]) for row in rows if row.get(key) is not None])
    return min(rows, key=lambda row: abs(float(row.get(key, 0.0)) - target))


def preview(text: str, limit: int = 220) -> str:
    squashed = " ".join(text.split())
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 3] + "..."


def bucket_window(records: list[dict[str, Any]], nsamples: int) -> dict[str, list[dict[str, Any]]]:
    sorted_records = sorted(records, key=lambda row: row["weighted_mean_cosine"], reverse=True)
    middle_start = max(0, min(len(sorted_records) - nsamples, len(sorted_records) // 2 - nsamples // 2))
    return {
        "high": sorted_records[:nsamples],
        "mid": sorted_records[middle_start : middle_start + nsamples],
        "low": sorted_records[-nsamples:],
    }


def load_quality_rows(report_path: Path) -> dict[str, dict[str, float]]:
    markdown = report_path.read_text(encoding="utf-8")
    rows = extract_markdown_table(markdown, "## 6. 全部任务综合结果")
    parsed: dict[str, dict[str, float]] = {}
    for row in rows:
        model_key = DISPLAY_TO_KEY.get(row["Model"])
        if model_key is None:
            continue
        parsed[model_key] = {
            "combined_mean": parse_float(row["Combined Mean"]) or 0.0,
            "delta_vs_wikitext2": parse_float(row["Delta vs WikiText2"]) or 0.0,
            "mean_abs_gap_to_wikitext2": parse_float(row["Mean Abs Gap vs WikiText2"]) or 0.0,
        }
    return parsed


def load_candidate_scores(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            block_strengths = np.asarray(raw["block_strengths"], dtype=np.float64)
            records.append(
                {
                    "weighted_mean_cosine": float(raw["weighted_mean_cosine"]),
                    "mean_cosine": float(raw["mean_cosine"]),
                    "min_block_cosine": float(raw["min_block_cosine"]),
                    "block_strength_cosine": float(raw["block_strength_cosine"]),
                    "mean_abs_linear_delta": float(raw["mean_abs_linear_delta"]),
                    "num_tokens": int(raw["num_tokens"]),
                    "loss": float(raw["loss"]),
                    "block_strengths": block_strengths,
                    "text_preview": raw.get("text_preview", ""),
                }
            )
    return records


def load_reference_profile(anchor_path: Path) -> dict[str, Any]:
    payload = np.load(anchor_path)
    candidate_key = None
    candidate_array = None
    for key in payload.files:
        value = payload[key]
        if value.ndim == 2 and value.shape[0] == 36:
            candidate_key = key
            candidate_array = value.astype(np.float64)
            break
    if candidate_array is None:
        raise RuntimeError(f"Could not find 36-block anchor array in {anchor_path}")

    block_vectors = candidate_array
    block_norms = np.linalg.norm(block_vectors, axis=1)
    linear_means = None
    if block_vectors.shape[1] % len(LINEAR_NAMES) == 0:
        hidden_size = block_vectors.shape[1] // len(LINEAR_NAMES)
        linear_means = block_vectors.reshape(block_vectors.shape[0], len(LINEAR_NAMES), hidden_size).mean(axis=2)
    return {
        "array_key": candidate_key,
        "block_vectors": block_vectors,
        "block_norms": block_norms,
        "block_mass": block_norms / max(float(np.sum(block_norms)), 1e-12),
        "linear_means": linear_means,
    }


def gradient_metrics_for_bucket(
    source_name: str,
    bucket_name: str,
    rows: list[dict[str, Any]],
    summary_bucket: dict[str, Any],
    quality_rows: dict[str, dict[str, float]],
    reference_profile: dict[str, Any],
) -> dict[str, Any]:
    total_strengths = [float(np.sum(row["block_strengths"])) for row in rows]
    block_entropies = [normalized_entropy(row["block_strengths"]) for row in rows]
    block_ginis = [gini(row["block_strengths"]) for row in rows]
    top3_masses = [topk_mass(row["block_strengths"], 3) for row in rows]
    top5_masses = [topk_mass(row["block_strengths"], 5) for row in rows]
    strength_cvs = [safe_div(float(np.std(row["block_strengths"])), float(np.mean(row["block_strengths"]))) for row in rows]
    weighted_mean_cosines = [float(row["weighted_mean_cosine"]) for row in rows]
    strength_cosines = [float(row["block_strength_cosine"]) for row in rows]
    min_block_cosines = [float(row["min_block_cosine"]) for row in rows]
    losses = [float(row["loss"]) for row in rows]
    num_tokens = [float(row["num_tokens"]) for row in rows]
    mean_block_strength = np.mean(np.stack([row["block_strengths"] for row in rows], axis=0), axis=0)
    set_block_mass = mean_block_strength / max(float(np.sum(mean_block_strength)), 1e-12)
    reference_block_mass = np.asarray(reference_profile["block_mass"], dtype=np.float64)

    linear_strength = np.asarray(summary_bucket["mean_block_linear_strength"], dtype=np.float64)
    linear_family_strength = np.sum(linear_strength, axis=0)
    linear_family_share = linear_family_strength / max(float(np.sum(linear_family_strength)), 1e-12)
    attention_share = float(np.sum(linear_family_share[:4]))
    mlp_share = float(np.sum(linear_family_share[4:]))

    dataset_key = f"{source_name}_{bucket_name}"
    quality = quality_rows[dataset_key]
    return {
        "dataset": dataset_key,
        "display_name": DISPLAY_NAMES[dataset_key],
        "source": source_name,
        "bucket": bucket_name,
        "quality": quality,
        "weighted_mean_cosine": summarize_numeric(weighted_mean_cosines),
        "total_strength": summarize_numeric(total_strengths),
        "sample_block_entropy": summarize_numeric(block_entropies),
        "sample_block_gini": summarize_numeric(block_ginis),
        "sample_top3_mass": summarize_numeric(top3_masses),
        "sample_top5_mass": summarize_numeric(top5_masses),
        "sample_block_cv": summarize_numeric(strength_cvs),
        "sample_strength_cosine": summarize_numeric(strength_cosines),
        "sample_min_block_cosine": summarize_numeric(min_block_cosines),
        "loss": summarize_numeric(losses),
        "num_tokens": summarize_numeric(num_tokens),
        "set_block_mass": set_block_mass.tolist(),
        "set_block_entropy": float(normalized_entropy(mean_block_strength)),
        "set_block_gini": float(gini(mean_block_strength)),
        "set_top5_mass": float(topk_mass(mean_block_strength, 5)),
        "early_mass": float(np.sum(set_block_mass[:12])),
        "middle_mass": float(np.sum(set_block_mass[12:24])),
        "late_mass": float(np.sum(set_block_mass[24:])),
        "block_profile_cosine_to_wikitext2": float(cosine_similarity(set_block_mass, reference_block_mass)),
        "block_profile_l1_to_wikitext2": float(np.mean(np.abs(set_block_mass - reference_block_mass))),
        "linear_family_share": {name: float(share) for name, share in zip(LINEAR_NAMES, linear_family_share.tolist(), strict=True)},
        "attention_share": attention_share,
        "mlp_share": mlp_share,
        "top_linear_family": LINEAR_NAMES[int(np.argmax(linear_family_share))],
    }


def top_distinctive_tokens(base: Counter[str], target: Counter[str], topn: int = 8) -> list[str]:
    base_total = sum(base.values()) or 1
    target_total = sum(target.values()) or 1
    alpha = 0.5
    base_vocab = max(len(base), 1)
    target_vocab = max(len(target), 1)
    scored: list[tuple[float, str]] = []
    for token, count in target.items():
        target_prob = (count + alpha) / (target_total + alpha * target_vocab)
        base_prob = (base.get(token, 0) + alpha) / (base_total + alpha * base_vocab)
        score = math.log(target_prob / base_prob)
        scored.append((score, token))
    scored.sort(reverse=True)
    return [token for _, token in scored[:topn]]


def token_counter(rows: list[dict[str, Any]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(content_tokens(row["text"]))
    return counter


def build_semantic_metrics(dataset_rows: dict[str, list[dict[str, Any]]], max_features: int) -> dict[str, dict[str, float]]:
    dataset_names = list(dataset_rows)
    corpus = [row["text"] for rows in dataset_rows.values() for row in rows]
    if not corpus:
        return {name: {"semantic_cosine_to_wikitext2": 0.0, "semantic_dispersion": 0.0} for name in dataset_names}

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), stop_words="english", min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, rows in dataset_rows.items():
        end = start + len(rows)
        offsets[name] = (start, end)
        start = end

    centroids: dict[str, np.ndarray] = {}
    for name in dataset_names:
        start, end = offsets[name]
        slice_matrix = matrix[start:end]
        centroid = np.asarray(slice_matrix.mean(axis=0)).reshape(-1)
        centroids[name] = centroid

    wiki_centroid = centroids["wikitext2"]
    results: dict[str, dict[str, float]] = {}
    for name in dataset_names:
        start, end = offsets[name]
        slice_matrix = matrix[start:end]
        centroid = centroids[name]
        sample_dense = slice_matrix.toarray()
        sample_cosines = [cosine_similarity(vector, centroid) for vector in sample_dense]
        results[name] = {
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
    type_token_ratio = safe_div(len(set(all_word_tokens)), len(all_word_tokens))
    content_type_token_ratio = safe_div(len(set(all_content_tokens)), len(all_content_tokens))
    word_entropy = normalized_entropy(np.asarray(list(word_counter.values()), dtype=np.float64))
    content_entropy = normalized_entropy(np.asarray(list(content_counter.values()), dtype=np.float64))
    distinct2 = bigram_distinct_ratio(all_word_tokens)

    subword_lengths: list[int] = []
    all_subword_ids: list[int] = []
    if tokenizer is not None:
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            subword_lengths.append(len(token_ids))
            all_subword_ids.extend(token_ids)
    subword_per_word = safe_div(sum(subword_lengths), max(sum(words_per_doc), 1)) if subword_lengths else 0.0
    unique_subword_ratio = safe_div(len(set(all_subword_ids)), len(all_subword_ids)) if all_subword_ids else 0.0
    subword_distinct2 = bigram_distinct_ratio(all_subword_ids) if all_subword_ids else 0.0

    return {
        "dataset": dataset_name,
        "display_name": DISPLAY_NAMES.get(dataset_name, dataset_name),
        "num_samples": len(rows),
        "mean_words": mean(words_per_doc),
        "mean_alpha_words": mean(alpha_words_per_doc),
        "mean_sentences": mean(sentence_counts),
        "mean_sentence_length": safe_div(sum(words_per_doc), max(sum(sentence_counts), 1)),
        "digit_char_share": mean(digits_per_char),
        "punctuation_char_share": mean(punctuation_per_char),
        "question_ratio": question_ratio,
        "math_ratio": math_ratio,
        "listlike_ratio": listlike_ratio,
        "lexical_density": lexical_density,
        "type_token_ratio": type_token_ratio,
        "content_type_token_ratio": content_type_token_ratio,
        "word_entropy": word_entropy,
        "content_entropy": content_entropy,
        "distinct2": distinct2,
        "subword_per_word": subword_per_word,
        "unique_subword_ratio": unique_subword_ratio,
        "subword_distinct2": subword_distinct2,
        "content_counter": dict(content_counter.most_common(200)),
    }


def source_candidate_correlations(records: list[dict[str, Any]]) -> dict[str, float]:
    similarities = [float(record["weighted_mean_cosine"]) for record in records]
    total_strengths = [float(np.sum(record["block_strengths"])) for record in records]
    entropies = [normalized_entropy(record["block_strengths"]) for record in records]
    top3 = [topk_mass(record["block_strengths"], 3) for record in records]
    strength_cos = [float(record["block_strength_cosine"]) for record in records]
    losses = [float(record["loss"]) for record in records]
    lengths = [float(record["num_tokens"]) for record in records]
    return {
        "corr_similarity_total_strength": spearman_corr(similarities, total_strengths),
        "corr_similarity_entropy": spearman_corr(similarities, entropies),
        "corr_similarity_top3_mass": spearman_corr(similarities, top3),
        "corr_similarity_strength_cosine": spearman_corr(similarities, strength_cos),
        "corr_similarity_loss": spearman_corr(similarities, losses),
        "corr_similarity_num_tokens": spearman_corr(similarities, lengths),
    }


def quality_metric_correlations(bucket_metrics: list[dict[str, Any]], text_metrics: dict[str, dict[str, Any]]) -> dict[str, float]:
    names = [metric["dataset"] for metric in bucket_metrics]
    quality = [metric["quality"]["combined_mean"] for metric in bucket_metrics]
    similarity = [metric["weighted_mean_cosine"]["mean"] for metric in bucket_metrics]
    total_strength = [math.log1p(metric["total_strength"]["mean"]) for metric in bucket_metrics]
    sample_entropy = [metric["sample_block_entropy"]["mean"] for metric in bucket_metrics]
    set_entropy = [metric["set_block_entropy"] for metric in bucket_metrics]
    top5 = [metric["set_top5_mass"] for metric in bucket_metrics]
    profile_cos = [metric["block_profile_cosine_to_wikitext2"] for metric in bucket_metrics]
    semantic = [text_metrics[name]["semantic_cosine_to_wikitext2"] for name in names]
    text_entropy = [text_metrics[name]["content_entropy"] for name in names]
    token_distinct2 = [text_metrics[name]["subword_distinct2"] for name in names]
    fragmentation = [text_metrics[name]["subword_per_word"] for name in names]
    return {
        "quality_vs_similarity": spearman_corr(quality, similarity),
        "quality_vs_log_total_strength": spearman_corr(quality, total_strength),
        "quality_vs_sample_block_entropy": spearman_corr(quality, sample_entropy),
        "quality_vs_set_block_entropy": spearman_corr(quality, set_entropy),
        "quality_vs_negative_set_top5_mass": spearman_corr(quality, [-value for value in top5]),
        "quality_vs_block_profile_cosine": spearman_corr(quality, profile_cos),
        "quality_vs_semantic_similarity": spearman_corr(quality, semantic),
        "quality_vs_content_entropy": spearman_corr(quality, text_entropy),
        "quality_vs_subword_distinct2": spearman_corr(quality, token_distinct2),
        "quality_vs_negative_fragmentation": spearman_corr(quality, [-value for value in fragmentation]),
    }


def plot_quality_scatter(bucket_metrics: list[dict[str, Any]], out_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)
    source_colors = {"gsm8k": "#C24E2A", "webfine_edu": "#1E6F8C"}
    specs = [
        ("weighted_mean_cosine", "Similarity", lambda item: item["weighted_mean_cosine"]["mean"]),
        ("total_strength", "Log Total Strength", lambda item: math.log1p(item["total_strength"]["mean"])),
        ("sample_block_entropy", "Sample Block Entropy", lambda item: item["sample_block_entropy"]["mean"]),
        ("set_top5_mass", "1 - Set Top5 Mass", lambda item: 1.0 - item["set_top5_mass"]),
    ]
    for axis, (_, title, getter) in zip(axes.flat, specs, strict=True):
        for item in bucket_metrics:
            x_value = getter(item)
            y_value = item["quality"]["combined_mean"]
            axis.scatter(x_value, y_value, s=70, color=source_colors[item["source"]], alpha=0.85)
            axis.text(x_value, y_value + 0.00018, item["display_name"], fontsize=7)
        axis.set_title(title)
        axis.set_ylabel("Combined Mean")
        axis.grid(alpha=0.25)
    figure.suptitle("Calibration Quality vs Gradient Distribution Proxies", fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, 0.97])
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_block_profiles(
    bucket_metrics: dict[str, dict[str, Any]],
    reference_profile: dict[str, Any],
    out_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=180, sharey=True)
    blocks = np.arange(1, 37)
    reference = np.asarray(reference_profile["block_mass"], dtype=np.float64)
    source_specs = [
        ("gsm8k", "GSM8K", "gsm8k_high", "gsm8k_low"),
        ("webfine_edu", "WebFine-Edu", "webfine_edu_high", "webfine_edu_low"),
    ]
    colors = {"reference": "#333333", "high": "#2C7C59", "low": "#C24E2A"}
    for axis, (_, title, high_key, low_key) in zip(axes, source_specs, strict=True):
        axis.plot(blocks, reference, color=colors["reference"], linewidth=2.0, label="WikiText2 anchor")
        axis.plot(blocks, bucket_metrics[high_key]["set_block_mass"], color=colors["high"], linewidth=1.8, label="High bucket")
        axis.plot(blocks, bucket_metrics[low_key]["set_block_mass"], color=colors["low"], linewidth=1.8, label="Low bucket")
        axis.set_title(title)
        axis.set_xlabel("Decoder Block")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Normalized Block Strength Mass")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Block Strength Profiles Relative to WikiText2 Anchor", fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_text_heatmap(text_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    ordered = ["wikitext2", "gsm8k_high", "gsm8k_low", "webfine_edu_high", "webfine_edu_low"]
    columns = [
        ("semantic_cosine_to_wikitext2", "Semantic↔Wiki"),
        ("content_entropy", "Content Entropy"),
        ("subword_distinct2", "Subword Distinct-2"),
        ("subword_per_word", "Subword/Word"),
        ("math_ratio", "Math Ratio"),
        ("listlike_ratio", "List Ratio"),
    ]
    raw = np.asarray([[text_metrics[name][column] for column, _ in columns] for name in ordered], dtype=np.float64)
    scaled = MinMaxScaler().fit_transform(raw)
    figure, axis = plt.subplots(figsize=(8.8, 4.6), dpi=180)
    image = axis.imshow(scaled, aspect="auto", cmap="YlGnBu")
    axis.set_xticks(np.arange(len(columns)), [label for _, label in columns], rotation=25, ha="right")
    axis.set_yticks(np.arange(len(ordered)), [DISPLAY_NAMES[name] for name in ordered])
    for row_index in range(scaled.shape[0]):
        for column_index in range(scaled.shape[1]):
            axis.text(column_index, row_index, f"{raw[row_index, column_index]:.3f}", ha="center", va="center", fontsize=7)
    axis.set_title("Text and Token Metrics for High/Low Buckets")
    figure.colorbar(image, ax=axis, shrink=0.82, label="Min-Max scaled")
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def gradient_table_rows(bucket_metrics: list[dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for item in bucket_metrics:
        rows.append(
            [
                item["display_name"],
                f"{item['quality']['combined_mean']:.4f}",
                f"{item['weighted_mean_cosine']['mean']:.4f}",
                f"{item['total_strength']['mean']:.4f}",
                f"{item['sample_block_entropy']['mean']:.4f}",
                f"{item['set_block_entropy']:.4f}",
                f"{item['set_top5_mass']:.4f}",
                f"{item['block_profile_cosine_to_wikitext2']:.4f}",
                f"{item['attention_share']:.4f}",
                f"{item['mlp_share']:.4f}",
            ]
        )
    return rows


def text_table_rows(text_metrics: dict[str, dict[str, Any]]) -> list[list[str]]:
    ordered = ["wikitext2", "gsm8k_high", "gsm8k_low", "webfine_edu_high", "webfine_edu_low"]
    rows: list[list[str]] = []
    for name in ordered:
        item = text_metrics[name]
        rows.append(
            [
                item["display_name"],
                f"{item['semantic_cosine_to_wikitext2']:.4f}",
                f"{item['semantic_dispersion']:.4f}",
                f"{item['content_entropy']:.4f}",
                f"{item['subword_distinct2']:.4f}",
                f"{item['subword_per_word']:.4f}",
                f"{item['math_ratio']:.4f}",
                f"{item['listlike_ratio']:.4f}",
            ]
        )
    return rows


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    separator = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_report(
    out_root: Path,
    bucket_metrics: list[dict[str, Any]],
    text_metrics: dict[str, dict[str, Any]],
    quality_correlations: dict[str, float],
    source_correlations: dict[str, dict[str, float]],
    distinctive_tokens: dict[str, Any],
    representatives: dict[str, dict[str, str]],
) -> str:
    metrics_by_name = {item["dataset"]: item for item in bucket_metrics}

    gsm8k_high = metrics_by_name["gsm8k_high"]
    gsm8k_low = metrics_by_name["gsm8k_low"]
    webfine_high = metrics_by_name["webfine_edu_high"]
    webfine_low = metrics_by_name["webfine_edu_low"]

    lines: list[str] = []
    lines.append("# 20260508 相似度高低桶的梯度与文本属性复盘")
    lines.append("")
    lines.append("## 1. 目标")
    lines.append("- 基于 20260424 已经完成的 bucket 划分与量化结果，追问两个问题：")
    lines.append("- 相似度高/低的数据，其梯度强度与分布形态到底差在哪，能否解释最终校准质量。")
    lines.append("- 相似度高/低的数据在语义、文本丰富度、子词层 token 差异上分别是什么风格。")
    lines.append("")
    lines.append("## 2. 核心结论")
    lines.append(f"- WebFine-Edu 里，高相似桶的优势首先来自参考对齐，而不是绝对强度：虽然 Low 桶的 mean total strength 更大 ({webfine_low['total_strength']['mean']:.4f} vs {webfine_high['total_strength']['mean']:.4f})，但 High 桶的 sample-level block entropy 更高 ({webfine_low['sample_block_entropy']['mean']:.4f} -> {webfine_high['sample_block_entropy']['mean']:.4f})，block profile cosine 也明显更接近 WikiText2 ({webfine_low['block_profile_cosine_to_wikitext2']:.4f} -> {webfine_high['block_profile_cosine_to_wikitext2']:.4f})，最终 Combined Mean 从 {webfine_low['quality']['combined_mean']:.4f} 提升到 {webfine_high['quality']['combined_mean']:.4f}。")
    lines.append(f"- GSM8K 里，低相似桶虽然 weighted cosine 更低 ({gsm8k_low['weighted_mean_cosine']['mean']:.4f} vs {gsm8k_high['weighted_mean_cosine']['mean']:.4f})，但 Combined Mean 反而更高 ({gsm8k_low['quality']['combined_mean']:.4f} vs {gsm8k_high['quality']['combined_mean']:.4f})。它的 mean total strength 从 {gsm8k_high['total_strength']['mean']:.4f} 抬到 {gsm8k_low['total_strength']['mean']:.4f}，set entropy 也略高 ({gsm8k_high['set_block_entropy']:.4f} -> {gsm8k_low['set_block_entropy']:.4f})，说明这里存在一种“低对齐但高刺激”的补偿路径。")
    lines.append(f"- 在 6 个量化桶上，没有任何单一标量能稳定解释质量。被测试的单项里，set block entropy 的秩相关最高 ({quality_correlations['quality_vs_set_block_entropy']:.3f})，similarity 反而只有 {quality_correlations['quality_vs_similarity']:.3f}，semantic similarity 也只有 {quality_correlations['quality_vs_semantic_similarity']:.3f}。更合理的做法是分源域同时看参考对齐和梯度强度。")
    lines.append(f"- 文本层面，WebFine-Edu-High 在语义上最接近 WikiText2，semantic centroid cosine 为 {text_metrics['webfine_edu_high']['semantic_cosine_to_wikitext2']:.4f}；GSM8K-Low 则保持了极高的 math ratio ({text_metrics['gsm8k_low']['math_ratio']:.4f}) 和更高的子词碎片率，说明它并不更像参考域，但更容易形成高能量、公式化的梯度刺激。")
    lines.append("")
    lines.append("## 3. 梯度分布指标")
    lines.append(build_markdown_table(
        [
            "Subset",
            "Combined Mean",
            "Mean Cosine",
            "Mean Total Strength",
            "Sample Entropy",
            "Set Entropy",
            "Set Top5 Mass",
            "Block Profile Cos",
            "Attn Share",
            "MLP Share",
        ],
        gradient_table_rows(bucket_metrics),
    ))
    lines.append("")
    lines.append(f"![质量与梯度代理散点图]({(out_root / 'figures' / 'quality_metric_scatter.png').relative_to(out_root).as_posix()})")
    lines.append("")
    lines.append(f"![各源域 high/low 的 block 强度曲线]({(out_root / 'figures' / 'block_strength_profiles.png').relative_to(out_root).as_posix()})")
    lines.append("")
    lines.append("### GSM8K")
    lines.append(f"- 高相似桶的优势是几何更接近 WikiText2：block profile cosine 更高 ({gsm8k_high['block_profile_cosine_to_wikitext2']:.4f} vs {gsm8k_low['block_profile_cosine_to_wikitext2']:.4f})，sample 级 strength cosine 也更高 ({gsm8k_high['sample_strength_cosine']['mean']:.4f} vs {gsm8k_low['sample_strength_cosine']['mean']:.4f})。")
    lines.append(f"- 但低相似桶的平均总梯度强度更高 ({gsm8k_low['total_strength']['mean']:.4f} vs {gsm8k_high['total_strength']['mean']:.4f})，而且更偏向前 12 个 block ({gsm8k_high['early_mass']:.4f} -> {gsm8k_low['early_mass']:.4f})，attention share 下降 ({gsm8k_high['attention_share']:.4f} -> {gsm8k_low['attention_share']:.4f})。这说明它并不是‘更像参考集’，而是走了一条更 MLP-heavy、能量更大的路径。")
    lines.append(f"- 如果只看分布健康度，GSM8K-Low 的 set entropy 略高 ({gsm8k_high['set_block_entropy']:.4f} -> {gsm8k_low['set_block_entropy']:.4f})，set top5 mass 基本持平 ({gsm8k_high['set_top5_mass']:.4f} vs {gsm8k_low['set_top5_mass']:.4f})。因此它的优势更像是‘更强的整体激活’而不是‘显著更均匀的覆盖’。")
    lines.append(f"- 但它与 WikiText2 的 mean abs gap 更大 ({gsm8k_low['quality']['mean_abs_gap_to_wikitext2']:.4f} vs {gsm8k_high['quality']['mean_abs_gap_to_wikitext2']:.4f})，说明低相似桶更像是‘提升某些任务均值’，而不是‘复刻参考集行为’。")
    lines.append("")
    lines.append("### WebFine-Edu")
    lines.append(f"- WebFine-Edu-High 的关键不是更强，而是更贴近参考分布：它的 similarity 更高 ({webfine_high['weighted_mean_cosine']['mean']:.4f} vs {webfine_low['weighted_mean_cosine']['mean']:.4f})，block profile cosine 也显著更好 ({webfine_high['block_profile_cosine_to_wikitext2']:.4f} vs {webfine_low['block_profile_cosine_to_wikitext2']:.4f})。")
    lines.append(f"- Low 桶虽然总梯度更强 ({webfine_low['total_strength']['mean']:.4f} vs {webfine_high['total_strength']['mean']:.4f})，set entropy 甚至略高 ({webfine_low['set_block_entropy']:.4f} vs {webfine_high['set_block_entropy']:.4f})，但这些强度没有转化成更好的校准质量，说明 strength 如果脱离参考语义与 profile 对齐，收益会被抵消。")
    lines.append(f"- 从 attention/MLP 比例看，High 桶更接近参考 prose 的 attention-heavy 配比，而 Low 桶的 MLP share 更高 ({webfine_low['mlp_share']:.4f} vs {webfine_high['mlp_share']:.4f})，对应到文本上就是更强的说明书 / 题单 / 条目式风格。")
    lines.append("")
    lines.append("### 源域内部相关性")
    lines.append(build_markdown_table(
        [
            "Source",
            "corr(sim, total_strength)",
            "corr(sim, entropy)",
            "corr(sim, top3_mass)",
            "corr(sim, strength_cos)",
            "corr(sim, loss)",
            "corr(sim, num_tokens)",
        ],
        [
            [
                "GSM8K",
                f"{source_correlations['gsm8k']['corr_similarity_total_strength']:.3f}",
                f"{source_correlations['gsm8k']['corr_similarity_entropy']:.3f}",
                f"{source_correlations['gsm8k']['corr_similarity_top3_mass']:.3f}",
                f"{source_correlations['gsm8k']['corr_similarity_strength_cosine']:.3f}",
                f"{source_correlations['gsm8k']['corr_similarity_loss']:.3f}",
                f"{source_correlations['gsm8k']['corr_similarity_num_tokens']:.3f}",
            ],
            [
                "WebFine-Edu",
                f"{source_correlations['webfine_edu']['corr_similarity_total_strength']:.3f}",
                f"{source_correlations['webfine_edu']['corr_similarity_entropy']:.3f}",
                f"{source_correlations['webfine_edu']['corr_similarity_top3_mass']:.3f}",
                f"{source_correlations['webfine_edu']['corr_similarity_strength_cosine']:.3f}",
                f"{source_correlations['webfine_edu']['corr_similarity_loss']:.3f}",
                f"{source_correlations['webfine_edu']['corr_similarity_num_tokens']:.3f}",
            ],
        ],
    ))
    lines.append("")
    lines.append("- GSM8K 里 similarity 与 total strength / entropy 的相关性如果偏弱甚至反向，就说明这个源域内部存在‘几何上不像，但梯度刺激更好’的样本群。")
    lines.append("- WebFine-Edu 里 similarity 与 strength cosine、entropy 更一致，说明这里 high bucket 的优势更接近一种稳定的参考域对齐。")
    lines.append("")
    lines.append("## 4. 语义、丰富度与 token 指标")
    lines.append(build_markdown_table(
        [
            "Subset",
            "Semantic↔Wiki",
            "Semantic Dispersion",
            "Content Entropy",
            "Subword Distinct-2",
            "Subword/Word",
            "Math Ratio",
            "List Ratio",
        ],
        text_table_rows(text_metrics),
    ))
    lines.append("")
    lines.append(f"![文本与 token 指标热力图]({(out_root / 'figures' / 'text_metric_heatmap.png').relative_to(out_root).as_posix()})")
    lines.append("")
    lines.append("### 语义风格")
    lines.append(f"- GSM8K 高低桶都强烈偏向数值推理，但低相似桶更短、更密、更偏公式化；高相似桶更像‘自然语言题面 + 逐步解答’。这可以从 math ratio 与 subword/word 同时较高看出来。")
    lines.append(f"- WebFine-Edu-High 更接近新闻、百科、叙述性文章语义；Low 桶则混入了更多教学活动说明、书籍介绍、题单与操作指令，semantic cosine 下降、list-like 比例上升。")
    lines.append("")
    lines.append("### 词汇/子词丰富度")
    lines.append(f"- WikiText2 与 WebFine-Edu-High 的 content entropy 与 subword distinct-2 都高于 GSM8K，说明它们提供的是更宽的叙述/主题覆盖。")
    lines.append(f"- GSM8K-Low 的 subword/word 比例高，表示一个词被切成更多子词，通常对应更高的数字、符号、单位、百分号、算式片段密度。这类 token 化形态会带来更尖锐的参数更新。")
    lines.append("")
    lines.append("### 代表性文本")
    for name in ["gsm8k_high", "gsm8k_low", "webfine_edu_high", "webfine_edu_low"]:
        lines.append(f"- {DISPLAY_NAMES[name]}: {representatives[name]['preview']}")
    lines.append("")
    lines.append("### 区分 high/low 的代表 token")
    lines.append(f"- GSM8K-High 相对 GSM8K-Low 更突出的词：{', '.join(distinctive_tokens['gsm8k']['high_vs_low'])}")
    lines.append(f"- GSM8K-Low 相对 GSM8K-High 更突出的词：{', '.join(distinctive_tokens['gsm8k']['low_vs_high'])}")
    lines.append(f"- WebFine-Edu-High 相对 WebFine-Edu-Low 更突出的词：{', '.join(distinctive_tokens['webfine_edu']['high_vs_low'])}")
    lines.append(f"- WebFine-Edu-Low 相对 WebFine-Edu-High 更突出的词：{', '.join(distinctive_tokens['webfine_edu']['low_vs_high'])}")
    lines.append(f"- GSM8K-Low 相对 WikiText2 更突出的词：{', '.join(distinctive_tokens['vs_wiki']['gsm8k_low'])}")
    lines.append(f"- WebFine-Edu-High 相对 WikiText2 更突出的词：{', '.join(distinctive_tokens['vs_wiki']['webfine_edu_high'])}")
    lines.append("")
    lines.append("## 5. 回答原问题")
    lines.append("- 可以，但答案不是单变量。平均相似度、总梯度强度、entropy、top-k concentration 都各自只解释一部分。")
    lines.append("- 更准确的结论是：好校准集通常至少满足两件事之一。第一类是和参考集足够对齐，同时样本级梯度分布不坏，WebFine-Edu-High 属于这种模式。第二类是在域偏移较大的情况下，用更强的总体梯度去补偿对齐损失，GSM8K-Low 属于这种模式。")
    lines.append("- 但第二类模式的代价是与参考集行为差得更远，所以它更像任务均值优化，而不是稳定复刻 WikiText2 校准效应。")
    lines.append("- 因此，更合理的筛样目标不是单独最大化 cosine，也不是单独追强度，而是联合考虑 similarity、total strength、set entropy、top-k concentration，再辅以文本层面对语义和 token 结构的约束。")
    lines.append("")
    lines.append("## 6. 局限")
    lines.append("- 当前最终量化结果只有 6 个 bucket 点位，因此所有相关系数都只能当作探索性证据，不宜解释成严格统计定律。")
    lines.append("- WikiText2 参考锚点只提供了 anchor 级 block profile，没有逐样本强度分布，所以和 bucket 样本级统计不是完全同构。")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    root = workspace_root()
    source_root = root / args.source_root
    out_root = root / args.out_root
    figures_dir = out_root / "figures"
    results_dir = out_root / "results"
    ensure_dir(figures_dir)
    ensure_dir(results_dir)

    report_path = source_root / "REPORT.md"
    quality_rows = load_quality_rows(report_path)

    source_summaries = {
        "gsm8k": read_json(source_root / "results" / "gsm8k_summary.json"),
        "webfine_edu": read_json(source_root / "results" / "webfine_edu_summary.json"),
    }
    reference_profile = load_reference_profile(source_root / "results" / "wikitext2_reference_anchor.npz")

    candidate_scores = {
        "gsm8k": load_candidate_scores(source_root / "results" / "gsm8k_sample_scores.jsonl"),
        "webfine_edu": load_candidate_scores(source_root / "results" / "webfine_edu_sample_scores.jsonl"),
    }
    source_correlations = {name: source_candidate_correlations(records) for name, records in candidate_scores.items()}

    bucket_rows = {source_name: bucket_window(records, args.bucket_size) for source_name, records in candidate_scores.items()}

    bucket_metrics: list[dict[str, Any]] = []
    metrics_by_name: dict[str, dict[str, Any]] = {}
    for source_name, buckets in bucket_rows.items():
        for bucket_name, rows in buckets.items():
            metric = gradient_metrics_for_bucket(
                source_name,
                bucket_name,
                rows,
                source_summaries[source_name]["bucket_summaries"][bucket_name],
                quality_rows,
                reference_profile,
            )
            bucket_metrics.append(metric)
            metrics_by_name[metric["dataset"]] = metric
    bucket_metrics.sort(key=lambda item: (item["source"], SELECTION_BUCKETS.index(item["bucket"])))

    dataset_rows = {
        "wikitext2": read_jsonl(source_root / "data" / "wikitext2_128x512.jsonl"),
        "gsm8k_high": read_jsonl(source_root / "data" / "gsm8k_high_128x512.jsonl"),
        "gsm8k_mid": read_jsonl(source_root / "data" / "gsm8k_mid_128x512.jsonl"),
        "gsm8k_low": read_jsonl(source_root / "data" / "gsm8k_low_128x512.jsonl"),
        "webfine_edu_high": read_jsonl(source_root / "data" / "webfine_edu_high_128x512.jsonl"),
        "webfine_edu_mid": read_jsonl(source_root / "data" / "webfine_edu_mid_128x512.jsonl"),
        "webfine_edu_low": read_jsonl(source_root / "data" / "webfine_edu_low_128x512.jsonl"),
    }

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, trust_remote_code=True)
    text_metrics = {name: compute_text_metrics(name, rows, tokenizer) for name, rows in dataset_rows.items()}
    semantic_metrics = build_semantic_metrics(dataset_rows, args.tfidf_max_features)
    for name, values in semantic_metrics.items():
        text_metrics[name].update(values)

    quality_corr = quality_metric_correlations(bucket_metrics, text_metrics)

    counters = {name: token_counter(rows) for name, rows in dataset_rows.items()}
    distinctive_tokens = {
        "gsm8k": {
            "high_vs_low": top_distinctive_tokens(counters["gsm8k_low"], counters["gsm8k_high"]),
            "low_vs_high": top_distinctive_tokens(counters["gsm8k_high"], counters["gsm8k_low"]),
        },
        "webfine_edu": {
            "high_vs_low": top_distinctive_tokens(counters["webfine_edu_low"], counters["webfine_edu_high"]),
            "low_vs_high": top_distinctive_tokens(counters["webfine_edu_high"], counters["webfine_edu_low"]),
        },
        "vs_wiki": {
            "gsm8k_low": top_distinctive_tokens(counters["wikitext2"], counters["gsm8k_low"]),
            "webfine_edu_high": top_distinctive_tokens(counters["wikitext2"], counters["webfine_edu_high"]),
        },
    }

    representatives: dict[str, dict[str, str]] = {}
    for name, rows in dataset_rows.items():
        if name == "wikitext2":
            continue
        record = representative_record(rows, "weighted_mean_cosine") or rows[0]
        representatives[name] = {
            "preview": preview(record["text"]),
        }

    plot_quality_scatter(bucket_metrics, figures_dir / "quality_metric_scatter.png")
    plot_block_profiles(metrics_by_name, reference_profile, figures_dir / "block_strength_profiles.png")
    plot_text_heatmap(text_metrics, figures_dir / "text_metric_heatmap.png")

    analysis_payload = {
        "source_root": str(source_root),
        "out_root": str(out_root),
        "quality_metric_correlations": quality_corr,
        "source_candidate_correlations": source_correlations,
        "bucket_metrics": bucket_metrics,
        "text_metrics": {
            name: {key: value for key, value in metrics.items() if key != "content_counter"}
            for name, metrics in text_metrics.items()
        },
        "distinctive_tokens": distinctive_tokens,
        "representatives": representatives,
    }
    write_json(results_dir / "analysis.json", analysis_payload)

    report = render_report(
        out_root=out_root,
        bucket_metrics=bucket_metrics,
        text_metrics=text_metrics,
        quality_correlations=quality_corr,
        source_correlations=source_correlations,
        distinctive_tokens=distinctive_tokens,
        representatives=representatives,
    )
    (out_root / "REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()