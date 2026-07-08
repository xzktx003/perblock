#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset


SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers


LINEAR_SPECS = (
    {"name": "q_proj", "suffix": "q_proj.weight", "reduce_dim": 0},
    {"name": "k_proj", "suffix": "k_proj.weight", "reduce_dim": 0},
    {"name": "v_proj", "suffix": "v_proj.weight", "reduce_dim": 0},
    {"name": "o_proj", "suffix": "o_proj.weight", "reduce_dim": 0},
    {"name": "gate_proj", "suffix": "gate_proj.weight", "reduce_dim": 0},
    {"name": "up_proj", "suffix": "up_proj.weight", "reduce_dim": 0},
    {"name": "down_proj", "suffix": "down_proj.weight", "reduce_dim": 1},
)
DEFAULT_BASE_MODEL = "/data01/home/chenzx/model/Qwen3-8B"
DEFAULT_REFERENCE_SOURCE = "research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl"
DEFAULT_CANDIDATES = (
    "gsm8k=research/research-20260416/data/gsm8k_train_official.jsonl",
    "webfine_edu=hf://HuggingFaceFW/fineweb-edu|sample-10BT|train",
)
WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build WikiText2-aligned calibration buckets from per-block weight-gradient similarity."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base model path.")
    parser.add_argument(
        "--reference-source",
        default=DEFAULT_REFERENCE_SOURCE,
        help="Reference dataset used to build the WikiText2 block gradient anchor.",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help=(
            "Candidate source in the form name=path_or_hf_spec. "
            "HF spec format: hf://dataset_name|subset|split. Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--candidate-max-samples",
        action="append",
        default=[],
        help="Optional per-candidate sample cap in the form name=count.",
    )
    parser.add_argument("--out-dir", default="research/research-20260424/data", help="Subset output directory.")
    parser.add_argument("--results-dir", default="research/research-20260424/results", help="Analysis output directory.")
    parser.add_argument("--figures-dir", default="research/research-20260424/figures", help="Figure output directory.")
    parser.add_argument("--nsamples", type=int, default=128, help="Samples per output bucket.")
    parser.add_argument(
        "--reference-max-samples",
        type=int,
        default=128,
        help="Maximum reference samples used to build the WikiText2 anchor.",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Max token length per sample.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument("--transformers-src", default=None, help="Optional local transformers source checkout.")
    parser.add_argument(
        "--reuse-reference",
        action="store_true",
        help="Reuse a cached reference anchor if reference artifacts already exist.",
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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_name_value(specs: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid name=value spec: {spec}")
        name, value = spec.split("=", 1)
        parsed[name.strip()] = value.strip()
    return parsed


def parse_name_int(specs: list[str]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for name, value in parse_name_value(specs).items():
        parsed[name] = int(value)
    return parsed


def read_jsonl_rows(path: Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def extract_text(row: dict[str, Any]) -> str | None:
    for key in ("text", "content", "document", "raw_content"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def load_hf_rows(spec: str, max_samples: int | None) -> list[dict[str, Any]]:
    raw_spec = spec[len("hf://") :]
    parts = raw_spec.split("|")
    dataset_name = parts[0]
    subset = parts[1] if len(parts) > 1 and parts[1] else None
    split = parts[2] if len(parts) > 2 and parts[2] else "train"
    dataset = load_dataset(dataset_name, subset, split=split, streaming=True)

    rows: list[dict[str, Any]] = []
    for raw_index, row in enumerate(dataset):
        text = extract_text(row)
        if not text:
            continue
        curated = {
            "text": text,
            "raw_index": raw_index,
            "source_dataset": dataset_name,
            "source_config": subset,
            "source_split": split,
        }
        rows.append(curated)
        if max_samples is not None and len(rows) >= max_samples:
            break
    if not rows:
        raise RuntimeError(f"No valid text rows found in HF source {spec}")
    return rows


def load_rows(source_spec: str, max_samples: int | None) -> list[dict[str, Any]]:
    if source_spec.startswith("hf://"):
        return load_hf_rows(source_spec, max_samples=max_samples)

    path = workspace_root() / source_spec
    if not path.exists():
        raise FileNotFoundError(f"Dataset source not found: {source_spec}")

    rows = read_jsonl_rows(path, max_samples=max_samples)
    curated_rows: list[dict[str, Any]] = []
    for raw_index, row in enumerate(rows):
        text = extract_text(row)
        if not text:
            continue
        curated = dict(row)
        curated.setdefault("text", text)
        curated.setdefault("raw_index", raw_index)
        curated_rows.append(curated)
    if not curated_rows:
        raise RuntimeError(f"No valid text rows found in {source_spec}")
    return curated_rows


def summarize_text_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    word_counts: list[int] = []
    sentence_counts: list[int] = []
    digit_counts: list[int] = []
    for row in rows:
        text = row["text"]
        word_counts.append(len(WORD_PATTERN.findall(text)))
        sentence_counts.append(max(len(re.findall(r"[.!?]+", text)), 1))
        digit_counts.append(len(re.findall(r"\d", text)))
    return {
        "num_samples": float(len(rows)),
        "mean_word_count": statistics.fmean(word_counts),
        "mean_sentence_count": statistics.fmean(sentence_counts),
        "mean_digit_count": statistics.fmean(digit_counts),
    }


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    numerator = float(np.dot(left, right))
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    return numerator / denominator


def format_preview(text: str, max_chars: int = 200) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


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


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any, list[torch.nn.Module]]:
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.base_model,
        dtype=getattr(torch, args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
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
                raise KeyError(
                    f"Layer {block_index} is missing parameter suffix {linear_spec['suffix']}"
                )

            if linear_spec["name"] == "down_proj":
                current_hidden = int(matched_param.shape[0])
            else:
                current_hidden = int(matched_param.shape[1])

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
            reduced = grad.mean(dim=handle["spec"]["reduce_dim"]).cpu().numpy().astype(np.float32)
            if reduced.ndim != 1 or reduced.shape[0] != hidden_size:
                raise RuntimeError(
                    f"Unexpected reduced shape {reduced.shape} for {handle['name']}; hidden_size={hidden_size}"
                )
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


def encode_text(tokenizer: Any, text: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    return input_ids, attention_mask


def compute_reference_anchor(
    args: argparse.Namespace,
    tokenizer: Any,
    model: torch.nn.Module,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    mean_block_matrix: np.ndarray | None = None
    mean_block_linear_matrix: np.ndarray | None = None
    sample_count = 0
    losses: list[float] = []
    token_counts: list[int] = []

    for row in rows:
        input_ids, attention_mask = encode_text(tokenizer, row["text"], args.max_length)
        input_ids = input_ids.to(args.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(args.device)
        if input_ids.shape[-1] < 2:
            continue

        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
        loss = outputs.loss
        loss.backward()

        block_matrix, block_linear_matrix, _block_strengths = extract_block_profile(block_handles, hidden_size)
        if mean_block_matrix is None:
            mean_block_matrix = block_matrix.astype(np.float64)
            mean_block_linear_matrix = block_linear_matrix.astype(np.float64)
        else:
            mean_block_matrix += block_matrix
            mean_block_linear_matrix += block_linear_matrix
        sample_count += 1
        losses.append(float(loss.detach().float().item()))
        token_counts.append(int(input_ids.shape[-1]))

    if mean_block_matrix is None or mean_block_linear_matrix is None or sample_count == 0:
        raise RuntimeError("Reference anchor computation produced no valid samples")

    mean_block_matrix /= float(sample_count)
    mean_block_linear_matrix /= float(sample_count)
    block_weights = np.linalg.norm(mean_block_matrix, axis=1)
    block_weight_share = block_weights / max(float(block_weights.sum()), 1e-12)

    return {
        "num_samples": sample_count,
        "hidden_size": hidden_size,
        "num_blocks": int(mean_block_matrix.shape[0]),
        "block_vector_size": int(mean_block_matrix.shape[1]),
        "linear_names": [spec["name"] for spec in LINEAR_SPECS],
        "mean_block_matrix": mean_block_matrix.astype(np.float32),
        "mean_block_linear_matrix": mean_block_linear_matrix.astype(np.float32),
        "block_weights": block_weights.astype(np.float32),
        "block_weight_share": block_weight_share.astype(np.float32),
        "mean_loss": float(np.mean(losses)),
        "mean_token_count": float(np.mean(token_counts)),
    }


def score_candidate_rows(
    args: argparse.Namespace,
    tokenizer: Any,
    model: torch.nn.Module,
    block_handles: list[list[dict[str, Any]]],
    hidden_size: int,
    rows: list[dict[str, Any]],
    reference_anchor: dict[str, Any],
) -> list[dict[str, Any]]:
    reference_matrix = reference_anchor["mean_block_matrix"]
    reference_block_weights = reference_anchor["block_weights"].astype(np.float64)
    reference_block_weight_share = reference_anchor["block_weight_share"].astype(np.float64)
    reference_block_linear_matrix = reference_anchor["mean_block_linear_matrix"].astype(np.float64)
    scores: list[dict[str, Any]] = []

    for sample_index, row in enumerate(rows):
        input_ids, attention_mask = encode_text(tokenizer, row["text"], args.max_length)
        input_ids = input_ids.to(args.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(args.device)
        if input_ids.shape[-1] < 2:
            continue

        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
        loss = outputs.loss
        loss.backward()

        block_matrix, block_linear_matrix, block_strengths = extract_block_profile(block_handles, hidden_size)
        block_cosines = np.asarray(
            [cosine_similarity(block_matrix[index], reference_matrix[index]) for index in range(block_matrix.shape[0])],
            dtype=np.float64,
        )
        coarse_delta = np.abs(block_linear_matrix.astype(np.float64) - reference_block_linear_matrix)
        record = {
            "sample_index": sample_index,
            "raw_index": int(row.get("raw_index", sample_index)),
            "num_tokens": int(input_ids.shape[-1]),
            "loss": float(loss.detach().float().item()),
            "weighted_mean_cosine": float(np.sum(block_cosines * reference_block_weight_share)),
            "mean_cosine": float(block_cosines.mean()),
            "min_block_cosine": float(block_cosines.min()),
            "block_strength_cosine": float(cosine_similarity(block_strengths.astype(np.float64), reference_block_weights)),
            "mean_abs_linear_delta": float(coarse_delta.mean()),
            "block_cosines": [float(value) for value in block_cosines.tolist()],
            "block_strengths": [float(value) for value in block_strengths.tolist()],
            "block_linear_strength": block_linear_matrix.astype(np.float32).tolist(),
            "text_preview": format_preview(row["text"]),
            "source_row": row,
        }
        scores.append(record)

    if not scores:
        raise RuntimeError("Candidate scoring produced no valid samples")
    return scores


def bucket_window(records: list[dict[str, Any]], nsamples: int) -> dict[str, list[dict[str, Any]]]:
    if len(records) < nsamples:
        raise ValueError(f"Need at least {nsamples} candidate records, found {len(records)}")
    sorted_records = sorted(records, key=lambda row: row["weighted_mean_cosine"], reverse=True)
    middle_start = max(0, min(len(sorted_records) - nsamples, len(sorted_records) // 2 - nsamples // 2))
    buckets = {
        "high": sorted_records[:nsamples],
        "mid": sorted_records[middle_start : middle_start + nsamples],
        "low": sorted_records[-nsamples:],
    }
    for rank, record in enumerate(sorted_records, start=1):
        record["global_rank"] = rank
    return buckets


def choose_representative(records: list[dict[str, Any]]) -> dict[str, Any]:
    target_score = float(np.mean([record["weighted_mean_cosine"] for record in records]))
    return min(records, key=lambda record: abs(record["weighted_mean_cosine"] - target_score))


def bucket_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    score_values = [record["weighted_mean_cosine"] for record in records]
    mean_block_cosines = np.mean(np.asarray([record["block_cosines"] for record in records], dtype=np.float64), axis=0)
    mean_block_linear = np.mean(np.asarray([record["block_linear_strength"] for record in records], dtype=np.float64), axis=0)
    representative = choose_representative(records)
    return {
        "num_samples": len(records),
        "score_min": float(min(score_values)),
        "score_max": float(max(score_values)),
        "score_mean": float(np.mean(score_values)),
        "score_median": float(np.median(score_values)),
        "mean_block_cosines": [float(value) for value in mean_block_cosines.tolist()],
        "mean_block_linear_strength": mean_block_linear.tolist(),
        "representative": {
            "raw_index": int(representative["raw_index"]),
            "global_rank": int(representative["global_rank"]),
            "weighted_mean_cosine": float(representative["weighted_mean_cosine"]),
            "text_preview": representative["text_preview"],
            "block_cosines": representative["block_cosines"],
            "block_linear_strength": representative["block_linear_strength"],
        },
    }


def build_subset_rows(
    source_name: str,
    bucket_name: str,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    subset_rows: list[dict[str, Any]] = []
    for subset_index, record in enumerate(records):
        source_row = dict(record["source_row"])
        source_row.update(
            {
                "subset": f"{source_name}_{bucket_name}",
                "subset_index": subset_index,
                "source_rank": int(record["global_rank"]),
                "weighted_mean_cosine": float(record["weighted_mean_cosine"]),
                "mean_cosine": float(record["mean_cosine"]),
                "min_block_cosine": float(record["min_block_cosine"]),
                "block_strength_cosine": float(record["block_strength_cosine"]),
                "mean_abs_linear_delta": float(record["mean_abs_linear_delta"]),
            }
        )
        subset_rows.append(source_row)
    return subset_rows


def save_candidate_score_records(path: Path, records: list[dict[str, Any]]) -> None:
    serializable_rows = []
    for record in records:
        serializable = {key: value for key, value in record.items() if key != "source_row"}
        serializable_rows.append(serializable)
    write_jsonl(path, serializable_rows)


def plot_similarity_histogram(records: list[dict[str, Any]], out_path: Path, title: str) -> None:
    scores = np.asarray([record["weighted_mean_cosine"] for record in records], dtype=np.float64)
    plt.figure(figsize=(8, 5))
    plt.hist(scores, bins=40, color="#3a6ea5", alpha=0.85, edgecolor="white")
    plt.axvline(float(scores.mean()), color="#c4473a", linestyle="--", linewidth=2, label=f"mean={scores.mean():.4f}")
    plt.xlabel("Weighted Mean Block Cosine To WikiText2")
    plt.ylabel("Sample Count")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_bucket_block_cosine_heatmap(
    bucket_summaries: dict[str, dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    bucket_order = ["high", "mid", "low"]
    matrix = np.stack(
        [np.asarray(bucket_summaries[name]["mean_block_cosines"], dtype=np.float64) for name in bucket_order],
        axis=0,
    )
    plt.figure(figsize=(14, 4.2))
    image = plt.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest", vmin=-1.0, vmax=1.0)
    plt.yticks(np.arange(len(bucket_order)), [name.upper() for name in bucket_order])
    plt.xticks(np.arange(matrix.shape[1]), [f"B{index}" for index in range(matrix.shape[1])], rotation=90, fontsize=8)
    plt.xlabel("Decoder Block")
    plt.ylabel("Bucket")
    plt.title(title)
    colorbar = plt.colorbar(image, pad=0.01)
    colorbar.set_label("Mean Block Cosine")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_block_linear_examples(
    reference_matrix: np.ndarray,
    bucket_summaries: dict[str, dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    panel_order = [
        ("wikitext2", reference_matrix, None),
        ("high", np.asarray(bucket_summaries["high"]["representative"]["block_linear_strength"], dtype=np.float64), bucket_summaries["high"]["representative"]["weighted_mean_cosine"]),
        ("mid", np.asarray(bucket_summaries["mid"]["representative"]["block_linear_strength"], dtype=np.float64), bucket_summaries["mid"]["representative"]["weighted_mean_cosine"]),
        ("low", np.asarray(bucket_summaries["low"]["representative"]["block_linear_strength"], dtype=np.float64), bucket_summaries["low"]["representative"]["weighted_mean_cosine"]),
    ]
    log_panels = [np.log10(np.clip(panel_matrix, 1e-12, None)) for _, panel_matrix, _ in panel_order]
    vmin = float(min(panel.min() for panel in log_panels))
    vmax = float(max(panel.max() for panel in log_panels))
    figure, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)

    image = None
    for axis, (panel_name, panel_matrix, score), log_panel in zip(axes.flatten(), panel_order, log_panels):
        image = axis.imshow(log_panel, aspect="auto", cmap="magma", interpolation="nearest", vmin=vmin, vmax=vmax)
        score_part = "" if score is None else f"\nweighted cosine={score:.4f}"
        axis.set_title(f"{panel_name}{score_part}")
        axis.set_xticks(np.arange(len(LINEAR_SPECS)))
        axis.set_xticklabels([spec["name"] for spec in LINEAR_SPECS], rotation=45, ha="right")
        axis.set_yticks(np.arange(panel_matrix.shape[0]))
        axis.set_yticklabels([f"B{index}" for index in range(panel_matrix.shape[0])], fontsize=7)

    figure.suptitle(title, y=0.98)
    figure.subplots_adjust(left=0.08, right=0.90, top=0.92, bottom=0.10, wspace=0.10, hspace=0.18)
    if image is not None:
        colorbar_axis = figure.add_axes([0.92, 0.18, 0.016, 0.64])
        colorbar = figure.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("log10(mean abs grad strength)")
    figure.savefig(out_path, dpi=180)
    plt.close(figure)


def reference_artifact_paths(results_root: Path) -> tuple[Path, Path]:
    return results_root / "wikitext2_reference_anchor.npz", results_root / "wikitext2_reference_summary.json"


def save_reference_anchor(results_root: Path, anchor: dict[str, Any]) -> None:
    npz_path, summary_path = reference_artifact_paths(results_root)
    np.savez_compressed(
        npz_path,
        mean_block_matrix=anchor["mean_block_matrix"],
        mean_block_linear_matrix=anchor["mean_block_linear_matrix"],
        block_weights=anchor["block_weights"],
        block_weight_share=anchor["block_weight_share"],
    )
    summary = {key: value for key, value in anchor.items() if not isinstance(value, np.ndarray)}
    write_json(summary_path, summary)


def load_reference_anchor(results_root: Path) -> dict[str, Any]:
    npz_path, summary_path = reference_artifact_paths(results_root)
    if not npz_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Reference anchor artifacts are missing")
    anchor = read_json(summary_path)
    cached = np.load(npz_path)
    try:
        anchor["mean_block_matrix"] = np.array(cached["mean_block_matrix"])
        anchor["mean_block_linear_matrix"] = np.array(cached["mean_block_linear_matrix"])
        anchor["block_weights"] = np.array(cached["block_weights"])
        anchor["block_weight_share"] = np.array(cached["block_weight_share"])
    finally:
        cached.close()
    return anchor


def main() -> None:
    args = parse_args()
    candidate_specs = parse_name_value(args.candidate or list(DEFAULT_CANDIDATES))
    candidate_caps = parse_name_int(args.candidate_max_samples)

    data_root = workspace_root() / args.out_dir
    results_root = workspace_root() / args.results_dir
    figures_root = workspace_root() / args.figures_dir
    ensure_dir(data_root)
    ensure_dir(results_root)
    ensure_dir(figures_root)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    reference_rows = load_rows(args.reference_source, max_samples=args.reference_max_samples)
    tokenizer, model, blocks = load_model_and_tokenizer(args)
    block_handles, hidden_size = resolve_linear_handles(blocks)

    if args.reuse_reference:
        try:
            reference_anchor = load_reference_anchor(results_root)
        except FileNotFoundError:
            reference_anchor = compute_reference_anchor(
                args=args,
                tokenizer=tokenizer,
                model=model,
                block_handles=block_handles,
                hidden_size=hidden_size,
                rows=reference_rows,
            )
            save_reference_anchor(results_root, reference_anchor)
    else:
        reference_anchor = compute_reference_anchor(
            args=args,
            tokenizer=tokenizer,
            model=model,
            block_handles=block_handles,
            hidden_size=hidden_size,
            rows=reference_rows,
        )
        save_reference_anchor(results_root, reference_anchor)

    reference_subset_path = data_root / "wikitext2_128x512.jsonl"
    write_jsonl(reference_subset_path, reference_rows[: args.nsamples])

    manifest: dict[str, Any] = {
        "model": args.base_model,
        "selection_strategy": {
            "reference_source": args.reference_source,
            "reference_max_samples": args.reference_max_samples,
            "candidate_sources": candidate_specs,
            "bucket_size": args.nsamples,
            "score": "weighted mean cosine between per-block concatenated 7-linear hidden-size vectors and the WikiText2 reference anchor",
            "block_vector_definition": {
                "linear_order": [spec["name"] for spec in LINEAR_SPECS],
                "segment_length": hidden_size,
                "per_linear_reduction": "mean(abs(weight_grad)) over the non-hidden axis, then concatenate 7 hidden-size vectors per block",
            },
        },
        "reference_anchor": {
            key: value for key, value in reference_anchor.items() if not isinstance(value, np.ndarray)
        },
        "datasets": {
            "wikitext2": {
                "path": str(reference_subset_path),
                **summarize_text_rows(reference_rows[: args.nsamples]),
            }
        },
        "candidate_runs": {},
    }

    for source_name, source_spec in candidate_specs.items():
        source_rows = load_rows(source_spec, max_samples=candidate_caps.get(source_name))
        score_records = score_candidate_rows(
            args=args,
            tokenizer=tokenizer,
            model=model,
            block_handles=block_handles,
            hidden_size=hidden_size,
            rows=source_rows,
            reference_anchor=reference_anchor,
        )
        buckets = bucket_window(score_records, args.nsamples)
        bucket_summaries = {bucket_name: bucket_summary(bucket_records) for bucket_name, bucket_records in buckets.items()}

        scores_path = results_root / f"{source_name}_sample_scores.jsonl"
        summary_path = results_root / f"{source_name}_summary.json"
        save_candidate_score_records(scores_path, score_records)

        for bucket_name, bucket_records in buckets.items():
            subset_rows = build_subset_rows(source_name, bucket_name, bucket_records)
            subset_path = data_root / f"{source_name}_{bucket_name}_128x512.jsonl"
            write_jsonl(subset_path, subset_rows)
            manifest["datasets"][f"{source_name}_{bucket_name}"] = {
                "path": str(subset_path),
                "source_name": source_name,
                "bucket": bucket_name,
                **summarize_text_rows(subset_rows),
                "weighted_mean_cosine_mean": bucket_summaries[bucket_name]["score_mean"],
                "weighted_mean_cosine_median": bucket_summaries[bucket_name]["score_median"],
                "weighted_mean_cosine_min": bucket_summaries[bucket_name]["score_min"],
                "weighted_mean_cosine_max": bucket_summaries[bucket_name]["score_max"],
            }

        write_json(
            summary_path,
            {
                "source_name": source_name,
                "source_spec": source_spec,
                "num_candidates": len(score_records),
                "candidate_max_samples": candidate_caps.get(source_name),
                "bucket_summaries": bucket_summaries,
                "overall_score_mean": float(np.mean([record["weighted_mean_cosine"] for record in score_records])),
                "overall_score_std": float(np.std([record["weighted_mean_cosine"] for record in score_records])),
                "score_file": str(scores_path),
            },
        )

        plot_similarity_histogram(
            score_records,
            figures_root / f"{source_name}_weighted_cosine_histogram.png",
            title=f"{source_name}: Weighted Mean Block Cosine To WikiText2",
        )
        plot_bucket_block_cosine_heatmap(
            bucket_summaries,
            figures_root / f"{source_name}_bucket_block_cosine_heatmap.png",
            title=f"{source_name}: Mean Block Cosine By Bucket",
        )
        plot_block_linear_examples(
            reference_anchor["mean_block_linear_matrix"],
            bucket_summaries,
            figures_root / f"{source_name}_block_linear_strength_examples.png",
            title=f"{source_name}: Block x 7-Linear Gradient Strength Examples",
        )

        manifest["candidate_runs"][source_name] = {
            "source_spec": source_spec,
            "candidate_max_samples": candidate_caps.get(source_name),
            "num_candidates": len(score_records),
            "scores_path": str(scores_path),
            "summary_path": str(summary_path),
            "figures": {
                "histogram": f"figures/{source_name}_weighted_cosine_histogram.png",
                "bucket_block_cosine_heatmap": f"figures/{source_name}_bucket_block_cosine_heatmap.png",
                "block_linear_examples": f"figures/{source_name}_block_linear_strength_examples.png",
            },
            "bucket_summaries": bucket_summaries,
        }

    manifest_path = data_root / "calibration_manifest.json"
    write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "reference_samples": reference_anchor["num_samples"],
                "candidate_runs": list(candidate_specs.keys()),
            },
            ensure_ascii=False,
        )
    )

    uses_hf_streaming = args.reference_source.startswith("hf://") or any(
        source_spec.startswith("hf://") for source_spec in candidate_specs.values()
    )
    if uses_hf_streaming:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()