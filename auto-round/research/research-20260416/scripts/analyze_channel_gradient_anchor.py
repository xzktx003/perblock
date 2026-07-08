#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = RESEARCH_ROOT.parent.parent
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model, locate_decoder_layers_with_prefix

EPS = 1e-12
DEFAULT_MODEL = "/data01/home/chenzx/model/Qwen3-8B"
DEFAULT_REFERENCE_DATASET = (
    WORKSPACE_ROOT / "research" / "research-20260406" / "data" / "processed_calib" / "wikitext2_128x512.jsonl"
)
DEFAULT_TARGET_DATASET = WORKSPACE_ROOT / "calib_dataset_128samples_512seqlen" / "gsm8k_train_calib.jsonl"
DEFAULT_OUT_DIR = RESEARCH_ROOT / "results" / "qwen3_8b_channel_anchor"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build WikiText2 channel anchors from decoder-output gradients and score GSM8K samples."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model path.")
    parser.add_argument("--reference-dataset", default=str(DEFAULT_REFERENCE_DATASET), help="Reference json/jsonl path.")
    parser.add_argument("--target-dataset", default=str(DEFAULT_TARGET_DATASET), help="Target json/jsonl path.")
    parser.add_argument("--reference-name", default="wikitext2", help="Short name used in output filenames.")
    parser.add_argument("--target-name", default="gsm8k", help="Short name used in output filenames.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    parser.add_argument("--max-reference-samples", type=int, default=128, help="Max reference samples; <=0 means all.")
    parser.add_argument("--max-target-samples", type=int, default=128, help="Max target samples; <=0 means all.")
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer truncation length.")
    parser.add_argument("--device", default="cuda:0", help="Torch device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--channel-metric",
        default="mean_square",
        choices=["mean_square", "mean_abs"],
        help="How to reduce token gradients into per-channel response strength.",
    )
    parser.add_argument("--report-top-k", type=int, default=32, help="Top-K channels shown in summaries.")
    parser.add_argument(
        "--overlap-top-k",
        type=int,
        default=64,
        help="Top-K overlap used as an auxiliary layer metric.",
    )
    parser.add_argument("--log-every", type=int, default=8, help="Progress log interval.")
    parser.add_argument("--cache-clear-every", type=int, default=16, help="CUDA cache clear interval.")
    parser.add_argument(
        "--save-target-response-matrix",
        action="store_true",
        help="Persist the full target sample-by-layer-by-channel response tensor. Disable for large target sets.",
    )
    parser.add_argument("--transformers-src", default=None, help="Optional local transformers checkout.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def to_absolute_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.absolute()


def normalize_limit(limit: int | None) -> int | None:
    if limit is None or limit <= 0:
        return None
    return int(limit)


def summarize_scalar(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "median": float(np.median(values)),
    }


def preview_text(text: str, max_chars: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def load_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    rows: list[dict[str, Any]] = []
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for raw_index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                text = row.get("text")
                if isinstance(text, str) and text.strip():
                    enriched = dict(row)
                    enriched.setdefault("raw_index", raw_index)
                    rows.append(enriched)
                if limit is not None and len(rows) >= limit:
                    break
        return rows

    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates: list[Any]
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            candidates = payload["data"]
        elif isinstance(payload.get("samples"), list):
            candidates = payload["samples"]
        else:
            raise ValueError(f"Unsupported JSON structure in {path}")
    else:
        raise ValueError(f"Unsupported JSON structure in {path}")

    for raw_index, row in enumerate(candidates):
        if isinstance(row, str):
            row = {"text": row}
        if not isinstance(row, dict):
            continue
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            enriched = dict(row)
            enriched.setdefault("raw_index", raw_index)
            rows.append(enriched)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size <= 1 or y.size <= 1:
        return 0.0
    x_center = x - x.mean()
    y_center = y - y.mean()
    denom = float(np.linalg.norm(x_center) * np.linalg.norm(y_center))
    if denom <= EPS:
        return 0.0
    return float(np.dot(x_center, y_center) / denom)


def cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= EPS:
        return 0.0
    return float(np.dot(x, y) / denom)


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.asarray([], dtype=np.float64)

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)

    start = 0
    while start < sorted_values.size:
        end = start + 1
        while end < sorted_values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1)
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rankdata(x), rankdata(y))


def topk_overlap(anchor_order: np.ndarray, sample_vector: np.ndarray, top_k: int) -> float:
    if top_k <= 0:
        return 0.0
    actual_k = min(top_k, sample_vector.shape[0], anchor_order.shape[0])
    if actual_k <= 0:
        return 0.0
    sample_top = np.argsort(-sample_vector, kind="stable")[:actual_k]
    overlap = np.intersect1d(anchor_order[:actual_k], sample_top, assume_unique=False)
    return float(overlap.size / actual_k)


class ChannelResponseCapture:
    def __init__(self, decoder_layers: list[nn.Module], metric: str) -> None:
        self.metric = metric
        self.channel_scores: list[torch.Tensor | None] = [None] * len(decoder_layers)
        self.handles = [layer.register_full_backward_hook(self._make_hook(index)) for index, layer in enumerate(decoder_layers)]

    def _reduce_channels(self, gradient: torch.Tensor) -> torch.Tensor:
        reduce_dims = tuple(range(gradient.ndim - 1))
        if self.metric == "mean_square":
            return gradient.pow(2).mean(dim=reduce_dims)
        return gradient.abs().mean(dim=reduce_dims)

    def _make_hook(self, index: int):
        def hook_fn(_module, _grad_input, grad_output):
            gradient = grad_output[0] if grad_output else None
            if gradient is None:
                return
            self.channel_scores[index] = self._reduce_channels(gradient.detach().float()).cpu()

        return hook_fn

    def reset(self) -> None:
        for index in range(len(self.channel_scores)):
            self.channel_scores[index] = None

    def collect(self) -> np.ndarray:
        arrays: list[np.ndarray] = []
        for index, value in enumerate(self.channel_scores):
            if value is None:
                raise RuntimeError(f"Layer {index} did not emit a backward response.")
            arrays.append(value.numpy().astype(np.float32, copy=False))
        return np.stack(arrays, axis=0)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def maybe_clear_cuda_cache(device: torch.device, step: int, interval: int) -> None:
    if interval <= 0:
        return
    if device.type == "cuda" and step % interval == 0:
        torch.cuda.empty_cache()


def compute_response_matrix(
    model: nn.Module,
    tokenizer,
    capture: ChannelResponseCapture,
    text: str,
    max_length: int,
    device: torch.device,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if input_ids.shape[1] < 4:
        return None, {"num_tokens": int(input_ids.shape[1]), "loss": 0.0}

    capture.reset()
    model.zero_grad(set_to_none=True)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        use_cache=False,
    )
    loss = outputs.loss
    loss.backward()

    response_matrix = capture.collect()
    metadata = {
        "num_tokens": int(input_ids.shape[1]),
        "loss": float(loss.detach().float().item()),
    }

    del outputs
    del loss
    return response_matrix, metadata


def build_reference_anchor(
    model: nn.Module,
    tokenizer,
    capture: ChannelResponseCapture,
    rows: list[dict[str, Any]],
    max_length: int,
    device: torch.device,
    report_top_k: int,
    log_every: int,
    cache_clear_every: int,
    reference_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    running_sum: np.ndarray | None = None
    running_sum_sq: np.ndarray | None = None
    processed_rows: list[dict[str, Any]] = []
    start_time = time.time()

    for sample_index, row in enumerate(rows):
        response_matrix, meta = compute_response_matrix(
            model=model,
            tokenizer=tokenizer,
            capture=capture,
            text=row["text"],
            max_length=max_length,
            device=device,
        )
        if response_matrix is None:
            continue

        if running_sum is None:
            running_sum = np.zeros_like(response_matrix, dtype=np.float64)
            running_sum_sq = np.zeros_like(response_matrix, dtype=np.float64)

        running_sum += response_matrix
        running_sum_sq += np.square(response_matrix)

        layer_mass = response_matrix.sum(axis=1)
        processed_rows.append(
            {
                "sample_index": len(processed_rows),
                "raw_index": int(row.get("raw_index", sample_index)),
                "num_tokens": int(meta["num_tokens"]),
                "loss": float(meta["loss"]),
                "total_strength": float(response_matrix.sum()),
                "layer_mass": layer_mass.tolist(),
                "text_preview": preview_text(row["text"]),
            }
        )

        current = len(processed_rows)
        if log_every > 0 and current % log_every == 0:
            elapsed = time.time() - start_time
            print(
                f"[reference:{reference_name}] processed {current}/{len(rows)} samples in {elapsed / max(current, 1):.2f}s/sample"
            )
        maybe_clear_cuda_cache(device, current, cache_clear_every)

    if not processed_rows or running_sum is None or running_sum_sq is None:
        raise RuntimeError("No usable reference samples were processed.")

    count = len(processed_rows)
    anchor_mean = running_sum / count
    anchor_var = np.maximum(running_sum_sq / count - np.square(anchor_mean), 0.0)
    anchor_std = np.sqrt(anchor_var)
    ranking = np.argsort(-anchor_mean, axis=1, kind="stable")
    layer_mass = anchor_mean.sum(axis=1)
    layer_mass_ratio = layer_mass / max(float(layer_mass.sum()), EPS)
    actual_top_k = min(report_top_k, anchor_mean.shape[1])

    summary = {
        "num_samples": count,
        "num_layers": int(anchor_mean.shape[0]),
        "hidden_size": int(anchor_mean.shape[1]),
        "report_top_k": int(actual_top_k),
        "sample_token_stats": summarize_scalar(np.asarray([row["num_tokens"] for row in processed_rows], dtype=np.float64)),
        "sample_loss_stats": summarize_scalar(np.asarray([row["loss"] for row in processed_rows], dtype=np.float64)),
        "sample_strength_stats": summarize_scalar(
            np.asarray([row["total_strength"] for row in processed_rows], dtype=np.float64)
        ),
        "layer_mass": layer_mass.tolist(),
        "layer_mass_ratio": layer_mass_ratio.tolist(),
        "top_channel_indices_per_layer": [ranking[layer_index, :actual_top_k].tolist() for layer_index in range(ranking.shape[0])],
        "top_channel_scores_per_layer": [
            anchor_mean[layer_index, ranking[layer_index, :actual_top_k]].astype(np.float64).tolist()
            for layer_index in range(ranking.shape[0])
        ],
    }
    return (
        anchor_mean.astype(np.float32),
        anchor_std.astype(np.float32),
        ranking.astype(np.int32),
        summary,
        processed_rows,
    )


def score_target_dataset(
    model: nn.Module,
    tokenizer,
    capture: ChannelResponseCapture,
    rows: list[dict[str, Any]],
    anchor_mean: np.ndarray,
    anchor_ranking: np.ndarray,
    max_length: int,
    device: torch.device,
    overlap_top_k: int,
    log_every: int,
    cache_clear_every: int,
    target_name: str,
    jsonl_path: Path,
    save_target_response_matrix: bool,
) -> tuple[list[dict[str, Any]], np.ndarray | None, dict[str, Any]]:
    layer_weights = anchor_mean.sum(axis=1).astype(np.float64)
    layer_weights = layer_weights / max(float(layer_weights.sum()), EPS)
    anchor_log = np.log1p(anchor_mean.astype(np.float64))

    sample_records: list[dict[str, Any]] = []
    response_rows: list[np.ndarray] | None = [] if save_target_response_matrix else None
    start_time = time.time()

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for sample_index, row in enumerate(rows):
            response_matrix, meta = compute_response_matrix(
                model=model,
                tokenizer=tokenizer,
                capture=capture,
                text=row["text"],
                max_length=max_length,
                device=device,
            )
            if response_matrix is None:
                continue

            if response_rows is not None:
                response_rows.append(response_matrix.astype(np.float32, copy=False))
            response_log = np.log1p(response_matrix.astype(np.float64))
            layer_spearman = np.zeros(anchor_mean.shape[0], dtype=np.float64)
            layer_pearson_log = np.zeros(anchor_mean.shape[0], dtype=np.float64)
            layer_cosine_log = np.zeros(anchor_mean.shape[0], dtype=np.float64)
            layer_topk_overlap = np.zeros(anchor_mean.shape[0], dtype=np.float64)

            for layer_index in range(anchor_mean.shape[0]):
                anchor_vector = anchor_mean[layer_index].astype(np.float64)
                sample_vector = response_matrix[layer_index].astype(np.float64)
                layer_spearman[layer_index] = spearman_corr(anchor_vector, sample_vector)
                layer_pearson_log[layer_index] = pearson_corr(anchor_log[layer_index], response_log[layer_index])
                layer_cosine_log[layer_index] = cosine_similarity(anchor_log[layer_index], response_log[layer_index])
                layer_topk_overlap[layer_index] = topk_overlap(anchor_ranking[layer_index], sample_vector, overlap_top_k)

            record = {
                "sample_index": len(sample_records),
                "raw_index": int(row.get("raw_index", sample_index)),
                "num_tokens": int(meta["num_tokens"]),
                "loss": float(meta["loss"]),
                "total_strength": float(response_matrix.sum()),
                "network_spearman_weighted": float(np.dot(layer_weights, layer_spearman)),
                "network_spearman_mean": float(layer_spearman.mean()),
                "network_pearson_log_weighted": float(np.dot(layer_weights, layer_pearson_log)),
                "network_cosine_log_weighted": float(np.dot(layer_weights, layer_cosine_log)),
                "layer_spearman": layer_spearman.tolist(),
                "layer_pearson_log": layer_pearson_log.tolist(),
                "layer_cosine_log": layer_cosine_log.tolist(),
                "layer_topk_overlap": layer_topk_overlap.tolist(),
                "text_preview": preview_text(row["text"]),
                "text": row["text"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            sample_records.append(record)

            current = len(sample_records)
            if log_every > 0 and current % log_every == 0:
                elapsed = time.time() - start_time
                print(f"[target:{target_name}] processed {current}/{len(rows)} samples in {elapsed / max(current, 1):.2f}s/sample")
            maybe_clear_cuda_cache(device, current, cache_clear_every)

    if not sample_records:
        raise RuntimeError("No usable target samples were processed.")

    ranking_metric = "network_spearman_weighted"
    ranked_records = sorted(sample_records, key=lambda item: float(item[ranking_metric]), reverse=True)
    for rank_index, record in enumerate(ranked_records, start=1):
        record["rank"] = rank_index

    layer_spearman_matrix = np.asarray([record["layer_spearman"] for record in sample_records], dtype=np.float64)
    layer_pearson_matrix = np.asarray([record["layer_pearson_log"] for record in sample_records], dtype=np.float64)
    layer_overlap_matrix = np.asarray([record["layer_topk_overlap"] for record in sample_records], dtype=np.float64)
    weighted_scores = np.asarray([record[ranking_metric] for record in sample_records], dtype=np.float64)
    mean_scores = np.asarray([record["network_spearman_mean"] for record in sample_records], dtype=np.float64)
    pearson_scores = np.asarray([record["network_pearson_log_weighted"] for record in sample_records], dtype=np.float64)
    cosine_scores = np.asarray([record["network_cosine_log_weighted"] for record in sample_records], dtype=np.float64)

    summary = {
        "num_samples": len(sample_records),
        "ranking_metric": ranking_metric,
        "layer_weights": layer_weights.tolist(),
        "network_spearman_weighted_stats": summarize_scalar(weighted_scores),
        "network_spearman_mean_stats": summarize_scalar(mean_scores),
        "network_pearson_log_weighted_stats": summarize_scalar(pearson_scores),
        "network_cosine_log_weighted_stats": summarize_scalar(cosine_scores),
        "layer_spearman_mean": layer_spearman_matrix.mean(axis=0).tolist(),
        "layer_spearman_std": layer_spearman_matrix.std(axis=0).tolist(),
        "layer_pearson_log_mean": layer_pearson_matrix.mean(axis=0).tolist(),
        "layer_topk_overlap_mean": layer_overlap_matrix.mean(axis=0).tolist(),
        "top_samples": [
            {
                "rank": record["rank"],
                "sample_index": record["sample_index"],
                "network_spearman_weighted": record["network_spearman_weighted"],
                "network_spearman_mean": record["network_spearman_mean"],
                "text_preview": record["text_preview"],
            }
            for record in ranked_records[:5]
        ],
        "bottom_samples": [
            {
                "rank": record["rank"],
                "sample_index": record["sample_index"],
                "network_spearman_weighted": record["network_spearman_weighted"],
                "network_spearman_mean": record["network_spearman_mean"],
                "text_preview": record["text_preview"],
            }
            for record in ranked_records[-5:]
        ],
        "target_response_matrix_saved": bool(response_rows is not None),
    }
    response_tensor = np.stack(response_rows, axis=0) if response_rows is not None else None
    return ranked_records, response_tensor, summary


def main() -> None:
    args = parse_args()
    out_dir = to_absolute_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_dataset = to_absolute_path(args.reference_dataset)
    target_dataset = to_absolute_path(args.target_dataset)
    reference_limit = normalize_limit(args.max_reference_samples)
    target_limit = normalize_limit(args.max_target_samples)

    config = {
        "model": str(Path(args.model).expanduser()),
        "reference_dataset": str(reference_dataset),
        "target_dataset": str(target_dataset),
        "reference_name": args.reference_name,
        "target_name": args.target_name,
        "out_dir": str(out_dir),
        "max_reference_samples": reference_limit,
        "max_target_samples": target_limit,
        "max_length": int(args.max_length),
        "device": args.device,
        "dtype": args.dtype,
        "channel_metric": args.channel_metric,
        "report_top_k": int(args.report_top_k),
        "overlap_top_k": int(args.overlap_top_k),
        "save_target_response_matrix": bool(args.save_target_response_matrix),
        "transformers_src": args.transformers_src,
        "trust_remote_code": bool(args.trust_remote_code),
    }
    write_json(out_dir / "analysis_config.json", config)

    reference_rows = load_rows(reference_dataset, reference_limit)
    target_rows = load_rows(target_dataset, target_limit)
    print(f"Loaded {len(reference_rows)} reference rows from {reference_dataset}")
    print(f"Loaded {len(target_rows)} target rows from {target_dataset}")

    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    _, decoder_layers = locate_decoder_layers_with_prefix(model)
    capture = ChannelResponseCapture(decoder_layers, metric=args.channel_metric)
    model_device = next(model.parameters()).device

    try:
        anchor_mean, anchor_std, anchor_ranking, anchor_summary, reference_sample_rows = build_reference_anchor(
            model=model,
            tokenizer=tokenizer,
            capture=capture,
            rows=reference_rows,
            max_length=args.max_length,
            device=model_device,
            report_top_k=args.report_top_k,
            log_every=args.log_every,
            cache_clear_every=args.cache_clear_every,
            reference_name=args.reference_name,
        )

        anchor_payload_path = out_dir / f"{args.reference_name}_anchor_payload.npz"
        np.savez_compressed(
            anchor_payload_path,
            anchor_mean=anchor_mean,
            anchor_std=anchor_std,
            anchor_ranking=anchor_ranking,
        )

        anchor_summary_payload = {
            "reference_name": args.reference_name,
            "reference_dataset": str(reference_dataset),
            "channel_metric": args.channel_metric,
            **anchor_summary,
        }
        write_json(out_dir / f"{args.reference_name}_anchor_summary.json", anchor_summary_payload)
        write_json(
            out_dir / f"{args.reference_name}_anchor_rankings.json",
            {
                "reference_name": args.reference_name,
                "reference_dataset": str(reference_dataset),
                "num_layers": int(anchor_ranking.shape[0]),
                "hidden_size": int(anchor_ranking.shape[1]),
                "layer_channel_rankings": [
                    {
                        "layer_index": layer_index,
                        "channel_indices_desc": anchor_ranking[layer_index].tolist(),
                    }
                    for layer_index in range(anchor_ranking.shape[0])
                ],
            },
        )
        write_json(out_dir / f"{args.reference_name}_reference_samples.json", reference_sample_rows)
        print(f"Saved reference anchor payload to {anchor_payload_path}")

        sample_scores_path = out_dir / f"{args.target_name}_sample_scores.jsonl"
        ranked_records, response_tensor, scoring_summary = score_target_dataset(
            model=model,
            tokenizer=tokenizer,
            capture=capture,
            rows=target_rows,
            anchor_mean=anchor_mean,
            anchor_ranking=anchor_ranking,
            max_length=args.max_length,
            device=model_device,
            overlap_top_k=args.overlap_top_k,
            log_every=args.log_every,
            cache_clear_every=args.cache_clear_every,
            target_name=args.target_name,
            jsonl_path=sample_scores_path,
            save_target_response_matrix=args.save_target_response_matrix,
        )

        layer_spearman_matrix = np.asarray([record["layer_spearman"] for record in ranked_records], dtype=np.float32)
        layer_pearson_matrix = np.asarray([record["layer_pearson_log"] for record in ranked_records], dtype=np.float32)
        layer_overlap_matrix = np.asarray([record["layer_topk_overlap"] for record in ranked_records], dtype=np.float32)
        weighted_scores = np.asarray(
            [record["network_spearman_weighted"] for record in ranked_records], dtype=np.float32
        )
        response_payload: dict[str, np.ndarray] = {
            "layer_spearman_matrix": layer_spearman_matrix,
            "layer_pearson_log_matrix": layer_pearson_matrix,
            "layer_topk_overlap_matrix": layer_overlap_matrix,
            "network_spearman_weighted": weighted_scores,
        }
        if response_tensor is not None:
            response_payload["sample_response_matrix"] = response_tensor.astype(np.float32, copy=False)
        np.savez_compressed(out_dir / f"{args.target_name}_response_payload.npz", **response_payload)

        write_json(out_dir / f"{args.target_name}_ranked_samples.json", ranked_records)
        write_json(
            out_dir / f"{args.target_name}_scoring_summary.json",
            {
                "target_name": args.target_name,
                "target_dataset": str(target_dataset),
                "reference_name": args.reference_name,
                "reference_dataset": str(reference_dataset),
                "channel_metric": args.channel_metric,
                **scoring_summary,
            },
        )
        print(f"Saved target scoring payloads under {out_dir}")
    finally:
        capture.close()


if __name__ == "__main__":
    main()