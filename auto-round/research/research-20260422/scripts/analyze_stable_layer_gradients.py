#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import build_device_map, enable_transformers_source, load_tokenizer_and_model, locate_decoder_layers, prepare_tokenizer


ATTN_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_SUFFIXES = ("gate_proj", "up_proj", "down_proj")
DEFAULT_WEIGHT_HEATMAP_PARAM_SUFFIX = "o_proj.weight"


def disable_broken_awq_dispatch() -> None:
    import peft.import_utils as peft_import_utils

    @lru_cache(maxsize=None)
    def awq_unavailable() -> bool:
        return False

    peft_import_utils.is_auto_awq_available = awq_unavailable
    try:
        import peft.tuners.lora.awq as peft_lora_awq

        peft_lora_awq.is_auto_awq_available = awq_unavailable
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze layer gradients after stable finetuning.")
    parser.add_argument("--base-model", required=True, help="Base model path.")
    parser.add_argument("--experiment-root", default="research/research-20260422", help="Experiment root.")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Optional dataset name from the manifest. Can be passed multiple times.",
    )
    parser.add_argument("--device", default="cuda:5", help="Analysis device.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing per-dataset summary/npz artifacts when available instead of recomputing gradients.",
    )
    parser.add_argument(
        "--weight-heatmap-layer",
        type=int,
        default=None,
        help="Optional decoder layer index for same-shape weight-gradient heatmap comparison. Defaults to the hottest trainable layer in the reference dataset.",
    )
    parser.add_argument(
        "--weight-heatmap-param-suffix",
        default=DEFAULT_WEIGHT_HEATMAP_PARAM_SUFFIX,
        help="Parameter suffix inside the selected layer to visualize, e.g. o_proj.weight or q_proj.weight.",
    )
    return parser.parse_args()


def read_jsonl_texts(path: Path, max_samples: int) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
            if len(texts) >= max_samples:
                break
    if not texts:
        raise RuntimeError(f"No valid text rows in {path}")
    return texts


def normalized_entropy(values: np.ndarray) -> float:
    positive = np.clip(values.astype(np.float64), 0.0, None)
    total = float(positive.sum())
    if total <= 1e-12:
        return 0.0
    probs = np.clip(positive / total, 1e-12, None)
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(entropy / math.log(len(values)))


def layer_centroid(values: np.ndarray) -> float:
    positive = np.clip(values.astype(np.float64), 0.0, None)
    total = float(positive.sum())
    if total <= 1e-12:
        return 0.0
    layer_indices = np.arange(len(values), dtype=np.float64)
    return float(np.sum(layer_indices * positive) / total)


def split_thirds(values: np.ndarray) -> dict[str, float]:
    length = len(values)
    third = length // 3
    front = values[:third].sum()
    middle = values[third : 2 * third].sum()
    tail = values[2 * third :].sum()
    total = max(float(values.sum()), 1e-12)
    return {
        "front_share": float(front / total),
        "middle_share": float(middle / total),
        "tail_share": float(tail / total),
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    numerator = float(np.dot(a, b))
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-12:
        return 0.0
    return numerator / denominator


def resolve_base_model_path(model_path: str) -> str:
    candidate = Path(model_path).expanduser().resolve(strict=False)
    if candidate.exists():
        return str(candidate)

    model_name = candidate.name
    for root in [Path("/data01/home/chenzx/model"), Path("/data01/datasets")]:
        fallback = root / model_name
        if fallback.exists():
            return str(fallback.resolve())

    return str(candidate)


def top_layers(values: np.ndarray, top_k: int = 5) -> list[int]:
    indices = np.argsort(values)[::-1][:top_k]
    return [int(index) for index in indices]


def format_top_layers(values: np.ndarray, top_k: int = 5) -> str:
    indices = np.argsort(values)[::-1][:top_k]
    return ", ".join(f"L{int(index)} ({float(values[index]):.4f})" for index in indices)


def format_layer_deltas(values: np.ndarray, reference: np.ndarray, top_k: int = 3, direction: str = "up") -> str:
    deltas = values - reference
    ordered = np.argsort(deltas)[::-1] if direction == "up" else np.argsort(deltas)
    selected = ordered[:top_k]
    return ", ".join(f"L{int(index)} ({float(deltas[index]):+.4f})" for index in selected)


def l1_distance(values: np.ndarray, reference: np.ndarray) -> float:
    return float(np.abs(values - reference).sum())


def weight_heatmap_slug(param_suffix: str) -> str:
    return param_suffix.replace(".", "_").replace("/", "_")


def weight_heatmap_artifact_path(results_root: Path, dataset_name: str, layer_index: int, param_suffix: str) -> Path:
    return results_root / f"{dataset_name}_weight_grad_L{layer_index}_{weight_heatmap_slug(param_suffix)}.npz"


def attach_input_hooks(blocks: list[torch.nn.Module]) -> tuple[dict[int, torch.Tensor | None], list[Any]]:
    hook_state: dict[int, torch.Tensor | None] = {index: None for index in range(len(blocks))}
    hooks: list[Any] = []

    def make_hook(block_index: int):
        def capture_block_input(_module, input_args, input_kwargs, _output):
            hidden_states = input_kwargs.get("hidden_states")
            if hidden_states is None and input_args:
                hidden_states = input_args[0]
            if isinstance(hidden_states, torch.Tensor):
                hidden_states.retain_grad()
                hook_state[block_index] = hidden_states

        return capture_block_input

    for block_index, block in enumerate(blocks):
        hooks.append(block.register_forward_hook(make_hook(block_index), with_kwargs=True))

    return hook_state, hooks


def collect_trainable_grad_stats(layer: torch.nn.Module) -> tuple[float, float, float]:
    total_sq = 0.0
    attn_sq = 0.0
    mlp_sq = 0.0
    for name, parameter in layer.named_parameters():
        if parameter.grad is None or not parameter.requires_grad:
            continue
        norm = float(parameter.grad.detach().float().norm().item())
        total_sq += norm ** 2
        if any(suffix in name for suffix in ATTN_SUFFIXES):
            attn_sq += norm ** 2
        elif any(suffix in name for suffix in MLP_SUFFIXES):
            mlp_sq += norm ** 2
    return math.sqrt(total_sq), math.sqrt(attn_sq), math.sqrt(mlp_sq)


def infer_resolved_mode(training_summary: dict[str, Any], run_dir: Path) -> str:
    resolved_mode = training_summary.get("resolved_tuning_mode")
    if resolved_mode in {"full", "lora"}:
        return resolved_mode
    if (run_dir / "adapter").exists():
        return "lora"
    if (run_dir / "model").exists():
        return "full"
    raise FileNotFoundError(f"Unable to infer the tuning mode from {run_dir}")


def load_run_model(
    base_model_path: str,
    run_dir: Path,
    training_summary: dict[str, Any],
    device: str,
    dtype_name: str,
    trust_remote_code: bool,
    transformers_src: str | None,
) -> tuple[Any, Any, str]:
    disable_broken_awq_dispatch()
    dtype = getattr(torch, dtype_name)
    resolved_mode = infer_resolved_mode(training_summary, run_dir)
    tokenizer_dir = run_dir / "tokenizer"

    if resolved_mode == "lora":
        tokenizer, model = load_tokenizer_and_model(
            model_path=resolve_base_model_path(base_model_path),
            dtype=dtype,
            device=device,
            trust_remote_code=trust_remote_code,
            transformers_src=transformers_src,
        )
        adapter_dir = Path(training_summary.get("adapter_dir") or (run_dir / "adapter"))
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    else:
        enable_transformers_source(transformers_src)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(training_summary.get("model_dir") or (run_dir / "model"))
        tokenizer_source = str(tokenizer_dir) if tokenizer_dir.exists() else resolve_base_model_path(base_model_path)
        tokenizer = prepare_tokenizer(
            AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=trust_remote_code)
        )
        model = AutoModelForCausalLM.from_pretrained(
            resolve_base_model_path(str(model_dir)),
            trust_remote_code=trust_remote_code,
            torch_dtype=dtype,
            device_map=build_device_map(device),
        )

    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    return tokenizer, model, resolved_mode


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

    raise RuntimeError("Unable to locate decoder layers from the loaded run model.")


def compute_dataset_gradients(
    base_model_path: str,
    run_dir: Path,
    training_summary: dict[str, Any],
    dataset_path: Path,
    device: str,
    dtype_name: str,
    max_samples: int,
    max_length: int,
    trust_remote_code: bool,
    transformers_src: str | None,
) -> dict[str, Any]:
    tokenizer, model, resolved_mode = load_run_model(
        base_model_path=base_model_path,
        run_dir=run_dir,
        training_summary=training_summary,
        device=device,
        dtype_name=dtype_name,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )

    blocks = resolve_decoder_blocks(model)
    hook_state, hooks = attach_input_hooks(blocks)
    texts = read_jsonl_texts(dataset_path, max_samples)

    input_grad_rows: list[np.ndarray] = []
    trainable_grad_rows: list[np.ndarray] = []
    attn_trainable_grad_rows: list[np.ndarray] = []
    mlp_trainable_grad_rows: list[np.ndarray] = []
    losses: list[float] = []

    try:
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            if input_ids.shape[-1] < 2:
                continue

            model.zero_grad(set_to_none=True)
            for block_index in range(len(blocks)):
                hook_state[block_index] = None

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
            loss = outputs.loss
            loss.backward()

            input_grad_strengths = []
            trainable_grad_strengths = []
            attn_grad_strengths = []
            mlp_grad_strengths = []

            for block_index, block in enumerate(blocks):
                hidden_states = hook_state[block_index]
                if hidden_states is None or hidden_states.grad is None:
                    raise RuntimeError(f"Missing input gradient for layer {block_index}")
                hidden_grad = hidden_states.grad.detach().float()
                input_grad_strengths.append(float(hidden_grad.pow(2).sum().item()))
                trainable_total, trainable_attn, trainable_mlp = collect_trainable_grad_stats(block)
                trainable_grad_strengths.append(trainable_total)
                attn_grad_strengths.append(trainable_attn)
                mlp_grad_strengths.append(trainable_mlp)

            input_grad_rows.append(np.asarray(input_grad_strengths, dtype=np.float64))
            trainable_grad_rows.append(np.asarray(trainable_grad_strengths, dtype=np.float64))
            attn_trainable_grad_rows.append(np.asarray(attn_grad_strengths, dtype=np.float64))
            mlp_trainable_grad_rows.append(np.asarray(mlp_grad_strengths, dtype=np.float64))
            losses.append(float(loss.detach().float().item()))
    finally:
        for hook in hooks:
            hook.remove()

    input_grad_matrix = np.stack(input_grad_rows, axis=0)
    trainable_grad_matrix = np.stack(trainable_grad_rows, axis=0)
    attn_trainable_grad_matrix = np.stack(attn_trainable_grad_rows, axis=0)
    mlp_trainable_grad_matrix = np.stack(mlp_trainable_grad_rows, axis=0)

    mean_input_grad = input_grad_matrix.mean(axis=0)
    mean_trainable_grad = trainable_grad_matrix.mean(axis=0)
    mean_attn_trainable_grad = attn_trainable_grad_matrix.mean(axis=0)
    mean_mlp_trainable_grad = mlp_trainable_grad_matrix.mean(axis=0)

    input_share = mean_input_grad / max(float(mean_input_grad.sum()), 1e-12)
    trainable_share = mean_trainable_grad / max(float(mean_trainable_grad.sum()), 1e-12)

    return {
        "resolved_tuning_mode": resolved_mode,
        "num_samples": int(input_grad_matrix.shape[0]),
        "num_layers": int(input_grad_matrix.shape[1]),
        "mean_loss": float(np.mean(losses)),
        "input_grad_matrix": input_grad_matrix,
        "trainable_grad_matrix": trainable_grad_matrix,
        "attn_trainable_grad_matrix": attn_trainable_grad_matrix,
        "mlp_trainable_grad_matrix": mlp_trainable_grad_matrix,
        "mean_input_grad": mean_input_grad,
        "mean_trainable_grad": mean_trainable_grad,
        "mean_attn_trainable_grad": mean_attn_trainable_grad,
        "mean_mlp_trainable_grad": mean_mlp_trainable_grad,
        "input_share": input_share,
        "trainable_share": trainable_share,
        "input_entropy": normalized_entropy(input_share),
        "trainable_entropy": normalized_entropy(trainable_share),
        "input_centroid": layer_centroid(mean_input_grad),
        "trainable_centroid": layer_centroid(mean_trainable_grad),
        "input_thirds": split_thirds(input_share),
        "trainable_thirds": split_thirds(trainable_share),
        "input_top_layers": top_layers(mean_input_grad),
        "trainable_top_layers": top_layers(mean_trainable_grad),
    }


def compute_mean_weight_grad_matrix(
    base_model_path: str,
    run_dir: Path,
    training_summary: dict[str, Any],
    dataset_path: Path,
    device: str,
    dtype_name: str,
    max_samples: int,
    max_length: int,
    trust_remote_code: bool,
    transformers_src: str | None,
    layer_index: int,
    param_suffix: str,
) -> tuple[np.ndarray, str]:
    tokenizer, model, _resolved_mode = load_run_model(
        base_model_path=base_model_path,
        run_dir=run_dir,
        training_summary=training_summary,
        device=device,
        dtype_name=dtype_name,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )

    blocks = resolve_decoder_blocks(model)
    if layer_index < 0 or layer_index >= len(blocks):
        raise IndexError(f"Layer index {layer_index} is out of range for {len(blocks)} decoder blocks")

    target_layer = blocks[layer_index]
    texts = read_jsonl_texts(dataset_path, max_samples)
    accumulator: torch.Tensor | None = None
    matched_name: str | None = None
    valid_samples = 0

    try:
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            if input_ids.shape[-1] < 2:
                continue

            model.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
            loss = outputs.loss
            loss.backward()

            current_grad: torch.Tensor | None = None
            current_name: str | None = None
            for name, parameter in target_layer.named_parameters():
                if not name.endswith(param_suffix):
                    continue
                if parameter.grad is None:
                    raise RuntimeError(f"Missing gradient for layer {layer_index} parameter {name}")
                current_grad = parameter.grad.detach().float().abs().cpu()
                current_name = name
                break

            if current_grad is None or current_name is None:
                available_names = ", ".join(name for name, _parameter in target_layer.named_parameters())
                raise KeyError(
                    f"Unable to locate parameter suffix '{param_suffix}' in layer {layer_index}. Available names: {available_names}"
                )

            if accumulator is None:
                accumulator = current_grad.clone()
                matched_name = current_name
            else:
                if matched_name != current_name:
                    raise RuntimeError(f"Parameter match changed across samples: {matched_name} vs {current_name}")
                accumulator.add_(current_grad)
            valid_samples += 1
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if accumulator is None or matched_name is None or valid_samples == 0:
        raise RuntimeError(f"No valid samples collected for layer {layer_index} parameter suffix {param_suffix}")

    return (accumulator / float(valid_samples)).numpy(), matched_name


def save_weight_heatmap_artifact(
    artifact_path: Path,
    mean_abs_grad: np.ndarray,
    matched_name: str,
    param_suffix: str,
    layer_index: int,
) -> None:
    np.savez_compressed(
        artifact_path,
        mean_abs_grad=np.asarray(mean_abs_grad, dtype=np.float32),
        matched_name=np.asarray(matched_name),
        param_suffix=np.asarray(param_suffix),
        layer_index=np.asarray(layer_index, dtype=np.int64),
    )


def load_weight_heatmap_artifact(artifact_path: Path) -> dict[str, Any]:
    cached = np.load(artifact_path)
    try:
        return {
            "mean_abs_grad": np.array(cached["mean_abs_grad"]),
            "matched_name": str(cached["matched_name"].item()),
            "param_suffix": str(cached["param_suffix"].item()),
            "layer_index": int(cached["layer_index"].item()),
        }
    finally:
        cached.close()


def save_dataset_artifacts(dataset_name: str, dataset_result: dict[str, Any], out_dir: Path) -> None:
    serializable = {
        key: value
        for key, value in dataset_result.items()
        if not isinstance(value, np.ndarray)
    }
    (out_dir / f"{dataset_name}_summary.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(
        out_dir / f"{dataset_name}_layer_gradients.npz",
        input_grad_matrix=dataset_result["input_grad_matrix"],
        trainable_grad_matrix=dataset_result["trainable_grad_matrix"],
        attn_trainable_grad_matrix=dataset_result["attn_trainable_grad_matrix"],
        mlp_trainable_grad_matrix=dataset_result["mlp_trainable_grad_matrix"],
        mean_input_grad=dataset_result["mean_input_grad"],
        mean_trainable_grad=dataset_result["mean_trainable_grad"],
        mean_attn_trainable_grad=dataset_result["mean_attn_trainable_grad"],
        mean_mlp_trainable_grad=dataset_result["mean_mlp_trainable_grad"],
        input_share=dataset_result["input_share"],
        trainable_share=dataset_result["trainable_share"],
    )


def load_cached_dataset_artifacts(dataset_name: str, out_dir: Path) -> dict[str, Any]:
    summary_path = out_dir / f"{dataset_name}_summary.json"
    npz_path = out_dir / f"{dataset_name}_layer_gradients.npz"
    if not summary_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"Missing cached analysis artifacts for {dataset_name}")

    dataset_result = json.loads(summary_path.read_text(encoding="utf-8"))
    cached_arrays = np.load(npz_path)
    try:
        for key in cached_arrays.files:
            dataset_result[key] = np.array(cached_arrays[key])
    finally:
        cached_arrays.close()
    return dataset_result


def plot_lines(series_map: dict[str, np.ndarray], y_label: str, title: str, out_path: Path, log_scale: bool = False) -> None:
    use_log_scale = log_scale and any(np.any(values > 0) for values in series_map.values())
    plt.figure(figsize=(12, 6))
    for dataset_name, values in series_map.items():
        plot_values = np.where(values > 0, values, np.nan) if use_log_scale else values
        plt.plot(np.arange(len(values)), plot_values, marker="o", linewidth=2, label=dataset_name)
    plt.xlabel("Layer Index")
    plt.ylabel(y_label)
    plt.title(title)
    if use_log_scale:
        plt.yscale("log")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_heatmap(
    series_map: dict[str, np.ndarray],
    value_label: str,
    title: str,
    out_path: Path,
    log_scale: bool = False,
    cmap: str = "viridis",
) -> None:
    dataset_names = list(series_map.keys())
    matrix = np.stack([np.asarray(series_map[name], dtype=np.float64) for name in dataset_names], axis=0)
    display_matrix = np.log10(np.clip(matrix, 1e-12, None)) if log_scale else matrix

    plt.figure(figsize=(14, max(3.4, 1.6 + 0.8 * len(dataset_names))))
    image = plt.imshow(display_matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    layer_indices = np.arange(matrix.shape[1])
    peak_layers = np.argmax(matrix, axis=1)

    plt.xticks(layer_indices, [f"L{index}" for index in layer_indices], rotation=90, fontsize=8)
    plt.yticks(np.arange(len(dataset_names)), dataset_names)
    plt.scatter(peak_layers, np.arange(len(dataset_names)), marker="s", s=24, c="white", edgecolors="black", linewidths=0.5)
    plt.xlabel("Layer Index")
    plt.ylabel("Dataset")
    plt.title(title)
    colorbar = plt.colorbar(image, pad=0.01)
    colorbar.set_label(f"log10({value_label})" if log_scale else value_label)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_weight_matrix_heatmap_compare(
    matrix_map: dict[str, np.ndarray],
    layer_index: int,
    matched_name: str,
    out_path: Path,
) -> None:
    dataset_names = list(matrix_map.keys())
    rows = math.ceil(len(dataset_names) / 2)
    cols = 2
    figure, axes = plt.subplots(rows, cols, figsize=(12, max(5.0, 4.8 * rows)))
    axes_array = np.atleast_1d(axes).reshape(rows, cols)

    log_matrices = {
        name: np.log10(np.clip(np.asarray(matrix_map[name], dtype=np.float64), 1e-12, None))
        for name in dataset_names
    }
    stacked = np.concatenate([values.reshape(-1) for values in log_matrices.values()])
    vmin = float(np.percentile(stacked, 5))
    vmax = float(np.percentile(stacked, 99.5))
    image = None

    for axis, dataset_name in zip(axes_array.flatten(), dataset_names):
        matrix = log_matrices[dataset_name]
        image = axis.imshow(matrix, cmap="inferno", aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
        axis.set_title(f"{dataset_name}\nshape={matrix_map[dataset_name].shape}")
        axis.set_xticks([])
        axis.set_yticks([])

    for axis in axes_array.flatten()[len(dataset_names):]:
        axis.axis("off")

    figure.subplots_adjust(left=0.04, right=0.88, top=0.90, bottom=0.04, wspace=0.06, hspace=0.16)
    if image is not None:
        colorbar_axis = figure.add_axes([0.905, 0.16, 0.018, 0.68])
        colorbar = figure.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("log10(mean abs grad)")
    figure.suptitle(f"Stable Finetuning: L{layer_index} {matched_name} Mean-Abs Gradient Heatmap Compare", y=0.98)
    figure.savefig(out_path, dpi=180)
    plt.close(figure)


def render_figures(figures_root: Path, dataset_results: dict[str, dict[str, Any]]) -> None:
    plot_lines(
        {name: result["input_share"] for name, result in dataset_results.items()},
        y_label="Mean Input-Gradient Share",
        title="Stable Finetuning: Layer Input-Gradient Share",
        out_path=figures_root / "layer_input_grad_share_compare.png",
    )
    plot_lines(
        {name: result["trainable_share"] for name, result in dataset_results.items()},
        y_label="Mean Trainable-Gradient Share",
        title="Stable Finetuning: Layer Trainable-Gradient Share",
        out_path=figures_root / "layer_trainable_grad_share_compare.png",
    )
    plot_lines(
        {name: result["mean_trainable_grad"] for name, result in dataset_results.items()},
        y_label="Mean Trainable-Gradient Norm",
        title="Stable Finetuning: Layer Trainable-Gradient Magnitude",
        out_path=figures_root / "layer_trainable_grad_magnitude_compare.png",
        log_scale=True,
    )

    plot_heatmap(
        {name: result["input_share"] for name, result in dataset_results.items()},
        value_label="Input-Gradient Share",
        title="Stable Finetuning: Layer Input-Gradient Share Heatmap",
        out_path=figures_root / "layer_input_grad_share_heatmap.png",
        cmap="Blues",
    )
    plot_heatmap(
        {name: result["mean_input_grad"] for name, result in dataset_results.items()},
        value_label="Mean Input-Gradient Norm",
        title="Stable Finetuning: Layer Input-Gradient Magnitude Heatmap",
        out_path=figures_root / "layer_input_grad_magnitude_heatmap.png",
        log_scale=True,
        cmap="cividis",
    )
    plot_heatmap(
        {name: result["trainable_share"] for name, result in dataset_results.items()},
        value_label="Trainable-Gradient Share",
        title="Stable Finetuning: Layer Trainable-Gradient Share Heatmap",
        out_path=figures_root / "layer_trainable_grad_share_heatmap.png",
        cmap="viridis",
    )
    plot_heatmap(
        {name: result["mean_trainable_grad"] for name, result in dataset_results.items()},
        value_label="Mean Trainable-Gradient Norm",
        title="Stable Finetuning: Layer Trainable-Gradient Magnitude Heatmap",
        out_path=figures_root / "layer_trainable_grad_magnitude_heatmap.png",
        log_scale=True,
        cmap="magma",
    )


def prepare_weight_heatmap_analysis(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    selected_datasets: list[str],
    results_root: Path,
    figures_root: Path,
    run_summaries: dict[str, Any],
    dataset_results: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if not selected_datasets:
        return None

    reference_dataset = "wikitext2" if "wikitext2" in dataset_results else selected_datasets[0]
    layer_index = args.weight_heatmap_layer
    if layer_index is None:
        layer_index = int(np.argmax(dataset_results[reference_dataset]["mean_trainable_grad"]))

    param_suffix = args.weight_heatmap_param_suffix
    mean_abs_grad_map: dict[str, np.ndarray] = {}
    matched_name: str | None = None

    for dataset_name in selected_datasets:
        artifact_path = weight_heatmap_artifact_path(results_root, dataset_name, layer_index, param_suffix)
        if args.reuse_existing and artifact_path.exists():
            cached = load_weight_heatmap_artifact(artifact_path)
            if cached["layer_index"] == layer_index and cached["param_suffix"] == param_suffix:
                mean_abs_grad_map[dataset_name] = cached["mean_abs_grad"]
                if matched_name is None:
                    matched_name = cached["matched_name"]
                continue

        dataset_info = manifest["datasets"][dataset_name]
        run_dir = results_root / dataset_name
        mean_abs_grad, current_name = compute_mean_weight_grad_matrix(
            base_model_path=run_summaries[dataset_name].get("base_model", args.base_model),
            run_dir=run_dir,
            training_summary=run_summaries[dataset_name],
            dataset_path=Path(dataset_info["local_path"]),
            device=args.device,
            dtype_name=args.dtype,
            max_samples=args.max_samples,
            max_length=args.max_length,
            trust_remote_code=args.trust_remote_code,
            transformers_src=args.transformers_src,
            layer_index=layer_index,
            param_suffix=param_suffix,
        )
        save_weight_heatmap_artifact(artifact_path, mean_abs_grad, current_name, param_suffix, layer_index)
        mean_abs_grad_map[dataset_name] = mean_abs_grad
        if matched_name is None:
            matched_name = current_name

    if matched_name is None:
        matched_name = param_suffix

    figure_name = f"layer_{layer_index}_{weight_heatmap_slug(param_suffix)}_mean_abs_grad_heatmap_compare.png"
    figure_path = figures_root / figure_name
    plot_weight_matrix_heatmap_compare(mean_abs_grad_map, layer_index, matched_name, figure_path)

    reference_matrix = mean_abs_grad_map[reference_dataset]
    reference_share = reference_matrix / max(float(reference_matrix.sum()), 1e-12)
    pattern_summary: dict[str, dict[str, float]] = {}
    for dataset_name, matrix in mean_abs_grad_map.items():
        matrix_share = matrix / max(float(matrix.sum()), 1e-12)
        log_matrix = np.log10(np.clip(matrix, 1e-12, None))
        reference_log_matrix = np.log10(np.clip(reference_matrix, 1e-12, None))
        pattern_summary[dataset_name] = {
            "cosine_to_reference": cosine_similarity(matrix_share.reshape(-1), reference_share.reshape(-1)),
            "l1_to_reference": float(np.abs(matrix_share - reference_share).sum()),
            "mean_abs_grad": float(matrix.mean()),
            "max_abs_grad": float(matrix.max()),
            "raw_l1_mean": float(np.mean(np.abs(matrix - reference_matrix))),
            "log_l1_mean": float(np.mean(np.abs(log_matrix - reference_log_matrix))),
            "mean_gap": float(abs(matrix.mean() - reference_matrix.mean())),
        }

    comparable_datasets = [name for name in selected_datasets if name != reference_dataset]
    best_match = max(comparable_datasets, key=lambda name: pattern_summary[name]["cosine_to_reference"]) if comparable_datasets else reference_dataset
    strongest_dataset = max(selected_datasets, key=lambda name: pattern_summary[name]["mean_abs_grad"])
    best_raw_match = min(comparable_datasets, key=lambda name: pattern_summary[name]["raw_l1_mean"]) if comparable_datasets else reference_dataset
    best_log_match = min(comparable_datasets, key=lambda name: pattern_summary[name]["log_l1_mean"]) if comparable_datasets else reference_dataset
    closest_mean_match = min(comparable_datasets, key=lambda name: pattern_summary[name]["mean_gap"]) if comparable_datasets else reference_dataset

    return {
        "reference_dataset": reference_dataset,
        "layer_index": layer_index,
        "param_suffix": param_suffix,
        "matched_name": matched_name,
        "shape": list(reference_matrix.shape),
        "figure_rel_path": f"figures/{figure_name}",
        "pattern_summary": pattern_summary,
        "best_match": best_match,
        "strongest_dataset": strongest_dataset,
        "best_raw_match": best_raw_match,
        "best_log_match": best_log_match,
        "closest_mean_match": closest_mean_match,
    }


def build_pairwise_similarity(dataset_results: dict[str, dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    names = list(dataset_results.keys())
    matrix: dict[str, dict[str, float]] = {}
    for left_name in names:
        row: dict[str, float] = {}
        for right_name in names:
            row[right_name] = cosine_similarity(dataset_results[left_name][key], dataset_results[right_name][key])
        matrix[left_name] = row
    return matrix


def render_report(
    experiment_root: Path,
    run_summaries: dict[str, Any],
    dataset_results: dict[str, dict[str, Any]],
    combined: dict[str, Any],
    weight_heatmap_analysis: dict[str, Any] | None = None,
) -> None:
    report_path = experiment_root / "REPORT.md"
    dataset_order = list(dataset_results.keys())
    reference_dataset = combined["reference_dataset"]
    trainable_cosine_to_reference = combined["trainable_share_cosine_to_reference"]
    input_cosine_to_reference = combined["input_share_cosine_to_reference"]
    resolved_modes = sorted({combined["dataset_summaries"][name]["resolved_tuning_mode"] for name in dataset_order})
    resolved_mode = resolved_modes[0] if len(resolved_modes) == 1 else "mixed"
    trainable_label = "LoRA 适配器" if resolved_mode == "lora" else "可训练参数"
    tuning_desc = "LoRA PEFT" if resolved_mode == "lora" else "全参微调"
    target_modules_note = "，target_modules=q/k/v/o, gate/up/down_proj" if resolved_mode == "lora" else ""

    gsm8k_variants = [name for name in ["gsm8k_low", "gsm8k_mid", "gsm8k_high"] if name in dataset_results]
    best_trainable_match = None
    best_input_match = None
    lowest_entropy = None
    strongest_trainable_grad = None
    if gsm8k_variants and reference_dataset in dataset_results:
        best_trainable_match = max(gsm8k_variants, key=lambda name: trainable_cosine_to_reference[name])
        best_input_match = max(gsm8k_variants, key=lambda name: input_cosine_to_reference[name])
        lowest_entropy = min(gsm8k_variants, key=lambda name: dataset_results[name]["trainable_entropy"])
        strongest_trainable_grad = max(gsm8k_variants, key=lambda name: float(dataset_results[name]["mean_trainable_grad"].sum()))

    base_summary = run_summaries[reference_dataset]
    visible_devices = sorted({str(summary.get("runtime", {}).get("cuda_visible_devices") or "unknown") for summary in run_summaries.values()})
    logical_devices = sorted({str(summary.get("runtime", {}).get("device") or "unknown") for summary in run_summaries.values()})
    device_line = (
        f"- 设备：训练与分析统一使用可见 GPU {visible_devices[0]}，进程内设备 {logical_devices[0]}。"
        if len(visible_devices) == 1 and len(logical_devices) == 1
        else f"- 设备：训练可见卡 {', '.join(visible_devices)}；进程内设备 {', '.join(logical_devices)}。"
    )
    auto_fallback_happened = any(summary.get("probe", {}).get("fallback_triggered") for summary in run_summaries.values())

    lines = [
        "# Qwen3-8B 稳定微调后逐层梯度报告",
        "",
        "## 1. 实验目标",
        "- 在完全一致的训练超参下，对 wikitext2、gsm8k_low、gsm8k_mid、gsm8k_high 分别做稳定微调。",
        "- 训练过程中用同一套稳定判据自动停下，然后观察稳定后模型每一层的梯度分布。",
        f"- 主要看两种层级信号：层输入梯度响应和层{trainable_label}梯度响应。",
        "",
        "## 2. 统一设置",
        f"- 基座模型：{base_summary['base_model']}",
        f"- 训练方式：统一使用 {tuning_desc}{target_modules_note}",
        f"- 学习率：{base_summary['hyperparameters']['learning_rate']}",
        f"- micro batch size：{base_summary['hyperparameters']['micro_batch_size']}",
        f"- grad accumulation：{base_summary['hyperparameters']['grad_accum_steps']}",
        f"- 最大步数：{base_summary['max_steps']}",
        f"- 最小步数：{base_summary['hyperparameters']['min_steps']}",
        f"- 稳定窗口：{base_summary['hyperparameters']['stability_window']}，相对改进阈值：{base_summary['hyperparameters']['stability_tolerance']}",
        device_line,
    ]
    if base_summary.get("requested_base_model") and base_summary["requested_base_model"] != base_summary["base_model"]:
        lines.append(
            f"- 路径回退：请求路径是 {base_summary['requested_base_model']}，当前机器实际使用的是 {base_summary['base_model']}。"
        )
    if auto_fallback_happened and resolved_mode == "lora":
        lines.append("- 单卡环境下，全参探针触发显存不足，因此四个数据集统一回退到 LoRA，再做正式比较。")

    lines.extend(
        [
            "",
            "## 3. 微调稳定性",
            "| Dataset | Mode | Stable Stop | Steps | Final Loss | Last Window Mean | Peak Memory GiB |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset_name in dataset_order:
        summary = run_summaries[dataset_name]
        peak_memory = "n/a" if summary["peak_memory_gib"] is None else f"{summary['peak_memory_gib']:.2f}"
        lines.append(
            f"| {dataset_name} | {summary.get('resolved_tuning_mode', 'unknown')} | {'yes' if summary['stopped_for_stability'] else 'no'} | {summary['optimizer_steps']} | {summary['final_step_loss']:.4f} | {summary['last_window_mean_loss']:.4f} | {peak_memory} |"
        )

    lines.extend(
        [
            "",
            "## 4. 梯度摘要",
            f"| Dataset | Input Entropy | {trainable_label} Entropy | Input Centroid | {trainable_label} Centroid | Input Cosine To {reference_dataset} | {trainable_label} Cosine To {reference_dataset} |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset_name in dataset_order:
        result = dataset_results[dataset_name]
        lines.append(
            f"| {dataset_name} | {result['input_entropy']:.4f} | {result['trainable_entropy']:.4f} | {result['input_centroid']:.2f} | {result['trainable_centroid']:.2f} | {input_cosine_to_reference[dataset_name]:.4f} | {trainable_cosine_to_reference[dataset_name]:.4f} |"
        )

    reference_input_share = dataset_results[reference_dataset]["input_share"]
    reference_trainable_share = dataset_results[reference_dataset]["trainable_share"]

    lines.extend(
        [
            "",
            "## 5. 分层输入梯度",
            "| Dataset | Front-12 Share | Mid-12 Share | Tail-12 Share | L1 Distance To wikitext2 | Top-5 Input Layers |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for dataset_name in dataset_order:
        result = dataset_results[dataset_name]
        lines.append(
            f"| {dataset_name} | {result['input_thirds']['front_share']:.4f} | {result['input_thirds']['middle_share']:.4f} | {result['input_thirds']['tail_share']:.4f} | {l1_distance(result['input_share'], reference_input_share):.4f} | {format_top_layers(result['input_share'])} |"
        )

    lines.extend(
        [
            "",
            "### 输入梯度热力图",
            "![层输入梯度占比热力图](figures/layer_input_grad_share_heatmap.png)",
            "",
            "![层输入梯度强度热力图](figures/layer_input_grad_magnitude_heatmap.png)",
            "",
            "- 先看占比热力图：它把每个数据集的输入梯度归一化到 1，适合比较‘梯度预算最后堆在哪几层’，不受总梯度强弱影响。",
            "- 再看强度热力图：它直接看稳定后的绝对输入梯度强度，适合回答‘真正的响应有多强’，而不是只看比例。",
            "- 横轴是层，纵轴是数据集，颜色越亮表示该层越热；白色方块标的是该数据集最强的那一层。",
        ]
    )

    if best_trainable_match is not None:
        lines.extend(
            [
                "",
                "这一组表可以直接回答‘输入把梯度主要压在哪些层’。",
                f"- {reference_dataset} 的输入梯度极度集中在前层，L0 一层就占了 {dataset_results[reference_dataset]['input_share'][0]:.4f}，前 12 层合计占比 {dataset_results[reference_dataset]['input_thirds']['front_share']:.4f}。",
                f"- gsm8k_low 和 {reference_dataset} 最像，输入分布的 L1 距离只有 {l1_distance(dataset_results['gsm8k_low']['input_share'], reference_input_share):.4f}。它主要是把一部分权重从 L1、L2 挪到 L4、L5、L6：{format_layer_deltas(dataset_results['gsm8k_low']['input_share'], reference_input_share, direction='up')}；对应下降最大的是 {format_layer_deltas(dataset_results['gsm8k_low']['input_share'], reference_input_share, direction='down')}。",
                f"- gsm8k_mid 的输入响应最尖，L0 单层占比抬到 {dataset_results['gsm8k_mid']['input_share'][0]:.4f}，比 {reference_dataset} 高 {dataset_results['gsm8k_mid']['input_share'][0] - dataset_results[reference_dataset]['input_share'][0]:+.4f}。它不是把梯度摊开，而是更强地压回最前层。",
                f"- gsm8k_high 则相反。它的前 12 层占比降到 {dataset_results['gsm8k_high']['input_thirds']['front_share']:.4f}，中间 12 层升到 {dataset_results['gsm8k_high']['input_thirds']['middle_share']:.4f}，说明 high 的输入梯度更容易往中层扩散。最明显抬升的是 {format_layer_deltas(dataset_results['gsm8k_high']['input_share'], reference_input_share, direction='up')}。",
                f"- 结合两张输入热力图一起看，结论很直接：gsm8k_low 的层响应形状最接近 {reference_dataset}；gsm8k_mid 最前层化；gsm8k_high 最容易把输入响应摊到中层。",
            ]
        )

    lines.extend(
        [
            "",
            f"## 6. 分层{trainable_label}梯度",
            f"| Dataset | Front-12 Share | Mid-12 Share | Tail-12 Share | L1 Distance To {reference_dataset} | Top-5 {trainable_label} Layers |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for dataset_name in dataset_order:
        result = dataset_results[dataset_name]
        lines.append(
            f"| {dataset_name} | {result['trainable_thirds']['front_share']:.4f} | {result['trainable_thirds']['middle_share']:.4f} | {result['trainable_thirds']['tail_share']:.4f} | {l1_distance(result['trainable_share'], reference_trainable_share):.4f} | {format_top_layers(result['trainable_share'])} |"
        )

    lines.extend(
        [
            "",
            f"### {trainable_label}热力图",
            f"![层{trainable_label}占比热力图](figures/layer_trainable_grad_share_heatmap.png)",
            "",
            f"![层{trainable_label}强度热力图](figures/layer_trainable_grad_magnitude_heatmap.png)",
            "",
            f"- 占比热力图回答的是‘有限的{trainable_label}更新预算分给了哪些层’，它更适合比较结构相似性。",
            f"- 强度热力图回答的是‘稳定后真正的绝对{trainable_label}梯度有多强’，这里用的是 log10 色阶，所以既能看到主热点，也能看到尾部弱热点。",
            f"- 如果一行只剩少数几个高亮块，说明{trainable_label}更新非常集中；如果中层连成暖带，说明更新被摊开到了更多层。",
        ]
    )

    if best_trainable_match is not None:
        lines.extend(
            [
                "",
                f"这一组表更像是在回答‘真正的参数更新最后打到了哪些层’。",
                f"- 四个数据集共同的主骨架都是 L6、L34、L35，但相对强度差很多。{reference_dataset} 的前三个主层分别是 {format_top_layers(dataset_results[reference_dataset]['trainable_share'], top_k=3)}。",
                f"- gsm8k_low 和 {reference_dataset} 的{trainable_label}分布最接近，L1 距离只有 {l1_distance(dataset_results['gsm8k_low']['trainable_share'], reference_trainable_share):.4f}。它的主要增强层是 {format_layer_deltas(dataset_results['gsm8k_low']['trainable_share'], reference_trainable_share, direction='up')}，主要回落层是 {format_layer_deltas(dataset_results['gsm8k_low']['trainable_share'], reference_trainable_share, direction='down')}。整体上仍然保住了和 {reference_dataset} 相同的主层结构。",
                f"- gsm8k_mid 的更新最偏深层。它的尾部 12 层占比升到 {dataset_results['gsm8k_mid']['trainable_thirds']['tail_share']:.4f}，同时中间 12 层只剩 {dataset_results['gsm8k_mid']['trainable_thirds']['middle_share']:.4f}。拉升最明显的是 {format_layer_deltas(dataset_results['gsm8k_mid']['trainable_share'], reference_trainable_share, direction='up')}；被压低最多的是 {format_layer_deltas(dataset_results['gsm8k_mid']['trainable_share'], reference_trainable_share, direction='down')}。",
                f"- gsm8k_high 的特点不是更深，而是更分散到中层。它把一部分更新从 L35、L6 抽走，转移到 L16、L18、L19、L20、L21 这一带：上升最大的是 {format_layer_deltas(dataset_results['gsm8k_high']['trainable_share'], reference_trainable_share, direction='up')}，下降最大的是 {format_layer_deltas(dataset_results['gsm8k_high']['trainable_share'], reference_trainable_share, direction='down')}。",
                f"- 结合两张{trainable_label}热力图看，最终结论是：如果目标是让稳定后的参数更新形状尽量贴近 {reference_dataset}，gsm8k_low 最接近；gsm8k_mid 最深层集中；gsm8k_high 则把更多更新扩散到了中层。",
            ]
        )

    if weight_heatmap_analysis is not None:
        weight_reference = weight_heatmap_analysis["reference_dataset"]
        weight_layer_index = weight_heatmap_analysis["layer_index"]
        matched_name = weight_heatmap_analysis["matched_name"]
        weight_shape = weight_heatmap_analysis["shape"]
        pattern_summary = weight_heatmap_analysis["pattern_summary"]
        lines.extend(
            [
                "",
                "### 单层 weight 维度梯度热力图对比",
                f"![单层 weight 同形状平均梯度热力图]({weight_heatmap_analysis['figure_rel_path']})",
                "",
                f"- 这里固定看 {weight_reference} 中最热的可训练层 L{weight_layer_index}，并且只取该层的 `{matched_name}`。这样四个数据集看到的是完全同一个 weight 张量，矩阵尺寸保持为原始 weight 的 {weight_shape[0]} × {weight_shape[1]}。",
                "- 每个子图的每个像素就是这个 weight 里的一个参数位置，颜色表示 128 个样本上平均绝对梯度强度。",
                "- 颜色用的是 log10 色阶，所以亮块不是‘略大一点’，而是说明这些位置长期都在持续收到更强更新。",
                "- 看这张图时，先比较亮块位置是否一致，再比较亮块是更集中还是更扩散：位置相近说明细粒度更新模式相似，扩散更宽说明更新区域更分散。",
                "",
                f"| Dataset | Weight-Pattern Cosine To {weight_reference} | Weight-Pattern L1 To {weight_reference} | Mean Abs Grad | Max Abs Grad |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for dataset_name in dataset_order:
            metrics = pattern_summary[dataset_name]
            lines.append(
                f"| {dataset_name} | {metrics['cosine_to_reference']:.4f} | {metrics['l1_to_reference']:.4f} | {metrics['mean_abs_grad']:.6e} | {metrics['max_abs_grad']:.6e} |"
            )
        lines.extend(
            [
                "",
                f"- 在这个单层单 weight 的细粒度视角下，和 {weight_reference} 最接近的仍然是 {weight_heatmap_analysis['best_match']}。这说明前面在层级统计里看到的相似性，并不只是总量相似，连 weight 内部的热点位置也更接近。",
                f"- 平均绝对梯度最强的是 {weight_heatmap_analysis['strongest_dataset']}。如果它同时没有成为最接近 {weight_reference} 的数据集，就说明它是‘更猛地推同一层’，但推的具体位置不一定和参考集最像。",
                f"- 但如果你是直接用肉眼看图，最容易先看到的是整体亮度和对比度。在这一层上，未归一化强度最接近 {weight_reference} 的是 {weight_heatmap_analysis['best_raw_match']}，log 色阶下的平均像素差最小也是 {weight_heatmap_analysis['best_log_match']}，而且整体均值最接近的是 {weight_heatmap_analysis['closest_mean_match']}。所以你会觉得 {weight_heatmap_analysis['best_log_match']} 更像，这是正常的。",
                f"- 这张图给出的补充结论是：层级聚合视角里最像 {weight_reference} 的仍然是 gsm8k_low，但在代表性单层 L{weight_layer_index} 的 `{matched_name}` 这个更细粒度的 weight 视角里，热点位置最接近 {weight_reference} 的变成了 {weight_heatmap_analysis['best_match']}。这说明‘哪一个数据集更像参考集’会随观察粒度变化。",
            ]
        )

    lines.extend(["", "## 7. 直接观察到什么"])
    if best_trainable_match is not None:
        reference_input_front = dataset_results[reference_dataset]["input_thirds"]["front_share"]
        high_input_front = dataset_results["gsm8k_high"]["input_thirds"]["front_share"] if "gsm8k_high" in dataset_results else None
        low_trainable_tail = dataset_results["gsm8k_low"]["trainable_thirds"]["tail_share"] if "gsm8k_low" in dataset_results else None
        mid_trainable_tail = dataset_results["gsm8k_mid"]["trainable_thirds"]["tail_share"] if "gsm8k_mid" in dataset_results else None
        lines.extend(
            [
                f"- 结合四张热力图一起看，最接近 {reference_dataset} 的仍然是 gsm8k_low；最大的结构偏移来自 gsm8k_mid 的深层集中，以及 gsm8k_high 的中层扩散。",
                f"- 在代表性单层 L{weight_heatmap_analysis['layer_index']} 的 `{weight_heatmap_analysis['matched_name']}` 上，细粒度 weight 热点也最接近 {reference_dataset} 的是 {weight_heatmap_analysis['best_match']}。" if weight_heatmap_analysis is not None else "- 当前报告没有额外展开单层 weight 维度热力图。",
                f"- 从稳定后的层{trainable_label}梯度分布看，和 {reference_dataset} 最接近的 GSM8K 分桶是 {best_trainable_match}。可以把它理解成：在真正推动参数继续更新时，它的层分布最像参考集。",
                f"- 从稳定后的层输入梯度分布看，和 {reference_dataset} 最接近的 GSM8K 分桶是 {best_input_match}。这更接近 20260420 的分析口径，因为它直接看模型内部响应。",
                f"- 三个 GSM8K 分桶里，层{trainable_label}梯度熵最低的是 {lowest_entropy}。这通常表示更新更集中在少数层，分布更窄。",
                f"- 三个 GSM8K 分桶里，总{trainable_label}梯度最强的是 {strongest_trainable_grad}。这表示它给可训练部分施加的更新压力最大，但压力大不等于更平衡。",
                "",
                "## 8. 和 20260420 结论怎么连起来看",
                "- 20260420 的核心结论是：gsm8k_mid 最像平衡型替代集，gsm8k_high 更偏强推理但分布更偏，gsm8k_low 最模板化。",
                f"- 这次实验不是直接做量化，而是先让模型在每个数据集上用完全一致的 {tuning_desc} 配置微调到稳定，再看稳定后的层梯度。",
                f"- 这次两个视角都指向 {best_input_match}：它的输入梯度相似度是 {input_cosine_to_reference[best_input_match]:.4f}，{trainable_label}梯度相似度是 {trainable_cosine_to_reference[best_trainable_match]:.4f}。更直白地说，在稳定的全参训练里，gsm8k_low 反而最像 wikitext2 的梯度分布。" if best_input_match == best_trainable_match else f"- 这次两个视角没有指向同一个分桶：输入梯度最像 {reference_dataset} 的是 {best_input_match}，{trainable_label}梯度最像 {reference_dataset} 的是 {best_trainable_match}。这说明模型的响应分布和实际更新分布不是同一件事。",
                "- 这和 20260420 的量化结论不一样。20260420 更像是在看‘哪种数据更适合做量化校准’，而这次更像是在看‘模型稳定微调后，梯度最后落在哪些层’。两个问题相关，但不是同一个问题，所以最优分桶可以不同。",
                f"- 进一步看单层 L{weight_heatmap_analysis['layer_index']} 的 `{weight_heatmap_analysis['matched_name']}`，最接近 {reference_dataset} 的细粒度热点模式变成了 {weight_heatmap_analysis['best_match']}。这说明层级总量分布和单个 weight 内部热点，并不是同一个比较尺度。" if weight_heatmap_analysis is not None else "- 这次报告没有额外展开单层 weight 维度的细粒度比较。",
                f"- 如果按热力图的整体亮度和对比度来判断，单层 `{weight_heatmap_analysis['matched_name']}` 上最像 {reference_dataset} 的会更接近 {weight_heatmap_analysis['best_log_match']}；如果按归一化后的热点位置分布来判断，最像的则是 {weight_heatmap_analysis['best_match']}。" if weight_heatmap_analysis is not None else "- 当前报告没有区分绝对强度相似和归一化热点分布相似。",
                f"- gsm8k_mid 在这次实验里并不是最像 {reference_dataset}，但它的{trainable_label}梯度熵最低，只有 {dataset_results['gsm8k_mid']['trainable_entropy']:.4f}；同时它压到尾部层的占比达到 {mid_trainable_tail:.4f}。这说明它的更新更集中、更偏深层，不像 20260420 里那种‘整体更平衡’的表现。" if "gsm8k_mid" in dataset_results and mid_trainable_tail is not None else "- gsm8k_mid 在这次实验里没有表现出最接近参考集的梯度分布。",
                f"- gsm8k_high 的输入梯度熵最高，而且前 12 层占比从 {reference_dataset} 的 {reference_input_front:.4f} 降到 {high_input_front:.4f}。可以理解成：high 里的长叙事和多步推理把响应往中层摊开了一些，但这种摊开没有让它在稳定微调后更接近 {reference_dataset}。" if high_input_front is not None else "- gsm8k_high 让输入响应更分散，但没有成为最接近参考集的分桶。",
                f"- gsm8k_low 虽然在 20260420 里更像模板化数据，但这次它的尾部可训练梯度占比也只有 {low_trainable_tail:.4f}，比 gsm8k_mid 更接近 {reference_dataset} 的 {dataset_results[reference_dataset]['trainable_thirds']['tail_share']:.4f}。这说明‘模板化’并不必然意味着稳定微调后的梯度就更偏。" if low_trainable_tail is not None else "- gsm8k_low 这次在稳定微调后表现得比 20260420 的量化结论更接近参考集。",
            ]
        )
    else:
        lines.extend(
            [
                f"- 当前报告只覆盖 {', '.join(dataset_order)}，因此这里只做单数据集或子集烟测，不展开跨数据集结论。",
                f"- 从这次子集结果可以确认：稳定微调后的层输入梯度、层{trainable_label}梯度、相似度矩阵和图都能正常生成。",
            ]
        )

    lines.extend(
        [
            "",
            "## 9. 文件说明",
            "- figures/layer_input_grad_share_compare.png：稳定后数据集的层输入梯度占比分布。",
            "- figures/layer_input_grad_share_heatmap.png：稳定后数据集 × 层的输入梯度占比热力图。",
            "- figures/layer_input_grad_magnitude_heatmap.png：稳定后数据集 × 层的输入梯度强度热力图。",
            "- figures/layer_trainable_grad_share_compare.png：稳定后数据集的层可训练梯度占比分布。",
            "- figures/layer_trainable_grad_share_heatmap.png：稳定后数据集 × 层的层可训练梯度占比热力图。",
            "- figures/layer_trainable_grad_magnitude_compare.png：稳定后数据集的层可训练梯度强度。",
            "- figures/layer_trainable_grad_magnitude_heatmap.png：稳定后数据集 × 层的层可训练梯度强度热力图（颜色按 log10 强度显示）。",
            f"- {weight_heatmap_analysis['figure_rel_path']}：单层 L{weight_heatmap_analysis['layer_index']} 的 `{weight_heatmap_analysis['matched_name']}` 在不同数据集上的平均绝对梯度热力图对比。" if weight_heatmap_analysis is not None else "- 单层 weight 维度热力图：当前未生成。",
            "- results/*_summary.json：每个数据集自己的梯度统计。",
            "- results/combined_analysis.json：整合后的比较结果。",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    experiment_root = Path(args.experiment_root)
    data_manifest_path = experiment_root / "data" / "dataset_manifest.json"
    results_root = experiment_root / "results"
    figures_root = experiment_root / "figures"
    figures_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    selected_datasets = args.dataset if args.dataset else list(manifest["datasets"].keys())

    run_summaries: dict[str, Any] = {}
    dataset_results: dict[str, dict[str, Any]] = {}

    for dataset_name in selected_datasets:
        if dataset_name not in manifest["datasets"]:
            raise KeyError(f"Unknown dataset name: {dataset_name}")
        dataset_info = manifest["datasets"][dataset_name]
        run_dir = results_root / dataset_name
        training_summary_path = run_dir / "training_summary.json"
        if not training_summary_path.exists():
            raise FileNotFoundError(f"Missing finished run artifacts for {dataset_name}: {run_dir}")

        run_summaries[dataset_name] = json.loads(training_summary_path.read_text(encoding="utf-8"))
        cached_summary_path = results_root / f"{dataset_name}_summary.json"
        cached_npz_path = results_root / f"{dataset_name}_layer_gradients.npz"
        if args.reuse_existing and cached_summary_path.exists() and cached_npz_path.exists():
            dataset_result = load_cached_dataset_artifacts(dataset_name, results_root)
        else:
            dataset_result = compute_dataset_gradients(
                base_model_path=run_summaries[dataset_name].get("base_model", args.base_model),
                run_dir=run_dir,
                training_summary=run_summaries[dataset_name],
                dataset_path=Path(dataset_info["local_path"]),
                device=args.device,
                dtype_name=args.dtype,
                max_samples=args.max_samples,
                max_length=args.max_length,
                trust_remote_code=args.trust_remote_code,
                transformers_src=args.transformers_src,
            )
            save_dataset_artifacts(dataset_name, dataset_result, results_root)
        dataset_results[dataset_name] = dataset_result

    input_share_cosine_matrix = build_pairwise_similarity(dataset_results, "input_share")
    trainable_share_cosine_matrix = build_pairwise_similarity(dataset_results, "trainable_share")

    combined_analysis = {
        "input_share_cosine_matrix": input_share_cosine_matrix,
        "trainable_share_cosine_matrix": trainable_share_cosine_matrix,
        "reference_dataset": "wikitext2" if "wikitext2" in dataset_results else selected_datasets[0],
        "input_share_cosine_to_reference": {
            name: input_share_cosine_matrix[name]["wikitext2" if "wikitext2" in dataset_results else selected_datasets[0]]
            for name in dataset_results
        },
        "trainable_share_cosine_to_reference": {
            name: trainable_share_cosine_matrix[name]["wikitext2" if "wikitext2" in dataset_results else selected_datasets[0]]
            for name in dataset_results
        },
        "dataset_summaries": {
            name: {
                key: value for key, value in result.items() if not isinstance(value, np.ndarray)
            }
            for name, result in dataset_results.items()
        },
    }
    (results_root / "combined_analysis.json").write_text(
        json.dumps(combined_analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    render_figures(figures_root, dataset_results)

    weight_heatmap_analysis = prepare_weight_heatmap_analysis(
        args=args,
        manifest=manifest,
        selected_datasets=selected_datasets,
        results_root=results_root,
        figures_root=figures_root,
        run_summaries=run_summaries,
        dataset_results=dataset_results,
    )

    render_report(experiment_root, run_summaries, dataset_results, combined_analysis, weight_heatmap_analysis)
    print(json.dumps({"report": str((experiment_root / 'REPORT.md').resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()