#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model_utils import load_tokenizer_and_model, locate_decoder_layers_with_prefix
from online_metric_utils import block_token_ids, get_dtype, select_start_token, top_p_filter


EPS = 1e-12


@dataclass
class ModelSpec:
    label: str
    model_path: str
    transformers_src: str | None


@dataclass
class SearchState:
    token_ids: tuple[int, ...]
    lm_score: float
    score: float
    past_key_values: Any
    next_logits: torch.Tensor
    layer_histories: tuple[torch.Tensor, ...]
    trace_values: tuple[float, ...]
    fro_sq_values: tuple[float, ...]


class LayerFeatureRecorder:
    def __init__(self, model: torch.nn.Module, monitor_layers: list[int]):
        _, layers = locate_decoder_layers_with_prefix(model)
        self.monitor_layers = monitor_layers
        self.cache: dict[int, torch.Tensor | None] = {layer_index: None for layer_index in monitor_layers}
        self.hooks: list[Any] = []
        for layer_index in monitor_layers:
            self.hooks.append(
                layers[layer_index].register_forward_hook(self._make_hook(layer_index), with_kwargs=True)
            )

    def _make_hook(self, layer_index: int):
        def hook(_module, _args, _kwargs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"Unexpected layer output type for layer {layer_index}: {type(hidden)}")
            self.cache[layer_index] = hidden[:, -1, :].detach()

        return hook

    def clear(self) -> None:
        for layer_index in self.monitor_layers:
            self.cache[layer_index] = None

    def collect(self) -> tuple[torch.Tensor, ...]:
        features: list[torch.Tensor] = []
        for layer_index in self.monitor_layers:
            feature = self.cache.get(layer_index)
            if feature is None:
                raise RuntimeError(f"Missing cached feature for layer {layer_index}")
            features.append(feature[0])
        return tuple(features)

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track actual logdet and IVSE surrogate trajectories during generation."
    )
    parser.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Model specification in LABEL::MODEL_PATH::TRANSFORMERS_SRC form. Use an empty third field when not needed.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory used to store raw traces, figures, and a markdown summary.",
    )
    parser.add_argument("--generation-steps", type=int, default=128, help="Number of continuation tokens to generate.")
    parser.add_argument("--prefix-len", type=int, default=8, help="Shared sampled prefix length.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k used in sampling baselines and prefix sampling.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p used in sampling baselines and prefix sampling.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature used for the shared prefix and naive baseline.")
    parser.add_argument(
        "--low-temperature",
        type=float,
        default=0.3,
        help="Temperature used for the low-temperature baseline.",
    )
    parser.add_argument("--beam-width", type=int, default=2, help="Beam width for beam and IVSE generation.")
    parser.add_argument(
        "--monitor-layers",
        type=int,
        default=8,
        help="Number of evenly spaced decoder layers monitored for trajectory statistics.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Penalty coefficient used in the surrogate term log(trace) - beta * R_peak.",
    )
    parser.add_argument(
        "--geom-scale",
        type=float,
        default=1.0,
        help="Scale applied to the candidate-set normalized IVSE geometric score.",
    )
    parser.add_argument(
        "--logdet-eps",
        type=float,
        default=1e-4,
        help="Epsilon used in logdet(G + eps I).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.05,
        help="Penalty applied to repeated tokens for all decoding methods.",
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=6,
        help="Block repeated ngrams of this size for all decoding methods.",
    )
    parser.add_argument("--seed", type=int, default=20260404, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def parse_model_specs(specs: list[str]) -> list[ModelSpec]:
    model_specs: list[ModelSpec] = []
    for spec in specs:
        parts = spec.split("::")
        if len(parts) != 3:
            raise RuntimeError(f"Invalid --model-spec: {spec}")
        label, model_path, transformers_src = parts
        if not label or not model_path:
            raise RuntimeError(f"Invalid --model-spec: {spec}")
        model_specs.append(
            ModelSpec(
                label=label,
                model_path=model_path,
                transformers_src=transformers_src or None,
            )
        )
    return model_specs


def slugify(text: str) -> str:
    slug = []
    for char in text.lower():
        if char.isalnum():
            slug.append(char)
        elif char in {"-", "_"}:
            slug.append(char)
        else:
            slug.append("-")
    return "".join(slug).strip("-")


def select_monitor_layers(num_layers: int, requested: int) -> list[int]:
    if requested <= 0:
        raise RuntimeError("--monitor-layers must be positive")
    if requested >= num_layers:
        return list(range(num_layers))
    raw = np.linspace(0, num_layers - 1, requested)
    picked = sorted({int(round(value)) for value in raw})
    if picked[-1] != num_layers - 1:
        picked[-1] = num_layers - 1
    if picked[0] != 0:
        picked[0] = 0
    while len(picked) < requested:
        for candidate in range(num_layers):
            if candidate not in picked:
                picked.append(candidate)
            if len(picked) == requested:
                break
    return sorted(picked)[:requested]


def banned_ngram_tokens(token_ids: tuple[int, ...], ngram_size: int) -> set[int]:
    if ngram_size <= 0 or len(token_ids) + 1 < ngram_size:
        return set()
    prefix = tuple(token_ids[-(ngram_size - 1) :]) if ngram_size > 1 else tuple()
    seen: dict[tuple[int, ...], set[int]] = {}
    for start in range(len(token_ids) - ngram_size + 1):
        ngram = token_ids[start : start + ngram_size]
        key = tuple(ngram[:-1]) if ngram_size > 1 else tuple()
        seen.setdefault(key, set()).add(int(ngram[-1]))
    return seen.get(prefix, set())


def apply_generation_constraints(
    logits: torch.Tensor,
    token_ids: tuple[int, ...],
    blocked_token_ids: list[int],
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> torch.Tensor:
    constrained = logits.clone()
    if blocked_token_ids:
        constrained[blocked_token_ids] = float("-inf")
    if repetition_penalty > 1.0 and token_ids:
        seen_token_ids = sorted(set(token_ids))
        constrained[seen_token_ids] = constrained[seen_token_ids] / repetition_penalty
    banned_tokens = banned_ngram_tokens(token_ids, no_repeat_ngram_size)
    if banned_tokens:
        constrained[list(banned_tokens)] = float("-inf")
    return constrained


def zscore(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (values - mean) / std


def minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-9:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = 0.5 * (index + end) + 1.0
        for cursor in range(index, end + 1):
            ranks[order[cursor]] = average
        index = end + 1
    return ranks


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    return pearson_corr(average_rank(a), average_rank(b))


@torch.inference_mode()
def initialize_state(model, recorder: LayerFeatureRecorder, start_token_id: int) -> SearchState:
    recorder.clear()
    device = next(model.parameters()).device
    outputs = model(input_ids=torch.tensor([[start_token_id]], device=device), use_cache=True)
    _ = recorder.collect()
    return SearchState(
        token_ids=tuple(),
        lm_score=0.0,
        score=0.0,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        layer_histories=tuple(),
        trace_values=tuple(),
        fro_sq_values=tuple(),
    )


@torch.inference_mode()
def advance_state(model, recorder: LayerFeatureRecorder, state: SearchState, token_id: int) -> SearchState:
    recorder.clear()
    device = next(model.parameters()).device
    outputs = model(
        input_ids=torch.tensor([[token_id]], device=device),
        past_key_values=state.past_key_values,
        use_cache=True,
    )
    features = recorder.collect()
    if not state.layer_histories:
        layer_histories = tuple(feature.unsqueeze(0) for feature in features)
        trace_values = []
        fro_sq_values = []
        for feature in features:
            vector = feature.float()
            norm_sq = float(vector.pow(2).sum().item())
            trace_values.append(norm_sq)
            fro_sq_values.append(norm_sq * norm_sq)
    else:
        layer_histories_list: list[torch.Tensor] = []
        trace_values = []
        fro_sq_values = []
        for history, trace_value, fro_sq_value, feature in zip(
            state.layer_histories,
            state.trace_values,
            state.fro_sq_values,
            features,
        ):
            vector = feature.float()
            dots = history.float() @ vector
            cross_sq_sum = float((dots * dots).sum().item())
            norm_sq = float(vector.pow(2).sum().item())
            layer_histories_list.append(torch.cat([history, feature.unsqueeze(0)], dim=0))
            trace_values.append(trace_value + norm_sq)
            fro_sq_values.append(fro_sq_value + 2.0 * cross_sq_sum + norm_sq * norm_sq)
        layer_histories = tuple(layer_histories_list)
    return SearchState(
        token_ids=state.token_ids + (int(token_id),),
        lm_score=state.lm_score,
        score=state.score,
        past_key_values=outputs.past_key_values,
        next_logits=outputs.logits[0, -1, :].float(),
        layer_histories=layer_histories,
        trace_values=tuple(trace_values),
        fro_sq_values=tuple(fro_sq_values),
    )


def sample_token_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[int, float]:
    scaled = logits / max(temperature, 1e-6)
    if top_k > 0:
        values, _ = torch.topk(scaled, k=min(top_k, scaled.shape[-1]))
        threshold = values[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)
    scaled = top_p_filter(scaled, top_p)
    probs = torch.softmax(scaled, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    log_probs = torch.log(probs.gather(dim=-1, index=next_token).clamp_min(1e-12))
    return int(next_token.item()), float(log_probs.item())


def continue_sampling(
    model,
    recorder: LayerFeatureRecorder,
    state: SearchState,
    blocked_token_ids: list[int],
    generation_steps: int,
    top_k: int,
    top_p: float,
    temperature: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> SearchState:
    current = state
    for _ in range(generation_steps):
        logits = apply_generation_constraints(
            logits=current.next_logits,
            token_ids=current.token_ids,
            blocked_token_ids=blocked_token_ids,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        next_token, token_logprob = sample_token_from_logits(
            logits=logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        current = advance_state(model, recorder, current, next_token)
        current.lm_score += token_logprob
        current.score = current.lm_score
    return current


def continue_search(
    model,
    recorder: LayerFeatureRecorder,
    state: SearchState,
    blocked_token_ids: list[int],
    generation_steps: int,
    beam_width: int,
    beta: float,
    geom_scale: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    ivse_enabled: bool,
) -> SearchState:
    beams = [state]
    for _ in range(generation_steps):
        candidates: list[SearchState] = []
        log_trace_rows: list[list[float]] = []
        r_peak_rows: list[list[float]] = []
        for beam in beams:
            logits = apply_generation_constraints(
                logits=beam.next_logits,
                token_ids=beam.token_ids,
                blocked_token_ids=blocked_token_ids,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            log_probs = F.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, k=beam_width)
            for token_logprob, token_id in zip(top_log_probs.tolist(), top_indices.tolist()):
                child = advance_state(model, recorder, beam, int(token_id))
                child.lm_score = beam.lm_score + float(token_logprob)
                child.score = child.lm_score
                candidates.append(child)
                log_trace_rows.append([math.log(max(value, EPS)) for value in child.trace_values])
                r_peak_rows.append(
                    [math.sqrt(max(value, EPS)) / max(trace_value, EPS) for value, trace_value in zip(child.fro_sq_values, child.trace_values)]
                )

        if ivse_enabled:
            log_trace_matrix = np.asarray(log_trace_rows, dtype=np.float64)
            r_peak_matrix = np.asarray(r_peak_rows, dtype=np.float64)
            geom_scores = zscore(log_trace_matrix) - beta * zscore(r_peak_matrix)
            geom_scores = geom_scores.mean(axis=1)
            rescored: list[SearchState] = []
            for child, geom_score in zip(candidates, geom_scores.tolist()):
                child.score = child.lm_score + geom_scale * float(geom_score)
                rescored.append(child)
            candidates = rescored

        candidates.sort(key=lambda row: row.score, reverse=True)
        beams = candidates[:beam_width]
    return max(beams, key=lambda row: row.score)


def build_shared_prefix(
    model,
    recorder: LayerFeatureRecorder,
    blocked_token_ids: list[int],
    start_token_id: int,
    prefix_len: int,
    top_k: int,
    top_p: float,
    temperature: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> SearchState:
    state = initialize_state(model, recorder, start_token_id)
    for _ in range(prefix_len):
        logits = apply_generation_constraints(
            logits=state.next_logits,
            token_ids=state.token_ids,
            blocked_token_ids=blocked_token_ids,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        next_token, token_logprob = sample_token_from_logits(
            logits=logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        state = advance_state(model, recorder, state, next_token)
        state.lm_score += token_logprob
        state.score = state.lm_score
    return state


def compute_layer_logdet(history: torch.Tensor, eps: float) -> float:
    x = history.float().cpu()
    token_gram = x @ x.T
    token_count, hidden_size = x.shape
    eye = torch.eye(token_count, dtype=torch.float64)
    sign, logabsdet = torch.linalg.slogdet(token_gram.double() + eps * eye)
    if sign <= 0:
        raise RuntimeError("Encountered a non-positive determinant during logdet computation")
    return float((hidden_size - token_count) * math.log(eps) + logabsdet.item())


def compute_layer_surrogate(history: torch.Tensor, beta: float) -> float:
    x = history.float().cpu()
    token_gram = x @ x.T
    trace_value = float(torch.trace(token_gram).item())
    fro_value = float(torch.linalg.matrix_norm(token_gram, ord="fro").item())
    return float(math.log(max(trace_value, EPS)) - beta * (fro_value / max(trace_value, EPS)))


def compute_average_spectrum(history: tuple[torch.Tensor, ...]) -> np.ndarray:
    spectra: list[np.ndarray] = []
    for layer_history in history:
        x = layer_history.float().cpu()
        token_gram = x @ x.T
        eigvals = torch.linalg.eigvalsh(token_gram.double()).clamp_min(0.0).cpu().numpy()
        eigvals = np.sort(eigvals)[::-1]
        total = float(eigvals.sum())
        if total > 0.0:
            eigvals = eigvals / total
        spectra.append(eigvals)
    return np.mean(np.stack(spectra, axis=0), axis=0)


def compute_trajectory_payload(
    state: SearchState,
    prefix_len: int,
    generation_steps: int,
    beta: float,
    logdet_eps: float,
) -> dict[str, Any]:
    actual_values: list[float] = []
    surrogate_values: list[float] = []
    prefix_actual = float(
        np.mean([compute_layer_logdet(history[:prefix_len], logdet_eps) for history in state.layer_histories])
    )
    prefix_surrogate = float(
        np.mean([compute_layer_surrogate(history[:prefix_len], beta) for history in state.layer_histories])
    )
    for step in range(1, generation_steps + 1):
        end = prefix_len + step
        actual = float(np.mean([compute_layer_logdet(history[:end], logdet_eps) for history in state.layer_histories]))
        surrogate = float(np.mean([compute_layer_surrogate(history[:end], beta) for history in state.layer_histories]))
        actual_values.append(actual - prefix_actual)
        surrogate_values.append(surrogate - prefix_surrogate)
    actual_array = np.asarray(actual_values, dtype=np.float64)
    surrogate_array = np.asarray(surrogate_values, dtype=np.float64)
    actual_deltas = np.diff(actual_array)
    surrogate_deltas = np.diff(surrogate_array)
    if actual_deltas.size == 0:
        trend_agreement = 0.0
    else:
        trend_agreement = float(np.mean(np.sign(actual_deltas) == np.sign(surrogate_deltas)))
    return {
        "actual_logdet": actual_values,
        "surrogate": surrogate_values,
        "normalized_actual_logdet": minmax(actual_array).tolist(),
        "normalized_surrogate": minmax(surrogate_array).tolist(),
        "pearson": pearson_corr(actual_array, surrogate_array),
        "spearman": spearman_corr(actual_array, surrogate_array),
        "trend_agreement": trend_agreement,
        "final_spectrum": compute_average_spectrum(state.layer_histories).tolist(),
    }


def render_combined_figure(summary: dict[str, Any], out_file: Path) -> None:
    model_labels = list(summary.keys())
    rows = len(model_labels)
    fig, axes = plt.subplots(rows, 3, figsize=(18, 5.2 * rows), squeeze=False)
    method_order = ["ivse", "naive", "beam", "low_temperature"]
    method_colors = {
        "ivse": "#0f766e",
        "naive": "#b45309",
        "beam": "#1d4ed8",
        "low_temperature": "#7c3aed",
    }
    method_labels = {
        "ivse": "IVSE",
        "naive": "Naive Sampling",
        "beam": "Beam Search",
        "low_temperature": "Low-Temp Sampling",
    }

    for row_index, model_label in enumerate(model_labels):
        payload = summary[model_label]
        ivse = payload["methods"]["ivse"]
        steps = np.arange(1, len(ivse["trajectory"]["actual_logdet"]) + 1)

        ax_main = axes[row_index, 0]
        ax_main.plot(
            steps,
            ivse["trajectory"]["normalized_actual_logdet"],
            label="Actual logdet",
            color="#111827",
            linewidth=2.2,
        )
        ax_main.plot(
            steps,
            ivse["trajectory"]["normalized_surrogate"],
            label="Surrogate",
            color=method_colors["ivse"],
            linewidth=2.2,
        )
        ax_main.set_title(
            f"{model_label}: IVSE actual vs surrogate\n"
            f"Pearson={ivse['trajectory']['pearson']:.3f}, Spearman={ivse['trajectory']['spearman']:.3f}"
        )
        ax_main.set_xlabel("Generation step")
        ax_main.set_ylabel("Normalized trajectory")
        ax_main.grid(alpha=0.25)
        ax_main.legend(frameon=False)

        ax_methods = axes[row_index, 1]
        for method_name in method_order:
            trajectory = payload["methods"][method_name]["trajectory"]["actual_logdet"]
            ax_methods.plot(
                steps,
                trajectory,
                label=method_labels[method_name],
                color=method_colors[method_name],
                linewidth=2.0,
            )
        ax_methods.set_title(f"{model_label}: actual logdet across methods")
        ax_methods.set_xlabel("Generation step")
        ax_methods.set_ylabel("Delta logdet")
        ax_methods.grid(alpha=0.25)
        ax_methods.legend(frameon=False)

        ax_spectrum = axes[row_index, 2]
        for method_name in method_order:
            spectrum = np.asarray(payload["methods"][method_name]["trajectory"]["final_spectrum"], dtype=np.float64)
            ranks = np.arange(1, len(spectrum) + 1)
            ax_spectrum.plot(
                ranks,
                spectrum,
                label=method_labels[method_name],
                color=method_colors[method_name],
                linewidth=2.0,
            )
        ax_spectrum.set_title(f"{model_label}: final eigenvalue distribution")
        ax_spectrum.set_xlabel("Eigenvalue rank")
        ax_spectrum.set_ylabel("Normalized eigenvalue mass")
        ax_spectrum.set_yscale("log")
        ax_spectrum.grid(alpha=0.25)
        ax_spectrum.legend(frameon=False)

    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_markdown_summary(summary: dict[str, Any], out_file: Path) -> None:
    lines: list[str] = []
    lines.append("# IVSE Surrogate Tracking")
    lines.append("")
    for model_label, payload in summary.items():
        ivse = payload["methods"]["ivse"]
        lines.append(f"## {model_label}")
        lines.append("")
        lines.append(f"- monitored_layers: {payload['monitor_layers']}")
        lines.append(f"- prefix_text: {payload['prefix_text']}")
        lines.append(f"- ivse_pearson: {ivse['trajectory']['pearson']:.4f}")
        lines.append(f"- ivse_spearman: {ivse['trajectory']['spearman']:.4f}")
        lines.append(f"- ivse_trend_agreement: {ivse['trajectory']['trend_agreement']:.4f}")
        for method_name, method_payload in payload["methods"].items():
            final_actual = method_payload["trajectory"]["actual_logdet"][-1]
            preview = method_payload["text_preview"]
            lines.append(f"- {method_name}_final_delta_logdet: {final_actual:.4f}")
            lines.append(f"- {method_name}_text_preview: {preview}")
        lines.append("")
    out_file.write_text("\n".join(lines), encoding="utf-8")


def run_for_model(spec: ModelSpec, args: argparse.Namespace) -> dict[str, Any]:
    print(f"loading {spec.label} from {spec.model_path}", flush=True)
    tokenizer, model = load_tokenizer_and_model(
        model_path=spec.model_path,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=spec.transformers_src,
    )
    blocked_token_ids = block_token_ids(tokenizer)
    start_token_id = select_start_token(tokenizer)
    _, decoder_layers = locate_decoder_layers_with_prefix(model)
    monitor_layers = select_monitor_layers(len(decoder_layers), args.monitor_layers)
    recorder = LayerFeatureRecorder(model, monitor_layers)

    try:
        prefix_state = build_shared_prefix(
            model=model,
            recorder=recorder,
            blocked_token_ids=blocked_token_ids,
            start_token_id=start_token_id,
            prefix_len=args.prefix_len,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        prefix_text = tokenizer.decode(prefix_state.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        methods: dict[str, SearchState] = {}
        print(f"running IVSE for {spec.label}", flush=True)
        methods["ivse"] = continue_search(
            model=model,
            recorder=recorder,
            state=prefix_state,
            blocked_token_ids=blocked_token_ids,
            generation_steps=args.generation_steps,
            beam_width=args.beam_width,
            beta=args.beta,
            geom_scale=args.geom_scale,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            ivse_enabled=True,
        )
        print(f"running naive sampling for {spec.label}", flush=True)
        methods["naive"] = continue_sampling(
            model=model,
            recorder=recorder,
            state=prefix_state,
            blocked_token_ids=blocked_token_ids,
            generation_steps=args.generation_steps,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        print(f"running beam search for {spec.label}", flush=True)
        methods["beam"] = continue_search(
            model=model,
            recorder=recorder,
            state=prefix_state,
            blocked_token_ids=blocked_token_ids,
            generation_steps=args.generation_steps,
            beam_width=args.beam_width,
            beta=args.beta,
            geom_scale=args.geom_scale,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            ivse_enabled=False,
        )
        print(f"running low-temperature sampling for {spec.label}", flush=True)
        methods["low_temperature"] = continue_sampling(
            model=model,
            recorder=recorder,
            state=prefix_state,
            blocked_token_ids=blocked_token_ids,
            generation_steps=args.generation_steps,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.low_temperature,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )

        payload = {
            "model_path": spec.model_path,
            "monitor_layers": monitor_layers,
            "prefix_len": args.prefix_len,
            "generation_steps": args.generation_steps,
            "prefix_text": prefix_text,
            "methods": {},
        }
        for method_name, final_state in methods.items():
            text = tokenizer.decode(final_state.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            payload["methods"][method_name] = {
                "final_lm_score": final_state.lm_score,
                "final_score": final_state.score,
                "token_count": len(final_state.token_ids),
                "text_preview": text[:300],
                "trajectory": compute_trajectory_payload(
                    state=final_state,
                    prefix_len=args.prefix_len,
                    generation_steps=args.generation_steps,
                    beta=args.beta,
                    logdet_eps=args.logdet_eps,
                ),
            }
        return payload
    finally:
        recorder.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    model_specs = parse_model_specs(args.model_spec)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    for spec in model_specs:
        summary[spec.label] = run_for_model(spec, args)

    summary_path = out_dir / "trajectory_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_path = out_dir / "ivse_surrogate_tracking.png"
    render_combined_figure(summary, figure_path)

    markdown_path = out_dir / "ivse_surrogate_tracking.md"
    write_markdown_summary(summary, markdown_path)

    print(f"wrote summary to {summary_path}", flush=True)
    print(f"wrote figure to {figure_path}", flush=True)
    print(f"wrote markdown to {markdown_path}", flush=True)


if __name__ == "__main__":
    main()