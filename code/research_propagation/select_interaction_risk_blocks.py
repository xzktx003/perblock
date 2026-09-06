#!/usr/bin/env python3
"""Select quantized blocks with a second-order counterfactual risk model."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from research_propagation.select_counterfactual_blocks import (
    _decoder_layers,
    accept_counterfactual_risk,
    load_checkpoint,
    mean_nll_teacher_risk,
    precompute_teacher_targets,
)


RISK_KEYS = ("mean_nll", "mean_margin_violation", "confident_flips")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection-output", required=True)
    parser.add_argument(
        "--skip-save-model",
        action="store_true",
        help=(
            "Write only the selection artifact. This avoids materializing an "
            "intermediate strict-gate checkpoint when a later certification gate "
            "will compose the final model."
        ),
    )
    parser.add_argument(
        "--anchor-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument(
        "--candidate-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--screen-segments", type=int, default=8)
    parser.add_argument("--certification-segments", type=int, default=24)
    parser.add_argument("--shortlist-size", type=int, default=16)
    parser.add_argument("--max-set-size", type=int, default=10)
    parser.add_argument("--beam-width", type=int, default=128)
    parser.add_argument("--exact-screen-candidates", type=int, default=16)
    parser.add_argument(
        "--interaction-cache",
        help=(
            "Optional prior CIRS selection JSON with the same anchor, candidate, "
            "teacher and screen split. Reuses singleton/pair measurements only."
        ),
    )
    parser.add_argument("--min-nll-improvement", type=float, default=1e-5)
    parser.add_argument("--max-margin-violation-regression", type=float, default=0.0)
    parser.add_argument("--max-confident-flip-increase", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--margin-cap", type=float, default=4.0)
    parser.add_argument("--fragile-threshold", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    return parser.parse_args()


def risk_delta(
    proposed: Mapping[str, float | int],
    baseline: Mapping[str, float | int],
) -> dict[str, float]:
    return {key: float(proposed[key]) - float(baseline[key]) for key in RISK_KEYS}


def discrete_pair_interaction(
    pair: Mapping[str, float | int],
    left: Mapping[str, float | int],
    right: Mapping[str, float | int],
    baseline: Mapping[str, float | int],
) -> dict[str, float]:
    """Return the mixed second difference of every terminal risk component."""

    return {
        key: float(pair[key])
        - float(left[key])
        - float(right[key])
        + float(baseline[key])
        for key in RISK_KEYS
    }


def predict_subset_risk(
    subset: Sequence[int],
    baseline: Mapping[str, float | int],
    singleton_deltas: Mapping[int, Mapping[str, float]],
    pair_interactions: Mapping[tuple[int, int], Mapping[str, float]],
) -> dict[str, float]:
    prediction = {key: float(baseline[key]) for key in RISK_KEYS}
    ordered = tuple(sorted(int(index) for index in subset))
    for index in ordered:
        for key in RISK_KEYS:
            prediction[key] += float(singleton_deltas[index][key])
    for left, right in itertools.combinations(ordered, 2):
        for key in RISK_KEYS:
            prediction[key] += float(pair_interactions[(left, right)][key])
    return prediction


def predicted_gate_passes(
    risk: Mapping[str, float],
    baseline: Mapping[str, float | int],
    *,
    min_nll_improvement: float,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
) -> bool:
    return (
        float(baseline["mean_nll"]) - float(risk["mean_nll"])
        >= min_nll_improvement
        and float(risk["mean_margin_violation"])
        - float(baseline["mean_margin_violation"])
        <= max_margin_violation_regression
        and float(risk["confident_flips"])
        - float(baseline["confident_flips"])
        <= max_confident_flip_increase
    )


def _ranking_key(
    subset: tuple[int, ...],
    prediction: Mapping[str, float],
    baseline: Mapping[str, float | int],
) -> tuple[float, float, float, int, tuple[int, ...]]:
    """Rank NLL first while softly penalizing predicted decision regression."""

    margin_regression = max(
        0.0,
        float(prediction["mean_margin_violation"])
        - float(baseline["mean_margin_violation"]),
    )
    flip_regression = max(
        0.0,
        float(prediction["confident_flips"])
        - float(baseline["confident_flips"]),
    )
    return (
        margin_regression,
        flip_regression,
        float(prediction["mean_nll"]),
        len(subset),
        subset,
    )


def search_quadratic_subsets(
    indices: Sequence[int],
    baseline: Mapping[str, float | int],
    singleton_deltas: Mapping[int, Mapping[str, float]],
    pair_interactions: Mapping[tuple[int, int], Mapping[str, float]],
    *,
    max_set_size: int,
    beam_width: int,
    min_nll_improvement: float,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
) -> list[dict[str, object]]:
    """Search the quadratic set model, retaining all pairs before beam pruning.

    Retaining all size-two sets is important: a useful complementary pair may have
    two individually harmful members and would be lost by singleton-only pruning.
    """

    normalized = tuple(sorted(int(index) for index in indices))
    if len(set(normalized)) != len(normalized):
        raise ValueError("candidate indices must be unique")
    if max_set_size < 1 or beam_width < 1:
        raise ValueError("max_set_size and beam_width must be positive")

    predicted: dict[tuple[int, ...], dict[str, float]] = {}
    for size in range(1, min(2, max_set_size) + 1):
        for subset in itertools.combinations(normalized, size):
            predicted[subset] = predict_subset_risk(
                subset, baseline, singleton_deltas, pair_interactions
            )

    previous = list(itertools.combinations(normalized, 2)) if max_set_size >= 2 else [
        (index,) for index in normalized
    ]
    if max_set_size >= 2:
        previous.sort(key=lambda subset: _ranking_key(subset, predicted[subset], baseline))
        previous = previous[:beam_width]

    for size in range(3, min(max_set_size, len(normalized)) + 1):
        proposals: set[tuple[int, ...]] = set()
        for subset in previous:
            for index in normalized:
                if index in subset:
                    continue
                proposal = tuple(sorted((*subset, index)))
                if len(proposal) == size:
                    proposals.add(proposal)
        for subset in proposals:
            predicted[subset] = predict_subset_risk(
                subset, baseline, singleton_deltas, pair_interactions
            )
        previous = sorted(
            proposals,
            key=lambda subset: _ranking_key(subset, predicted[subset], baseline),
        )[:beam_width]

    feasible: list[dict[str, object]] = []
    for subset, risk in predicted.items():
        if not predicted_gate_passes(
            risk,
            baseline,
            min_nll_improvement=min_nll_improvement,
            max_margin_violation_regression=max_margin_violation_regression,
            max_confident_flip_increase=max_confident_flip_increase,
        ):
            continue
        feasible.append(
            {
                "blocks": list(subset),
                "predicted_risk": risk,
                "predicted_nll_improvement": float(baseline["mean_nll"])
                - risk["mean_nll"],
            }
        )
    feasible.sort(
        key=lambda item: (
            float(item["predicted_risk"]["mean_nll"]),  # type: ignore[index]
            len(item["blocks"]),  # type: ignore[arg-type]
            item["blocks"],
        )
    )
    return feasible


def stratified_prediction_sample(
    predictions: Sequence[dict[str, object]],
    budget: int,
) -> list[dict[str, object]]:
    """Allocate exact checks across cardinalities to control truncation bias."""

    if budget <= 0:
        raise ValueError("exact-screen budget must be positive")
    by_size: dict[int, list[dict[str, object]]] = {}
    for prediction in predictions:
        size = len(prediction["blocks"])  # type: ignore[arg-type]
        by_size.setdefault(size, []).append(prediction)
    selected: list[dict[str, object]] = []
    rank = 0
    while len(selected) < budget:
        added = False
        for size in sorted(by_size):
            group = by_size[size]
            if rank >= len(group):
                continue
            selected.append(group[rank])
            added = True
            if len(selected) == budget:
                break
        if not added:
            break
        rank += 1
    return selected


@contextmanager
def substituted_blocks(
    anchor: torch.nn.Module,
    candidate: torch.nn.Module,
    block_indices: Sequence[int],
    device: torch.device,
) -> Iterator[None]:
    """Temporarily insert candidate blocks and restore the exact anchor state."""

    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate have different decoder depths")
    indices = tuple(sorted(int(index) for index in block_indices))
    if len(set(indices)) != len(indices):
        raise ValueError("block indices must be unique")
    if indices and (indices[0] < 0 or indices[-1] >= len(anchor_layers)):
        raise ValueError("block index out of range")
    originals: dict[int, torch.nn.Module] = {}
    proposals: dict[int, torch.nn.Module] = {}
    try:
        for index in indices:
            originals[index] = anchor_layers[index]
            proposals[index] = candidate_layers[index].to(device)
            anchor_layers[index] = proposals[index]
        yield
    finally:
        for index in reversed(tuple(originals)):
            anchor_layers[index] = originals[index]
            if index in proposals:
                proposals[index].to("cpu")


def _json_risk(risk: Mapping[str, float | int]) -> dict[str, float | int]:
    return {key: risk[key] for key in risk}


def select_interaction_risk_blocks(
    anchor: torch.nn.Module,
    candidate: torch.nn.Module,
    screen_segments: Sequence[torch.Tensor],
    screen_teacher_targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    certification_segments: Sequence[torch.Tensor],
    certification_teacher_targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    shortlist_size: int,
    max_set_size: int,
    beam_width: int,
    exact_screen_candidates: int,
    min_nll_improvement: float,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
    temperature: float,
    margin_cap: float,
    fragile_threshold: float,
    measurement_cache: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate have different decoder depths")

    def evaluate(
        segments: Sequence[torch.Tensor],
        targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, float | int]:
        return mean_nll_teacher_risk(
            anchor,
            segments,
            targets,
            device,
            temperature=temperature,
            margin_cap=margin_cap,
            fragile_threshold=fragile_threshold,
        )

    if measurement_cache is None:
        screen_anchor = evaluate(screen_segments, screen_teacher_targets)
        singleton_risks: dict[int, dict[str, float | int]] = {}
        for index in range(len(anchor_layers)):
            with substituted_blocks(anchor, candidate, [index], device):
                singleton_risks[index] = evaluate(
                    screen_segments, screen_teacher_targets
                )

        ranked = sorted(
            singleton_risks,
            key=lambda index: (
                float(singleton_risks[index]["mean_nll"]),
                abs(
                    float(singleton_risks[index]["mean_margin_violation"])
                    - float(screen_anchor["mean_margin_violation"])
                ),
                index,
            ),
        )
        shortlist = sorted(ranked[: min(shortlist_size, len(ranked))])
        pair_risks: dict[tuple[int, int], dict[str, float | int]] = {}
        for left, right in itertools.combinations(shortlist, 2):
            with substituted_blocks(anchor, candidate, [left, right], device):
                pair_risks[(left, right)] = evaluate(
                    screen_segments, screen_teacher_targets
                )
    else:
        screen_anchor = {
            key: value
            for key, value in measurement_cache["screen_anchor_risk"].items()
        }
        singleton_risks = {
            int(index): {key: value for key, value in risk.items()}
            for index, risk in measurement_cache["singleton_risks"].items()
        }
        shortlist = [int(index) for index in measurement_cache["shortlist"]]
        pair_risks = {}
        for key, risk in measurement_cache["pair_risks"].items():
            left, right = (int(value) for value in key.split(","))
            pair_risks[(left, right)] = {
                risk_key: value for risk_key, value in risk.items()
            }
        expected_pairs = set(itertools.combinations(shortlist, 2))
        if set(pair_risks) != expected_pairs:
            raise ValueError("interaction cache does not contain the complete shortlist pair set")
        if len(singleton_risks) != len(anchor_layers):
            raise ValueError("interaction cache singleton count does not match model depth")

    singleton_deltas = {
        index: risk_delta(singleton_risks[index], screen_anchor) for index in shortlist
    }
    pair_interactions: dict[tuple[int, int], dict[str, float]] = {}
    for left, right in itertools.combinations(shortlist, 2):
        pair_interactions[(left, right)] = discrete_pair_interaction(
            pair_risks[(left, right)],
            singleton_risks[left],
            singleton_risks[right],
            screen_anchor,
        )

    predictions = search_quadratic_subsets(
        shortlist,
        screen_anchor,
        singleton_deltas,
        pair_interactions,
        max_set_size=max_set_size,
        beam_width=beam_width,
        min_nll_improvement=min_nll_improvement,
        max_margin_violation_regression=max_margin_violation_regression,
        max_confident_flip_increase=max_confident_flip_increase,
    )

    exact_predictions = stratified_prediction_sample(
        predictions, exact_screen_candidates
    )
    exact_results: list[dict[str, object]] = []
    for prediction in exact_predictions:
        blocks = [int(index) for index in prediction["blocks"]]  # type: ignore[index]
        with substituted_blocks(anchor, candidate, blocks, device):
            exact_risk = evaluate(screen_segments, screen_teacher_targets)
        gate = accept_counterfactual_risk(
            current=screen_anchor,
            proposed=exact_risk,
            min_nll_improvement=min_nll_improvement,
            max_margin_violation_regression=max_margin_violation_regression,
            max_confident_flip_increase=max_confident_flip_increase,
        )
        exact_results.append(
            {
                **prediction,
                "exact_screen_risk": exact_risk,
                "exact_screen_gate": gate,
            }
        )

    screen_safe = [
        item for item in exact_results if bool(item["exact_screen_gate"]["accepted"])  # type: ignore[index]
    ]
    screen_safe.sort(
        key=lambda item: (
            float(item["exact_screen_risk"]["mean_nll"]),  # type: ignore[index]
            len(item["blocks"]),  # type: ignore[arg-type]
            item["blocks"],
        )
    )
    proposed_blocks = (
        [int(index) for index in screen_safe[0]["blocks"]] if screen_safe else []  # type: ignore[index]
    )

    certification_anchor = evaluate(
        certification_segments, certification_teacher_targets
    )
    if proposed_blocks:
        with substituted_blocks(anchor, candidate, proposed_blocks, device):
            certification_proposal = evaluate(
                certification_segments, certification_teacher_targets
            )
        certification_gate = accept_counterfactual_risk(
            current=certification_anchor,
            proposed=certification_proposal,
            min_nll_improvement=min_nll_improvement,
            max_margin_violation_regression=max_margin_violation_regression,
            max_confident_flip_increase=max_confident_flip_increase,
        )
    else:
        certification_proposal = certification_anchor.copy()
        certification_gate = {
            "accepted": False,
            "checks": {"nonempty_screen_candidate": False},
            "deltas": {},
        }
    accepted_blocks = proposed_blocks if certification_gate["accepted"] else []

    negative_interactions = sum(
        1
        for value in pair_interactions.values()
        if float(value["mean_nll"]) < 0.0
    )
    return {
        "method": "counterfactual_interaction_risk_selection",
        "risk_model": (
            "second-order discrete set expansion fitted from singleton and pair "
            "full-model counterfactuals"
        ),
        "screen_anchor_risk": screen_anchor,
        "shortlist": shortlist,
        "singleton_risks": {str(key): value for key, value in singleton_risks.items()},
        "pair_risks": {
            f"{left},{right}": value for (left, right), value in pair_risks.items()
        },
        "pair_interactions": {
            f"{left},{right}": value
            for (left, right), value in pair_interactions.items()
        },
        "negative_nll_interactions": negative_interactions,
        "measured_pair_count": len(pair_interactions),
        "predicted_feasible_count": len(predictions),
        "exact_allocation": "round_robin_across_set_cardinalities",
        "top_predictions": exact_predictions,
        "exact_screen_results": exact_results,
        "proposed_blocks": proposed_blocks,
        "certification_anchor_risk": certification_anchor,
        "certification_proposal_risk": certification_proposal,
        "certification_gate": certification_gate,
        "accepted_blocks": accepted_blocks,
        "empty_set_fallback": not accepted_blocks,
    }


def main() -> None:
    args = parse_args()
    if args.seqlen != 2048:
        raise ValueError("repository protocol requires --seqlen 2048")
    positive_ints = {
        "screen_segments": args.screen_segments,
        "certification_segments": args.certification_segments,
        "shortlist_size": args.shortlist_size,
        "max_set_size": args.max_set_size,
        "beam_width": args.beam_width,
        "exact_screen_candidates": args.exact_screen_candidates,
    }
    invalid = {key: value for key, value in positive_ints.items() if value <= 0}
    if invalid:
        raise ValueError(f"positive integer arguments required: {invalid}")
    if args.min_nll_improvement < 0.0:
        raise ValueError("--min-nll-improvement must be non-negative")
    if args.max_margin_violation_regression < 0.0:
        raise ValueError("--max-margin-violation-regression must be non-negative")
    if args.max_confident_flip_increase < 0:
        raise ValueError("--max-confident-flip-increase must be non-negative")
    if args.anchor_loader != "transformers" or args.candidate_loader != "transformers":
        raise ValueError("CIRS currently saves only same-format Transformers checkpoints")
    output_dir = Path(args.output_dir)
    selection_output = Path(args.selection_output)
    if output_dir.exists() and not args.skip_save_model:
        raise FileExistsError(f"refusing to overwrite output checkpoint: {output_dir}")
    if selection_output.exists():
        raise FileExistsError(f"refusing to overwrite selection output: {selection_output}")

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    encoded = tokenizer(
        "\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    total_segments = args.screen_segments + args.certification_segments
    available = encoded.shape[1] // args.seqlen
    if total_segments > available:
        raise ValueError(
            f"requested {total_segments} validation segments, but only {available} exist"
        )
    segments = [
        encoded[:, index * args.seqlen : (index + 1) * args.seqlen]
        for index in range(total_segments)
    ]
    screen_segments = segments[: args.screen_segments]
    certification_segments = segments[args.screen_segments :]

    started = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    teacher.eval()
    if hasattr(teacher.config, "use_cache"):
        teacher.config.use_cache = False
    teacher_targets = precompute_teacher_targets(teacher, segments, device)
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    anchor, anchor_wrapper = load_checkpoint(
        args.anchor,
        loader=args.anchor_loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    candidate, candidate_wrapper = load_checkpoint(
        args.candidate,
        loader=args.candidate_loader,
        dtype=dtype,
        device=torch.device("cpu"),
        gptq_backend=args.gptq_backend,
    )
    _ = (anchor_wrapper, candidate_wrapper)
    measurement_cache = None
    if args.interaction_cache:
        cache_path = Path(args.interaction_cache)
        measurement_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        expected_identity = {
            "anchor": str(Path(args.anchor).resolve()),
            "candidate": str(Path(args.candidate).resolve()),
            "teacher": str(Path(args.teacher).resolve()),
        }
        for key, expected in expected_identity.items():
            actual = str(Path(str(measurement_cache.get(key))).resolve())
            if actual != expected:
                raise ValueError(
                    f"interaction cache {key} mismatch: expected {expected}, got {actual}"
                )
        if int(measurement_cache.get("seqlen", -1)) != args.seqlen:
            raise ValueError("interaction cache sequence length mismatch")
        if int(measurement_cache.get("screen_segments", -1)) != args.screen_segments:
            raise ValueError("interaction cache screen split mismatch")
        if len(measurement_cache.get("shortlist", [])) != min(
            args.shortlist_size, len(_decoder_layers(anchor))
        ):
            raise ValueError("interaction cache shortlist size mismatch")
    summary = select_interaction_risk_blocks(
        anchor,
        candidate,
        screen_segments,
        teacher_targets[: args.screen_segments],
        certification_segments,
        teacher_targets[args.screen_segments :],
        device=device,
        shortlist_size=args.shortlist_size,
        max_set_size=args.max_set_size,
        beam_width=args.beam_width,
        exact_screen_candidates=args.exact_screen_candidates,
        min_nll_improvement=args.min_nll_improvement,
        max_margin_violation_regression=args.max_margin_violation_regression,
        max_confident_flip_increase=args.max_confident_flip_increase,
        temperature=args.temperature,
        margin_cap=args.margin_cap,
        fragile_threshold=args.fragile_threshold,
        measurement_cache=measurement_cache,
    )

    accepted_blocks = [int(index) for index in summary["accepted_blocks"]]  # type: ignore[index]
    if accepted_blocks:
        anchor_layers = _decoder_layers(anchor)
        candidate_layers = _decoder_layers(candidate)
        for index in accepted_blocks:
            previous = anchor_layers[index]
            anchor_layers[index] = candidate_layers[index].to(device)
            previous.to("cpu")

    if not args.skip_save_model:
        output_dir.mkdir(parents=True)
        anchor.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
    summary.update(
        {
            "anchor": args.anchor,
            "candidate": args.candidate,
            "teacher": args.teacher,
            "screen_split": (
                "wikitext-2-raw-v1:validation"
                f"[0:{args.screen_segments} segments]"
            ),
            "certification_split": (
                "wikitext-2-raw-v1:validation"
                f"[{args.screen_segments}:{total_segments} segments]"
            ),
            "test_metrics_used": False,
            "seqlen": args.seqlen,
            "screen_segments": args.screen_segments,
            "certification_segments": args.certification_segments,
            "shortlist_size": args.shortlist_size,
            "max_set_size": args.max_set_size,
            "beam_width": args.beam_width,
            "exact_screen_candidates": args.exact_screen_candidates,
            "interaction_cache": (
                str(Path(args.interaction_cache).resolve())
                if args.interaction_cache
                else None
            ),
            "gates": {
                "min_nll_improvement": args.min_nll_improvement,
                "max_margin_violation_regression": args.max_margin_violation_regression,
                "max_confident_flip_increase": args.max_confident_flip_increase,
            },
            "trainable_parameters": 0,
            "extra_inference_parameters": 0,
            "checkpoint_saved": not args.skip_save_model,
            "elapsed_seconds": time.time() - started,
        }
    )
    selection_output.parent.mkdir(parents=True, exist_ok=True)
    encoded_summary = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    selection_output.write_text(encoded_summary, encoding="utf-8")
    if not args.skip_save_model:
        (output_dir / "interaction_risk_selection.json").write_text(
            encoded_summary, encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "accepted_blocks": accepted_blocks,
                "empty_set_fallback": not accepted_blocks,
                "negative_nll_interactions": summary["negative_nll_interactions"],
                "measured_pair_count": summary["measured_pair_count"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
