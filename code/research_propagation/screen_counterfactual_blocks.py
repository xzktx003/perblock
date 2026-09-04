#!/usr/bin/env python3
"""Screen independent quantized-block substitutions on a held-out data subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from research_propagation.select_counterfactual_blocks import (
    _decoder_layers,
    accept_counterfactual_risk,
    mean_nll_teacher_risk,
    load_checkpoint,
    normalize_candidate_block_indices,
    precompute_teacher_targets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--teacher")
    parser.add_argument("--anchor-as-teacher", action="store_true")
    parser.add_argument(
        "--anchor-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument(
        "--candidate-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--screen-segments", type=int, default=8)
    parser.add_argument("--segment-offset", type=int, default=0)
    parser.add_argument("--min-nll-improvement", type=float, default=1e-5)
    parser.add_argument("--max-margin-violation-regression", type=float, default=0.0)
    parser.add_argument("--max-confident-flip-increase", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--margin-cap", type=float, default=4.0)
    parser.add_argument("--fragile-threshold", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    return parser.parse_args()


def screen_blocks_pareto(
    anchor: torch.nn.Module,
    candidate: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    teacher_targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    min_nll_improvement: float,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
    temperature: float,
    margin_cap: float,
    fragile_threshold: float,
) -> dict[str, object]:
    """Independently screen each candidate block against a fixed anchor."""

    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate have different decoder depths")
    block_indices = normalize_candidate_block_indices(None, len(anchor_layers))

    def evaluate(model: torch.nn.Module) -> dict[str, float | int]:
        return mean_nll_teacher_risk(
            model,
            segments,
            teacher_targets,
            device,
            temperature=temperature,
            margin_cap=margin_cap,
            fragile_threshold=fragile_threshold,
        )

    anchor_risk = evaluate(anchor)
    decisions: list[dict[str, object]] = []
    for index in block_indices:
        previous = anchor_layers[index]
        proposal = candidate_layers[index].to(device)
        anchor_layers[index] = proposal
        proposed_risk = evaluate(anchor)
        decision = accept_counterfactual_risk(
            current=anchor_risk,
            proposed=proposed_risk,
            min_nll_improvement=min_nll_improvement,
            max_margin_violation_regression=max_margin_violation_regression,
            max_confident_flip_increase=max_confident_flip_increase,
        )
        anchor_layers[index] = previous
        proposal.to("cpu")
        decisions.append(
            {
                "block_index": index,
                "anchor_risk": anchor_risk,
                "proposed_risk": proposed_risk,
                **decision,
            }
        )

    return {
        "screening_objective": "independent_nll_and_fp_decision_pareto",
        "anchor_risk": anchor_risk,
        "screened_blocks": [
            int(item["block_index"]) for item in decisions if item["accepted"]
        ],
        "evaluated_blocks": block_indices,
        "decisions": decisions,
    }


def main() -> None:
    args = parse_args()
    if args.seqlen != 2048:
        raise ValueError("repository protocol requires --seqlen 2048")
    if args.screen_segments <= 0:
        raise ValueError("--screen-segments must be positive")
    if args.segment_offset < 0:
        raise ValueError("--segment-offset must be non-negative")
    if args.min_nll_improvement < 0:
        raise ValueError("--min-nll-improvement must be non-negative")
    if args.max_margin_violation_regression < 0:
        raise ValueError("--max-margin-violation-regression must be non-negative")
    if args.max_confident_flip_increase < 0:
        raise ValueError("--max-confident-flip-increase must be non-negative")
    if bool(args.teacher) == bool(args.anchor_as_teacher):
        raise ValueError("provide exactly one of --teacher or --anchor-as-teacher")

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
    available = encoded.shape[1] // args.seqlen
    end = args.segment_offset + args.screen_segments
    if end > available:
        raise ValueError(
            f"requested screen segments [{args.segment_offset}, {end}), "
            f"but only {available} are available"
        )
    segments = [
        encoded[:, index * args.seqlen : (index + 1) * args.seqlen]
        for index in range(args.segment_offset, end)
    ]

    started = time.time()
    if args.teacher:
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
    else:
        teacher_targets = None

    anchor, anchor_wrapper = load_checkpoint(
        args.anchor,
        loader=args.anchor_loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    if args.anchor_as_teacher:
        teacher_targets = precompute_teacher_targets(anchor, segments, device)
    if teacher_targets is None:
        raise RuntimeError("teacher targets were not initialized")
    candidate, candidate_wrapper = load_checkpoint(
        args.candidate,
        loader=args.candidate_loader,
        dtype=dtype,
        device=torch.device("cpu"),
        gptq_backend=args.gptq_backend,
    )
    _ = (anchor_wrapper, candidate_wrapper)

    summary = screen_blocks_pareto(
        anchor,
        candidate,
        segments,
        teacher_targets,
        device=device,
        min_nll_improvement=args.min_nll_improvement,
        max_margin_violation_regression=args.max_margin_violation_regression,
        max_confident_flip_increase=args.max_confident_flip_increase,
        temperature=args.temperature,
        margin_cap=args.margin_cap,
        fragile_threshold=args.fragile_threshold,
    )
    summary.update(
        {
            "anchor": args.anchor,
            "candidate": args.candidate,
            "teacher": args.teacher if args.teacher else "frozen_anchor_top2",
            "anchor_loader": args.anchor_loader,
            "candidate_loader": args.candidate_loader,
            "gptq_backend": (
                args.gptq_backend
                if "gptqmodel" in (args.anchor_loader, args.candidate_loader)
                else None
            ),
            "screen_split": "wikitext-2-raw-v1:validation",
            "screen_segment_offset": args.segment_offset,
            "screen_segments": args.screen_segments,
            "screen_tokens": args.screen_segments * (args.seqlen - 1),
            "seqlen": args.seqlen,
            "gates": {
                "min_nll_improvement": args.min_nll_improvement,
                "max_margin_violation_regression": args.max_margin_violation_regression,
                "max_confident_flip_increase": args.max_confident_flip_increase,
            },
            "elapsed_seconds": time.time() - started,
            "test_metrics_used": False,
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
