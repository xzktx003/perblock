#!/usr/bin/env python3
"""Evaluate FP-teacher decision preservation on an independent text split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--margin-cap", type=float, default=4.0)
    parser.add_argument("--fragile-threshold", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def alignment_batch_statistics(
    teacher_top_values: torch.Tensor,
    teacher_top_indices: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    temperature: float,
    margin_cap: float,
    fragile_threshold: float,
    clip_margin_violation: bool = False,
) -> dict[str, float | int]:
    """Return additive decision-alignment statistics for one token batch."""

    if teacher_top_values.shape != teacher_top_indices.shape:
        raise ValueError("teacher top-value/index shapes must match")
    if teacher_top_values.shape[-1] != 2:
        raise ValueError("teacher tensors must contain exactly the top two entries")
    if teacher_top_values.shape[:-1] != student_logits.shape[:-1]:
        raise ValueError("teacher and student token shapes must match")
    if temperature <= 0.0 or margin_cap <= 0.0 or fragile_threshold < 0.0:
        raise ValueError("invalid alignment hyperparameters")

    teacher_index = teacher_top_indices[..., 0]
    teacher_margin = (
        (teacher_top_values[..., 0].float() - teacher_top_values[..., 1].float())
        / temperature
    ).clamp(max=margin_cap)
    student_top_values, student_top_indices = torch.topk(student_logits, k=2, dim=-1)
    student_teacher = student_logits.gather(-1, teacher_index.unsqueeze(-1)).squeeze(-1)
    top_is_teacher = student_top_indices[..., 0].eq(teacher_index)
    student_competitor = torch.where(
        top_is_teacher,
        student_top_values[..., 1],
        student_top_values[..., 0],
    )
    student_margin = (student_teacher.float() - student_competitor.float()) / temperature
    violation = F.relu(teacher_margin - student_margin)
    # Legacy experiments clipped only the teacher margin, leaving this loss
    # unbounded. Opt in explicitly so old caches retain their original meaning.
    if clip_margin_violation:
        violation = violation.clamp(max=margin_cap)
    agreement = top_is_teacher
    fragile = teacher_margin <= fragile_threshold
    confident = ~fragile

    return {
        "tokens": agreement.numel(),
        "agreements": int(agreement.sum()),
        "margin_violation_sum": float(violation.sum()),
        "fragile_tokens": int(fragile.sum()),
        "fragile_agreements": int((agreement & fragile).sum()),
        "confident_tokens": int(confident.sum()),
        "confident_flips": int(((~agreement) & confident).sum()),
        "teacher_margin_sum": float(teacher_margin.sum()),
        "student_margin_sum": float(student_margin.sum()),
    }


def _add_statistics(total: dict[str, float | int], update: dict[str, float | int]) -> None:
    for key, value in update.items():
        total[key] = total.get(key, 0) + value


def main() -> None:
    args = parse_args()
    if args.seqlen != 2048:
        raise ValueError("repository experiment protocol requires --seqlen 2048")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=args.trust_remote_code)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(device)
    student = AutoModelForCausalLM.from_pretrained(
        args.student,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(device)
    for model in (teacher, student):
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
    encoded = tokenizer(
        "\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    segments = min(encoded.shape[1] // args.seqlen, args.max_samples)
    if segments <= 0:
        raise RuntimeError(f"WikiText-2 {args.split} has no complete evaluation segment")

    totals: dict[str, float | int] = {}
    started = time.time()
    with torch.inference_mode():
        for index in range(segments):
            begin = index * args.seqlen
            input_ids = encoded[:, begin : begin + args.seqlen].to(device)
            teacher_logits = teacher(input_ids=input_ids, use_cache=False).logits[:, :-1]
            teacher_top_values, teacher_top_indices = torch.topk(teacher_logits, k=2, dim=-1)
            del teacher_logits
            student_logits = student(input_ids=input_ids, use_cache=False).logits[:, :-1]
            update = alignment_batch_statistics(
                teacher_top_values,
                teacher_top_indices,
                student_logits,
                temperature=args.temperature,
                margin_cap=args.margin_cap,
                fragile_threshold=args.fragile_threshold,
            )
            _add_statistics(totals, update)
            del input_ids, teacher_top_values, teacher_top_indices, student_logits

    tokens = int(totals["tokens"])
    fragile_tokens = int(totals["fragile_tokens"])
    confident_tokens = int(totals["confident_tokens"])
    result: dict[str, Any] = {
        "teacher": args.teacher,
        "student": args.student,
        "dataset": f"wikitext-2-raw-v1:{args.split}",
        "seqlen": args.seqlen,
        "segments": segments,
        "tokens": tokens,
        "temperature": args.temperature,
        "margin_cap": args.margin_cap,
        "fragile_threshold": args.fragile_threshold,
        "top1_agreement": float(totals["agreements"]) / tokens,
        "fragile_top1_agreement": (
            float(totals["fragile_agreements"]) / fragile_tokens
            if fragile_tokens
            else None
        ),
        "confident_flip_rate": (
            float(totals["confident_flips"]) / confident_tokens
            if confident_tokens
            else None
        ),
        "mean_margin_violation": float(totals["margin_violation_sum"]) / tokens,
        "mean_teacher_margin": float(totals["teacher_margin_sum"]) / tokens,
        "mean_student_margin": float(totals["student_margin_sum"]) / tokens,
        "raw_counts": totals,
        "elapsed_seconds": time.time() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
