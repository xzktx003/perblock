#!/usr/bin/env python3
"""Greedily accept candidate quantized blocks under held-out end-to-end NLL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from research_propagation.evaluate_teacher_alignment import alignment_batch_statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--anchor-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument(
        "--candidate-loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection-output", required=True)
    parser.add_argument(
        "--skip-save-model",
        action="store_true",
        help=(
            "Write only the certification decision. Use this when anchor and "
            "candidate have different packed module formats and a later exporter "
            "will project accepted blocks into one legal deployment format."
        ),
    )
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--selection-segments", type=int, default=32)
    parser.add_argument("--selection-segment-offset", type=int, default=0)
    parser.add_argument(
        "--candidate-blocks-file",
        help=(
            "Optional JSON list, or JSON object with a screened_blocks list, "
            "restricting the blocks evaluated during conditional certification."
        ),
    )
    parser.add_argument("--min-nll-improvement", type=float, default=1e-5)
    parser.add_argument(
        "--teacher",
        help=(
            "Optional FP teacher. When supplied, block acceptance additionally "
            "requires non-regression of teacher-margin risk and confident flips."
        ),
    )
    parser.add_argument(
        "--anchor-as-teacher",
        action="store_true",
        help=(
            "Cache the frozen anchor's top-two decisions before block replacement. "
            "This provides a feasible decision-preservation reference when the FP "
            "teacher cannot fit on the experiment's single GPU."
        ),
    )
    parser.add_argument("--max-margin-violation-regression", type=float, default=0.0)
    parser.add_argument("--max-confident-flip-increase", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--margin-cap", type=float, default=4.0)
    parser.add_argument("--fragile-threshold", type=float, default=1.0)
    parser.add_argument(
        "--selection-mode",
        choices=("conditional_forward", "conditional_reverse", "independent_merge"),
        default="conditional_forward",
        help=(
            "conditional modes score each block against the current accepted model; "
            "independent_merge scores every block against the original anchor and then "
            "merges all independently accepted blocks"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    return parser.parse_args()


def _decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    candidates = (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    )
    for layers in candidates:
        if isinstance(layers, torch.nn.ModuleList):
            return layers
    raise RuntimeError("could not resolve decoder ModuleList")


def load_checkpoint(
    path: str,
    *,
    loader: str,
    dtype: torch.dtype,
    device: torch.device,
    gptq_backend: str,
) -> tuple[torch.nn.Module, object | None]:
    """Load a dense or standard GPTQ checkpoint and retain its native wrapper."""

    wrapper = None
    if loader == "gptqmodel":
        from gptqmodel import GPTQModel

        wrapper = GPTQModel.load(path, device=str(device), backend=gptq_backend)
        model = wrapper.model
    elif loader == "transformers":
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
    else:
        raise ValueError(f"unsupported checkpoint loader: {loader}")
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, wrapper


def normalize_candidate_block_indices(
    candidate_block_indices: Sequence[int] | None,
    depth: int,
) -> list[int]:
    """Validate and normalize an optional candidate-block shortlist."""

    if depth <= 0:
        raise ValueError("decoder depth must be positive")
    if candidate_block_indices is None:
        return list(range(depth))
    normalized = [int(index) for index in candidate_block_indices]
    if len(set(normalized)) != len(normalized):
        raise ValueError("candidate block indices must be unique")
    invalid = [index for index in normalized if index < 0 or index >= depth]
    if invalid:
        raise ValueError(f"candidate block indices out of range for depth {depth}: {invalid}")
    return sorted(normalized)


@torch.inference_mode()
def mean_nll(
    model: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> float:
    total_nll = 0.0
    total_tokens = 0
    for input_ids in segments:
        inputs = input_ids.to(device)
        logits = model(input_ids=inputs, use_cache=False).logits.float()
        labels = inputs[:, 1:].contiguous()
        total_nll += float(
            F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
                labels.view(-1),
                reduction="sum",
            )
        )
        total_tokens += labels.numel()
    return total_nll / total_tokens


def accept_counterfactual_risk(
    *,
    current: dict[str, float | int],
    proposed: dict[str, float | int],
    min_nll_improvement: float,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
) -> dict[str, Any]:
    """Apply an NLL descent gate with optional FP-decision Pareto constraints."""

    nll_improvement = float(current["mean_nll"]) - float(proposed["mean_nll"])
    checks = {"nll": nll_improvement >= min_nll_improvement}
    deltas: dict[str, float | int] = {"nll_improvement": nll_improvement}
    alignment_keys = {"mean_margin_violation", "confident_flips"}
    current_has_alignment = alignment_keys.issubset(current)
    proposed_has_alignment = alignment_keys.issubset(proposed)
    if current_has_alignment != proposed_has_alignment:
        raise ValueError("current and proposed risks must have matching alignment fields")
    if current_has_alignment:
        margin_delta = float(proposed["mean_margin_violation"]) - float(
            current["mean_margin_violation"]
        )
        flip_delta = int(proposed["confident_flips"]) - int(current["confident_flips"])
        deltas.update(
            {
                "mean_margin_violation": margin_delta,
                "confident_flips": flip_delta,
            }
        )
        checks.update(
            {
                "teacher_margin": margin_delta <= max_margin_violation_regression,
                "confident_flips": flip_delta <= max_confident_flip_increase,
            }
        )
    return {"accepted": all(checks.values()), "checks": checks, "deltas": deltas}


@torch.inference_mode()
def precompute_teacher_targets(
    teacher: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Cache only FP top-two logits and indices for the held-out prefixes."""

    targets: list[tuple[torch.Tensor, torch.Tensor]] = []
    for input_ids in segments:
        inputs = input_ids.to(device)
        logits = teacher(input_ids=inputs, use_cache=False).logits[:, :-1]
        values, indices = torch.topk(logits, k=2, dim=-1)
        targets.append((values.cpu(), indices.cpu()))
        del inputs, logits, values, indices
    return targets


@torch.inference_mode()
def mean_nll_teacher_risk(
    model: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    teacher_targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    temperature: float,
    margin_cap: float,
    fragile_threshold: float,
    clip_margin_violation: bool = False,
) -> dict[str, float | int]:
    """Evaluate language-model NLL and FP decision preservation in one pass."""

    if len(segments) != len(teacher_targets):
        raise ValueError("teacher target count must match selection segment count")
    total_nll = 0.0
    total_tokens = 0
    totals: dict[str, float | int] = {}
    for input_ids, (teacher_values, teacher_indices) in zip(
        segments, teacher_targets, strict=True
    ):
        inputs = input_ids.to(device)
        logits = model(input_ids=inputs, use_cache=False).logits.float()
        labels = inputs[:, 1:].contiguous()
        student_logits = logits[:, :-1].contiguous()
        total_nll += float(
            F.cross_entropy(
                student_logits.view(-1, student_logits.shape[-1]),
                labels.view(-1),
                reduction="sum",
            )
        )
        total_tokens += labels.numel()
        update = alignment_batch_statistics(
            teacher_values.to(device),
            teacher_indices.to(device),
            student_logits,
            temperature=temperature,
            margin_cap=margin_cap,
            fragile_threshold=fragile_threshold,
            clip_margin_violation=clip_margin_violation,
        )
        for key, value in update.items():
            totals[key] = totals.get(key, 0) + value
        del inputs, logits, labels, student_logits

    tokens = int(totals["tokens"])
    fragile_tokens = int(totals["fragile_tokens"])
    confident_tokens = int(totals["confident_tokens"])
    return {
        "mean_nll": total_nll / total_tokens,
        "tokens": tokens,
        "top1_agreement": float(totals["agreements"]) / tokens,
        "fragile_top1_agreement": float(totals["fragile_agreements"])
        / fragile_tokens,
        "confident_tokens": confident_tokens,
        "confident_flips": int(totals["confident_flips"]),
        "confident_flip_rate": float(totals["confident_flips"])
        / confident_tokens,
        "mean_margin_violation": float(totals["margin_violation_sum"]) / tokens,
    }


def select_blocks(
    anchor: torch.nn.Module,
    candidate: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    *,
    device: torch.device,
    min_nll_improvement: float,
    selection_mode: str = "conditional_forward",
    candidate_block_indices: Sequence[int] | None = None,
) -> dict[str, object]:
    """Select candidate blocks with conditional or independent counterfactual scores."""

    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate have different decoder depths")
    if selection_mode not in {
        "conditional_forward",
        "conditional_reverse",
        "independent_merge",
    }:
        raise ValueError(f"unsupported selection mode: {selection_mode}")

    initial_nll = mean_nll(anchor, segments, device)
    current_nll = initial_nll
    decisions: list[dict[str, object]] = []
    order = normalize_candidate_block_indices(candidate_block_indices, len(anchor_layers))
    if selection_mode == "conditional_reverse":
        order.reverse()

    for index in order:
        previous = anchor_layers[index]
        proposal = candidate_layers[index].to(device)
        anchor_layers[index] = proposal
        proposed_nll = mean_nll(anchor, segments, device)
        reference_nll = (
            initial_nll if selection_mode == "independent_merge" else current_nll
        )
        improvement = reference_nll - proposed_nll
        accepted = improvement >= min_nll_improvement
        if accepted and selection_mode != "independent_merge":
            previous.to("cpu")
            current_nll = proposed_nll
        else:
            anchor_layers[index] = previous
            proposal.to("cpu")
        decisions.append(
            {
                "block_index": index,
                "nll_before": reference_nll,
                "proposed_nll": proposed_nll,
                "nll_improvement": improvement,
                "accepted": accepted,
            }
        )

    if selection_mode == "independent_merge":
        for item in decisions:
            if not item["accepted"]:
                continue
            index = int(item["block_index"])
            previous = anchor_layers[index]
            anchor_layers[index] = candidate_layers[index].to(device)
            previous.to("cpu")
        current_nll = mean_nll(anchor, segments, device)

    return {
        "selection_mode": selection_mode,
        "evaluation_order": order,
        "initial_nll": initial_nll,
        "final_nll": current_nll,
        "relative_ppl_improvement": 1.0 - math.exp(current_nll) / math.exp(initial_nll),
        "accepted_blocks": [item["block_index"] for item in decisions if item["accepted"]],
        "decisions": decisions,
    }


def select_blocks_pareto(
    anchor: torch.nn.Module,
    candidate: torch.nn.Module,
    segments: Sequence[torch.Tensor],
    teacher_targets: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    min_nll_improvement: float,
    selection_mode: str,
    max_margin_violation_regression: float,
    max_confident_flip_increase: int,
    temperature: float,
    margin_cap: float,
    fragile_threshold: float,
    candidate_block_indices: Sequence[int] | None = None,
    clip_margin_violation: bool = False,
) -> dict[str, object]:
    """Select blocks in the intersection of NLL and FP-decision descent cones."""

    if selection_mode not in {"conditional_forward", "conditional_reverse"}:
        raise ValueError("Pareto selection supports only conditional directions")
    anchor_layers = _decoder_layers(anchor)
    candidate_layers = _decoder_layers(candidate)
    if len(anchor_layers) != len(candidate_layers):
        raise ValueError("anchor and candidate have different decoder depths")

    def evaluate(model: torch.nn.Module) -> dict[str, float | int]:
        return mean_nll_teacher_risk(
            model,
            segments,
            teacher_targets,
            device,
            temperature=temperature,
            margin_cap=margin_cap,
            fragile_threshold=fragile_threshold,
            clip_margin_violation=clip_margin_violation,
        )

    initial_risk = evaluate(anchor)
    current_risk = initial_risk
    decisions: list[dict[str, object]] = []
    order = normalize_candidate_block_indices(candidate_block_indices, len(anchor_layers))
    if selection_mode == "conditional_reverse":
        order.reverse()

    for index in order:
        risk_before = current_risk.copy()
        previous = anchor_layers[index]
        proposal = candidate_layers[index].to(device)
        anchor_layers[index] = proposal
        proposed_risk = evaluate(anchor)
        decision = accept_counterfactual_risk(
            current=current_risk,
            proposed=proposed_risk,
            min_nll_improvement=min_nll_improvement,
            max_margin_violation_regression=max_margin_violation_regression,
            max_confident_flip_increase=max_confident_flip_increase,
        )
        accepted = bool(decision["accepted"])
        if accepted:
            previous.to("cpu")
            current_risk = proposed_risk
        else:
            anchor_layers[index] = previous
            proposal.to("cpu")
        decisions.append(
            {
                "block_index": index,
                "risk_before": risk_before,
                "proposed_risk": proposed_risk,
                **decision,
            }
        )

    initial_nll = float(initial_risk["mean_nll"])
    final_nll = float(current_risk["mean_nll"])
    return {
        "selection_mode": selection_mode,
        "selection_objective": "nll_and_fp_decision_pareto",
        "evaluation_order": order,
        "initial_nll": initial_nll,
        "final_nll": final_nll,
        "relative_ppl_improvement": 1.0 - math.exp(final_nll) / math.exp(initial_nll),
        "initial_risk": initial_risk,
        "final_risk": current_risk,
        "accepted_blocks": [
            item["block_index"] for item in decisions if item["accepted"]
        ],
        "gates": {
            "min_nll_improvement": min_nll_improvement,
            "max_margin_violation_regression": max_margin_violation_regression,
            "max_confident_flip_increase": max_confident_flip_increase,
        },
        "decisions": decisions,
    }


def main() -> None:
    args = parse_args()
    if args.seqlen != 2048:
        raise ValueError("repository protocol requires --seqlen 2048")
    if args.selection_segments <= 0:
        raise ValueError("--selection-segments must be positive")
    if args.selection_segment_offset < 0:
        raise ValueError("--selection-segment-offset must be non-negative")
    if args.min_nll_improvement < 0.0:
        raise ValueError("--min-nll-improvement must be non-negative")
    if args.max_margin_violation_regression < 0.0:
        raise ValueError("--max-margin-violation-regression must be non-negative")
    if args.max_confident_flip_increase < 0:
        raise ValueError("--max-confident-flip-increase must be non-negative")
    if args.teacher and args.selection_mode == "independent_merge":
        raise ValueError("teacher-constrained selection requires a conditional direction")
    if args.teacher and args.anchor_as_teacher:
        raise ValueError("--teacher and --anchor-as-teacher are mutually exclusive")
    if (
        not args.skip_save_model
        and (args.anchor_loader != "transformers" or args.candidate_loader != "transformers")
    ):
        raise ValueError(
            "standard packed checkpoints require --skip-save-model; materialize "
            "accepted blocks with compose_gptq_blocks.py"
        )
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
    count = min(args.selection_segments, max(0, available - args.selection_segment_offset))
    if count != args.selection_segments:
        raise ValueError(
            f"requested {args.selection_segments} segments at offset "
            f"{args.selection_segment_offset}, but only {available} are available"
        )
    segments = [
        encoded[:, index * args.seqlen : (index + 1) * args.seqlen]
        for index in range(
            args.selection_segment_offset,
            args.selection_segment_offset + count,
        )
    ]

    candidate_block_indices = None
    if args.candidate_blocks_file:
        shortlist_payload = json.loads(
            Path(args.candidate_blocks_file).read_text(encoding="utf-8")
        )
        if isinstance(shortlist_payload, dict):
            shortlist_payload = shortlist_payload.get("screened_blocks")
        if not isinstance(shortlist_payload, list):
            raise ValueError(
                "candidate blocks file must contain a JSON list or an object "
                "with a screened_blocks list"
            )
        candidate_block_indices = [int(index) for index in shortlist_payload]

    started = time.time()
    teacher_targets = None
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

    anchor, anchor_wrapper = load_checkpoint(
        args.anchor,
        loader=args.anchor_loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    if args.anchor_as_teacher:
        teacher_targets = precompute_teacher_targets(anchor, segments, device)
    candidate, candidate_wrapper = load_checkpoint(
        args.candidate,
        loader=args.candidate_loader,
        dtype=dtype,
        device=torch.device("cpu"),
        gptq_backend=args.gptq_backend,
    )
    # Native wrappers can own compiled-kernel state; keep them live throughout
    # all counterfactual module swaps.
    _ = (anchor_wrapper, candidate_wrapper)

    if teacher_targets is None:
        summary = select_blocks(
            anchor,
            candidate,
            segments,
            device=device,
            min_nll_improvement=args.min_nll_improvement,
            selection_mode=args.selection_mode,
            candidate_block_indices=candidate_block_indices,
        )
    else:
        summary = select_blocks_pareto(
            anchor,
            candidate,
            segments,
            teacher_targets,
            device=device,
            min_nll_improvement=args.min_nll_improvement,
            selection_mode=args.selection_mode,
            max_margin_violation_regression=args.max_margin_violation_regression,
            max_confident_flip_increase=args.max_confident_flip_increase,
            temperature=args.temperature,
            margin_cap=args.margin_cap,
            fragile_threshold=args.fragile_threshold,
            candidate_block_indices=candidate_block_indices,
        )
    output_dir = Path(args.output_dir)
    if not args.skip_save_model:
        output_dir.mkdir(parents=True, exist_ok=True)
        anchor.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
    summary.update(
        {
            "anchor": args.anchor,
            "candidate": args.candidate,
            "teacher": args.teacher
            or ("frozen_anchor_top2" if args.anchor_as_teacher else None),
            "anchor_loader": args.anchor_loader,
            "candidate_loader": args.candidate_loader,
            "gptq_backend": (
                args.gptq_backend
                if "gptqmodel" in (args.anchor_loader, args.candidate_loader)
                else None
            ),
            "selection_split": "wikitext-2-raw-v1:validation",
            "seqlen": args.seqlen,
            "selection_segments": count,
            "selection_segment_offset": args.selection_segment_offset,
            "selection_tokens": count * (args.seqlen - 1),
            "candidate_blocks_file": args.candidate_blocks_file,
            "min_nll_improvement": args.min_nll_improvement,
            "trainable_parameters": 0,
            "extra_inference_parameters": 0,
            "model_saved": not args.skip_save_model,
            "model_save_policy": (
                "same-format checkpoint saved"
                if not args.skip_save_model
                else "decision only; heterogeneous in-memory modules were not serialized"
            ),
            "elapsed_seconds": time.time() - started,
        }
    )
    selection_output = Path(args.selection_output)
    selection_output.parent.mkdir(parents=True, exist_ok=True)
    selection_output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not args.skip_save_model:
        (output_dir / "counterfactual_selection.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
