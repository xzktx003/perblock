#!/usr/bin/env python3
"""Candidate-free empirical FP-repair proxy for RAUBA block screening.

For every probed block, this script captures the quantized anchor context on
WikiText-2 train, replaces only that block's boundary activation with the
corresponding original floating-point source block output, and replays the
frozen anchor suffix.  The score is the exact train NLL gain of this empirical
replacement under the captured context.

This is an empirical FP-repair proxy.  It is not a mathematical upper bound and
does not guarantee that a reachable W3 block update can realize the same gain.
The probe never reads validation/test data, never updates quantizer parameters,
never writes a candidate checkpoint, and never packs candidate tensors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(__file__).resolve().parent / "results"
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for _path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0605" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0609" / "scripts",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: E402
    FIXED_REPRODUCIBILITY_SEED,
    REQUIRED_SEQLEN,
    REQUIRED_SEGMENTS,
    _as_hidden,
    _decoder_layers,
    _parse_block_indices,
    capture_layer_contexts,
    require_exactly_one_visible_gpu,
    sha256_tensor,
    suffix_counterfactual_nll,
    tree_detach_to,
)


METHOD = "RAUBA-source-repair-counterfactual-empirical-fp-proxy-gate0"
TASK_DATASET = "wikitext"
TASK_CONFIG = "wikitext-2-raw-v1"
TASK_SPLIT = "train"


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("non-finite NLL gain encountered")
    return sum(values) / len(values)


def aggregate_repair_gains(
    block_rows: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    selected_count: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Rank blocks by exact mean train NLL gain, breaking ties by block index."""

    if selected_count <= 0 or selected_count > len(block_rows):
        raise ValueError("selected_count must be within the number of probed blocks")
    summaries: list[dict[str, Any]] = []
    for block, rows_iter in block_rows.items():
        rows = list(rows_iter)
        if not rows:
            raise ValueError(f"block {block} has no rows")
        gains = [float(row["nll_gain"]) for row in rows]
        anchor_nlls = [float(row["anchor_nll"]) for row in rows]
        repair_nlls = [float(row["counterfactual_nll"]) for row in rows]
        summaries.append(
            {
                "block": int(block),
                "probe_count": len(rows),
                "mean_nll_gain": _mean(gains),
                "mean_anchor_nll": _mean(anchor_nlls),
                "mean_counterfactual_nll": _mean(repair_nlls),
                "ranking_score": _mean(gains),
                "ranking_rule": "mean_train_nll_gain_desc_then_block_asc",
            }
        )
    blocks = sorted(row["block"] for row in summaries)
    if not blocks or blocks != sorted(set(blocks)) or blocks[0] < 0:
        raise ValueError("block rows must contain unique non-negative block indices")
    ranked = sorted(summaries, key=lambda row: (-float(row["ranking_score"]), int(row["block"])))
    selected = [int(row["block"]) for row in ranked[:selected_count]]
    return summaries, selected


def build_audit(*, block_count: int, segments: int) -> dict[str, Any]:
    """Serialize the no-candidate/no-training contract for this probe."""

    if block_count <= 0 or segments <= 0:
        raise ValueError("block_count and segments must be positive")
    return {
        "validation_or_test_used": False,
        "validation_or_test_input": None,
        "task_dataset": TASK_DATASET,
        "task_config": TASK_CONFIG,
        "task_split": TASK_SPLIT,
        "quantizer_update": False,
        "quantizer_update_steps": 0,
        "optimizer_updates_executed": 0,
        "deployable_candidate_training_steps": 0,
        "candidate_checkpoint_written": False,
        "model_checkpoint_written": False,
        "candidate_tensor_packing": False,
        "packed_candidate_tensors_written": False,
        "candidate_free_probe": True,
        "empirical_fp_repair_proxy": True,
        "mathematical_upper_bound": False,
        "reachable_w3_benefit_guarantee": False,
        "anchor_suffix_replays": block_count * segments,
        "exact_anchor_forward_passes": segments,
        "source_block_forward_passes": block_count * segments,
        "frozen_anchor_suffix": True,
    }


def validate_repair_audit(payload: Mapping[str, Any]) -> None:
    audit = payload.get("audit")
    if not isinstance(audit, Mapping):
        raise ValueError("missing audit")
    if payload.get("validation_or_test_input") is not None:
        raise ValueError("probe must not read validation/test input")
    required_false = (
        "validation_or_test_used",
        "quantizer_update",
        "candidate_checkpoint_written",
        "model_checkpoint_written",
        "candidate_tensor_packing",
        "packed_candidate_tensors_written",
        "mathematical_upper_bound",
        "reachable_w3_benefit_guarantee",
    )
    for key in required_false:
        if bool(audit.get(key, True)):
            raise ValueError(f"audit field {key} must be false")
    required_zero = (
        "quantizer_update_steps",
        "optimizer_updates_executed",
        "deployable_candidate_training_steps",
    )
    for key in required_zero:
        if int(audit.get(key, -1)) != 0:
            raise ValueError(f"audit field {key} must be zero")
    if audit.get("task_dataset") != TASK_DATASET or audit.get("task_split") != TASK_SPLIT:
        raise ValueError("only WikiText-2 train is allowed")
    if not bool(audit.get("candidate_free_probe", False)):
        raise ValueError("audit must mark the probe as candidate-free")
    if not bool(audit.get("empirical_fp_repair_proxy", False)):
        raise ValueError("audit must mark the probe as an empirical FP-repair proxy")


def ensure_results_output_path(output: Path) -> Path:
    """Resolve and require an output path under code/research_propagation/results."""

    resolved = output.expanduser().resolve()
    root = RESULTS_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"--output must be under {root}") from exc
    if resolved.exists():
        raise FileExistsError(resolved)
    return resolved


def _load_wikitext_train_segments(tokenizer: Any, *, segments: int, seqlen: int) -> torch.Tensor:
    from datasets import load_dataset

    dataset = load_dataset(TASK_DATASET, TASK_CONFIG, split=TASK_SPLIT)
    if "text" not in dataset.column_names:
        raise ValueError("WikiText-2 train split does not expose a text column")
    ids = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    required = segments * seqlen
    if ids.shape[1] < required:
        raise ValueError(f"not enough WikiText-2 train tokens for {segments}x{seqlen}")
    return ids[:, :required].reshape(segments, seqlen)


@torch.no_grad()
def source_repair_counterfactual_block(
    source_block: torch.nn.Module,
    *,
    anchor_records: Sequence[Mapping[str, Any]],
    anchor: torch.nn.Module,
    block_index: int,
    task_input_ids: Sequence[torch.Tensor],
    anchor_nlls: Sequence[float],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Score FP source-block output inserted at the captured anchor boundary."""

    if len(anchor_records) <= 0 or not (
        len(anchor_records) == len(task_input_ids) == len(anchor_nlls)
    ):
        raise ValueError("source-repair scoring requires matching non-empty folds")
    source_block = source_block.to(device).eval()
    rows = []
    for segment_index, (anchor_record, task_input, anchor_nll) in enumerate(
        zip(anchor_records, task_input_ids, anchor_nlls)
    ):
        task_input_on_device = task_input.to(device)
        anchor_args = tree_detach_to(anchor_record["args"], device)
        anchor_kwargs = tree_detach_to(anchor_record["kwargs"], device)
        replacement = _as_hidden(source_block(*anchor_args, **anchor_kwargs)).detach()
        counterfactual_nll = suffix_counterfactual_nll(
            anchor,
            block_index=block_index,
            replacement_hidden=replacement,
            input_ids=task_input_on_device,
            layer_kwargs=anchor_kwargs,
        )
        rows.append(
            {
                "segment": segment_index,
                "fold": segment_index,
                "anchor_nll": float(anchor_nll),
                "counterfactual_nll": counterfactual_nll,
                "nll_gain": float(anchor_nll) - counterfactual_nll,
                "source_repair": "original_fp_source_block_output_at_anchor_context",
                "quantizer_update_steps": 0,
                "candidate_checkpoint_written": False,
                "candidate_tensor_packing": False,
            }
        )
        del task_input_on_device, anchor_args, anchor_kwargs, replacement
    source_block.to("cpu")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Original FP source model or local path.")
    parser.add_argument("--anchor", required=True, help="Quantized anchor checkpoint.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument("--seqlen", type=int, default=REQUIRED_SEQLEN)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, required=True)
    parser.add_argument(
        "--blocks",
        default=None,
        help="Optional comma-separated decoder block indices to probe (default: all blocks).",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = ensure_results_output_path(args.output)
    if args.segments < 1 or args.segments > REQUIRED_SEGMENTS or args.seqlen != REQUIRED_SEQLEN:
        raise ValueError("source-repair probe requires 1..4 WikiText-2 train segments at seqlen 2048")
    if args.selected_count <= 0:
        raise ValueError("--k must be positive")

    torch.manual_seed(FIXED_REPRODUCIBILITY_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXED_REPRODUCIBILITY_SEED)
    torch.use_deterministic_algorithms(True)
    visible = require_exactly_one_visible_gpu()
    started = time.perf_counter()
    device = torch.device("cuda:0")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    task_segments = _load_wikitext_train_segments(
        tokenizer,
        segments=args.segments,
        seqlen=args.seqlen,
    )
    input_hashes = {"task_segments_sha256": sha256_tensor(task_segments)}

    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    depth = len(_decoder_layers(anchor))
    block_indices = _parse_block_indices(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected count exceeds the number of probed blocks")

    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    if len(_decoder_layers(source)) != depth:
        raise ValueError("source and anchor decoder depths differ")

    torch.cuda.reset_peak_memory_stats()
    anchor_nlls = []
    anchor_contexts = []
    records_payload = [
        {
            "segment": segment_index,
            "task_input_sha256": sha256_tensor(task_segments[segment_index : segment_index + 1]),
            "blocks": [],
        }
        for segment_index in range(args.segments)
    ]
    for segment_index in range(args.segments):
        task_input = task_segments[segment_index : segment_index + 1].to(device)
        anchor_nll, anchor_records = capture_layer_contexts(anchor, task_input)
        anchor_nlls.append(anchor_nll)
        anchor_contexts.append(anchor_records)
        records_payload[segment_index]["anchor_nll"] = anchor_nll
        gc.collect()
        torch.cuda.empty_cache()

    task_inputs = [
        task_segments[segment_index : segment_index + 1]
        for segment_index in range(args.segments)
    ]
    block_rows: dict[int, list[dict[str, Any]]] = {index: [] for index in block_indices}
    for block_index in block_indices:
        rows = source_repair_counterfactual_block(
            source.model.layers[block_index],
            anchor_records=[
                anchor_contexts[segment_index][block_index]
                for segment_index in range(args.segments)
            ],
            anchor=anchor,
            block_index=block_index,
            task_input_ids=task_inputs,
            anchor_nlls=anchor_nlls,
            device=device,
        )
        for segment_index, row in enumerate(rows):
            block_rows[block_index].append(row)
            records_payload[segment_index]["blocks"].append({"block": block_index, **row})
        gc.collect()
        torch.cuda.empty_cache()

    summary, selected = aggregate_repair_gains(
        block_rows,
        selected_count=args.selected_count,
    )
    elapsed = time.perf_counter() - started
    result: dict[str, Any] = {
        "method": METHOD,
        "source": args.source,
        "anchor": args.anchor,
        "candidate_input": None,
        "materialized_candidate_model": None,
        "validation_or_test_input": None,
        "dataset": f"{TASK_DATASET}/{TASK_CONFIG}:{TASK_SPLIT}",
        "configuration": {
            "segments": args.segments,
            "seqlen": args.seqlen,
            "probed_blocks": block_indices,
            "selected_count": args.selected_count,
            "fixed_reproducibility_seed": FIXED_REPRODUCIBILITY_SEED,
            "deterministic_algorithms": True,
            "selection_rule": "rank by exact mean WikiText-2 train NLL gain; ties by block index",
            "proxy_interpretation": "empirical FP-repair proxy only",
        },
        "selected_blocks": selected,
        "physical_gpu": visible,
        "cost": {
            "elapsed_seconds": elapsed,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        },
        "frozen_at_unix": time.time(),
        "input_hashes": input_hashes,
        "audit": build_audit(block_count=len(block_indices), segments=args.segments),
        "source_sha256": {
            Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        },
        "summary": summary,
        "records": records_payload,
        "interpretation": (
            "This result is an empirical FP-repair proxy: it measures train NLL after "
            "replacing one anchor block output with the original FP source block output "
            "at the captured anchor context and replaying the frozen anchor suffix. "
            "It is not a mathematical upper bound and does not guarantee reachable W3 benefit."
        ),
    }
    validate_repair_audit(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(
        json.dumps(
            {
                "selected_blocks": result["selected_blocks"],
                "elapsed_seconds": result["cost"]["elapsed_seconds"],
                "peak_cuda_allocated_bytes": result["cost"]["peak_cuda_allocated_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
