"""Anchor-referenced finite event continuation (AFEC v2) probe.

AFEC v2 reuses the FHQE construction machinery but scores every candidate
against the deployed anchor output, includes horizon 0, and coalesces virtual
events whose QDQ projection restores the exact initial quantizer state.  The
probe is construction-only: it reads no oracle, validation, or held-out quality
signal before freezing its selected blocks.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from research_propagation.pre_generation_diagnostic import mean_repair_upper_bounds
from research_propagation.probe_exact_reachable_candidates import (
    capture_anchor_cotangents,
    capture_source_contexts,
    tree_detach_to,
)
from research_propagation.probe_finite_horizon_quantizer_events import (
    ETA_MIN_RATIO,
    INVALID_SCORE_SENTINEL,
    PEAK_LR,
    QDQ_DISPLACEMENT_RATIO,
    QDQ_GRID_STEPS,
    QDQ_SAMPLE_COUNT,
    SELECTED_COUNT,
    apply_virtual_direction,
    cumulative_horizon_lrs,
    measure_fold,
    project_wrapped_block_qdq,
    quantizer_parameter_signs,
    require_finite,
    restore_quantizer_parameters,
    select_blocks_with_riub_fallback,
    snapshot_quantizer_parameters,
    stable_direction_from_fold_gradients,
    tensor_sha256,
    wrapped_block_with_imatrix,
)
from research_propagation.probe_option_action_response import sha256_file
from research_propagation.probe_reachable_candidates import matched_riub_blocks
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint


AFEC_METHOD = "AFEC-anchor-referenced-event-continuation-v2"
AFEC_HORIZONS = (0, 1, 8, 25, 50)


def cumulative_afec_horizon_lrs(
    horizons: tuple[int, ...] = AFEC_HORIZONS,
    *,
    steps: int = 50,
    peak_lr: float = PEAK_LR,
    eta_min_ratio: float = ETA_MIN_RATIO,
) -> dict[int, float]:
    """Return cumulative cosine LR by horizon, with horizon 0 mapped to 0."""

    positives = tuple(horizon for horizon in horizons if horizon > 0)
    positive_lrs = cumulative_horizon_lrs(positives, steps=steps, peak_lr=peak_lr, eta_min_ratio=eta_min_ratio) if positives else {}
    result: dict[int, float] = {}
    for horizon in horizons:
        if horizon < 0 or horizon > steps:
            raise ValueError("horizon outside LR schedule")
        result[int(horizon)] = 0.0 if horizon == 0 else float(positive_lrs[int(horizon)])
    return result


def anchor_reference_response(anchor_record: dict[str, Any], *, device: torch.device) -> float:
    """Compute -<anchor_output, cotangent> on the packed anchor context."""

    if "anchor_output" not in anchor_record:
        raise KeyError("anchor_record must contain anchor_output for AFEC reference scoring")
    output = tree_detach_to(anchor_record["anchor_output"], device).float()
    cotangent = tree_detach_to(anchor_record["gradient"], device).float()
    if output.shape != cotangent.shape:
        raise ValueError("anchor output and cotangent shapes differ")
    return require_finite(float((-(output * cotangent).sum()).detach()), name="anchor_reference_response")


def make_afec_row(
    *,
    block: int,
    fold: int,
    horizon: int,
    reconstruction_loss: float,
    candidate_response: float,
    anchor_reference: float,
    h0_reconstruction_loss: float,
    h0_candidate_response: float,
    qdq_projection_count: int,
    reused_h0: bool = False,
) -> dict[str, Any]:
    """Create one fold/horizon AFEC row.

    ``score`` is the total anchor-referenced gain.  ``event_increment`` is kept
    separately to prevent the FHQE-v1 delta from being used as the acquisition
    objective.
    """

    reconstruction = require_finite(reconstruction_loss, name="reconstruction_loss")
    candidate = require_finite(candidate_response, name="candidate_response")
    reference = require_finite(anchor_reference, name="anchor_reference_response")
    h0_reconstruction = require_finite(h0_reconstruction_loss, name="h0_reconstruction_loss")
    h0_response = require_finite(h0_candidate_response, name="h0_candidate_response")
    total_gain = require_finite(candidate - reference, name="total_anchor_gain")
    event_increment = require_finite(candidate - h0_response, name="event_increment")
    return {
        "block": int(block),
        "fold": int(fold),
        "horizon": int(horizon),
        "reconstruction_loss": reconstruction,
        "candidate_response": candidate,
        "anchor_reference_response": reference,
        "score": total_gain,
        "total_anchor_gain": total_gain,
        "event_increment": event_increment,
        "delta_reconstruction": require_finite(h0_reconstruction - reconstruction, name="delta_reconstruction"),
        "relative_to_h0_reconstruction_delta": require_finite(reconstruction - h0_reconstruction, name="relative_to_h0_reconstruction_delta"),
        "qdq_projection_count": int(qdq_projection_count),
        "reused_h0": bool(reused_h0),
    }


def choose_afec_horizon_by_reconstruction(rows: list[dict[str, Any]], horizons: tuple[int, ...] = AFEC_HORIZONS) -> int:
    """Select the horizon with smallest mean Huber reconstruction loss."""

    if not rows:
        raise ValueError("nonempty horizon rows required")
    means = {}
    for horizon in horizons:
        values = [require_finite(row["reconstruction_loss"], name=f"horizon_{horizon}_reconstruction") for row in rows if int(row["horizon"]) == int(horizon)]
        if not values:
            raise ValueError(f"missing reconstruction rows for horizon {horizon}")
        means[int(horizon)] = sum(values) / len(values)
    return min(means, key=lambda horizon: (means[horizon], horizon))


def afec_score_for_selected_horizon(rows: list[dict[str, Any]], selected_horizon: int, *, atol: float = 1.0e-12) -> float:
    """Return min-fold total gain if both folds do not worsen vs h0."""

    h0_by_fold = {int(row["fold"]): row for row in rows if int(row["horizon"]) == 0 and int(row["fold"]) >= 0}
    selected = [row for row in rows if int(row["horizon"]) == int(selected_horizon) and int(row["fold"]) >= 0]
    if not selected:
        raise ValueError("selected horizon has no rows")
    for row in selected:
        fold = int(row["fold"])
        if fold not in h0_by_fold:
            raise ValueError(f"missing h0 row for fold {fold}")
        if require_finite(row["reconstruction_loss"], name="selected reconstruction_loss") > require_finite(h0_by_fold[fold]["reconstruction_loss"], name="h0 reconstruction_loss") + atol:
            return float("-inf")
    return min(require_finite(row["total_anchor_gain"], name="total_anchor_gain") for row in selected)


def all_projection_alphas_zero(qdq_rows: list[dict[str, Any]]) -> bool:
    """True only when every actual QDQ projection result reports alpha == 0."""

    if not qdq_rows:
        return False
    for row in qdq_rows:
        if "alpha" not in row:
            raise KeyError("QDQ projection diagnostic must contain alpha")
    return all(require_finite(row["alpha"], name="projection alpha") == 0.0 for row in qdq_rows)


def validate_qdq_projection(qdq_rows: list[dict[str, Any]], *, ratio: float = QDQ_DISPLACEMENT_RATIO) -> None:
    if not qdq_rows:
        raise RuntimeError("QDQ projection produced no per-layer diagnostics")
    for row in qdq_rows:
        if "alpha" not in row:
            raise KeyError("QDQ projection diagnostic must contain alpha")
        projected_ratio = require_finite(row.get("projected_ratio"), name="projected_ratio")
        require_finite(row["alpha"], name="projection alpha")
        if projected_ratio > ratio + 1.0e-6:
            raise RuntimeError(f"QDQ projection ratio {projected_ratio} exceeds {ratio}")


def reuse_h0_rows_for_horizon(h0_rows: list[dict[str, Any]], *, horizon: int, qdq_projection_count: int) -> list[dict[str, Any]]:
    """Copy measured h0 rows for an alpha-zero virtual horizon."""

    reused = []
    for row in h0_rows:
        if int(row["horizon"]) != 0 or int(row["fold"]) < 0:
            continue
        copied = dict(row)
        copied["horizon"] = int(horizon)
        copied["qdq_projection_count"] = int(qdq_projection_count)
        copied["reused_h0"] = True
        copied["event_increment"] = 0.0
        copied["relative_to_h0_reconstruction_delta"] = 0.0
        copied["delta_reconstruction"] = 0.0
        reused.append(copied)
    if not reused:
        raise ValueError("no h0 rows available for reuse")
    return reused


def assert_finite_afec_rows(block_rows: dict[int, list[dict[str, Any]]]) -> None:
    checked_fields = (
        "reconstruction_loss",
        "candidate_response",
        "anchor_reference_response",
        "score",
        "total_anchor_gain",
        "event_increment",
        "delta_reconstruction",
    )
    for block, rows in block_rows.items():
        for row in rows:
            if int(row.get("fold", -1)) < 0:
                continue
            for field in checked_fields:
                require_finite(row[field], name=f"block_{block}_{field}")


def score_afec_blocks(block_rows: dict[int, list[dict[str, Any]]], riub_order: list[int], *, count: int = SELECTED_COUNT) -> dict[str, Any]:
    per_block = {}
    for block, rows in block_rows.items():
        horizon = choose_afec_horizon_by_reconstruction(rows)
        per_block[int(block)] = {
            "selected_horizon": horizon,
            "score": afec_score_for_selected_horizon(rows, horizon),
        }
    selected = select_blocks_with_riub_fallback({block: row["score"] for block, row in per_block.items()}, riub_order, count=count)
    return {
        "per_block": per_block,
        "selected_blocks": selected["selected_blocks"],
        "afec_blocks": selected.get("fhqe_blocks", []),
        "fallback_blocks": selected["fallback_blocks"],
        "fallback_count": selected["fallback_count"],
        "riub_fallback_count": selected["riub_fallback_count"],
    }


def afec_block_summary_rows(
    per_block: dict[int, dict[str, Any]],
    riub_values: list[float],
    local_error_values: dict[int, float],
    reconstruction_norm_values: dict[int, float],
) -> list[dict[str, Any]]:
    rows = []
    for block in range(len(riub_values)):
        score = float(per_block.get(block, {}).get("score", float("-inf")))
        valid = math.isfinite(score) and score > 0.0
        rows.append({
            "block": block,
            "acquisition_score": score if valid else INVALID_SCORE_SENTINEL,
            "afec_score_invalid": not valid,
            "selected_horizon": per_block.get(block, {}).get("selected_horizon"),
            "repair_upper_bound_mean": float(riub_values[block]),
            "reconstruction_norm_mean": float(reconstruction_norm_values.get(block, local_error_values.get(block, 0.0))),
            "local_error_mse": float(local_error_values.get(block, 0.0)),
        })
    return rows


def build_afec_summary_payload(
    *,
    selected: dict[str, Any],
    rows: list[dict[str, Any]],
    elapsed_seconds: float,
    configuration: dict[str, Any] | None = None,
    audit_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "method": AFEC_METHOD,
        "configuration": {"selected_count": SELECTED_COUNT, **(configuration or {})},
        "selected_blocks": [int(block) for block in selected["selected_blocks"]],
        "selection": {
            "selected_blocks": [int(block) for block in selected["selected_blocks"]],
            "afec_blocks": [int(block) for block in selected.get("afec_blocks", [])],
            "riub_fallback_blocks": [int(block) for block in selected.get("fallback_blocks", [])],
            "riub_fallback_count": int(selected.get("riub_fallback_count", selected.get("fallback_count", 0))),
        },
        "elapsed_seconds": float(elapsed_seconds),
        "audit": {
            "optimizer_updates_executed": 0,
            "model_checkpoint_written": False,
            **(audit_extra or {}),
        },
        "validation_or_test_input": None,
        "summary": rows,
    }


def afec_rows_for_projected_horizon(
    block: torch.nn.Module,
    source_contexts: list[Any],
    anchor_contexts: list[Any],
    *,
    block_index: int,
    horizon: int,
    qdq_rows: list[dict[str, Any]],
    h0_rows: list[dict[str, Any]],
    baselines: list[dict[str, float]],
    device: torch.device,
    measure_fn: Any = measure_fold,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Measure a virtual horizon, or reuse h0 when projection is identity."""

    if all_projection_alphas_zero(qdq_rows):
        return reuse_h0_rows_for_horizon(h0_rows, horizon=horizon, qdq_projection_count=len(qdq_rows)), {
            "virtual_source_forward": 0,
            "virtual_anchor_forward": 0,
            "zero_projection_skipped_fold_evaluations": 2,
            "zero_projection_skipped_horizons": 1,
            "nonzero_virtual_horizons": 0,
        }
    rows = []
    for fold in (0, 1):
        result = measure_fn(block, source_contexts[fold][block_index], anchor_contexts[fold][block_index], device=device, create_graph=False)
        reconstruction = require_finite(result["reconstruction_loss"], name="virtual reconstruction_loss")
        candidate = require_finite(result["consumer_response"], name="virtual candidate_response")
        rows.append(make_afec_row(
            block=block_index,
            fold=fold,
            horizon=horizon,
            reconstruction_loss=reconstruction,
            candidate_response=candidate,
            anchor_reference=baselines[fold]["anchor_reference_response"],
            h0_reconstruction_loss=baselines[fold]["reconstruction_loss"],
            h0_candidate_response=baselines[fold]["candidate_response"],
            qdq_projection_count=len(qdq_rows),
        ))
    return rows, {
        "virtual_source_forward": 2,
        "virtual_anchor_forward": 2,
        "zero_projection_skipped_fold_evaluations": 0,
        "zero_projection_skipped_horizons": 0,
        "nonzero_virtual_horizons": 1,
    }


def _measure_afec_h0_rows(
    block: torch.nn.Module,
    source_contexts: list[Any],
    anchor_contexts: list[Any],
    *,
    block_index: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, torch.Tensor]], list[dict[str, float]]]:
    h0_rows = []
    fold_grads = []
    baselines = []
    for fold in (0, 1):
        result = measure_fold(block, source_contexts[fold][block_index], anchor_contexts[fold][block_index], device=device, create_graph=True)
        signs = quantizer_parameter_signs(block, result["reconstruction_tensor"])
        reference = anchor_reference_response(anchor_contexts[fold][block_index], device=device)
        reconstruction = require_finite(result["reconstruction_loss"], name="h0 reconstruction_loss")
        candidate = require_finite(result["consumer_response"], name="h0 candidate_response")
        row = make_afec_row(
            block=block_index,
            fold=fold,
            horizon=0,
            reconstruction_loss=reconstruction,
            candidate_response=candidate,
            anchor_reference=reference,
            h0_reconstruction_loss=reconstruction,
            h0_candidate_response=candidate,
            qdq_projection_count=0,
        )
        fold_grads.append(signs)
        baselines.append({
            "reconstruction_loss": reconstruction,
            "candidate_response": candidate,
            "anchor_reference_response": reference,
        })
        h0_rows.append(row)
        del result
    return h0_rows, fold_grads, baselines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--riub-diagnostic", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    parser.add_argument("--save-autograd-on-cpu", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")

    started = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()

    source = AutoModelForCausalLM.from_pretrained(args.source_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    input_ids = load_wiki_train_segments(str(args.anchor), segments=2, seqlen=2048)
    construction_input_sha256 = tensor_sha256(input_ids)
    source_contexts = [capture_source_contexts(source, row.unsqueeze(0).to(device)) for row in input_ids]
    source.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    anchor, _wrapper = load_checkpoint(str(args.anchor), loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    anchor.eval()
    anchor_contexts = []
    nll = []
    for row in input_ids:
        saved_tensor_context = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.save_autograd_on_cpu else nullcontext()
        with saved_tensor_context:
            loss, records = capture_anchor_cotangents(anchor, row.unsqueeze(0).to(device))
        anchor_contexts.append(records)
        nll.append(loss)

    depth = len(source.model.layers)
    riub_json = json.loads(args.riub_diagnostic.read_text())
    riub_values = mean_repair_upper_bounds(riub_json["records"])
    if len(riub_values) != depth:
        raise ValueError("RIUB diagnostic depth does not match model depth")
    riub = matched_riub_blocks(args.riub_diagnostic, SELECTED_COUNT, depth)
    horizon_lrs = cumulative_afec_horizon_lrs()

    block_rows: dict[int, list[dict[str, Any]]] = {}
    metrics: dict[str, torch.Tensor] = {}
    local_error_values: dict[int, float] = {}
    reconstruction_norm_values: dict[int, float] = {}
    projection_failures = []
    counts = {
        "anchor_backward": 2,
        "full_source_forward": 2,
        "block_imatrix_forward": depth * 2,
        "block_gradient_forward_vjp": depth * 2,
        "baseline_source_forward": 0,
        "baseline_anchor_forward": 0,
        "virtual_source_forward": 0,
        "virtual_anchor_forward": 0,
        "zero_projection_skipped_fold_evaluations": 0,
        "zero_projection_skipped_horizons": 0,
        "nonzero_virtual_horizons": 0,
    }

    for block_index, source_block in enumerate(source.model.layers):
        block_started = time.perf_counter()
        fold_records = [source_contexts[0][block_index], source_contexts[1][block_index]]
        block = wrapped_block_with_imatrix(source_block, fold_records, device=device)
        base = snapshot_quantizer_parameters(block)

        restore_quantizer_parameters(block, base)
        h0_rows, fold_grads, baselines = _measure_afec_h0_rows(
            block,
            source_contexts,
            anchor_contexts,
            block_index=block_index,
            device=device,
        )
        counts["baseline_source_forward"] += 2
        counts["baseline_anchor_forward"] += 2
        block_rows[block_index] = list(h0_rows)
        local_error_values[block_index] = sum(row["reconstruction_loss"] for row in h0_rows) / 2.0
        reconstruction_norm_values[block_index] = math.sqrt(max(local_error_values[block_index], 0.0))
        direction = stable_direction_from_fold_gradients(fold_grads[0], fold_grads[1])
        del fold_grads

        for horizon, alpha in horizon_lrs.items():
            if horizon == 0:
                continue
            restore_quantizer_parameters(block, base)
            apply_virtual_direction(block, base, direction, alpha)
            qdq = project_wrapped_block_qdq(block)
            try:
                validate_qdq_projection(qdq)
            except RuntimeError as exc:
                projection_failures.append({"block": block_index, "horizon": horizon, "error": str(exc)})
            if all_projection_alphas_zero(qdq):
                restore_quantizer_parameters(block, base)
            rows, horizon_counts = afec_rows_for_projected_horizon(
                block,
                source_contexts,
                anchor_contexts,
                block_index=block_index,
                horizon=horizon,
                qdq_rows=qdq,
                h0_rows=h0_rows,
                baselines=baselines,
                device=device,
            )
            block_rows[block_index].extend(rows)
            for key, value in horizon_counts.items():
                counts[key] += value
        metrics[f"block_{block_index}_direction_nonzero"] = torch.tensor([sum(int((value != 0).sum()) for value in direction.values())], dtype=torch.long)
        block_rows[block_index].append({
            "block": block_index,
            "fold": -1,
            "horizon": -1,
            "block_seconds": time.perf_counter() - block_started,
            "reconstruction_loss": 0.0,
            "candidate_response": 0.0,
            "anchor_reference_response": 0.0,
            "score": 0.0,
            "total_anchor_gain": 0.0,
            "event_increment": 0.0,
            "delta_reconstruction": 0.0,
        })
        del block
        torch.cuda.empty_cache()

    if projection_failures:
        raise RuntimeError(f"QDQ projection hard failure before freeze: {projection_failures[:5]}")
    assert_finite_afec_rows(block_rows)
    scored = score_afec_blocks({block: [row for row in rows if int(row["horizon"]) in AFEC_HORIZONS] for block, rows in block_rows.items()}, riub)

    args.output.mkdir(parents=True)
    save_file(metrics, str(args.output / "metrics.safetensors"))
    rows = afec_block_summary_rows(scored["per_block"], riub_values, local_error_values, reconstruction_norm_values)
    elapsed = time.perf_counter() - started
    payload = build_afec_summary_payload(
        selected=scored,
        rows=rows,
        elapsed_seconds=elapsed,
        configuration={
            "horizons": list(AFEC_HORIZONS),
            "qdq_projection": {"ratio": QDQ_DISPLACEMENT_RATIO, "sample_count": QDQ_SAMPLE_COUNT, "grid_steps": QDQ_GRID_STEPS},
        },
        audit_extra={
            "source_model": str(args.source_model),
            "anchor": str(args.anchor),
            "source_config_sha256": sha256_file(args.source_model / "config.json"),
            "anchor_config_sha256": sha256_file(args.anchor / "config.json") if (args.anchor / "config.json").is_file() else None,
            "source_sha256": sha256_file(Path(__file__)),
            "construction_segments": [0, 1],
            "construction_input_sha256": construction_input_sha256,
            "candidate_checkpoints": 0,
            "training_updates": 0,
            "projection_failures": projection_failures,
            "initial_anchor_nll": nll,
            "counts": counts,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "physical_gpu": visible,
            "gpu_count": torch.cuda.device_count(),
            "saved_autograd_tensors_on_cpu": args.save_autograd_on_cpu,
        },
    )
    debug_payload = {
        "protocol": {
            "scope": "AFEC v2 construction-only top6 freeze; no oracle or heldout quality input read",
            "source_model": str(args.source_model),
            "anchor": str(args.anchor),
            "source_config_sha256": sha256_file(args.source_model / "config.json"),
            "anchor_config_sha256": sha256_file(args.anchor / "config.json") if (args.anchor / "config.json").is_file() else None,
            "source_sha256": sha256_file(Path(__file__)),
            "construction_segments": [0, 1],
            "horizons": list(AFEC_HORIZONS),
            "qdq_projection": {"ratio": QDQ_DISPLACEMENT_RATIO, "sample_count": QDQ_SAMPLE_COUNT, "grid_steps": QDQ_GRID_STEPS},
        },
        "selection": scored,
        "projection_failures": projection_failures,
        "block_rows": block_rows,
        "counts": counts,
        "timing_seconds": {"total": elapsed},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    (args.output / "debug_details.json").write_text(json.dumps(debug_payload, indent=2) + "\n", encoding="utf-8")
    receipt = {
        "scope": "AFEC v2 construction-only top6 freeze; no oracle or heldout quality input read",
        "method": AFEC_METHOD,
        "summary_sha256": sha256_file(args.output / "summary.json"),
        "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        "fallback_count": scored["riub_fallback_count"],
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "summary"}, indent=2))


if __name__ == "__main__":
    main()
