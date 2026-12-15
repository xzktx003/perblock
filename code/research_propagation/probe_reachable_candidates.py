#!/usr/bin/env python3
"""Calibration-only QRCA probe over AutoRound's real W3 trainable variables.

This program performs forward/backward probes but deliberately suppresses every
optimizer update and writes no model checkpoint.  For each decoder block it
measures whether the candidate generator's reconstruction gradient agrees with
a frozen consumer/logit-lens gradient in the space of AutoRound rounding and
clipping/scale parameters.  Candidate identities are frozen in the output JSON
before any expensive sparse-candidate training is launched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0605" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0609" / "scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from auto_round import AutoRound  # noqa: E402
from research_propagation.quantize_consumer_projected import (  # noqa: E402
    _distribution_loss,
    configure_determinism,
)
from research_propagation.reachable_candidate_acquisition import (  # noqa: E402
    aggregate_probe_rows,
    reachable_gradient_agreement,
    select_reachable_blocks,
)
from research_propagation.pre_generation_diagnostic import (  # noqa: E402
    mean_repair_upper_bounds,
)
from hidden_losses import compute_hidden_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--riub-diagnostic", type=Path)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--nsamples", type=int, default=16)
    parser.add_argument("--probe-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--selected-count", type=int, default=8)
    parser.add_argument("--rounding-radius", type=float, default=0.10)
    parser.add_argument("--scale-radius", type=float, default=0.10)
    parser.add_argument("--uncertainty-scale", type=float, default=1.0)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def trainable_quantizer_entries(block) -> list[tuple[str, str, torch.Tensor]]:
    """Return stable (module.key, group, parameter) entries from wrapped block."""

    entries: list[tuple[str, str, torch.Tensor]] = []
    seen: set[int] = set()
    for module_name, module in block.named_modules():
        for key, parameter in getattr(module, "params", {}).items():
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            group = "scale" if "min" in key or "max" in key else "rounding"
            entries.append((f"{module_name}.{key}".lstrip("."), group, parameter))
    return entries


def matched_riub_blocks(path: Path | None, count: int, depth: int) -> list[int] | None:
    if path is None:
        return None
    diagnostic = json.loads(path.read_text())
    scores = mean_repair_upper_bounds(diagnostic["records"])
    if len(scores) != depth:
        raise ValueError("RIUB diagnostic depth does not match probed model")
    return sorted(sorted(range(depth), key=lambda i: (-scores[i], i))[:count])


def install_probe(compressor, args: argparse.Namespace, raw_rows: dict[str, list[dict]], audit: dict) -> None:
    original_quantize_block = compressor._quantize_block
    runtime = {"block": None, "block_name": None}

    def patched_quantize_block(
        self, block, input_ids, input_others, q_input=None, device="cpu", auto_offload=True
    ):
        previous = dict(runtime)
        runtime["block"] = block
        runtime["block_name"] = getattr(block, "tmp_name", None)
        started = time.perf_counter()
        try:
            return original_quantize_block(
                block, input_ids, input_others, q_input, device, auto_offload
            )
        finally:
            audit.setdefault("blocks", []).append(
                {
                    "block_name": runtime["block_name"],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            runtime.update(previous)

    def patched_get_loss(self, output_q, current_output, indices, _mse_loss, device="cpu"):
        block = runtime["block"]
        block_name = runtime["block_name"]
        if block is None or block_name is None:
            raise RuntimeError("QRCA probe lost active block identity")
        entries = trainable_quantizer_entries(block)
        if not entries:
            raise RuntimeError(f"no trainable quantizer parameters in {block_name}")
        parameters = tuple(entry[2] for entry in entries)
        reconstruction = compute_hidden_loss(
            "huber",
            output_q,
            current_output,
            indices,
            self.attention_mask,
            device,
            gamma_cos=0.0,
            huber_delta=1.0,
            probe_dim=256,
        )
        consumer = _distribution_loss(
            self,
            output_q,
            current_output,
            indices,
            device,
            topk=args.topk,
            temperature=args.temperature,
            lambda_fwd_kl=0.1,
            lambda_margin=0.0,
            margin_cap=4.0,
        )
        reconstruction_gradients = torch.autograd.grad(
            reconstruction,
            parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        consumer_gradients = torch.autograd.grad(
            consumer,
            parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        radii = [
            args.scale_radius if group == "scale" else args.rounding_radius
            for _, group, _ in entries
        ]
        agreement = reachable_gradient_agreement(
            consumer_gradients, reconstruction_gradients, radii
        )
        raw_rows.setdefault(block_name, []).append(
            {
                **agreement.__dict__,
                "consumer_loss": float(consumer.detach()),
                "reconstruction_loss": float(reconstruction.detach()),
                "rounding_parameter_numel": sum(
                    parameter.numel()
                    for _, group, parameter in entries
                    if group == "rounding"
                ),
                "scale_parameter_numel": sum(
                    parameter.numel()
                    for _, group, parameter in entries
                    if group == "scale"
                ),
            }
        )
        # The base loop performs its normal backward for bookkeeping, but the
        # patched step below discards those gradients without changing phi.
        return reconstruction

    def patched_step(self, scaler, optimizer, lr_schedule):
        audit["suppressed_optimizer_steps"] = audit.get("suppressed_optimizer_steps", 0) + 1
        optimizer.zero_grad()
        lr_schedule.step()

    compressor._quantize_block = types.MethodType(patched_quantize_block, compressor)
    compressor._get_loss = types.MethodType(patched_get_loss, compressor)
    compressor._step = types.MethodType(patched_step, compressor)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if torch.cuda.device_count() != 1:
        raise ValueError("QRCA requires exactly one visible GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("CUDA_VISIBLE_DEVICES must name exactly one physical GPU")
    if min(
        args.bits,
        args.group_size,
        args.seqlen,
        args.nsamples,
        args.probe_batches,
        args.batch_size,
        args.selected_count,
    ) <= 0:
        raise ValueError("quantization and probe sizes must be positive")
    if args.nsamples < args.probe_batches * args.batch_size:
        raise ValueError("nsamples must cover every frozen probe batch")
    if min(args.rounding_radius, args.scale_radius) < 0:
        raise ValueError("trust radii must be non-negative")
    configure_determinism(True)
    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False

    started = time.perf_counter()
    compressor = AutoRound(
        args.model,
        scheme=f"W{args.bits}A16",
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        dataset=args.dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.probe_batches,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        lr=1.0 / args.probe_batches,
        minmax_lr=1.0 / args.probe_batches,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        enable_adam=False,
        enable_alg_ext=True,
        quantization_objective="dist_overlap",
        output_distribution_temperature=args.temperature,
        output_distribution_topk=args.topk,
        output_distribution_num_positions=32,
        output_distribution_head_focus_regularization=0.0,
        output_distribution_abnormal_peak_regularization=0.0,
    )
    raw_rows: dict[str, list[dict]] = {}
    audit: dict[str, object] = {
        "optimizer_updates_executed": 0,
        "model_checkpoint_written": False,
    }
    install_probe(compressor, args, raw_rows, audit)
    torch.cuda.reset_peak_memory_stats()
    compressor.quantize()
    elapsed = time.perf_counter() - started

    indexed: dict[int, list[dict]] = {}
    for name, rows in raw_rows.items():
        try:
            index = int(name.rsplit(".", 1)[1])
        except (AttributeError, ValueError) as exc:
            raise RuntimeError(f"unexpected decoder block name: {name}") from exc
        indexed[index] = rows
    depth = len(indexed)
    if sorted(indexed) != list(range(depth)):
        raise RuntimeError("probe did not cover every decoder block exactly once")
    if any(len(rows) != args.probe_batches for rows in indexed.values()):
        raise RuntimeError("probe batch count differs across decoder blocks")
    summaries = [
        dict(
            block=index,
            **aggregate_probe_rows(
                indexed[index], uncertainty_scale=args.uncertainty_scale
            ),
        )
        for index in range(depth)
    ]
    selected = select_reachable_blocks(summaries, args.selected_count)
    riub = matched_riub_blocks(args.riub_diagnostic, args.selected_count, depth)
    source_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(__file__),
            Path(__file__).with_name("reachable_candidate_acquisition.py"),
        )
    }
    result = {
        "method": "QRCA-gradient-agreement-v1",
        "model": str(Path(args.model).resolve()),
        "candidate_input": None,
        "validation_or_test_input": None,
        "dataset": args.dataset,
        "configuration": {
            "bits": args.bits,
            "group_size": args.group_size,
            "seqlen": args.seqlen,
            "nsamples": args.nsamples,
            "probe_batches": args.probe_batches,
            "batch_size": args.batch_size,
            "selected_count": args.selected_count,
            "rounding_radius": args.rounding_radius,
            "scale_radius": args.scale_radius,
            "uncertainty_scale": args.uncertainty_scale,
            "seed": args.seed,
        },
        "selection_rule": (
            "top-K calibration UCB of positive consumer/reconstruction gradient "
            "agreement in actual AutoRound parameter trust geometry"
        ),
        "selected_blocks": selected,
        "matched_controls": {
            "riub": riub,
            "local_error": sorted(
                sorted(
                    summaries,
                    key=lambda row: (
                        -float(row["reconstruction_norm_mean"]),
                        int(row["block"]),
                    ),
                )[: args.selected_count],
                key=lambda row: int(row["block"]),
            ),
            "depth_prefix": list(range(args.selected_count)),
        },
        "physical_gpu": visible,
        "frozen_at_unix": time.time(),
        "elapsed_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "source_sha256": source_hashes,
        "audit": audit,
        "summary": summaries,
        "records": [
            {"block": index, "probes": indexed[index]} for index in range(depth)
        ],
        "interpretation": (
            "Calibration-only first-order acquisition certificate; no optimizer "
            "update, trained candidate, checkpoint, validation metric, or task-test "
            "score was accessed or produced."
        ),
    }
    # Store local-error controls as block identities, not summary dictionaries.
    result["matched_controls"]["local_error"] = [
        int(row["block"]) for row in result["matched_controls"]["local_error"]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "selected_blocks": selected,
                "matched_controls": result["matched_controls"],
                "elapsed_seconds": elapsed,
                "suppressed_optimizer_steps": audit.get("suppressed_optimizer_steps", 0),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
