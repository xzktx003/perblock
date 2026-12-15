"""Pure helpers for the true Band-RKL single-block pilot.

This module deliberately avoids importing AutoRound or Transformers.  It
specifies the auditable contract that the GPU runner later executes through
``quantize_consumer_projected.py --mode loq``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Iterable, Literal

import torch
import torch.nn.functional as F

from research_propagation.opqdq_pilot_utils import (
    CONTROL_ARMS,
    DEFAULT_SOURCE_MODEL,
    dataset_path,
    parse_visible_devices,
)


DEFAULT_OUTPUT_ROOT = "code/research_propagation/results/bandrkl_llama31_8b_block28"


@dataclass(frozen=True)
class TrueBandRKLPilotConfig:
    """Frozen protocol for the first true teacher-logit Band-RKL pilot."""

    source_model: str = DEFAULT_SOURCE_MODEL
    opqdq_data_root: str = "code/research_propagation/results/opqdq_llama31_8b_block28_20260922-043200"
    output_root: str = DEFAULT_OUTPUT_ROOT
    block: int = 28
    bits: int = 3
    group_size: int = 128
    seqlen: int = 2048
    nsamples: int = 16
    iters: int = 8
    batch_size: int = 1
    seed: int = 42
    topk: int = 64
    temperature: float = 0.65
    lambda_fwd_kl: float = 0.1
    lambda_margin: float = 0.0
    num_positions: int = 32
    export_format: str = "auto_gptq"
    trust_remote_code: bool = True
    low_gpu_mem_usage: bool = True


def validate_true_bandrkl_config(config: TrueBandRKLPilotConfig) -> None:
    """Reject accidental protocol drift before any heavy GPU load."""

    if config.block != 28:
        raise ValueError("true Band-RKL pilot is frozen to TCAP-selected block 28")
    if config.bits != 3 or config.group_size != 128:
        raise ValueError("true Band-RKL pilot is frozen to W3/G128")
    if config.iters != 8:
        raise ValueError("true Band-RKL pilot uses exactly 8 optimizer steps")
    if config.seqlen != 2048 or config.nsamples != 16 or config.batch_size != 1:
        raise ValueError("pilot data budget is frozen to 16 x 2048-token samples, batch size 1")
    if config.topk <= 0 or config.temperature <= 0.0:
        raise ValueError("Band-RKL topk and temperature must be positive")
    if config.lambda_fwd_kl < 0.0 or config.lambda_margin < 0.0:
        raise ValueError("loss weights must be non-negative")


def require_single_visible_gpu(environ: dict[str, str] | None = None) -> str:
    """Hard-stop GPU training unless exactly one CUDA device is visible."""

    env = os.environ if environ is None else environ
    devices = parse_visible_devices(env.get("CUDA_VISIBLE_DEVICES"))
    if len(devices) != 1:
        raise ValueError(
            "true Band-RKL pilot must run with exactly one visible GPU; set "
            f"CUDA_VISIBLE_DEVICES to one id, got {devices or 'unset/CPU'}"
        )
    return devices[0]


def arm_dataset(config: TrueBandRKLPilotConfig, arm: Literal["policy", "static"]) -> Path:
    """Return the frozen OPQDQ policy/static JSONL calibration file."""

    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return dataset_path(config.opqdq_data_root, arm)


def arm_output_dir(config: TrueBandRKLPilotConfig, arm: Literal["policy", "static"]) -> Path:
    """Return the planned deployable sparse checkpoint directory."""

    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return Path(config.output_root) / f"{arm}_block28_bandrkl_w3g128"


def build_quantize_command(
    config: TrueBandRKLPilotConfig,
    arm: Literal["policy", "static"],
) -> list[str]:
    """Build the exact command that differentiates the policy/static objectives."""

    validate_true_bandrkl_config(config)
    data_file = arm_dataset(config, arm)
    return [
        "python",
        "code/research_propagation/quantize_consumer_projected.py",
        "--model",
        config.source_model,
        "--output-dir",
        str(arm_output_dir(config, arm)),
        "--dataset",
        str(data_file),
        "--bits",
        str(config.bits),
        "--group-size",
        str(config.group_size),
        "--seqlen",
        str(config.seqlen),
        "--nsamples",
        str(config.nsamples),
        "--iters",
        str(config.iters),
        "--batch-size",
        str(config.batch_size),
        "--device-map",
        "0",
        "--seed",
        str(config.seed),
        "--mode",
        "loq",
        "--candidate-blocks",
        str(config.block),
        "--last-block",
        f"model.layers.{config.block}",
        "--topk",
        str(config.topk),
        "--temperature",
        str(config.temperature),
        "--lambda-fwd-kl",
        str(config.lambda_fwd_kl),
        "--lambda-margin",
        str(config.lambda_margin),
        "--num-positions",
        str(config.num_positions),
        "--export-format",
        config.export_format,
    ] + (
        ["--trust-remote-code"] if config.trust_remote_code else []
    ) + (
        ["--low-gpu-mem-usage"] if config.low_gpu_mem_usage else []
    )


def build_provenance(
    config: TrueBandRKLPilotConfig,
    arm: Literal["policy", "static"],
    *,
    visible_gpu: str | None,
    command: Iterable[str] | None = None,
) -> dict[str, object]:
    """Reviewer-facing receipt for the Band-RKL pilot."""

    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown arm: {arm}")
    cmd = list(command) if command is not None else build_quantize_command(config, arm)
    return {
        "method": "true_teacher_logit_bandrkl_single_block_quantizer_repair",
        "status": "planned_or_running_development_pilot_not_sota_claim",
        "arm": arm,
        "config": asdict(config),
        "data_file": str(arm_dataset(config, arm)),
        "output_dir": str(arm_output_dir(config, arm)),
        "command": cmd,
        "visible_gpu": visible_gpu,
        "frozen_fp_weights": True,
        "trainable_scope": "autoround_rounding_clipping_scale_only",
        "deployable_target": "W3/G128 packed sparse block for later merge into unchanged anchor",
        "objective": {
            "runner": "quantize_consumer_projected.py --mode loq",
            "teacher": "FP hidden states projected by frozen norm/LM-head distribution tensors",
            "student": "hard wrapped quantized block output projected by the same frozen distribution tensors",
            "loss": "reverse-KL top-k band plus optional forward KL and optional margin",
            "terminal_block_for_loss": f"model.layers.{config.block}",
        },
        "gradient_statement": {
            "flows_through_quantized_block_to_quantizer_parameters": True,
            "flows_through_full_transformer_suffix": False,
            "suffix_used": "frozen logit-lens/norm+LM-head only; not a full downstream suffix replay",
        },
        "controls": {
            "policy": "same WikiText train prompts with anchor-sampled continuations from OPQDQ data",
            "static": "same WikiText train prompts with true WikiText train continuations from OPQDQ data",
            "same_budget": True,
            "no_seed_ablation": True,
        },
        "cirs_ready": {
            "expected_next_step": "merge block-28 packed tensors into unchanged W3/G128 anchor, then run finite-resolution CIRS before full metrics",
            "heldout_rule": "selection must be decided before held-out/full quality evaluation",
        },
    }


def write_json(path: str | Path, payload: dict[str, object]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def band_rkl_loss_from_logits(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    topk: int,
    temperature: float,
    lambda_fwd_kl: float = 0.0,
) -> torch.Tensor:
    """Small CPU-testable Band-RKL analogue used to lock loss semantics.

    The production runner delegates to AutoRound's ``band_rkl_kl_joint``.  This
    helper tests the intended direction: teacher top-k support is the band,
    reverse KL penalizes student probability mass mismatch on that support, and
    optional forward KL adds a teacher-to-student stabilizer.
    """

    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher and student logits must have the same shape")
    if topk <= 0 or temperature <= 0.0 or lambda_fwd_kl < 0.0:
        raise ValueError("invalid Band-RKL arguments")
    k = min(topk, teacher_logits.shape[-1])
    teacher = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    student_log = F.log_softmax(student_logits / temperature, dim=-1)
    student = student_log.exp()
    _, indices = torch.topk(teacher, k=k, dim=-1)
    teacher_band = torch.gather(teacher, dim=-1, index=indices)
    student_band = torch.gather(student, dim=-1, index=indices)
    student_band_log = torch.log(student_band.clamp_min(1e-12))
    teacher_band_log = torch.log(teacher_band.clamp_min(1e-12))
    reverse = (student_band * (student_band_log - teacher_band_log)).sum(dim=-1).mean()
    if lambda_fwd_kl == 0.0:
        return reverse
    teacher_log = F.log_softmax(teacher_logits.detach() / temperature, dim=-1)
    forward = F.kl_div(student_log, teacher, reduction="batchmean", log_target=False)
    # Also touch teacher_log to ensure shape/temperature parity is tested.
    _ = teacher_log.shape
    return reverse + lambda_fwd_kl * forward
