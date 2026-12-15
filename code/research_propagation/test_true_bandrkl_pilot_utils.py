from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.true_bandrkl_pilot_utils import (  # noqa: E402
    TrueBandRKLPilotConfig,
    arm_dataset,
    band_rkl_loss_from_logits,
    build_provenance,
    build_quantize_command,
    require_single_visible_gpu,
    validate_true_bandrkl_config,
    write_json,
)


def test_bandrkl_loss_has_student_gradient_and_prefers_teacher_match() -> None:
    teacher = torch.tensor([[4.0, 1.0, -2.0, 0.5]])
    matched_student = teacher.clone().requires_grad_(True)
    shifted_student = torch.tensor([[-2.0, 0.5, 4.0, 1.0]], requires_grad=True)

    matched_loss = band_rkl_loss_from_logits(
        teacher, matched_student, topk=2, temperature=0.7, lambda_fwd_kl=0.1
    )
    shifted_loss = band_rkl_loss_from_logits(
        teacher, shifted_student, topk=2, temperature=0.7, lambda_fwd_kl=0.1
    )

    assert matched_loss.item() < shifted_loss.item()
    shifted_loss.backward()
    assert shifted_student.grad is not None
    assert torch.isfinite(shifted_student.grad).all()
    assert teacher.grad is None


def test_protocol_rejects_drift_and_single_gpu_is_enforced() -> None:
    validate_true_bandrkl_config(TrueBandRKLPilotConfig())
    with pytest.raises(ValueError, match="block 28"):
        validate_true_bandrkl_config(TrueBandRKLPilotConfig(block=29))
    with pytest.raises(ValueError, match="W3/G128"):
        validate_true_bandrkl_config(TrueBandRKLPilotConfig(bits=4))
    with pytest.raises(ValueError, match="8 optimizer steps"):
        validate_true_bandrkl_config(TrueBandRKLPilotConfig(iters=16))
    assert require_single_visible_gpu({"CUDA_VISIBLE_DEVICES": "6"}) == "6"
    with pytest.raises(ValueError, match="exactly one visible GPU"):
        require_single_visible_gpu({"CUDA_VISIBLE_DEVICES": "0,1"})


def test_policy_static_commands_use_loq_terminal_block_and_distinct_data(tmp_path: Path) -> None:
    config = TrueBandRKLPilotConfig(
        opqdq_data_root=str(tmp_path / "opqdq_data"),
        output_root=str(tmp_path / "bandrkl"),
    )
    policy_cmd = build_quantize_command(config, "policy")
    static_cmd = build_quantize_command(config, "static")

    assert "--mode" in policy_cmd
    assert policy_cmd[policy_cmd.index("--mode") + 1] == "loq"
    assert policy_cmd[policy_cmd.index("--candidate-blocks") + 1] == "28"
    assert policy_cmd[policy_cmd.index("--last-block") + 1] == "model.layers.28"
    assert policy_cmd[policy_cmd.index("--export-format") + 1] == "auto_gptq"
    assert "--low-gpu-mem-usage" in policy_cmd
    assert "--trust-remote-code" in policy_cmd
    assert str(arm_dataset(config, "policy")) in policy_cmd
    assert str(arm_dataset(config, "static")) in static_cmd
    assert policy_cmd != static_cmd


def test_provenance_is_cirs_ready_and_honest_about_suffix(tmp_path: Path) -> None:
    config = TrueBandRKLPilotConfig(output_root=str(tmp_path))
    provenance = build_provenance(config, "policy", visible_gpu="0")

    assert provenance["method"] == "true_teacher_logit_bandrkl_single_block_quantizer_repair"
    assert provenance["frozen_fp_weights"] is True
    assert provenance["trainable_scope"] == "autoround_rounding_clipping_scale_only"
    assert provenance["gradient_statement"]["flows_through_quantized_block_to_quantizer_parameters"] is True
    assert provenance["gradient_statement"]["flows_through_full_transformer_suffix"] is False
    assert provenance["cirs_ready"]["expected_next_step"].startswith("merge block-28")

    target = tmp_path / "receipt.json"
    write_json(target, provenance)
    restored = json.loads(target.read_text(encoding="utf-8"))
    assert restored["visible_gpu"] == "0"
