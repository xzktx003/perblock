from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation import probe_dcep_tcap_prior as dcep  # noqa: E402


def test_module_event_summaries_count_signed_events_and_concentration() -> None:
    before = {
        "mlp.down_proj": {
            "codes": torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int16),
            "scale": torch.ones(2, 3),
            "shape": [2, 3],
            "transposed_weight_layout": False,
        },
        "self_attn.q_proj": {
            "codes": torch.tensor([[1, 1], [6, 6]], dtype=torch.int16),
            "scale": torch.ones(2, 2),
            "shape": [2, 2],
            "transposed_weight_layout": True,
        },
    }
    after = {
        "mlp.down_proj": {
            "codes": torch.tensor([[1, 1, 1], [3, 5, 5]], dtype=torch.int16),
            "scale": torch.ones(2, 3) * 1.25,
            "shape": [2, 3],
            "transposed_weight_layout": False,
        },
        "self_attn.q_proj": {
            "codes": torch.tensor([[1, 2], [5, 6]], dtype=torch.int16),
            "scale": torch.ones(2, 2) * 0.75,
            "shape": [2, 2],
            "transposed_weight_layout": True,
        },
    }

    rows, stats = dcep._module_event_summaries(before, after)

    assert [row["module"] for row in rows] == ["mlp.down_proj", "self_attn.q_proj"]
    assert rows[0]["code_event_count"] == 3
    assert rows[0]["positive_code_events"] == 2
    assert rows[0]["negative_code_events"] == 1
    assert rows[1]["transposed_weight_layout"] is True
    assert stats["total_code_values"] == pytest.approx(10.0)
    assert stats["code_event_count"] == pytest.approx(5.0)
    assert stats["code_event_fraction"] == pytest.approx(0.5)
    assert stats["module_concentration"] == pytest.approx(3.0 / 5.0)
    assert stats["mean_abs_scale_delta"] == pytest.approx(0.25)


def test_discrete_parameter_delta_replaces_value_step_with_real_code_delta() -> None:
    value = torch.zeros(2, 3)
    scale = torch.zeros(1)
    entries = [
        ("mlp.up_proj.value", "rounding", value),
        ("mlp.up_proj.max_scale", "scale", scale),
    ]
    before = {
        "mlp.up_proj": {
            "codes": torch.tensor([[0, 1, 7], [3, 4, 5]], dtype=torch.int16),
        }
    }
    after = {
        "mlp.up_proj": {
            "codes": torch.tensor([[1, 1, 6], [3, 5, 5]], dtype=torch.int16),
        }
    }
    continuous_delta = {
        "mlp.up_proj.value": torch.full((2, 3), 99.0),
        "mlp.up_proj.max_scale": torch.tensor([0.125]),
    }

    result = dcep._discrete_parameter_delta(entries, before, after, continuous_delta)

    assert torch.equal(
        result["mlp.up_proj.value"],
        torch.tensor([[1, 0, -1], [0, 1, 0]], dtype=torch.float32),
    )
    assert torch.equal(result["mlp.up_proj.max_scale"], torch.tensor([0.125]))


def test_discrete_parameter_delta_rejects_missing_and_shape_mismatched_code_events() -> None:
    entries = [("attn.o_proj.value", "rounding", torch.zeros(2, 2))]

    with pytest.raises(RuntimeError, match="missing quantizer state"):
        dcep._discrete_parameter_delta(entries, {}, {}, {"attn.o_proj.value": torch.zeros(2, 2)})

    with pytest.raises(RuntimeError, match="code event shape mismatch"):
        dcep._discrete_parameter_delta(
            entries,
            {"attn.o_proj": {"codes": torch.zeros(1, 4, dtype=torch.int16)}},
            {"attn.o_proj": {"codes": torch.zeros(1, 4, dtype=torch.int16)}},
            {"attn.o_proj.value": torch.zeros(2, 2)},
        )


def test_linearized_gain_and_sign_agreement_are_deterministic() -> None:
    gradients = {
        "a.value": torch.tensor([1.0, -2.0]),
        "a.max_scale": torch.tensor([0.5]),
    }
    delta = {
        "a.value": torch.tensor([3.0, 4.0]),
        "a.max_scale": torch.tensor([-2.0]),
    }

    # Gain is negative gradient/delta inner product: -(3 - 8 - 1) = 6.
    assert dcep._linearized_gain(gradients, delta) == pytest.approx(6.0)
    assert dcep._sign_agreement([1.0, -2.0, 3.0, 0.0]) == pytest.approx(0.5)
    assert dcep._sign_agreement([]) == pytest.approx(0.0)


def test_run_rejects_existing_output_before_gpu_or_model_work(tmp_path: Path) -> None:
    output = tmp_path / "probe.json"
    output.write_text("{}\n", encoding="utf-8")
    args = Namespace(output=output)

    with pytest.raises(FileExistsError):
        dcep.run(args)
