from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.anchor_code_repair import pack_weight_codes  # noqa: E402
from research_propagation import probe_dcep_lite_prior as probe  # noqa: E402


class FakePackedLinear(torch.nn.Module):
    def __init__(self, codes: torch.Tensor, scales: torch.Tensor):
        super().__init__()
        self.qweight = pack_weight_codes(codes)
        self.qzeros = torch.zeros((1, 1), dtype=torch.int32)
        self.scales = scales
        self.bits = 3
        self.group_size = 4
        self.outfeatures = int(codes.shape[0])
        self.infeatures = int(codes.shape[1])


def test_static_decode_uses_unsigned_codes_and_separate_qzeros(monkeypatch: pytest.MonkeyPatch) -> None:
    codes = torch.arange(64, dtype=torch.int64).reshape(2, 32) % 8
    scales = torch.ones((2, 8), dtype=torch.float32) * 0.5
    anchor = FakePackedLinear(codes, scales)
    source = torch.nn.Linear(32, 2, bias=False)
    with torch.no_grad():
        source.weight.copy_(torch.zeros_like(source.weight))
    monkeypatch.setattr(probe, "unpack_anchor_zero_grid", lambda _module: torch.ones((2, 8)))

    payload, audit = probe.module_payload_from_packed_anchor(
        name="model.layers.0.mlp.down_proj",
        anchor_module=anchor,
        source_module=source,
        activation_summary=torch.ones(32),
        gradient_summary=torch.ones(2),
        bits=3,
        group_size=4,
    )

    assert payload["codes"].min().item() == 0
    assert payload["codes"].max().item() == 7
    assert audit["stored_code_min"] == 0
    assert audit["stored_code_max"] == 7
    # With zero-point 1 and scale .5, anchor weight is .5 * (code - 1).
    expected_delta = -0.5 * (codes.float() - 1.0)
    torch.testing.assert_close(payload["source_anchor_weight_delta"], expected_delta)


def test_group_value_expansion_allows_zero_qzeros() -> None:
    codes = torch.zeros((2, 5), dtype=torch.int64)
    values = torch.tensor([[0.0, 3.0], [1.0, 0.0]])

    expanded = probe._expand_group_values(values, codes=codes, group_size=3)

    torch.testing.assert_close(
        expanded,
        torch.tensor(
            [
                [0.0, 0.0, 0.0, 3.0, 3.0],
                [1.0, 1.0, 1.0, 0.0, 0.0],
            ]
        ),
    )


def test_build_result_ranks_dcep_and_controls_deterministically() -> None:
    def module(score: float) -> dict[str, object]:
        return {
            "module": "proj",
            "codes": torch.tensor([[1]], dtype=torch.int64),
            "scale": torch.ones((1, 1)),
            "activation_summary": torch.ones(1),
            "gradient_summary": torch.ones(1),
            "response_per_code": torch.tensor([[-score]]),
        }

    result = probe.build_result_from_payloads(
        block_payloads={0: [module(1.0)], 1: [module(3.0)], 2: [module(2.0)]},
        block_linear=[0.0, 5.0, 1.0],
        residual_norm=[9.0, 1.0, 3.0],
        cotangent_norm=[1.0, 7.0, 4.0],
        selected_count=2,
        bits=3,
        group_size=1,
        historical_positive_blocks=[1, 2],
    )

    assert result["selected_blocks"] == [1, 2]
    assert result["controls"]["signed_linear"] == [1, 2]
    assert result["controls"]["local_error"] == [0, 2]
    assert result["controls"]["riub_proxy"] == [2, 0]
    assert result["historical_positive_recall_posthoc"]["dcep_lite"]["recall"] == 1.0


def test_cli_defaults_and_registered_shape_guard(tmp_path: Path) -> None:
    args = probe.build_parser().parse_args(
        [
            "--source",
            "source",
            "--anchor",
            "anchor",
            "--output",
            str(tmp_path / "probe.json"),
            "--segments",
            "1",
            "--seqlen",
            "128",
        ]
    )
    assert args.selected_count == 6
    assert args.bits == 3
    assert args.group_size == 128
    with pytest.raises(ValueError, match="4x2048"):
        probe.run_probe(args)


def test_parse_blocks_validates_bounds() -> None:
    assert probe._parse_blocks("2,0,2", 4) == [0, 2]
    with pytest.raises(ValueError, match="within"):
        probe._parse_blocks("4", 4)
