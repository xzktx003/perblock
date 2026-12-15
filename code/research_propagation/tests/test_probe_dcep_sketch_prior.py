from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.anchor_code_repair import pack_weight_codes  # noqa: E402
from research_propagation.compose_gptq_blocks import _pack_zero_codes  # noqa: E402
from research_propagation import probe_dcep_sketch_prior as probe  # noqa: E402


class FakePackedLinear(torch.nn.Module):
    zero_offset = 1

    def __init__(self, codes: torch.Tensor, *, scale: float = 0.5, raw_zero: int = 0):
        super().__init__()
        self.register_buffer("qweight", pack_weight_codes(codes))
        groups = (codes.shape[1] + 3) // 4
        self.register_buffer(
            "qzeros",
            _pack_zero_codes(
                torch.full((groups, codes.shape[0]), raw_zero, dtype=torch.long),
                bits=3,
                packed_words=(codes.shape[0] * 3 + 31) // 32,
            ),
        )
        self.register_buffer("scales", torch.full((groups, codes.shape[0]), scale))
        self.bits = 3
        self.group_size = 4
        self.outfeatures = int(codes.shape[0])
        self.infeatures = int(codes.shape[1])


def test_module_sketch_scores_sampled_packed_anchor_and_records_cost_audit() -> None:
    codes = torch.full((2, 32), 3, dtype=torch.long)
    anchor = FakePackedLinear(codes)
    source = torch.nn.Linear(32, 2, bias=False)
    with torch.no_grad():
        # Anchor dequant is scale * (code - (raw_zero + offset)) = 1.0.
        # Source below anchor asks for negative code moves.
        source.weight.fill_(0.0)

    score, audit = probe.module_sketch_from_packed_anchor(
        name="model.layers.0.mlp.down_proj",
        anchor_module=anchor,
        source_module=source,
        activation_summary=torch.ones(32),
        gradient_summary=torch.ones(2),
        bits=3,
        group_size=4,
        sample_size=5,
        hash_seed=20260922,
        confidence_z=1.0,
    )

    assert score.sample_size == 5
    assert score.population_size == 64
    assert score.sampled_reachable_events == 5
    assert score.estimate > 0
    assert score.cost["full_code_tensors_materialized"] == 0
    assert audit["full_qweight_decode_materialized"] is False
    assert audit["source_weight_sampled_gather_only"] is True
    assert audit["zero_offset_rule"]["raw_qzeros_offset"] == 1
    assert audit["bpw"]["packed_storage_bpw_including_scales_zeros"] > 3.0
    assert len(audit["bpw"]["metadata_fingerprint_sha256"]) == 64


def test_build_result_uses_lcb_ranking_and_matched_controls() -> None:
    def module_score(block: int, estimate: float, se: float) -> object:
        return probe.DcepSketchModuleScore(
            module=f"model.layers.{block}.mlp.down_proj",
            shape=(1, 1),
            sample_size=1,
            population_size=1,
            estimate=estimate,
            standard_error=se,
            lower_confidence_bound=estimate - 1.96 * se,
            upper_confidence_bound=estimate + 1.96 * se,
            sampled_signed_event_gain=estimate,
            sampled_reachable_events=1,
            sampled_blocked_events=0,
            sampled_potential_events=1,
            sampled_positive_reachable_events=1,
            sampled_negative_reachable_events=0,
            stored_code_min=3,
            stored_code_max=3,
            qzero_min=1.0,
            qzero_max=1.0,
            scale_abs_mean_sample=1.0,
            cost={"sampled_coordinates": 1},
        )

    result = probe.build_result_from_module_scores(
        block_module_scores={
            0: [module_score(0, 10.0, 10.0)],
            1: [module_score(1, 5.0, 0.1)],
            2: [module_score(2, 4.0, 0.0)],
        },
        block_linear=[0.0, 7.0, 1.0],
        residual_norm=[9.0, 1.0, 3.0],
        cotangent_norm=[1.0, 7.0, 4.0],
        selected_count=2,
        rank_by="lower_confidence_bound",
        historical_positive_blocks=[1, 2],
    )

    assert result["selected_blocks"] == [1, 2]
    assert result["controls"]["signed_linear"] == [1, 2]
    assert result["controls"]["local_error"] == [0, 2]
    assert result["controls"]["riub_proxy"] == [2, 0]
    assert result["historical_positive_recall_posthoc"]["dcep_sketch"]["recall"] == 1.0


def test_cli_defaults_and_registered_gate_shape_guard(tmp_path: Path) -> None:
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
    assert args.sample_size == 2048
    assert args.rank_by == "lower_confidence_bound"
    with pytest.raises(ValueError, match="4x2048"):
        probe.run_probe(args)


def test_parse_blocks_and_zero_offset_validation() -> None:
    assert probe._parse_blocks("0,2", 3) == [0, 2]
    with pytest.raises(ValueError, match="ascending"):
        probe._parse_blocks("2,0", 3)
    with pytest.raises(ValueError, match="within"):
        probe._parse_blocks("3", 3)
    assert probe.zero_offset_for_module(FakePackedLinear(torch.zeros((1, 32), dtype=torch.long))) == 1
