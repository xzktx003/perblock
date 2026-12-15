import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.audit_code_atom_selection import validate_layout
from research_propagation.select_group_conservative_sink_contrast import (
    bf16_code_deltas_for_columns,
    choose_shadow_channels,
    compile_atomic_layout_and_selections,
    conservation_residual_ratio,
    enumerate_row_bundles,
    local_score,
    pair_local_score,
    response_energy_for_selection,
    select_best_negative_per_row,
    selected_metric_sums,
    selections_have_legal_freeze,
    shadow_selectivity_improvement_count,
    sink_baseline_ratio,
)


class TinyPacked(torch.nn.Module):
    def __init__(self, codes):
        super().__init__()
        self.bits = 3
        self.group_size = 128
        self.infeatures = 128
        self.outfeatures = codes.shape[0]
        self.register_buffer("qweight", pack_weight_codes(codes))
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((1, codes.shape[0]), 3), bits=3, packed_words=1))
        self.register_buffer("scales", torch.ones(1, codes.shape[0]))


def test_shadow_channel_uses_same_group_ratio_and_audit_is_not_used_for_freeze():
    first_sum = torch.zeros(1, 128)
    first_sq = torch.zeros(1, 128)
    bg_sum = torch.zeros(1, 128)
    bg_sq = torch.zeros(1, 128)
    # sink j=3.  k=5 has large first-token contrast and tiny background contrast.
    first_sum[0, 3] = 2
    first_sum[0, 5] = -2
    first_sq[0, 3] = 4
    first_sq[0, 5] = 4
    bg_sum[0, 3] = 1
    bg_sum[0, 5] = 1
    bg_sq[0, 3] = 1
    bg_sq[0, 5] = 1
    # k=6 would be worse despite nonzero values.
    first_sum[0, 6] = 1
    first_sq[0, 6] = 1
    bg_sum[0, 6] = -3
    bg_sq[0, 6] = 9
    chosen, ratio = choose_shadow_channels(3, first_sum, first_sq, bg_sum, bg_sq, first_count=1, background_count=1)
    assert chosen == [5]
    assert ratio[0, 5] < ratio[0, 6]


def test_bf16_pair_deltas_enforce_same_group_and_code_boundaries():
    codes = torch.full((2, 128), 4, dtype=torch.long)
    codes[0, 3] = 0
    codes[1, 7] = 7
    module = TinyPacked(codes)
    module.scales = torch.tensor([[0.3125, 0.5]])
    delta = bf16_code_deltas_for_columns(module, 3, 7)
    assert delta["code_a"].tolist() == [0, 4]
    assert delta["code_b"].tolist() == [4, 7]
    assert delta["minus_a"][0].item() == pytest.approx(-0.3125)
    assert delta["plus_b"][1].item() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="W3/G128"):
        bf16_code_deltas_for_columns(module, 3, 127, expected_group_size=64)


def test_enumeration_uses_actual_bf16_deltas_and_strict_conservative_directions():
    codes = torch.full((1, 128), 4, dtype=torch.long)
    module = TinyPacked(codes)
    module.scales = torch.tensor([[0.25]])
    coeffs = {
        "pair_jj": torch.tensor([2.0]),
        "pair_kk": torch.tensor([2.0]),
        "pair_jk": torch.tensor([-2.0]),
        "pair_bj": torch.tensor([3.0]),
        "pair_bk": torch.tensor([-3.0]),
        "sink_a": torch.tensor(2.0),
        "sink_b": torch.tensor([3.0]),
    }
    rows, bounds = enumerate_row_bundles("model.layers.0.self_attn.v_proj", module, 3, 5, coeffs)
    assert bounds == {"start": 0, "stop": 8}
    gcsc = [row for row in rows if row["rule_family"] == "gcsc_conservative_pair"]
    assert [row["directions"] for row in gcsc] == [[-1, 1], [1, -1]]
    assert gcsc[1]["deltas"] == [pytest.approx(0.25), pytest.approx(-0.25)]
    assert gcsc[1]["construction_score"] == pytest.approx(float(pair_local_score(2.0, 2.0, -2.0, 3.0, -3.0, 0.25, -0.25)))
    assert gcsc[1]["group_sum_error"] == pytest.approx(0.0)


def test_selection_requires_fixed_budget_negative_unique_rows_and_codes():
    rows = [
        {"global_id": 0, "rule_family": "gcsc_conservative_pair", "module": "m0", "row": 0, "indices": [1, 2], "construction_score": -2.0, "group_sum_error": 0.0},
        {"global_id": 1, "rule_family": "gcsc_conservative_pair", "module": "m0", "row": 0, "indices": [1, 3], "construction_score": -3.0, "group_sum_error": 0.0},
        {"global_id": 2, "rule_family": "gcsc_conservative_pair", "module": "m0", "row": 1, "indices": [4, 5], "construction_score": -1.0, "group_sum_error": 0.0},
        {"global_id": 3, "rule_family": "gcsc_conservative_pair", "module": "m0", "row": 2, "indices": [6, 7], "construction_score": 0.0, "group_sum_error": 0.0},
    ]
    selected = select_best_negative_per_row(rows, "gcsc_conservative_pair", 2)
    assert selected == [1, 2]
    rows_by_id = {row["global_id"]: row for row in rows}
    assert selections_have_legal_freeze(rows_by_id, selected, max_codes=4, pair=True)["unique_rows"] == 2
    with pytest.raises(ValueError, match="fewer"):
        select_best_negative_per_row(rows, "gcsc_conservative_pair", 3)
    with pytest.raises(ValueError, match="same output row"):
        selections_have_legal_freeze(rows_by_id, [0, 1], max_codes=4, pair=True)


def test_compile_atomic_layout_expands_bundles_to_replayable_atom_ids():
    rows_by_id = {
        0: {"global_id": 0, "module": "model.layers.0.self_attn.v_proj", "row": 0, "indices": [10, 11], "directions": [1, -1], "deltas": [0.25, -0.25], "construction_score": -1.0},
        1: {"global_id": 1, "module": "model.layers.0.self_attn.v_proj", "row": 1, "indices": [12, 13], "directions": [-1, 1], "deltas": [-0.25, 0.25], "construction_score": -0.9},
        2: {"global_id": 2, "module": "model.layers.0.self_attn.v_proj", "row": 2, "indices": [14], "directions": [1], "deltas": [0.25], "construction_score": -0.8},
        3: {"global_id": 3, "module": "model.layers.1.self_attn.v_proj", "row": 0, "indices": [20], "directions": [-1], "deltas": [-0.5], "construction_score": -0.7},
    }
    bundle_selections = {
        "gcsc_conservative_pair": {"global_ids": [0, 1], "rule": "pair"},
        "same_shadow_unconstrained_pair": {"global_ids": [0, 1], "rule": "pair-control"},
        "local_sink_single_128": {"global_ids": [2], "rule": "single128"},
        "local_sink_single_256": {"global_ids": [2, 3], "rule": "single256"},
    }
    layout, selections, bundle_ids, details = compile_atomic_layout_and_selections(rows_by_id, bundle_selections)
    validate_layout(layout, atom_count=sum(entry["stop"] - entry["start"] for entry in layout))
    assert len(selections["gcsc_conservative_pair"]["global_ids"]) == 4
    assert len(selections["same_shadow_unconstrained_pair"]["global_ids"]) == 4
    assert len(selections["local_sink_single_128"]["global_ids"]) == 1
    assert len(selections["local_sink_single_256"]["global_ids"]) == 2
    assert bundle_ids["gcsc_conservative_pair"]["bundle_ids"] == [0, 1]
    assert details["gcsc_conservative_pair"][0]["directions"] == [1, -1]


def test_metric_sums_and_background_response_energy_are_rule_shape_aware():
    rows_by_id = {
        0: {"module": "m", "row": 0, "indices": [10, 11], "deltas": [0.25, -0.25], "construction_score": -1.5, "group_sum_error": 0.0},
        1: {"module": "m", "row": 1, "indices": [12], "deltas": [0.25], "construction_score": -0.5, "group_sum_error": 0.25},
    }
    assert selected_metric_sums(rows_by_id, [0, 1])["objective_change"] == pytest.approx(-2.0)
    energy = response_energy_for_selection(
        rows_by_id,
        [0, 1],
        {("m", 0): (4.0, 4.0, -4.0), ("m", 1): (999.0, 999.0, 0.0)},
        {("m", 0): 999.0, ("m", 1): 8.0},
    )
    assert energy == pytest.approx(4.0 * 0.5 * 0.5 + 8.0 * 0.25 * 0.25)


def test_bf16_conservation_gate_uses_registered_ratio_not_abs_sum():
    rows_by_id = {
        0: {"deltas": [0.25, -0.25]},
        1: {"deltas": [0.5, -0.25]},
    }
    assert conservation_residual_ratio(rows_by_id, [0]) == pytest.approx(0.0)
    assert conservation_residual_ratio(rows_by_id, [1]) == pytest.approx((0.25**2) / (0.5**2 + 0.25**2))


def test_shadow_audit_threshold_compares_against_raw_sink_baseline_not_one():
    construction = torch.ones(2, 128)
    audit = torch.ones(2, 128)
    construction[0, 5] = 0.1
    construction[1, 6] = 0.2
    # Layer 0 has ratio 1.2 (> 1) but still improves over raw sink baseline 2.0.
    # Layer 1 has ratio 0.8 (< 1) but fails against raw sink baseline 0.5.
    audit[0, 5] = 1.2
    audit[1, 6] = 0.8
    result = shadow_selectivity_improvement_count(
        construction,
        audit,
        [5, 6],
        3,
        construction_baseline=torch.tensor([1.0, 1.0]),
        audit_baseline=torch.tensor([2.0, 0.5]),
    )
    assert result["improved_layers"] == 1
    assert result["passes_threshold"] is False
    assert result["audit_shadow_ratios"] == pytest.approx([1.2, 0.8])
    assert result["audit_sink_baseline_ratios"] == pytest.approx([2.0, 0.5])


def test_sink_baseline_ratio_uses_raw_sink_energy_counts():
    first_sq = torch.tensor([[4.0, 9.0], [16.0, 1.0]])
    bg_sq = torch.tensor([[20.0, 1.0], [8.0, 1.0]])
    ratio = sink_baseline_ratio(first_sq, bg_sq, 0, first_count=2, background_count=10)
    torch.testing.assert_close(ratio, torch.tensor([1.0, 0.1], dtype=torch.float64))
