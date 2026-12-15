from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from research_propagation import select_functional_majorized_code_repair as fmcr
from research_propagation.audit_code_atom_selection import validate_layout


def test_gershgorin_majorizer_upper_bounds_quadratic_small_matrix():
    weight = torch.tensor([[1.0, 2.0], [-0.5, 1.0]])
    hessian, diag = fmcr.gershgorin_majorizer(weight)
    certificate = fmcr.majorizer_dominance_margin(hessian, diag)
    assert certificate["min_diagonal_dominance_margin"] >= -1e-10
    assert fmcr.min_psd_margin(torch.diag(diag) - hessian) >= -1e-10

    target = torch.tensor([[0.25, -0.5]], dtype=torch.float64)
    response = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    true_change = fmcr.explicit_objective_change(response, target, hessian)
    majorized = float(2 * (-target).matmul(hessian).mul(response).sum() + response.square().mul(diag).sum())
    assert true_change <= majorized + 1e-10


def test_gqa_feature_mapping_repeats_kv_head_into_query_features():
    hslice, cols = fmcr.gqa_feature_slice(kv=1, head_dim=3, heads_per_kv=2)
    assert hslice == slice(2, 4)
    assert cols.tolist() == [6, 7, 8, 9, 10, 11]


def test_best_actions_matrix_search_unique_legal_and_stable_tie():
    a = torch.ones(2, 3, dtype=torch.float64)
    b = torch.tensor([[1.0, 1.0, -1.0], [0.0, 3.0, 2.0]], dtype=torch.float64)
    minus_delta = torch.full((2, 3), -0.5, dtype=torch.float64)
    plus_delta = torch.full((2, 3), 0.5, dtype=torch.float64)
    minus_legal = torch.tensor([[True, True, False], [False, False, False]])
    plus_legal = torch.tensor([[True, True, True], [False, True, True]])

    actions = fmcr.best_actions_for_rule(a, b, minus_legal, plus_legal, minus_delta, plus_delta)
    assert len(actions) == 2
    # Row 0 channels 0/1 tie under + direction; lower channel wins.
    assert actions[0]["row"] == 0
    assert actions[0]["channel"] == 0
    assert actions[0]["direction"] == 1
    # Row 1 only + directions are legal; strongest negative score is channel 1.
    assert actions[1]["row"] == 1
    assert actions[1]["channel"] == 1
    assert actions[1]["direction"] == 1


def test_accumulated_coefficients_match_explicit_full_and_majorized_objectives():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]])
    alpha = torch.tensor([[[[0.75, 0.25], [0.25, 0.75]]]])
    residual = torch.tensor([[[0.5, -0.25], [1.0, 0.75]]])
    hessian = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    diag = hessian.abs().sum(1)
    coeffs = fmcr.init_layer_coeffs(outfeatures=2, infeatures=2)

    fmcr.accumulate_fmcr_coefficients(coeffs, hidden, alpha, residual, hessian, diag, heads_per_kv=1)
    m = torch.matmul(alpha, hidden).double()
    target = torch.matmul(alpha, residual).double()
    ht = target.reshape(-1, 2).matmul(hessian).reshape_as(target)
    delta = torch.tensor(0.125)

    for row in range(2):
        for channel in range(2):
            response = torch.zeros_like(target)
            response[..., row] = m[..., channel] * delta
            expected_majorized = (
                response.square().mul(diag.reshape(1, 1, 1, 2)).sum()
                - 2 * response.mul(ht).sum()
            )
            score = fmcr.action_scores(
                coeffs["postwo_majorized_full_teacher_a"][row, channel],
                coeffs["postwo_majorized_full_teacher_b"][row, channel],
                delta,
            )
            assert torch.allclose(score, expected_majorized)

            expected_pre = ((response - target).square() - target.square()).sum()
            pre_score = fmcr.action_scores(
                coeffs["preo_full_teacher_a"][row, channel],
                coeffs["preo_full_teacher_b"][row, channel],
                delta,
            )
            assert torch.allclose(pre_score, expected_pre)


def test_cross_block_hessian_linear_term_uses_full_target_before_group_slice():
    hidden = torch.tensor([[[1.0], [0.0]]])
    alpha = torch.zeros(1, 2, 1, 2)
    alpha[:, :, :, 0] = 1.0
    residual = torch.zeros(1, 2, 2, 1)
    residual[:, 0, 1, 0] = 3.0  # target only in the other KV/query-head block
    hessian = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
    diag = hessian.abs().sum(1)
    coeffs = fmcr.init_layer_coeffs(outfeatures=2, infeatures=1)

    fmcr.accumulate_layer_coefficients(coeffs, hidden, alpha, residual, hessian, diag, heads_per_kv=1)

    # Action support is KV/head 0, but H couples it to target in KV/head 1.
    assert torch.allclose(coeffs["postwo_majorized_full_teacher_b"][0, 0], torch.tensor(6.0, dtype=torch.float64))
    assert torch.allclose(coeffs["postwo_majorized_full_teacher_b"][1, 0], torch.tensor(3.0, dtype=torch.float64))
    old_style = fmcr.init_layer_coeffs(outfeatures=1, infeatures=1)
    fmcr.accumulate_fmcr_coefficients(
        old_style,
        hidden,
        alpha[:, :1],
        residual[:, :, 0, :],
        hessian[:1, :1],
        diag[:1],
        heads_per_kv=1,
    )
    assert old_style["postwo_majorized_full_teacher_b"][0, 0] == 0


def test_union_layout_deduplicates_shared_physical_actions():
    shared = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 2, "index": 2, "direction": -1, "delta": -0.1}
    unique = {"module": "model.layers.1.self_attn.v_proj", "row": 1, "channel": 3, "index": 7, "direction": 1, "delta": 0.2}
    layout, selections = fmcr.build_union_layout({"a": [shared, unique], "b": [dict(shared)]})
    assert sum(block["stop"] - block["start"] for block in layout) == 2
    assert selections["a"]["global_ids"][0] == selections["b"]["global_ids"][0]


def test_standalone_selection_layout_requires_contiguous_start_stop():
    shared = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 2, "index": 2, "direction": -1, "delta": -0.1}
    unique = {"module": "model.layers.1.self_attn.v_proj", "row": 1, "channel": 3, "index": 7, "direction": 1, "delta": 0.2}
    layout, selections = fmcr.build_union_layout({"a": [shared, unique], "b": [dict(shared), dict(unique)]})
    frozen = {"layout": layout, "selections": selections, "atom_count": 2, "budget": 2}
    loaded = fmcr.load_standalone_selection(frozen)
    assert loaded["atom_count"] == 2
    validate_layout(layout, atom_count=2)
    broken = dict(frozen)
    broken["layout"] = [dict(layout[0], start=1)]
    with pytest.raises(ValueError, match="contiguous"):
        fmcr.load_standalone_selection(broken)


def test_construction_audit_isolation_in_top_selection():
    actions = [
        {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 0, "direction": -1, "score": -1.0},
        {"module": "model.layers.0.self_attn.v_proj", "row": 1, "channel": 0, "direction": -1, "score": -0.5},
        # Audit would prefer this one, but construction score is non-negative and must not enter.
        {"module": "model.layers.0.self_attn.v_proj", "row": 2, "channel": 0, "direction": -1, "score": 0.1, "audit_score": -10.0},
    ]
    selected = fmcr.stable_top_negative_actions(actions, 2)
    assert [item["row"] for item in selected] == [0, 1]


def test_bf16_dequant_weight_uses_packed_codes(monkeypatch):
    module = SimpleNamespace(
        qweight=torch.empty(1),
        qzeros=torch.empty(1, dtype=torch.int32),
        scales=torch.tensor([[0.5], [0.25]]),
        outfeatures=2,
        infeatures=2,
        bits=3,
        group_size=2,
    )
    monkeypatch.setattr(fmcr, "validate_quant_module", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(fmcr, "unpack_weight_codes", lambda _qweight: torch.tensor([[2, 3], [4, 5]]))
    monkeypatch.setattr(fmcr, "_unpack_zero_codes", lambda _qzeros, *, bits, out_features: torch.tensor([[1, 2]]))

    weight = fmcr.dequant_qlinear_weight_bf16(module, expected_group_size=2)
    expected = torch.tensor([[0.0, 0.5], [0.5, 1.0]], dtype=torch.bfloat16)
    assert torch.equal(weight, expected)


def test_o_proj_dequant_verification_on_mock_linear():
    linear = torch.nn.Linear(3, 2, bias=False).to(dtype=torch.bfloat16)
    sample = torch.linspace(-0.5, 0.5, 12).reshape(1, 4, 3).to(torch.bfloat16)
    audit = fmcr.verify_o_proj_dequant(linear, sample, linear.weight.detach().clone(), atol=0.0)
    assert audit["max_abs_error"] == 0.0


def test_explicit_postwo_change_matches_direct_f_linear_objective():
    weight = torch.tensor([[1.0, -0.5], [0.25, 2.0]], dtype=torch.float64)
    hessian = weight.t().matmul(weight)
    response = torch.tensor([[0.2, -0.1], [0.05, 0.3]], dtype=torch.float64)
    target = torch.tensor([[0.1, 0.4], [-0.2, 0.25]], dtype=torch.float64)
    direct = (
        F.linear(response - target, weight).square().sum()
        - F.linear(-target, weight).square().sum()
    )
    assert torch.allclose(torch.tensor(fmcr.explicit_objective_change(response, target, hessian), dtype=torch.float64), direct)
