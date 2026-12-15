import pytest
import torch
from safetensors.torch import save_file

from research_propagation.probe_causal_lowrank_certificates import (
    BUDGET,
    build_rank_projection_from_records,
    cauchy_intervals,
    exact_fallback_topb,
    interval_audit,
    load_reference_artifacts,
    per_atom_cauchy_intervals,
    residual_squared_norms,
    safe_candidate_mask,
    sink_rank_audit,
    sparse_token_responses,
    stable_topk_smallest,
    token_energy_order,
)


def test_stable_topk_and_exact_fallback_tie_break_by_atom_id():
    scores = torch.tensor([0.0, -1.0, -1.0, -2.0, -1.0])
    assert stable_topk_smallest(scores, 4) == [3, 1, 2, 4]
    mask = torch.tensor([False, True, True, False, True])
    assert exact_fallback_topb(scores, mask, 2) == [1, 2]
    with pytest.raises(ValueError, match="smaller than budget"):
        exact_fallback_topb(scores, mask, 4)


def test_safe_candidate_mask_uses_bth_smallest_upper_bound():
    lower = torch.tensor([-3.0, -2.0, 0.0, 5.0])
    upper = torch.tensor([-1.0, -4.0, -2.0, 6.0])
    with pytest.raises(ValueError, match="lower must be <= upper"):
        safe_candidate_mask(lower, upper, 2)
    lower = torch.tensor([-3.0, -2.0, -2.0, 5.0])
    upper = torch.tensor([-1.0, -1.0, -1.0, 6.0])
    # Stable Bth upper threshold keeps ties by interval rule, not by exact ID.
    mask, threshold = safe_candidate_mask(lower, upper, 2)
    assert threshold == pytest.approx(-1.0)
    assert mask.tolist() == [True, True, True, False]
    generator = torch.Generator().manual_seed(0)
    center = torch.randn(32, generator=generator)
    radius = torch.rand(32, generator=generator)
    mask, threshold = safe_candidate_mask(center - radius, center + radius, 5)
    assert mask.dtype == torch.bool
    assert threshold == pytest.approx(sorted((center + radius).tolist())[4])


def test_cauchy_intervals_cover_reference_scores_with_expected_beta():
    approx = torch.tensor([1.0, -2.0])
    row_sq = torch.tensor([9.0, 16.0])
    col_sq = torch.tensor([25.0, 36.0])
    rows = torch.tensor([0, 1])
    cols = torch.tensor([1, 0])
    deltas = torch.tensor([0.3, -0.6])
    lower, upper, beta = cauchy_intervals(approx, row_sq, col_sq, rows, cols, deltas, segments=3)
    torch.testing.assert_close(beta, torch.tensor([1.8, 4.0], dtype=torch.float64))
    audit = interval_audit(torch.tensor([1.5, -3.5]), lower, upper)
    assert audit["covered"] is True
    assert interval_audit(torch.tensor([3.0, 3.0]), lower, upper)["covered"] is False


def test_per_atom_cauchy_intervals_do_not_reindex_cross_module_local_coordinates():
    approx = torch.zeros(4)
    # These are already per atom for two modules with overlapping local row/col ids.
    per_atom_row = torch.tensor([1.0, 4.0, 9.0, 16.0])
    per_atom_col = torch.tensor([25.0, 36.0, 49.0, 64.0])
    deltas = torch.ones(4)
    _lower, _upper, beta = per_atom_cauchy_intervals(approx, per_atom_row, per_atom_col, deltas, segments=1)
    torch.testing.assert_close(beta, torch.tensor([5.0, 12.0, 21.0, 32.0], dtype=torch.float64))


def test_token_energy_order_keeps_sink_then_top_nonfirst_tokens():
    x = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 1.0]]])
    g = torch.tensor([[[1.0], [4.0], [1.0], [2.0]]])
    indices, energies = token_energy_order(x, g, max_residual_modes=2)
    assert indices.tolist() == [0, 1, 2]
    torch.testing.assert_close(energies, torch.tensor([1.0, 8.0, 3.0], dtype=torch.float64))


def test_residual_norms_and_sparse_token_responses_match_manual_contractions():
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    g = torch.tensor([[[0.5, 1.0], [1.5, -1.0], [2.0, 0.25]]])
    row_sq, col_sq = residual_squared_norms(x, g, torch.tensor([0, 2]))
    torch.testing.assert_close(row_sq, torch.tensor([2.25, 1.0], dtype=torch.float64))
    torch.testing.assert_close(col_sq, torch.tensor([9.0, 16.0], dtype=torch.float64))
    delta = torch.sparse_coo_tensor(torch.tensor([[0, 1], [1, 0]]), torch.tensor([0.25, -0.5]), size=(2, 2)).coalesce()
    responses = sparse_token_responses(x, g, delta, torch.tensor([0, 2]))
    expected0 = (0.5 * 2.0 * 0.25) + (2.0 * 6.0 * 0.25)
    expected1 = (1.0 * 1.0 * -0.5) + (0.25 * 5.0 * -0.5)
    # Sparse COO canonical order is row/col sorted: (0,1), then (1,0).
    torch.testing.assert_close(responses, torch.tensor([expected0, expected1], dtype=torch.float64))


def test_sink_rank_audit_detects_equal_and_distinct_segment_activations():
    equal = torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    audit = sink_rank_audit(equal)
    assert audit["three_segment_activations_equal"] is True
    assert audit["numeric_rank"] == 1
    distinct = torch.eye(3)
    audit = sink_rank_audit(distinct)
    assert audit["three_segment_activations_equal"] is False
    assert audit["numeric_rank"] == 3


def test_rank_projection_merges_three_sink_tokens_before_residual_budget():
    records = []
    for segment in range(3):
        records.append({
            "segment": segment,
            "sink_x": torch.tensor([1.0, 2.0]),
            "sink_g": torch.tensor([1.0 + segment, -1.0]),
            "top_indices": torch.tensor([1, 2]),
            "top_x": torch.tensor([[3.0, 0.0], [0.0, 4.0]]) + segment,
            "top_g": torch.tensor([[0.5, 0.0], [0.0, 0.25]]) + segment,
            "top_energies": torch.tensor([10.0 - segment, 1.0 + segment]),
            "global_row_sq": torch.ones(2) * 100,
            "global_col_sq": torch.ones(2) * 200,
        })
    displacement = torch.sparse_coo_tensor(torch.tensor([[0, 1], [0, 1]]), torch.tensor([0.25, -0.5]), size=(2, 2)).coalesce()
    _approx, row_residual, col_residual, structure = build_rank_projection_from_records(records, displacement, rank=2)
    assert structure["sink_rank"] == 1
    assert structure["selected_residual_count"] == 1
    assert structure["actual_rank_upper_bound"] == 2
    assert structure["selected_residual_tokens"][0]["segment"] == 0
    assert row_residual.shape == (2,)
    assert col_residual.shape == (2,)


def test_load_reference_artifacts_is_posthoc_and_validates_budget(tmp_path):
    scores = torch.arange(3 * 300, dtype=torch.float32).reshape(3, 300)
    save_file({"atom_nll_scores": scores}, str(tmp_path / "atom_nll_scores.safetensors"))
    ids = list(range(BUDGET))
    (tmp_path / "frozen_selection.json").write_text(
        '{"selections":{"nll_gradient":{"global_ids":' + str(ids) + '}}}',
        encoding="utf-8",
    )
    mean, loaded_ids, hashes = load_reference_artifacts(tmp_path, 300)
    torch.testing.assert_close(mean, scores.double().mean(0))
    assert loaded_ids == ids
    assert hashes["reference_self_replays_stable_top256"] is True
    (tmp_path / "frozen_selection.json").write_text('{"selections":{"nll_gradient":{"global_ids":[1]}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="256 unique"):
        load_reference_artifacts(tmp_path, 300)


def test_load_reference_artifacts_validates_hashes_and_stable_reference_order(tmp_path):
    scores = torch.arange(3 * 300, dtype=torch.float32).reshape(3, 300)
    save_file({"atom_nll_scores": scores}, str(tmp_path / "atom_nll_scores.safetensors"))
    frozen = {
        "manifest_sha256": "m",
        "response_sha256": "r",
        "probe_bank_sha256": "b",
        "calibration_inputs_sha256": "c",
        "selections": {"nll_gradient": {"global_ids": list(range(BUDGET))}},
    }
    import json
    (tmp_path / "frozen_selection.json").write_text(json.dumps(frozen), encoding="utf-8")
    load_reference_artifacts(tmp_path, 300, expected={"manifest_sha256": "m", "response_sha256": "r", "probe_bank_sha256": "b", "calibration_inputs_sha256": "c"})
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        load_reference_artifacts(tmp_path, 300, expected={"manifest_sha256": "wrong"})
    missing = dict(frozen)
    del missing["probe_bank_sha256"]
    (tmp_path / "frozen_selection.json").write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required probe_bank_sha256"):
        load_reference_artifacts(tmp_path, 300, expected={"probe_bank_sha256": "b"})
    (tmp_path / "frozen_selection.json").write_text(json.dumps(frozen), encoding="utf-8")
    frozen["selections"]["nll_gradient"]["global_ids"] = list(range(1, BUDGET + 1))
    (tmp_path / "frozen_selection.json").write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="stable top-256"):
        load_reference_artifacts(tmp_path, 300)
