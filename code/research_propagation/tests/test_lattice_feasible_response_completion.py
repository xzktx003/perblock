import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.audit_code_atom_selection import validate_layout
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.probe_option_action_response import sparse_action_displacement
from research_propagation.select_lattice_feasible_response_completion import (
    build_group_legal_moves_cache,
    background_energy,
    build_lfrc_and_controls_for_primary,
    build_primary_bundle,
    bundle_dominance_for_folds,
    bundle_metrics_for_folds,
    choose_lfrc_completion,
    column_moves_from_cache,
    compile_atomic_layout_and_selections,
    continuous_background_completion,
    enumerate_same_group_moves,
    is_legal_w3_step,
    load_audit_segments_after_freeze,
    load_construction_segments,
    selection_phase_diagnostics,
    structure_gate_summary,
    selection_diagnostics,
    target_change,
    validate_bundle_selection,
    validate_bundle_replay_against_anchor,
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


def fold(*, cjj=4.0, ckk=None, cjk=None, bj=None, bk=None):
    target_kk = torch.ones(128, dtype=torch.float64) if ckk is None else torch.tensor(ckk, dtype=torch.float64)
    target_jk = torch.zeros(128, dtype=torch.float64) if cjk is None else torch.tensor(cjk, dtype=torch.float64)
    target_bk = torch.zeros(1, 128, dtype=torch.float64) if bk is None else torch.tensor([bk], dtype=torch.float64)
    background_kk = target_kk.clone()
    background_jk = target_jk.clone()
    return {
        "target_jj": torch.tensor(cjj, dtype=torch.float64),
        "target_kk": target_kk,
        "target_jk": target_jk,
        "target_bj": torch.tensor([1.0] if bj is None else bj, dtype=torch.float64),
        "target_bk": target_bk,
        "background_jj": torch.tensor(cjj, dtype=torch.float64),
        "background_kk": background_kk,
        "background_jk": background_jk,
    }


def test_continuous_square_completion_decomposes_energy():
    result = continuous_background_completion(cjj=9.0, ckk=4.0, cjk=2.0, a=3.0, b=-2.0)
    explicit = background_energy(9.0, 4.0, 2.0, 3.0, -2.0)
    assert result["b_star"] == pytest.approx(-1.5)
    assert result["energy"] == pytest.approx(explicit)
    assert result["continuous_lower_bound"] + result["lattice_gap"] == pytest.approx(explicit)
    assert result["continuous_lower_bound"] == pytest.approx(72.0)
    assert result["lattice_gap"] == pytest.approx(1.0)


def test_quadratic_target_matches_explicit_squared_difference():
    xj = torch.tensor([2.0])
    xk = torch.tensor([3.0])
    residual = torch.tensor([5.0])
    a = 0.25
    b = -0.5
    expected = ((residual - (a * xj + b * xk)).square() - residual.square()).sum()
    actual = target_change(
        float((xj * xj).sum()),
        float((xk * xk).sum()),
        float((xj * xk).sum()),
        float((residual * xj).sum()),
        float((residual * xk).sum()),
        a,
        b,
    )
    assert actual == pytest.approx(float(expected))


def test_w3_boundaries_and_same_group_move_enumeration():
    assert not is_legal_w3_step(0, -1)
    assert is_legal_w3_step(0, 1)
    assert is_legal_w3_step(7, -1)
    assert not is_legal_w3_step(7, 1)
    with pytest.raises(ValueError, match="±1"):
        is_legal_w3_step(3, 2)
    codes = torch.full((1, 128), 4, dtype=torch.long)
    codes[0, 3] = 4
    codes[0, 5] = 0
    module = TinyPacked(codes)
    moves = enumerate_same_group_moves(module, row=0, primary_channel=3)
    by_k = {(move["k"], move["direction"]) for move in moves}
    assert (3, -1) not in by_k
    assert (5, -1) not in by_k
    assert (5, 1) in by_k
    assert all(0 <= move["k"] < 128 for move in moves)


def test_group_move_cache_unpacks_once_and_row_lookup_reuses_cache(monkeypatch):
    import research_propagation.select_lattice_feasible_response_completion as lfrc

    calls = {"unpack": 0}
    real_unpack = lfrc.unpack_weight_codes

    def counted_unpack(*args, **kwargs):
        calls["unpack"] += 1
        return real_unpack(*args, **kwargs)

    monkeypatch.setattr(lfrc, "unpack_weight_codes", counted_unpack)
    codes = torch.full((2, 128), 4, dtype=torch.long)
    module = TinyPacked(codes)
    cache = build_group_legal_moves_cache(module, primary_channel=3)
    assert cache["unpack_count"] == 1
    assert calls["unpack"] == 1
    assert "all_moves" not in cache
    assert "moves_by_row" not in cache
    row0 = enumerate_same_group_moves(module, row=0, primary_channel=3, moves_cache=cache)
    row1 = enumerate_same_group_moves(module, row=1, primary_channel=3, moves_cache=cache)
    assert calls["unpack"] == 1
    assert len(row0) == len(row1) == (127 * 2)
    primary_moves = column_moves_from_cache(cache, column=3)
    assert len(primary_moves) == 4


def test_tensorized_cache_row_moves_match_scalar_sparse_displacement():
    codes = torch.full((2, 128), 4, dtype=torch.long)
    codes[1, 5] = 0
    module = TinyPacked(codes)
    module.scales = torch.tensor([[0.25, 0.5]])
    cache = build_group_legal_moves_cache(module, primary_channel=3)
    moves = enumerate_same_group_moves(module, row=1, primary_channel=3, moves_cache=cache)
    move = next(item for item in moves if item["k"] == 5 and item["direction"] == 1)
    delta = sparse_action_displacement(
        module,
        torch.tensor([move["index"]]),
        torch.tensor([move["direction"]]),
    )
    assert move["delta"] == pytest.approx(float(delta.coalesce().values()[0]))


def test_construction_and_audit_segment_loader_order(tmp_path):
    events = []

    def loader(anchor, *, start_segment, segments, seqlen):
        events.append((anchor, start_segment, segments, seqlen))
        return torch.full((segments, seqlen), start_segment, dtype=torch.long)

    construction = load_construction_segments("anchor-path", seqlen=4, loader=loader)
    assert construction.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
    with pytest.raises(FileNotFoundError, match="frozen_selection"):
        load_audit_segments_after_freeze("anchor-path", tmp_path / "frozen_selection.json", seqlen=4, loader=loader)
    (tmp_path / "frozen_selection.json").write_text("{}\n")
    audit = load_audit_segments_after_freeze("anchor-path", tmp_path / "frozen_selection.json", seqlen=4, loader=loader)
    assert audit.tolist() == [[2, 2, 2, 2], [2, 2, 2, 2]]
    assert events == [
        ("anchor-path", 0, 2, 4),
        ("anchor-path", 2, 2, 4),
    ]


def test_replay_validation_checks_packed_code_legality_and_bf16_delta():
    codes = torch.full((1, 128), 4, dtype=torch.long)
    module = TinyPacked(codes)
    cache = build_group_legal_moves_cache(module, primary_channel=3)
    move = column_moves_from_cache(cache, column=3)[1]
    row = {
        "global_id": 0,
        "rule_family": "primary_only_128",
        "module": "model.layers.0.self_attn.v_proj",
        "row": 0,
        "primary_channel": 3,
        "indices": [move["index"]],
        "directions": [move["direction"]],
        "deltas": [move["delta"]],
    }
    selections = {"primary_only_128": {"bundle_ids": [0], "rule": "single"}}
    ok = validate_bundle_replay_against_anchor({"model.layers.0.self_attn.v_proj": module}, {0: row}, selections)
    assert ok["valid"] is True
    assert ok["checked_atoms"] == 1
    bad = {0: {**row, "deltas": [float(row["deltas"][0]) + 1.0]}}
    result = validate_bundle_replay_against_anchor({"model.layers.0.self_attn.v_proj": module}, bad, selections)
    assert result["valid"] is False
    assert result["errors"][0]["delta_ok"] is False


def test_two_fold_intersection_abstains_when_one_fold_fails():
    primary = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0}
    good = {"k": 5, "index": 5, "direction": -1, "delta": -0.5}
    folds = [
        fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[2.0 if i == 5 else 0.0 for i in range(128)]),
        fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[10.0 if i == 5 else 0.0 for i in range(128)]),
    ]
    result = choose_lfrc_completion(primary, [good], folds)
    assert result["accepted"] is False
    assert result["feasible_count"] == 0
    assert result["evaluated"][0]["background_feasible"] is True
    assert result["evaluated"][0]["target_feasible"] is False


def test_feasible_choice_uses_stable_lexicographic_tie_break():
    primary = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0}
    moves = [
        {"k": 7, "index": 7, "direction": 1, "delta": -0.5},
        {"k": 5, "index": 5, "direction": 1, "delta": -0.5},
    ]
    cjk = [3.0 if i in (5, 7) else 0.0 for i in range(128)]
    bk = [2.0 if i in (5, 7) else 0.0 for i in range(128)]
    folds = [fold(cjj=4.0, ckk=[1.0] * 128, cjk=cjk, bj=[3.0], bk=bk), fold(cjj=4.0, ckk=[1.0] * 128, cjk=cjk, bj=[3.0], bk=bk)]
    result = choose_lfrc_completion(primary, moves, folds)
    assert result["accepted"] is True
    assert result["completion"]["k"] == 5
    assert result["completion"]["direction"] == 1
    assert result["feasible_count"] == 2
    assert result["feasible_rate"] == pytest.approx(1.0)


def test_build_lfrc_abstain_and_controls_preserve_primary_when_infeasible():
    primary = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0}
    move = {"k": 5, "index": 5, "direction": 1, "delta": 0.5}
    folds = [fold(cjj=4.0, ckk=[1.0] * 128, cjk=[0.0] * 128, bj=[3.0], bk=[0.0] * 128), fold(cjj=4.0, ckk=[1.0] * 128, cjk=[0.0] * 128, bj=[3.0], bk=[0.0] * 128)]
    bundles, meta = build_lfrc_and_controls_for_primary(primary, [move], folds, global_start=10)
    by_family = {bundle["rule_family"]: bundle for bundle in bundles}
    assert meta["accepted"] is False
    assert by_family["lfrc"]["indices"] == [3]
    assert by_family["lfrc"]["directions"] == [1]
    assert by_family["background_only_completion"]["indices"] == [3]
    assert by_family["target_bcd_completion"]["indices"] == [3]


def test_background_and_target_controls_require_strict_single_objective_improvement():
    primary = {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0}
    no_bg_improve = {"k": 5, "index": 5, "direction": 1, "delta": 0.1}
    folds = [fold(cjj=4.0, ckk=[1.0] * 128, cjk=[0.0] * 128, bj=[3.0], bk=[100.0 if i == 5 else 0.0 for i in range(128)]), fold(cjj=4.0, ckk=[1.0] * 128, cjk=[0.0] * 128, bj=[3.0], bk=[100.0 if i == 5 else 0.0 for i in range(128)])]
    bundles, _meta = build_lfrc_and_controls_for_primary(primary, [no_bg_improve], folds, global_start=20)
    by_family = {bundle["rule_family"]: bundle for bundle in bundles}
    assert by_family["background_only_completion"]["indices"] == [3]
    assert by_family["target_bcd_completion"]["indices"] == [3, 5]

    no_target_improve = {"k": 5, "index": 5, "direction": 1, "delta": -0.5}
    folds = [fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[100.0 if i == 5 else 0.0 for i in range(128)]), fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[100.0 if i == 5 else 0.0 for i in range(128)])]
    bundles, _meta = build_lfrc_and_controls_for_primary(primary, [no_target_improve], folds, global_start=30)
    by_family = {bundle["rule_family"]: bundle for bundle in bundles}
    assert by_family["background_only_completion"]["indices"] == [3, 5]
    assert by_family["target_bcd_completion"]["indices"] == [3]


def test_phase_diagnostics_and_audit_dominance_use_current_folds_not_construction():
    primary = build_primary_bundle(
        {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0},
        [fold(cjj=4.0, bj=[3.0]), fold(cjj=4.0, bj=[3.0])],
        global_id=0,
        family="primary_only_128",
    )
    pair = {
        "global_id": 1,
        "rule_family": "lfrc",
        "module": "model.layers.0.self_attn.v_proj",
        "row": 0,
        "primary_channel": 3,
        "indices": [3, 5],
        "directions": [1, -1],
        "deltas": [1.0, -0.5],
        "construction_target": 999.0,
        "construction_background": 999.0,
        "worst_background_ratio": 999.0,
        "continuous_lower_bound": 999.0,
        "lattice_gap": 999.0,
        "accepted_completion": True,
    }
    audit_folds = [fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[2.0 if i == 5 else 0.0 for i in range(128)]), fold(cjj=4.0, ckk=[1.0] * 128, cjk=[3.0 if i == 5 else 0.0 for i in range(128)], bj=[3.0], bk=[2.0 if i == 5 else 0.0 for i in range(128)])]
    dominance = bundle_dominance_for_folds(primary, pair, audit_folds)
    assert dominance["fold0"]["background_lower"] is True
    assert dominance["fold1"]["background_lower"] is True
    assert dominance["aggregate"]["background_lower"] is True
    assert bundle_metrics_for_folds(pair, audit_folds)["background_response_energy_raw"] != pytest.approx(999.0)
    metrics = selection_phase_diagnostics({0: primary, 1: pair}, [0, 1], {"model.layers.0.self_attn.v_proj": audit_folds})
    assert set(metrics) == {"fold0", "fold1", "aggregate"}
    assert metrics["aggregate"]["physical_code_count"] == pytest.approx(3.0)


def test_structure_gates_use_accepted_completion_denominator():
    rows_by_id = {}
    primary_ids = []
    lfrc_ids = []
    construction_dom = []
    audit_dom = []
    for idx in range(128):
        primary_id = idx * 2
        lfrc_id = primary_id + 1
        primary_ids.append(primary_id)
        lfrc_ids.append(lfrc_id)
        rows_by_id[primary_id] = {
            "global_id": primary_id,
            "rule_family": "primary_only_128",
            "module": "model.layers.0.self_attn.v_proj",
            "row": idx,
            "indices": [idx * 128 + 3],
            "directions": [1],
            "deltas": [1.0],
            "construction_target": -1.0,
            "construction_background": 2.0,
        }
        accepted = idx < 32
        rows_by_id[lfrc_id] = {
            **rows_by_id[primary_id],
            "global_id": lfrc_id,
            "rule_family": "lfrc",
            "indices": [idx * 128 + 3, idx * 128 + 5] if accepted else [idx * 128 + 3],
            "directions": [1, -1] if accepted else [1],
            "deltas": [1.0, -0.5] if accepted else [1.0],
            "construction_target": -1.0,
            "construction_background": 1.0 if accepted else 2.0,
            "accepted_completion": accepted,
        }
        construction_dom.append({"dominates_all_folds_and_aggregate": accepted})
        audit_dom.append({"dominates_all_folds_and_aggregate": accepted})
    base_metrics = {
        phase: {"target_change": -128.0, "background_response_energy_raw": 128.0}
        for phase in ("fold0", "fold1", "aggregate")
    }
    metrics = {
        "lfrc": base_metrics,
        "primary_only_128": {
            phase: {"target_change": -128.0, "background_response_energy_raw": 256.0}
            for phase in ("fold0", "fold1", "aggregate")
        },
        "background_only_completion": {
            phase: {"target_change": -120.0, "background_response_energy_raw": 100.0}
            for phase in ("fold0", "fold1", "aggregate")
        },
        "target_bcd_completion": {
            phase: {"target_change": -130.0, "background_response_energy_raw": 150.0}
            for phase in ("fold0", "fold1", "aggregate")
        },
    }
    gates = structure_gate_summary(
        primary_ids=primary_ids,
        lfrc_ids=lfrc_ids,
        rows_by_id=rows_by_id,
        construction_metrics=metrics,
        audit_metrics=metrics,
        construction_dominance=construction_dom,
        audit_dominance=audit_dom,
        accepted_count=32,
        gate1_evidence={
            "frozen_before_audit": True,
            "candidate_checkpoints": 0,
            "candidate_quality_evaluations": 0,
            "replay_valid": True,
            "manifest_anchor_matches": True,
        },
    )
    assert gates["gate1_primary_legal_frozen_candidate_free"] is True
    assert gates["accepted_audit_dominance_denominator"] == 32
    assert gates["accepted_audit_dominance_count"] == 32
    assert gates["gate5_audit_accepted_bundle_dominance_rate"] is True


def test_no_duplicate_budget_and_replay_layout_compile():
    rows_by_id = {
        0: build_primary_bundle(
            {"module": "model.layers.0.self_attn.v_proj", "row": 0, "channel": 3, "index": 3, "direction": 1, "delta": 1.0},
            [fold(), fold()],
            global_id=0,
            family="primary_only_128",
        ),
        1: {
            "global_id": 1,
            "rule_family": "lfrc",
            "module": "model.layers.0.self_attn.v_proj",
            "row": 1,
            "indices": [131, 133],
            "directions": [1, -1],
            "deltas": [1.0, -0.5],
            "construction_target": -1.0,
            "construction_background": 1.0,
            "worst_background_ratio": 0.5,
            "continuous_lower_bound": 0.5,
            "lattice_gap": 0.5,
        },
    }
    assert validate_bundle_selection(rows_by_id, [0, 1], max_codes=3)["physical_code_count"] == 3
    with pytest.raises(ValueError, match="same output row"):
        validate_bundle_selection(rows_by_id, [0, 0], max_codes=2)
    bad = {
        2: {
            "global_id": 2,
            "rule_family": "bad",
            "module": "model.layers.0.self_attn.v_proj",
            "row": 2,
            "indices": [260, 260],
            "directions": [1, -1],
            "deltas": [1.0, -1.0],
            "construction_target": -1.0,
            "construction_background": 1.0,
        }
    }
    with pytest.raises(ValueError, match="duplicate physical coordinate"):
        validate_bundle_selection(bad, [2], max_codes=2)
    selections = {
        "lfrc": {"bundle_ids": [0, 1], "rule": "mixed"},
        "primary_only_128": {"bundle_ids": [0], "rule": "single"},
    }
    layout, atoms, bundles = compile_atomic_layout_and_selections(rows_by_id, selections)
    validate_layout(layout, atom_count=sum(entry["stop"] - entry["start"] for entry in layout))
    assert len(atoms["lfrc"]["global_ids"]) == 3
    assert bundles["lfrc"]["bundle_ids"] == [0, 1]
    diag = selection_diagnostics(rows_by_id, [0, 1])
    assert diag["physical_code_count"] == pytest.approx(3.0)
    assert diag["continuous_lower_bound"] + diag["lattice_gap"] <= diag["background_response_energy_raw"] + 1e-12
