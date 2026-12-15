import argparse
import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import research_propagation.select_activation_quotient_code_transport as aqct
from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.root_lattice_code_transport import fold_objectives
from research_propagation.prepare_aqct_segments import write_aqct_segments
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_PROJECTIONS,
    PackedTransport,
    audit_frozen_selection,
    audit_p0_gate,
    audit_packed_replay_structure,
    attach_selection_fold_scores,
    build_proposal_candidates_for_module,
    build_frozen_layout,
    collect_selection_fold_scores_streaming,
    exact_opposite_delta_pairs,
    load_audit_inputs,
    load_construction_inputs,
    training_p0_gate,
    transport_bf16_zero_sum,
    validate_aqct_input_manifest,
    validate_selection_structure,
    write_failure_artifact,
    write_frozen_selection,
)


def transport(id_, *, module="m", row=0, cols=(0, 1), features=None):
    if features is None:
        features = tuple(tuple(0.0 for _ in range(DEFAULT_PROJECTIONS)) for _ in range(2))
    return PackedTransport(
        id=id_,
        module=module,
        row=row,
        group=0,
        receiver_col=cols[0],
        supplier_col=cols[1],
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.5,
        supplier_delta_bf16=-0.5,
        proposal_score=-1.0,
        response_energy=1.0,
        fold_linear=(-1.0, -2.0),
        fold_lowrank_features=features,
    )


def test_bf16_pair_gate_requires_exact_delta_sum_and_reports_actual_deltas():
    ok = transport_bf16_zero_sum(scale=0.5, zero=0.0, receiver_code=1, supplier_code=4)
    assert ok["exact_zero"] is True
    assert ok["receiver_delta_bf16"] + ok["supplier_delta_bf16"] == 0.0

    bad = transport_bf16_zero_sum(scale=0.1, zero=0.0, receiver_code=1, supplier_code=4)
    assert bad["exact_zero"] is False
    assert bad["sum_delta_bf16"] != 0.0

    half_scale = torch.tensor(0.1, dtype=torch.float16)
    native = transport_bf16_zero_sum(scale=half_scale, zero=torch.tensor(0), receiver_code=1, supplier_code=4)
    old = (half_scale * torch.tensor(1, dtype=torch.float16)).to(torch.bfloat16).float()
    new = (half_scale * torch.tensor(2, dtype=torch.float16)).to(torch.bfloat16).float()
    assert native["receiver_delta_bf16"] == float(new - old)


def test_vectorized_proposal_recovers_exact_legal_pair_and_energy():
    class Module:
        pass

    module = Module()
    module.bits = 3
    module.group_size = 128
    module.infeatures = 128
    module.outfeatures = 2
    codes = torch.full((2, 128), 4, dtype=torch.long)
    module.qweight = pack_weight_codes(codes)
    module.qzeros = _pack_zero_codes(torch.zeros((1, 2), dtype=torch.long), bits=3, packed_words=1)
    module.scales = torch.full((1, 2), 0.5, dtype=torch.float32)
    module.g_idx = torch.arange(128, dtype=torch.long) // 128
    terms = torch.zeros((2, 128), dtype=torch.float32)
    terms[0, 3] = -10.0
    terms[0, 5] = 8.0
    terms[1, 7] = -2.0
    terms[1, 9] = 1.0
    activations = torch.zeros((1, 4, 128), dtype=torch.float32)
    activations[0, :, 3] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    activations[0, :, 5] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    activations[0, :, 7] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    activations[0, :, 9] = torch.tensor([1.0, 0.0, 1.0, 0.0])

    candidates, rejects = build_proposal_candidates_for_module(
        module_name="m",
        module=module,
        terms=terms,
        activations=activations,
        endpoints_per_sign=4,
        max_module_candidates=2,
    )

    assert [(row.row, row.receiver_col, row.supplier_col) for row in candidates] == [(0, 3, 5), (1, 7, 9)]
    expected_energy = float((0.5 * (activations[0, :, 3] - activations[0, :, 5])).square().sum())
    assert candidates[0].response_energy == pytest.approx(expected_energy)
    assert candidates[0].proposal_score == pytest.approx((-10.0 * 0.5 + 8.0 * -0.5) / expected_energy**0.5)
    assert rejects.get("bf16_nonzero_sum", 0) == 0

    bucketed_candidates, bucketed_rejects = build_proposal_candidates_for_module(
        module_name="m",
        module=module,
        terms=terms,
        activations=activations,
        endpoints_per_sign=4,
        max_module_candidates=2,
        pair_search="bucketed",
    )
    assert [candidate.to_dict() for candidate in bucketed_candidates] == [
        candidate.to_dict() for candidate in candidates
    ]
    assert bucketed_rejects == rejects


def test_exact_opposite_delta_join_enumerates_duplicate_cartesian_matches():
    positive = torch.tensor([[0.5, 0.5, 1.0], [-0.25, 0.0, 2.0]])
    negative = torch.tensor([[-0.5, -0.5, -1.0], [0.25, -0.0, -2.0]])

    row_groups, positive_positions, negative_positions = exact_opposite_delta_pairs(positive, negative)

    observed = set(
        zip(
            row_groups.tolist(),
            positive_positions.tolist(),
            negative_positions.tolist(),
        )
    )
    assert observed == {
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (0, 2, 2),
        (1, 0, 0),
        (1, 1, 1),
        (1, 2, 2),
    }


def test_bucketed_proposal_matches_dense_across_multiple_groups(monkeypatch):
    class Module:
        pass

    module = Module()
    module.bits = 3
    module.group_size = 128
    module.infeatures = 256
    module.outfeatures = 3
    codes = torch.full((3, 256), 4, dtype=torch.long)
    module.qweight = pack_weight_codes(codes)
    module.qzeros = _pack_zero_codes(torch.zeros((2, 3), dtype=torch.long), bits=3, packed_words=1)
    module.scales = torch.full((2, 3), 0.5, dtype=torch.float32)
    module.g_idx = torch.arange(256, dtype=torch.long) // 128
    monkeypatch.setattr(aqct, "PAIR_JOIN_ROW_GROUP_CHUNK_SIZE", 2)
    term_values = torch.arange(3 * 256, dtype=torch.long).reshape(3, 256)
    terms = ((term_values * 37).remainder(101).float() - 50.0) / 13.0
    activation_values = torch.arange(5 * 256, dtype=torch.long).reshape(1, 5, 256)
    activations = ((activation_values * 17).remainder(97).float() - 48.0) / 10.0

    dense, dense_rejects = build_proposal_candidates_for_module(
        module_name="multi",
        module=module,
        terms=terms,
        activations=activations,
        endpoints_per_sign=8,
        max_module_candidates=3,
    )
    bucketed, bucketed_rejects = build_proposal_candidates_for_module(
        module_name="multi",
        module=module,
        terms=terms,
        activations=activations,
        endpoints_per_sign=8,
        max_module_candidates=3,
        pair_search="bucketed",
    )

    assert [candidate.to_dict() for candidate in bucketed] == [candidate.to_dict() for candidate in dense]
    assert bucketed_rejects == dense_rejects


def test_attach_selection_scores_passes_raw_fisher_features_to_core():
    base = transport("a", features=())
    terms = torch.zeros((1, 4), dtype=torch.float64)
    # linear response: + column0*0.5 + column1*(-0.5) = 1.5
    terms[0, 0] = 5.0
    terms[0, 1] = 2.0
    # projection k response: k + 10 from recv/supplier terms.
    projections = []
    for k in range(DEFAULT_PROJECTIONS):
        p = torch.zeros((1, 4), dtype=torch.float64)
        p[0, 0] = 20 + k
        p[0, 1] = 0 + k
        projections.append({"m": p})

    attached = attach_selection_fold_scores(
        [base],
        fold_terms=[{"m": terms}, {"m": terms * 2}],
        fold_projection_terms=[projections, projections],
        projection_count=DEFAULT_PROJECTIONS,
    )[0]

    assert attached.fold_linear == pytest.approx((1.5, 3.0))
    assert attached.fold_lowrank_features[0] == pytest.approx(tuple(10.0 for _ in range(DEFAULT_PROJECTIONS)))
    # Current root core owns Q = sum g + ||raw_v||^2/(2R), so one candidate is
    # 1.5 + (8 * 10^2) / 16 = 51.5, not the pre-scaled 801.5.
    assert fold_objectives([attached.to_root_candidate()])[0] == pytest.approx(51.5)


def test_selection_streaming_starts_autograd_from_frozen_module_output():
    class FrozenProjection(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class FrozenToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = FrozenProjection()
            self.head = torch.nn.Linear(4, 8, bias=False)
            for parameter in self.parameters():
                parameter.requires_grad_(False)

        def forward(self, input_ids, use_cache=False):
            del use_cache
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=4).float()
            hidden = self.proj(hidden)
            return type("Output", (), {"logits": self.head(hidden)})()

    model = FrozenToyModel()
    candidate = transport("a", cols=(0, 1))
    loss, scores, forwards, backwards = collect_selection_fold_scores_streaming(
        model,
        {"m": model.proj},
        [candidate],
        torch.arange(2048, dtype=torch.long).remainder(4).unsqueeze(0),
        torch.device("cpu"),
        projection_count=DEFAULT_PROJECTIONS,
        fisher_seed=20260914,
    )

    assert loss > 0
    assert scores.shape == (1 + DEFAULT_PROJECTIONS, 1)
    assert forwards == 1
    assert backwards == 1 + DEFAULT_PROJECTIONS


def test_frozen_layout_expands_each_actual_code_atom_and_global_ids_per_rule():
    a = transport("a", row=0, cols=(0, 1))
    b = transport("b", row=1, cols=(2, 3))
    c = transport("c", row=2, cols=(4, 5))
    selected = {
        "interaction": {"selected_ids": ["a", "b"]},
        "diagonal": {"selected_ids": ["b", "c"]},
        "linear": {"selected_ids": ["a", "c"]},
    }
    layout, selections, counts = build_frozen_layout(selected, {x.id: x for x in (a, b, c)}, {"m": 128})

    assert counts == {"interaction": 4, "diagonal": 4, "linear": 4}
    assert len(layout) == 1
    assert layout[0]["start"] == 0
    assert layout[0]["stop"] == 6
    assert len(set(layout[0]["indices"])) == 6
    assert all(len(selections[name]["global_ids"]) == 4 for name in selections)
    assert all(len(set(selections[name]["global_ids"])) == 4 for name in selections)


def test_structure_gate_rejects_duplicate_module_row():
    a = transport("a", row=0, cols=(0, 1))
    b = transport("b", row=0, cols=(2, 3))
    selections = {
        name: {"transport_ids": ["a", "b"], "global_ids": [0, 1, 2, 3]}
        for name in ("interaction", "diagonal", "linear")
    }
    with pytest.raises(ValueError, match="module row"):
        validate_selection_structure(
            selections=selections,
            candidate_by_id={"a": a, "b": b},
            module_infeatures={"m": 128},
            budget_transports=2,
        )


def test_packed_replay_structure_checks_integer_and_bf16_sums():
    class Module:
        pass

    module = Module()
    module.bits = 3
    module.group_size = 128
    module.infeatures = 128
    module.outfeatures = 1
    codes = torch.full((1, 128), 4, dtype=torch.long)
    codes[0, 0] = 3
    codes[0, 1] = 5
    module.qweight = pack_weight_codes(codes)
    module.qzeros = _pack_zero_codes(torch.zeros((1, 1), dtype=torch.long), bits=3, packed_words=1)
    module.scales = torch.full((1, 1), 0.5, dtype=torch.float32)
    module.g_idx = torch.arange(128, dtype=torch.long) // 128

    receipt = audit_packed_replay_structure({"m": module}, [transport("a", row=0, cols=(0, 1))])

    assert receipt["transports"] == 1
    assert receipt["integer_codes"] == 2
    assert receipt["receipts"][0]["integer_sum_preserved"] is True
    assert receipt["receipts"][0]["bf16_weight_sum_preserved"] is True


def test_construction_and_audit_inputs_are_physically_separated(tmp_path):
    construction = tmp_path / "construction.safetensors"
    audit = tmp_path / "audit.safetensors"
    leaked = tmp_path / "leaked.safetensors"
    save_file({"input_ids": torch.ones((3, 2048), dtype=torch.long)}, str(construction))
    save_file({"input_ids": torch.ones((2, 2048), dtype=torch.long)}, str(audit))
    save_file({"input_ids": torch.ones((9, 2048), dtype=torch.long)}, str(leaked))

    assert tuple(load_construction_inputs(construction).shape) == (3, 2048)
    assert tuple(load_audit_inputs(audit).shape) == (2, 2048)
    with pytest.raises(ValueError, match="construction"):
        load_construction_inputs(leaked)
    with pytest.raises(ValueError, match="audit"):
        load_audit_inputs(leaked)


def test_input_manifest_binds_both_files_without_freeze_reading_audit(tmp_path):
    anchor = tmp_path / "anchor"
    anchor.mkdir()
    construction = torch.arange(3 * 2048).reshape(3, 2048)
    audit = torch.arange(2 * 2048).reshape(2, 2048) + 100_000
    manifest = write_aqct_segments(
        tmp_path / "inputs",
        anchor=str(anchor),
        construction=construction,
        audit=audit,
    )
    manifest_path = tmp_path / "inputs" / "manifest.json"
    construction_path = Path(manifest["construction"]["path"])
    audit_path = Path(manifest["audit"]["path"])
    checked = validate_aqct_input_manifest(
        manifest_path,
        anchor=str(anchor),
        construction_inputs=construction_path,
    )
    assert checked["audit"]["file_sha256"] == manifest["audit"]["file_sha256"]
    audit_path.write_bytes(b"tampered only after construction validation")
    # Construction validation never opens/hashes the audit file.
    validate_aqct_input_manifest(
        manifest_path,
        anchor=str(anchor),
        construction_inputs=construction_path,
    )
    with pytest.raises(ValueError, match="audit file hash"):
        validate_aqct_input_manifest(
            manifest_path,
            anchor=str(anchor),
            audit_inputs=audit_path,
        )


def test_training_and_audit_p0_gates_are_explicit():
    selected = {
        "interaction": {"robust_objective": -3.0},
        "diagonal": {"robust_objective": -2.0},
        "linear": {"robust_objective": -1.0},
    }
    assert training_p0_gate(selected)["passed"] is True
    variants = {
        "interaction": {
            "audit_nll": 0.9,
            "packed_replay_structure": {"transports": 128},
            "prefix_spearman": 0.6,
            "prefix_direction_agreement": 0.8,
        },
        "diagonal": {"audit_nll": 1.0, "packed_replay_structure": {"transports": 128}},
        "linear": {"audit_nll": 0.95, "packed_replay_structure": {"transports": 128}},
    }
    gate = audit_p0_gate(1.1, variants)
    assert gate["passed_without_single_coordinate_baseline"] is True
    assert gate["checks"]["single_coordinate_baseline_same_fold_within_0p5_percent"] == "unverified"
    assert gate["full_evaluation_allowed"] is False
    measured = audit_p0_gate(1.1, variants, singleton_same_fold_nll=0.901)
    assert measured["checks"]["single_coordinate_baseline_same_fold_within_0p5_percent"] is True
    assert measured["full_evaluation_allowed"] is True


def test_write_frozen_selection_writes_freeze_receipt_before_audit(tmp_path):
    construction = tmp_path / "construction.safetensors"
    save_file({"input_ids": torch.ones((3, 2048), dtype=torch.long)}, str(construction))
    source_manifest = tmp_path / "manifest.json"
    source_manifest.write_text('{"protocol":{"anchor":"anchor"}}', encoding="utf-8")
    input_manifest = tmp_path / "input_manifest.json"
    checked_input_manifest = {"audit": {"file_sha256": "a" * 64}}
    input_manifest.write_text(json.dumps(checked_input_manifest), encoding="utf-8")
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text("{}", encoding="utf-8")
    a = transport("a", row=0, cols=(0, 1))
    b = transport("b", row=1, cols=(2, 3))
    selected = {
        name: {
            "selected_ids": ["a", "b"],
            "fold_objectives": [-1.0, -2.0],
            "robust_objective": -1.0,
            "steps": [],
        }
        for name in ("interaction", "diagonal", "linear")
    }

    frozen = write_frozen_selection(
        output=tmp_path / "selection",
        anchor="anchor",
        construction_inputs=construction,
        source_manifest=source_manifest,
        input_manifest=input_manifest,
        checked_input_manifest=checked_input_manifest,
        singleton_baseline_commitment={"method": "test", "code_budget": 256},
        candidates_path=candidates_path,
        candidates=[a, b],
        selected=selected,
        module_infeatures={"m": 128},
        module_metadata_hashes={"m": "hash"},
        timings={"proposal": 1.0},
        counts={"candidate_count": 2, "fisher_projection_count_per_fold": DEFAULT_PROJECTIONS},
        budget_transports=2,
    )
    receipt = json.loads((tmp_path / "selection" / "freeze_receipt.json").read_text())

    assert frozen["fisher_projection_count_per_fold"] == DEFAULT_PROJECTIONS
    assert frozen["fisher_feature_storage"] == "raw terminal Fisher responses"
    assert "1/(2R)" in frozen["quadratic_normalization"]
    assert frozen["construction_inputs_sha256"]
    assert frozen["expected_audit_inputs_sha256"] == "a" * 64
    assert frozen["manifest_sha256"]
    assert frozen["source_manifest"] == str(source_manifest)
    assert frozen["audit_data_accessed_before_freeze_sha"] is False
    assert receipt["freeze_completed_before_audit"] is True
    assert receipt["audit_segments_loaded"] is False
    assert len(frozen["selections"]["interaction"]["global_ids"]) == 4
    assert not (tmp_path / "selection" / "audit.json").exists()


def test_failure_artifact_is_written_without_hashing_input_paths(tmp_path):
    args = argparse.Namespace(
        command="freeze",
        output=tmp_path / "failed",
        construction_inputs=tmp_path / "does-not-need-to-exist",
        input_manifest=tmp_path / "also-not-read",
        source_manifest=tmp_path / "also-not-read-2",
    )
    path = write_failure_artifact(args, RuntimeError("boom"), output_existed_before=False)
    payload = json.loads(path.read_text())
    assert payload["exception_type"] == "RuntimeError"
    assert payload["full_evaluation_allowed"] is False
    assert payload["input_paths_only"]["construction_inputs"].endswith("does-not-need-to-exist")


def test_audit_rejects_changed_candidate_file_before_touching_audit_input(tmp_path):
    selection = tmp_path / "selection"
    selection.mkdir()
    candidates = tmp_path / "candidates.json"
    candidates.write_text('{"candidates":[]}', encoding="utf-8")
    candidate_hash = hashlib.sha256(candidates.read_bytes()).hexdigest()
    frozen = {"anchor": "anchor", "candidates_sha256": candidate_hash}
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
    freeze_receipt = {
        "frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "freeze_completed_before_audit": True,
        "audit_segments_loaded": False,
    }
    (selection / "freeze_receipt.json").write_text(json.dumps(freeze_receipt), encoding="utf-8")
    candidates.write_text('{"candidates":[{"tampered":true}]}', encoding="utf-8")

    with pytest.raises(ValueError, match="candidate file hash"):
        audit_frozen_selection(
            selection_dir=selection,
            candidates_path=candidates,
            anchor="anchor",
            audit_inputs=tmp_path / "must-not-be-opened.safetensors",
            input_manifest=tmp_path / "must-not-be-opened.json",
            device=torch.device("cpu"),
        )
