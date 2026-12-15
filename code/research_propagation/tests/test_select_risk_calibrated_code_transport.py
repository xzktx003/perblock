import json

import pytest

from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.select_risk_calibrated_code_transport import (
    ALPHA_GRID,
    LINEAR_POLICY,
    POLICY_LABELS,
    PRIMARY_POLICY,
    alpha_label,
    calibration_entry_gate,
    choose_calibrated_alpha,
    core_policy_selection,
    rc_audit_gates,
    require_calibration_entry_before_audit,
    select_alpha_policies,
    write_rc_frozen_selection,
)


def transport(id_, *, row=0, cols=(0, 1), linear=(-1.0, -1.0), features=((1.0, 0.0), (1.0, 0.0))):
    return PackedTransport(
        id=id_,
        module="m",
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
        fold_linear=tuple(linear),
        fold_lowrank_features=tuple(tuple(row) for row in features),
    )


def test_alpha_grid_is_fixed_and_reliability_is_primary_policy():
    assert ALPHA_GRID == (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
    pool = [
        transport("a", row=0, cols=(0, 1), features=((1.0, 0.0), (1.0, 0.0))),
        transport("b", row=1, cols=(2, 3), features=((-1.0, 0.0), (1.0, 0.0))),
    ]

    policies = select_alpha_policies(pool, budget=2)

    assert PRIMARY_POLICY in policies
    assert LINEAR_POLICY in policies
    assert set(policies) == set(POLICY_LABELS)
    assert policies[PRIMARY_POLICY]["exhausted_budget"] is True
    assert core_policy_selection(pool, mode="shrinkage", alpha=0.0, budget=2)["exhausted_budget"] is True
    assert core_policy_selection(pool, mode="reliability", budget=2)["mode"] == "reliability"


def test_calibration_reports_best_alpha_control_but_does_not_define_primary():
    calibration = {
        alpha_label(0.0): {"alpha": 0.0, "anchor_referenced_segment_deltas": [0.1, 0.2]},
        alpha_label(0.125): {"alpha": 0.125, "anchor_referenced_segment_deltas": [0.1, 0.2]},
        alpha_label(0.25): {"alpha": 0.25, "anchor_referenced_segment_deltas": [0.2, 0.3]},
        PRIMARY_POLICY: {"alpha": None, "anchor_referenced_segment_deltas": [-1.0, -1.0]},
    }

    chosen = choose_calibrated_alpha(calibration)

    assert chosen["label"] == alpha_label(0.0)
    assert chosen["alpha"] == 0.0


def test_rc_audit_gate_uses_reliability_and_marks_singleton_unverified():
    calibration = {
        label: {"worst_anchor_referenced_delta": float(i)}
        for i, label in enumerate(POLICY_LABELS)
    }
    audit = {
        label: {
            "alpha": None,
            "segment_nll": [10.0 + i, 10.0 + i],
            "anchor_referenced_segment_deltas": [float(i), float(i)],
            "worst_anchor_referenced_delta": float(i),
        }
        for i, label in enumerate(POLICY_LABELS)
    }
    audit[PRIMARY_POLICY] = {
        "alpha": None,
        "segment_nll": [9.0, 9.0],
        "anchor_referenced_segment_deltas": [-1.0, -1.0],
        "worst_anchor_referenced_delta": -1.0,
    }
    selections = {label: {"transport_ids": [label]} for label in POLICY_LABELS}

    gate = rc_audit_gates(chosen_label=PRIMARY_POLICY, calibration=calibration, audit=audit, selections=selections, singleton_nll=9.01)

    assert gate["checks"]["primary_policy_is_reliability"] is True
    assert gate["checks"]["reliability_improves_anchor_on_audit"] is True
    assert gate["checks"]["singleton_nll_gradient_256_within_0p5_percent"] is True


def test_calibration_entry_gate_requires_reliability_to_beat_endpoint():
    calibration = {
        PRIMARY_POLICY: {"anchor_referenced_segment_deltas": [-0.2, -0.1]},
        alpha_label(0.0): {"anchor_referenced_segment_deltas": [0.0, 0.0]},
        alpha_label(1.0): {"anchor_referenced_segment_deltas": [-0.05, -0.05]},
    }
    assert calibration_entry_gate(calibration)["passed"] is True


def test_failed_calibration_gate_blocks_before_any_audit_access():
    with pytest.raises(ValueError, match="must remain unaccessed"):
        require_calibration_entry_before_audit({"calibration_entry_gate": {"passed": False}})
    require_calibration_entry_before_audit({"calibration_entry_gate": {"passed": True}})


def test_write_rc_frozen_selection_is_standalone_like_and_freezes_reliability(tmp_path):
    candidates = [transport("a", row=0, cols=(0, 1)), transport("b", row=1, cols=(2, 3))]
    policies = {
        PRIMARY_POLICY: {"transport_ids": ["a", "b"], "alpha": None},
        LINEAR_POLICY: {"transport_ids": ["a", "b"], "alpha": None},
        alpha_label(0.0): {"transport_ids": ["a", "b"], "alpha": 0.0},
        alpha_label(1.0): {"transport_ids": ["a", "b"], "alpha": 1.0},
    }
    # Fill the remaining alpha controls for receipt completeness.
    for alpha in ALPHA_GRID:
        policies.setdefault(alpha_label(alpha), {"transport_ids": ["a", "b"], "alpha": alpha})
    source_manifest = tmp_path / "manifest.json"
    source_manifest.write_text("{}", encoding="utf-8")
    v1_candidates = tmp_path / "candidates.json"
    v1_candidates.write_text(json.dumps({"candidates": [candidate.to_dict() for candidate in candidates]}), encoding="utf-8")
    v1_selection = tmp_path / "v1_selection"
    v1_selection.mkdir()
    (v1_selection / "frozen_selection.json").write_text("{}", encoding="utf-8")
    calibration_inputs = tmp_path / "calibration.safetensors"
    calibration_inputs.write_bytes(b"calibration")
    input_manifest = tmp_path / "input_manifest.json"
    input_manifest.write_text("{}", encoding="utf-8")
    checked_input = {"audit": {"file_sha256": "a" * 64, "input_ids_tensor_sha256": "b" * 64}}

    frozen = write_rc_frozen_selection(
        output=tmp_path / "selection",
        anchor="anchor",
        v1_candidates=v1_candidates,
        v1_selection=v1_selection,
        source_manifest=source_manifest,
        input_manifest=input_manifest,
        checked_input_manifest=checked_input,
        v1_binding={"v1": "bound"},
        singleton_commitment={"singleton": "bound"},
        calibration_inputs=calibration_inputs,
        candidates=candidates,
        policies=policies,
        calibration={label: {"alpha": policy["alpha"], "anchor_referenced_segment_deltas": [0.0, 0.0]} for label, policy in policies.items()},
        chosen={"alpha": 0.0, "label": alpha_label(0.0), "worst_anchor_referenced_delta": 0.0},
        module_infeatures={"m": 128},
        module_metadata_hashes={"m": "hash"},
        timing={"total": 1.0},
        counts={"candidate_count": 2},
        calibration_entry_gate={"passed": True},
        budget_transports=2,
    )
    receipt = json.loads((tmp_path / "selection" / "freeze_receipt.json").read_text())

    assert frozen["primary_policy"] == PRIMARY_POLICY
    assert frozen["chosen_label"] == PRIMARY_POLICY
    assert frozen["expected_audit_inputs_sha256"] == "a" * 64
    assert set(frozen["selections"]) == set(frozen["actual_code_counts"]) == set(frozen["structure_receipts"])
    assert not (tmp_path / "selection" / "audit.json").exists()
    assert receipt["audit_inputs_loaded"] is False
    assert receipt["primary_policy"] == PRIMARY_POLICY
