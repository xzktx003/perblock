import hashlib
import json

import pytest

from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.select_bounded_tail_repricing_control import (
    CONTROL_LABEL,
    DEFAULT_BUDGET_TRANSPORTS,
    SCR_LABEL,
    bounded_tail_repricing,
    ensure_audit_output,
    load_scr_freeze,
    rank_reliability_tail_topk,
    reliability_ids_from_scr,
    write_frozen_control,
)
from research_propagation.select_risk_calibrated_code_transport import PRIMARY_POLICY


def transport(
    id_: str,
    *,
    row: int,
    cols: tuple[int, int] = (0, 1),
    linear: tuple[float, float] = (-1.0, -1.0),
    features: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0)),
) -> PackedTransport:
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
        fold_linear=linear,
        fold_lowrank_features=features,
    )


def write_text_file(path, text="x"):
    path.write_text(text, encoding="utf-8")
    return path


def checked_manifest() -> dict:
    return {
        "calibration": {"file_sha256": "c" * 64, "input_ids_tensor_sha256": "d" * 64},
        "audit": {"file_sha256": "a" * 64, "input_ids_tensor_sha256": "b" * 64},
    }


def test_top8_uses_reliability_marginal_and_id_tie_break():
    candidates = [
        transport("fixed", row=0, linear=(0.0, 0.0)),
        transport("b", row=1, linear=(-2.0, -2.0)),
        transport("a", row=2, linear=(-2.0, -2.0)),
        transport("c", row=3, linear=(-1.0, -1.0)),
    ]

    ranked = rank_reliability_tail_topk(candidates, ["fixed"], top_k=3)

    assert [row["transport_id"] for row in ranked] == ["a", "b", "c"]
    assert ranked[0]["predicted_robust_marginal"] == ranked[1]["predicted_robust_marginal"]


def test_bounded_tail_repricing_uses_real_nll_and_real_nll_tie_break():
    candidates = [
        transport("p0", row=0, linear=(0.0, 0.0)),
        transport("p1", row=1, linear=(0.0, 0.0)),
        transport("a", row=2, linear=(-10.0, -10.0)),
        transport("b", row=3, linear=(-9.0, -9.0)),
        transport("c", row=4, linear=(-8.0, -8.0)),
    ]
    reliability_ids = ["p0", "p1", "a", "b", "c"]

    def score(ids):
        last = ids[-1]
        return {"a": 5.0, "b": 1.0, "c": 1.0}[last]

    selected = bounded_tail_repricing(
        candidates,
        reliability_ids,
        score,
        prefix_transports=2,
        tail_steps=1,
        top_k=3,
    )

    assert selected["transport_ids"] == ["p0", "p1", "b"]
    assert selected["candidate_states"] == 3
    assert selected["candidate_forward_passes"] == 6
    assert [row["transport_id"] for row in selected["steps"][0]["ranked_top_k"]] == ["a", "b", "c"]


def test_reliability_ids_require_128_frozen_transports():
    with pytest.raises(ValueError, match="at least 128"):
        reliability_ids_from_scr({"selections": {PRIMARY_POLICY: {"transport_ids": ["only-one"]}}})


def test_scr_freeze_rejects_selection_not_matching_protocol_pinned_hash(tmp_path):
    selection = tmp_path / "scr"
    selection.mkdir()
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(
        json.dumps({"primary_policy": PRIMARY_POLICY, "selections": {PRIMARY_POLICY: {"transport_ids": []}}}),
        encoding="utf-8",
    )
    (selection / "freeze_receipt.json").write_text(
        json.dumps(
            {
                "frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
                "audit_inputs_loaded": False,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="protocol-pinned hash"):
        load_scr_freeze(selection)


def test_write_frozen_control_records_budget_structure_and_no_audit_access(tmp_path):
    candidates = [transport(f"t{i:03d}", row=i) for i in range(DEFAULT_BUDGET_TRANSPORTS)]
    selected = {
        "transport_ids": [candidate.id for candidate in candidates],
        "fixed_prefix_transport_ids": [candidate.id for candidate in candidates[:120]],
        "steps": [],
        "candidate_states": 64,
        "candidate_forward_passes": 128,
        "top_k": 8,
        "tail_steps": 8,
        "prefix_transports": 120,
    }
    source_manifest = write_text_file(tmp_path / "source_manifest.json", "{}")
    input_manifest = write_text_file(tmp_path / "input_manifest.json", "{}")
    v1_candidates = tmp_path / "v1_candidates.json"
    v1_candidates.write_text(json.dumps({"candidates": [candidate.to_dict() for candidate in candidates]}), encoding="utf-8")
    calibration_inputs = tmp_path / "calibration.safetensors"
    calibration_inputs.write_bytes(b"calibration")
    scr_selection = tmp_path / "scr"
    scr_selection.mkdir()

    frozen = write_frozen_control(
        output=tmp_path / "bounded",
        anchor="anchor",
        v1_candidates_path=v1_candidates,
        scr_selection=scr_selection,
        source_manifest=source_manifest,
        input_manifest_path=input_manifest,
        checked_input_manifest=checked_manifest(),
        scr_binding={"scr_frozen_selection_sha256": "1" * 64, "scr_freeze_receipt_sha256": "2" * 64},
        candidates=candidates,
        selected=selected,
        scr_reliability_ids=[candidate.id for candidate in candidates],
        calibration_inputs=calibration_inputs,
        calibration_anchor_nll=10.0,
        calibration_selected_nll=9.0,
        module_infeatures={"m": 128},
        module_metadata_hashes={"m": "hash"},
        timing={"tail_repricing": 1.0},
        counts={"candidate_states": 64, "candidate_forward_passes": 128},
    )
    receipt = json.loads((tmp_path / "bounded" / "freeze_receipt.json").read_text(encoding="utf-8"))

    assert frozen["primary_control"] == CONTROL_LABEL
    assert set(frozen["selections"]) == {CONTROL_LABEL, SCR_LABEL}
    assert frozen["actual_code_counts"][CONTROL_LABEL] == DEFAULT_BUDGET_TRANSPORTS * 2
    assert frozen["expected_audit_inputs_sha256"] == "a" * 64
    assert frozen["audit_data_accessed_before_freeze_sha"] is False
    assert receipt["audit_inputs_loaded"] is False
    assert receipt["candidate_forward_passes"] == 128
    assert not (tmp_path / "bounded" / "audit.json").exists()


def test_audit_output_refuses_overwrite(tmp_path):
    audit_path = ensure_audit_output(tmp_path)
    audit_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        ensure_audit_output(tmp_path)
