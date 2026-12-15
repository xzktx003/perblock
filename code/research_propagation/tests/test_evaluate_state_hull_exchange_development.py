import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import research_propagation.evaluate_state_hull_exchange_development as shre
from research_propagation import prepare_bcrse_segments as preparer
from research_propagation.select_activation_quotient_code_transport import PackedTransport


def transport(id_: str, row: int) -> PackedTransport:
    return PackedTransport(
        id=id_,
        module="m",
        row=row,
        group=0,
        receiver_col=2 * row,
        supplier_col=2 * row + 1,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.5,
        supplier_delta_bf16=-0.5,
        proposal_score=0.0,
        response_energy=0.0,
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_split(path: Path, fill: int) -> tuple[Path, str, str]:
    ids = torch.full((2, 2048), fill, dtype=torch.long)
    save_file({"input_ids": ids}, str(path))
    return path, shre.bcrse.sha256_file(path), shre.bcrse.tensor_sha256(ids)


def make_fixture(tmp_path: Path):
    candidates = [transport(f"t{i:03d}", i) for i in range(132)]
    prior_candidates = [*candidates, transport("p999", 999)]
    cand_path = write_json(tmp_path / "candidates.json", {"candidates": [c.to_dict() for c in candidates]})
    source = write_json(tmp_path / "source.json", {"source": True})
    score_bank = {
        "anchor_scores_by_id": {c.id: (0.0, 0.0) for c in candidates},
        "reached_scores_by_id": {c.id: ((0.0, 0.0) if i < 128 else (-1.0, -1.0)) for i, c in enumerate(candidates)},
    }
    sel = tmp_path / "selection"
    write_json(sel / "score_bank.json", score_bank)
    construction, construction_sha, construction_tensor_sha = write_split(tmp_path / "construction.safetensors", 4)
    cal, cal_sha, cal_tensor_sha = write_split(tmp_path / "cal.safetensors", 7)
    aud, aud_sha, aud_tensor_sha = write_split(tmp_path / "audit.safetensors", 24)
    input_manifest_payload = {
        "protocol": preparer.PROTOCOL,
        "protocol_report": preparer.PROTOCOL_REPORT,
        "dataset": preparer.DATASET,
        "seqlen": preparer.SEQLEN,
        "continuous_token_stream": True,
        "physical_separation": True,
        "source_sha256": shre.bcrse.sha256_file(Path(preparer.__file__)),
        "anchor_tokenizer": "anchor",
        "construction": {
            "path": str(construction),
            "logical_segments": list(preparer.CONSTRUCTION_LOGICAL_SEGMENTS),
            "shape": [2, 2048],
            "file_sha256": construction_sha,
            "input_ids_tensor_sha256": construction_tensor_sha,
        },
        "calibration": {
            "path": str(cal),
            "logical_segments": list(preparer.CALIBRATION_LOGICAL_SEGMENTS),
            "shape": [2, 2048],
            "file_sha256": cal_sha,
            "input_ids_tensor_sha256": cal_tensor_sha,
        },
        "audit": {
            "path": str(aud),
            "logical_segments": list(preparer.AUDIT_LOGICAL_SEGMENTS),
            "shape": [2, 2048],
            "file_sha256": aud_sha,
            "input_ids_tensor_sha256": aud_tensor_sha,
        },
    }
    input_manifest = write_json(tmp_path / "input.json", input_manifest_payload)
    base_selection = tmp_path / "base_selection"
    prior = tmp_path / "prior"
    base_selection.mkdir()
    prior.mkdir()
    base_frozen = write_json(base_selection / "frozen_selection.json", {"base": True})
    base_receipt = write_json(base_selection / "freeze_receipt.json", {"base": True})
    prior_frozen = write_json(prior / "frozen_selection.json", {"prior": True})
    prior_receipt = write_json(prior / "freeze_receipt.json", {"prior": True})
    prior_candidates_path = write_json(prior / "candidates.json", {"fresh_candidates": [c.to_dict() for c in prior_candidates]})
    base_aqct_summary = write_json(tmp_path / "base_aqct_summary.json", {"aqct": True})
    base_pex_summary = write_json(tmp_path / "base_pex_summary.json", {"pex": True})
    selections = {
        "base_k0": {"transport_ids": [f"t{i:03d}" for i in range(128)]},
        "bc_rse_k16": {"transport_ids": ["t128", *[f"t{i:03d}" for i in range(1, 128)]]},
        "stale_bc_k16": {"transport_ids": ["t129", *[f"t{i:03d}" for i in range(1, 128)]]},
        "prior_rse_k16": {"transport_ids": ["p999", *[f"t{i:03d}" for i in range(1, 128)]]},
    }
    frozen = {
        "anchor": "anchor",
        "source_manifest": str(source),
        "source_manifest_sha256": shre.bcrse.sha256_file(source),
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": shre.bcrse.sha256_file(input_manifest),
        "construction_inputs": str(construction),
        "construction_inputs_sha256": construction_sha,
        "calibration_inputs": str(cal),
        "calibration_inputs_sha256": cal_sha,
        "expected_audit_inputs_sha256": aud_sha,
        "expected_audit_input_ids_tensor_sha256": aud_tensor_sha,
        "base_candidates_sha256": shre.bcrse.sha256_file(cand_path),
        "base_selection": str(base_selection),
        "base_selection_frozen_sha256": shre.bcrse.sha256_file(base_frozen),
        "base_selection_receipt_sha256": shre.bcrse.sha256_file(base_receipt),
        "prior_rse_selection": str(prior),
        "prior_rse_frozen_sha256": shre.bcrse.sha256_file(prior_frozen),
        "prior_rse_receipt_sha256": shre.bcrse.sha256_file(prior_receipt),
        "prior_rse_candidates": str(prior_candidates_path),
        "prior_rse_candidates_sha256": shre.bcrse.sha256_file(prior_candidates_path),
        "base_aqct_summary": str(base_aqct_summary),
        "base_aqct_summary_sha256": shre.bcrse.sha256_file(base_aqct_summary),
        "base_pex_summary": str(base_pex_summary),
        "base_pex_summary_sha256": shre.bcrse.sha256_file(base_pex_summary),
        "score_bank_sha256": shre.bcrse.sha256_file(sel / "score_bank.json"),
        "selections": selections,
        "chosen_bc": {"label": "bc_rse_k16", "k": 16},
        "chosen_stale": {"label": "stale_bc_k16", "k": 16},
        "singleton_baseline_commitment": {"ok": True},
    }
    frozen.update(shre.bcrse.source_hashes())
    frozen_path = write_json(sel / "frozen_selection.json", frozen)
    write_json(sel / "freeze_receipt.json", {"frozen_selection_sha256": shre.bcrse.sha256_file(frozen_path)})
    return sel, source, input_manifest, cand_path, cal, aud


def rows_for(labels):
    rows = {}
    for label in labels:
        if label == "shre_k2":
            rows[label] = {"segment_nll": [1.0, 1.0], "average_nll": 1.0}
        elif label.startswith("shre_"):
            rows[label] = {"segment_nll": [2.0, 2.0], "average_nll": 2.0}
        else:
            rows[label] = {"segment_nll": [3.0, 3.0], "average_nll": 3.0}
    return rows


def patch_runtime(monkeypatch):
    monkeypatch.setattr(shre.bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(shre.bcrse, "load_runtime_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(shre.bcrse, "load_committed_singleton_bank", lambda *args, **kwargs: ({}, {"singleton": "ok"}))
    def validate_structure(**kwargs):
        assert "p999" in kwargs["candidates_by_id"]
        return True, {"checked": True}

    monkeypatch.setattr(shre.bcrse, "validate_replay_structure", validate_structure)
    monkeypatch.setattr(shre.bcrse, "evaluate_named_selections", lambda *args, labels, **kwargs: rows_for(labels))
    monkeypatch.setattr(shre.bcrse.torch.cuda, "max_memory_allocated", lambda: 0)


def test_choose_k_and_audit_replays_chosen_without_reselection(tmp_path, monkeypatch):
    sel, source, input_manifest, cand, cal, aud = make_fixture(tmp_path)
    patch_runtime(monkeypatch)

    args = type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "selection_dir": sel,
            "source_manifest": source,
            "input_manifest": input_manifest,
            "base_candidates": cand,
            "calibration_inputs": cal,
            "audit_inputs": aud,
            "output_root": tmp_path / "results",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()
    payload = shre.evaluate_development(args)

    assert payload["chosen_shre"]["label"] == "shre_k2"
    assert payload["audit_replayed_label"] == "shre_k2"
    assert payload["audit_reselection_performed"] is False
    assert payload["audit24_25_seen_retrospective"] is True
    assert payload["input_manifest"] == str(input_manifest)
    assert payload["prior_rse_candidates_sha256"]


def test_score_bank_tamper_rejected(tmp_path):
    sel, source, _input, cand, _cal, _aud = make_fixture(tmp_path)
    (sel / "score_bank.json").write_text('{"tampered": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="score_bank_sha256 hash changed"):
        shre.preflight_selection(sel, source_manifest=source, base_candidates=cand)


def test_base_candidates_tamper_rejected(tmp_path):
    sel, source, _input, cand, _cal, _aud = make_fixture(tmp_path)
    cand.write_text('{"candidates": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="base candidates hash changed"):
        shre.preflight_selection(sel, source_manifest=source, base_candidates=cand)


def test_existing_result_dir_rejected(tmp_path, monkeypatch):
    sel, _source, _input, _cand, _cal, _aud = make_fixture(tmp_path)
    root = tmp_path / "results"
    target = root / f"shre_development_{sel.name}_20260915-000000"
    target.mkdir(parents=True)

    class FixedDate:
        @classmethod
        def now(cls, tz=None):
            from datetime import datetime

            return datetime(2026, 9, 15, 0, 0, 0, tzinfo=tz)

    monkeypatch.setattr(shre, "datetime", FixedDate)

    with pytest.raises(FileExistsError):
        shre.make_result_dir(root, sel)


def test_structure_failure_raises_before_nll_replay(tmp_path, monkeypatch):
    sel, source, input_manifest, cand, cal, aud = make_fixture(tmp_path)
    patch_runtime(monkeypatch)
    monkeypatch.setattr(shre.bcrse, "validate_replay_structure", lambda **kwargs: (False, {"error": "bad"}))
    monkeypatch.setattr(shre.bcrse, "evaluate_named_selections", lambda *args, **kwargs: pytest.fail("NLL replay must not run"))

    args = type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "selection_dir": sel,
            "source_manifest": source,
            "input_manifest": input_manifest,
            "base_candidates": cand,
            "calibration_inputs": cal,
            "audit_inputs": aud,
            "output_root": tmp_path / "results",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()

    with pytest.raises(RuntimeError, match="structure validation failed"):
        shre.evaluate_development(args)


def test_wrong_calibration_or_audit_binding_rejected_before_model(tmp_path, monkeypatch):
    sel, source, input_manifest, cand, cal, aud = make_fixture(tmp_path)
    loaded = {"model": False}
    monkeypatch.setattr(shre.bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(shre.bcrse, "load_runtime_model", lambda *args, **kwargs: loaded.__setitem__("model", True))
    bad_cal = tmp_path / "bad_cal.safetensors"
    write_split(bad_cal, 8)

    args = type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "selection_dir": sel,
            "source_manifest": source,
            "input_manifest": input_manifest,
            "base_candidates": cand,
            "calibration_inputs": bad_cal,
            "audit_inputs": aud,
            "output_root": tmp_path / "results",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()
    with pytest.raises(ValueError, match="calibration path differs"):
        shre.evaluate_development(args)
    assert loaded["model"] is False

    bad_audit = tmp_path / "bad_audit.safetensors"
    write_split(bad_audit, 25)
    args.calibration_inputs = cal
    args.audit_inputs = bad_audit
    with pytest.raises(ValueError, match="audit path differs"):
        shre.evaluate_development(args)
    assert loaded["model"] is False


def test_state_hull_core_is_static_without_fallback():
    source = Path(shre.__file__).read_text(encoding="utf-8")
    assert "importlib" not in source
    assert "_fallback_state_hull_exchange_path" not in source
    assert shre.state_hull_exchange_path.__module__ == "research_propagation.state_hull_exchange"
