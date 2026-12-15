import json
from pathlib import Path

import pytest
import torch

import research_propagation.evaluate_dsst_clean_ppl as ppl


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def candidate_row(id_: str, row: int) -> dict:
    return {
        "id": id_,
        "module": "model.layers.0.self_attn.v_proj",
        "row": row,
        "group": 0,
        "receiver_col": 2,
        "supplier_col": 3,
        "receiver_direction": 1,
        "supplier_direction": -1,
        "receiver_delta_bf16": 0.5,
        "supplier_delta_bf16": -0.5,
        "proposal_score": 0.0,
        "response_energy": 0.0,
        "fold_linear": [0.0, 0.0],
        "fold_lowrank_features": [[0.0], [0.0]],
    }


def make_clean_fixture(tmp_path: Path, monkeypatch):
    source = write_json(tmp_path / "source.json", {"source": True})
    selection = tmp_path / "selection"
    selection.mkdir()
    ids = [f"t{i:03d}" for i in range(128)]
    result = {
        "protocol": ppl.selector.PROTOCOL,
        "anchor": "anchor-model",
        "source_manifest": str(source),
        "source_manifest_sha256": ppl.sha256_file(source),
        "selections": {"dsst_k16": {"transport_ids": ids}},
        "frozen_dsst_transports": [candidate_row(tid, i) for i, tid in enumerate(ids)],
    }
    result_path = write_json(selection / "dsst_clean_result.json", result)
    receipt_path = write_json(selection / "freeze_receipt.json", {"protocol": ppl.selector.PROTOCOL, "dsst_clean_result_sha256": ppl.sha256_file(result_path)})
    audit = write_json(
        tmp_path / "audit.json",
        {
            "protocol": ppl.selector.PROTOCOL,
            "audit_gate": {"primary_passed": True},
            "audit_reselection_performed": False,
            "structure_ok": True,
        },
    )
    audit_receipt = write_json(
        tmp_path / "audit.json.receipt.json",
        {
            "protocol": ppl.selector.PROTOCOL,
            "audit_result_sha256": ppl.sha256_file(audit),
            "freeze_receipt_sha256": ppl.sha256_file(receipt_path),
            "primary_passed": True,
            "all_restore_verified": True,
        },
    )
    peer = write_json(
        tmp_path / "peer.json",
        {
            "protocol": ppl.preparer.PEER_GATE_PROTOCOL,
            "passed": True,
            "models": {
                "qwen3_4b": {
                    "selection_dir": str(selection),
                    "result_path": str(result_path),
                    "result_sha256": ppl.sha256_file(result_path),
                    "freeze_receipt": str(receipt_path),
                    "freeze_receipt_sha256": ppl.sha256_file(receipt_path),
                    "source_manifest": str(source),
                    "source_manifest_sha256": ppl.sha256_file(source),
                    "audit_result_target": str(audit),
                },
                "qwen3_8b": {
                    "selection_dir": str(tmp_path / "other"),
                    "result_sha256": "8" * 64,
                    "local_gate_passed": True,
                },
            },
        },
    )
    full_inputs = tmp_path / "inputs.safetensors"
    full_inputs.write_bytes(b"inputs")
    control = write_json(
        tmp_path / "asre_ppl.json",
        {
            "full_inputs_sha256": ppl.sha256_file(full_inputs),
            "state_results": {"anchor": {}, "base_k0": {}, "legacy_rse": {}},
        },
    )
    monkeypatch.setitem(
        ppl.MODEL_ARTIFACTS,
        "4b",
        {
            **ppl.MODEL_ARTIFACTS["4b"],
            "result_sha256": ppl.sha256_file(result_path),
            "freeze_receipt_sha256": ppl.sha256_file(receipt_path),
            "audit_sha256": ppl.sha256_file(audit),
            "audit_receipt_sha256": ppl.sha256_file(audit_receipt),
            "asre_ppl_control": control,
            "asre_ppl_control_sha256": ppl.sha256_file(control),
            "historical_ppl_controls": {
                "anchor": {"wiki": 12.0, "c4": 18.0},
                "inherited_base": {"wiki": 10.5, "c4": 17.0},
                "old_asre": {"wiki": 10.4, "c4": 16.9},
            },
        },
    )
    monkeypatch.setattr(ppl, "EXPECTED_PEER_GATE_SHA256", ppl.sha256_file(peer))
    monkeypatch.setattr(ppl, "EXPECTED_FULL_INPUTS", full_inputs)
    monkeypatch.setattr(ppl, "EXPECTED_FULL_INPUTS_SHA256", ppl.sha256_file(full_inputs))
    monkeypatch.setattr(ppl, "FULL_INPUT_SHAPES", {"wiki": [1, 2048], "c4": [1, 2048]})
    return source, selection, audit, audit_receipt, peer, full_inputs


def args_for(tmp_path, fixture):
    source, selection, audit, audit_receipt, peer, full_inputs = fixture
    return type(
        "Args",
        (),
        {
            "selection_dir": selection,
            "audit": audit,
            "audit_receipt": audit_receipt,
            "peer_gate": peer,
            "source_manifest": source,
            "full_inputs": full_inputs,
            "control_ppl": None,
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "dtype": "bfloat16",
            "batch_size": 8,
            "max_cuda_memory_gib": 70.0,
        },
    )()


def patch_runtime(monkeypatch):
    monkeypatch.setattr(ppl, "require_physical_gpu2", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(ppl.evaluate_code_atom_ppl, "load_ppl_inputs", lambda _path: {"wiki": torch.ones(1, 2048, dtype=torch.long), "c4": torch.ones(1, 2048, dtype=torch.long)})
    monkeypatch.setattr(ppl.evaluate_code_atom_ppl, "evaluate_state", lambda *_args, **_kwargs: {"wiki": {"perplexity": 10.0}, "c4": {"perplexity": 16.0}})
    monkeypatch.setattr(ppl.bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(ppl.bcrse, "runtime_modules", lambda _model: {})
    monkeypatch.setattr(ppl.bcrse, "module_infeatures", lambda _modules: {})
    monkeypatch.setattr(ppl.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"dsst_k16": True}))
    monkeypatch.setattr(ppl.bcrse, "apply_transport_selection", lambda *_args, **_kwargs: ({}, [{"applied": True}]))
    monkeypatch.setattr(ppl.bcrse, "restore_transport_selection", lambda *_args, **_kwargs: {"verified_equal": True})


def test_ppl_replay_writes_gate_and_bindings(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    patch_runtime(monkeypatch)
    result = ppl.evaluate_dsst_ppl(args_for(tmp_path, fixture))
    assert result["gate"]["passed"] is True
    assert result["checkpoint_exports"] == 0
    assert result["candidate_materializations"] == 0
    assert (tmp_path / "out" / "ppl_evaluation.json").is_file()


def test_ppl_restore_false_writes_failure(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    patch_runtime(monkeypatch)
    monkeypatch.setattr(ppl.bcrse, "restore_transport_selection", lambda *_args, **_kwargs: {"verified_equal": False})
    with pytest.raises(RuntimeError, match="restore"):
        ppl.evaluate_dsst_ppl(args_for(tmp_path, fixture))
    assert list((tmp_path / "out").glob("ppl.failure.*.json"))


def test_ppl_failure_writer_survives_source_hash_error(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    patch_runtime(monkeypatch)
    monkeypatch.setattr(ppl, "source_hashes", lambda: (_ for _ in ()).throw(ValueError("hash drift")))
    monkeypatch.setattr(ppl.bcrse, "restore_transport_selection", lambda *_args, **_kwargs: {"verified_equal": False})
    with pytest.raises(Exception):
        ppl.evaluate_dsst_ppl(args_for(tmp_path, fixture))
    failure = list((tmp_path / "out").glob("ppl.failure.*.json"))[0]
    assert "source_hash_error" in json.loads(failure.read_text(encoding="utf-8"))


def test_ppl_rejects_nonfixed_batch_before_model_load(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    args = args_for(tmp_path, fixture)
    args.batch_size = 1
    called = False

    def load_model(*_args, **_kwargs):
        nonlocal called
        called = True
        return torch.nn.Module()

    monkeypatch.setattr(ppl.bcrse, "load_runtime_model", load_model)
    with pytest.raises(ValueError, match="batch_size=8"):
        ppl.evaluate_dsst_ppl(args)

    assert called is False
    assert list((tmp_path / "out").glob("ppl.failure.*.json"))
