import json
from pathlib import Path

import pytest
import torch

import research_propagation.evaluate_dsst_clean_six as six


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
    result_path = write_json(
        selection / "dsst_clean_result.json",
        {
            "protocol": six.ppl.selector.PROTOCOL,
            "anchor": "anchor-model",
            "source_manifest": str(source),
            "source_manifest_sha256": six.ppl.sha256_file(source),
            "selections": {"dsst_k16": {"transport_ids": ids}},
            "frozen_dsst_transports": [candidate_row(tid, i) for i, tid in enumerate(ids)],
        },
    )
    receipt_path = write_json(selection / "freeze_receipt.json", {"protocol": six.ppl.selector.PROTOCOL, "dsst_clean_result_sha256": six.ppl.sha256_file(result_path)})
    audit = write_json(tmp_path / "audit.json", {"protocol": six.ppl.selector.PROTOCOL, "audit_gate": {"primary_passed": True}, "audit_reselection_performed": False, "structure_ok": True})
    audit_receipt = write_json(
        tmp_path / "audit.json.receipt.json",
        {
            "protocol": six.ppl.selector.PROTOCOL,
            "audit_result_sha256": six.ppl.sha256_file(audit),
            "freeze_receipt_sha256": six.ppl.sha256_file(receipt_path),
            "primary_passed": True,
            "all_restore_verified": True,
        },
    )
    peer = write_json(
        tmp_path / "peer.json",
        {
            "protocol": six.ppl.preparer.PEER_GATE_PROTOCOL,
            "passed": True,
            "models": {
                "qwen3_4b": {
                    "selection_dir": str(selection),
                    "result_path": str(result_path),
                    "result_sha256": six.ppl.sha256_file(result_path),
                    "freeze_receipt": str(receipt_path),
                    "freeze_receipt_sha256": six.ppl.sha256_file(receipt_path),
                    "source_manifest": str(source),
                    "source_manifest_sha256": six.ppl.sha256_file(source),
                    "audit_result_target": str(audit),
                },
                "qwen3_8b": {"result_sha256": "8" * 64},
            },
        },
    )
    anchor_control = write_json(
        tmp_path / "anchor_six.json",
        {
            "tasks": list(six.evaluate_six_tasks.TASKS),
            "task_metrics": {"x": {"primary_score": 0.5}},
            "macro_average_accuracy": 0.5,
            "completed_tasks": 6,
            "complete": True,
            "dtype": "bfloat16",
            "batch_size": 8,
        },
    )
    asre_control = write_json(
        tmp_path / "asre_six.json",
        {
            "tasks": list(six.evaluate_six_tasks.TASKS),
            "task_metrics": {"x": {"primary_score": 0.6}},
            "macro_average_accuracy": 0.6,
            "completed_tasks": 6,
            "complete": True,
            "metrics_selection": six.evaluate_six_tasks.PRIMARY_METRICS,
        },
    )
    monkeypatch.setitem(
        six.ppl.MODEL_ARTIFACTS,
        "4b",
        {
            **six.ppl.MODEL_ARTIFACTS["4b"],
            "result_sha256": six.ppl.sha256_file(result_path),
            "freeze_receipt_sha256": six.ppl.sha256_file(receipt_path),
            "audit_sha256": six.ppl.sha256_file(audit),
            "audit_receipt_sha256": six.ppl.sha256_file(audit_receipt),
            "anchor_six_control": anchor_control,
            "anchor_six_control_sha256": six.ppl.sha256_file(anchor_control),
            "asre_six_control": asre_control,
            "asre_six_control_sha256": six.ppl.sha256_file(asre_control),
            "historical_six_macro": {"anchor": 0.5, "old_asre": 0.6},
        },
    )
    monkeypatch.setattr(six.ppl, "EXPECTED_PEER_GATE_SHA256", six.ppl.sha256_file(peer))
    return source, selection, audit, audit_receipt, peer


def args_for(tmp_path, fixture):
    source, selection, audit, audit_receipt, peer = fixture
    return type(
        "Args",
        (),
        {
            "selection_dir": selection,
            "audit": audit,
            "audit_receipt": audit_receipt,
            "peer_gate": peer,
            "source_manifest": source,
            "anchor_six_control": None,
            "asre_six_control": None,
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "dtype": "bfloat16",
            "batch_size": 8,
            "trust_remote_code": False,
            "max_cuda_memory_gib": 70.0,
        },
    )()


def patch_runtime(monkeypatch):
    monkeypatch.setattr(six.ppl, "require_physical_gpu2", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(six.bcrse, "runtime_modules", lambda _model: {})
    monkeypatch.setattr(six.bcrse, "module_infeatures", lambda _modules: {})
    monkeypatch.setattr(six.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"dsst_k16": True}))
    monkeypatch.setattr(six.bcrse, "apply_transport_selection", lambda *_args, **_kwargs: ({}, [{"applied": True}]))
    monkeypatch.setattr(six.bcrse, "restore_transport_selection", lambda *_args, **_kwargs: {"verified_equal": True})


def fake_load_model(_args):
    return object(), torch.nn.Module(), object()


def fake_six_main(args, *, model_bundle):
    write_json(
        Path(args.output),
        {
            "tasks": list(six.evaluate_six_tasks.TASKS),
            "task_metrics": {task: {"primary_score": 0.61} for task in six.evaluate_six_tasks.TASKS},
            "macro_average_accuracy": 0.61,
            "completed_tasks": 6,
            "complete": True,
        },
    )


def test_six_replay_applies_and_restores(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    patch_runtime(monkeypatch)
    result = six.evaluate_dsst_six(args_for(tmp_path, fixture), load_model_fn=fake_load_model, six_main_fn=fake_six_main)
    assert result["gate"]["primary_passed"] is True
    assert result["checkpoint_exports"] == 0
    assert (tmp_path / "out" / "six_evaluation.json").is_file()


def test_six_no_overwrite_failure(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    patch_runtime(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "six_evaluation.json").write_text("exists", encoding="utf-8")
    with pytest.raises(FileExistsError):
        six.evaluate_dsst_six(args_for(tmp_path, fixture), load_model_fn=fake_load_model, six_main_fn=fake_six_main)
    assert list(out.glob("six.failure.*.json"))


def test_six_inner_output_exists_fails_before_hooks(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "six_tasks_full.json").write_text("exists", encoding="utf-8")
    args = args_for(tmp_path, fixture)
    called = {"model": False, "apply": False}

    def load_model(_args):
        called["model"] = True
        return fake_load_model(_args)

    monkeypatch.setattr(six.bcrse, "apply_transport_selection", lambda *_args, **_kwargs: called.update(apply=True))
    with pytest.raises(FileExistsError):
        six.evaluate_dsst_six(args, load_model_fn=load_model, six_main_fn=fake_six_main)

    assert called == {"model": False, "apply": False}
    assert list(out.glob("six.failure.*.json"))


def test_six_rejects_nonfixed_dtype_before_model_load(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    args = args_for(tmp_path, fixture)
    args.dtype = "float16"
    called = False

    def load_model(_args):
        nonlocal called
        called = True
        return fake_load_model(_args)

    with pytest.raises(ValueError, match="dtype=bfloat16"):
        six.evaluate_dsst_six(args, load_model_fn=load_model, six_main_fn=fake_six_main)

    assert called is False
    assert list((tmp_path / "out").glob("six.failure.*.json"))


def test_six_failure_writer_survives_source_hash_error(tmp_path, monkeypatch):
    fixture = make_clean_fixture(tmp_path, monkeypatch)
    args = args_for(tmp_path, fixture)
    args.batch_size = 1
    monkeypatch.setattr(six, "source_hashes", lambda: (_ for _ in ()).throw(ValueError("hash drift")))

    with pytest.raises(ValueError, match="batch_size=8"):
        six.evaluate_dsst_six(args, load_model_fn=fake_load_model, six_main_fn=fake_six_main)

    failure = list((tmp_path / "out").glob("six.failure.*.json"))[0]
    assert "source_hash_error" in json.loads(failure.read_text(encoding="utf-8"))
