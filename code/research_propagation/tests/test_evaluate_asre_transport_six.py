import argparse
import json
from pathlib import Path

import pytest
import torch

import research_propagation.evaluate_asre_transport_six as ev


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def candidate_row(idx: int) -> dict:
    return {
        "id": f"t{idx:03d}",
        "module": "model.layers.0.self_attn.q_proj",
        "row": idx,
        "group": 0,
        "receiver_col": 0,
        "supplier_col": 1,
        "receiver_direction": 1,
        "supplier_direction": -1,
        "receiver_delta_bf16": 1.0,
        "supplier_delta_bf16": -1.0,
        "proposal_score": 0.0,
        "response_energy": 0.0,
        "fold_linear": [0.0, 0.0],
        "fold_lowrank_features": [[0.0], [0.0]],
    }


def ids():
    return [f"t{i:03d}" for i in range(128)]


def input_rows(rows: int) -> torch.Tensor:
    return torch.arange(rows * ev.confirmation.preparer.SEQLEN, dtype=torch.long).reshape(
        rows,
        ev.confirmation.preparer.SEQLEN,
    )


def sealed_targets(manifest_path: Path) -> dict:
    sealed = ev.read_json(manifest_path)["sealed_audit"]
    return {
        "audit_tensor_target": str(sealed["path"]),
        "audit_receipt_target": str(sealed["receipt_path"]),
        "audit_result_target": str(sealed["audit_result_target"]),
    }


def write_minimal_peer_frozen(path: Path) -> Path:
    score_bank = write_json(path / "score_bank.json", {"scores": True})
    frozen = {
        "protocol": ev.confirmation.PROTOCOL,
        "local_gate": {"passed": True},
        "calibration_gate": {"passed": True},
        "audit_accessed": False,
        "score_bank_sha256": ev.bcrse.sha256_file(score_bank),
        **ev.confirmation.source_hashes(),
    }
    frozen_path = write_json(path / "frozen_selection.json", frozen)
    write_json(
        path / "freeze_receipt.json",
        {
            "protocol": ev.confirmation.PROTOCOL,
            "frozen_selection_sha256": ev.bcrse.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": True,
            "audit_accessed": False,
            **ev.confirmation.source_hashes(),
        },
    )
    return frozen_path


def make_fixture(tmp_path: Path):
    root = tmp_path / "fixture"
    selection_dir = root / "selection"
    source_manifest = write_json(root / "source.json", {"source": True})
    manifest = ev.confirmation.preparer.write_freeze_manifest(
        input_ids=input_rows(ev.confirmation.preparer.FREEZE_MIN_ROWS),
        output=root / "inputs",
        anchor="anchor-model",
        source="unit",
    )
    input_manifest = root / "inputs" / "asre_confirmation_manifest.json"
    ev.confirmation.preparer.write_freeze_manifest(
        input_ids=input_rows(ev.confirmation.preparer.FREEZE_MIN_ROWS),
        output=root / "peer_inputs",
        anchor="peer-anchor",
        source="unit",
    )
    peer_manifest = root / "peer_inputs" / "asre_confirmation_manifest.json"
    rows = [candidate_row(i) for i in range(128)]
    base_candidates = write_json(root / "base_candidates.json", {"candidates": rows})
    legacy_candidates = write_json(root / "legacy_candidates.json", {"candidates": rows})
    write_json(selection_dir / "score_bank.json", {"scores": True})
    frozen = {
        "protocol": ev.confirmation.PROTOCOL,
        "anchor": "anchor-model",
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": ev.bcrse.sha256_file(input_manifest),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": ev.bcrse.sha256_file(source_manifest),
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": ev.bcrse.sha256_file(base_candidates),
        "legacy_rse_selection": str(root),
        "legacy_rse_candidates": str(legacy_candidates),
        "legacy_rse_candidates_sha256": ev.bcrse.sha256_file(legacy_candidates),
        "audit_accessed": False,
        "local_gate": {"passed": True},
        "chosen": {
            "asre": {"label": "asre_k16", "k": 16},
            "fresh_bc": {"label": "fresh_bc_k1", "k": 1},
            "fresh_stale": {"label": "fresh_stale_k16", "k": 16},
            "fresh_shre": {"label": "fresh_shre_k8", "k": 8},
        },
        "selections": {
            "asre_k16": {"transport_ids": ids()},
            "fresh_bc_k1": {"transport_ids": ids()},
        },
        "score_bank_sha256": ev.bcrse.sha256_file(selection_dir / "score_bank.json"),
        **ev.confirmation.source_hashes(),
    }
    frozen_path = write_json(selection_dir / "frozen_selection.json", frozen)
    peer_frozen_path = write_minimal_peer_frozen(root / "peer")
    write_json(
        selection_dir / "freeze_receipt.json",
        {
            "protocol": ev.confirmation.PROTOCOL,
            "frozen_selection_sha256": ev.bcrse.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": True,
            "audit_accessed": False,
            **ev.confirmation.source_hashes(),
        },
    )
    pair_gate = write_json(
        root / "pair_gate.json",
        {
            "protocol": ev.confirmation.preparer.PEER_GATE_PROTOCOL,
            "passed": True,
            "selector_source_sha256": ev.bcrse.sha256_file(Path(ev.confirmation.__file__)),
            "preparer_source_sha256": ev.bcrse.sha256_file(Path(ev.confirmation.preparer.__file__)),
            "protocol_report_sha256": ev.bcrse.sha256_file(Path(ev.confirmation.PROTOCOL_REPORT)),
            "k_grid": list(ev.confirmation.preparer.K_GRID),
            "splits": {
                "construction": list(ev.confirmation.preparer.CONSTRUCTION_LOGICAL_SEGMENTS),
                "calibration": list(ev.confirmation.preparer.CALIBRATION_LOGICAL_SEGMENTS),
                "audit": list(ev.confirmation.preparer.AUDIT_LOGICAL_SEGMENTS),
            },
            "models": {
                "qwen3_4b": {
                    "frozen_selection": str(frozen_path),
                    "frozen_selection_sha256": ev.bcrse.sha256_file(frozen_path),
                    "input_manifest": str(input_manifest),
                    "input_manifest_sha256": ev.bcrse.sha256_file(input_manifest),
                    "local_gate_passed": True,
                    **sealed_targets(input_manifest),
                },
                "qwen3_8b": {
                    "frozen_selection": str(peer_frozen_path),
                    "frozen_selection_sha256": ev.bcrse.sha256_file(peer_frozen_path),
                    "input_manifest": str(peer_manifest),
                    "input_manifest_sha256": ev.bcrse.sha256_file(peer_manifest),
                    "local_gate_passed": True,
                    **sealed_targets(peer_manifest),
                },
            },
        },
    )
    audit_receipt = ev.confirmation.preparer.materialize_audit_after_preflight(
        manifest=manifest,
        manifest_path=input_manifest,
        peer_gate=pair_gate,
        input_ids=input_rows(ev.confirmation.preparer.AUDIT_SOURCE_ROWS),
    )
    replay_labels = [
        "anchor",
        "base_k0",
        "asre_k16",
        "fresh_bc_k1",
        "fresh_stale_k16",
        "fresh_shre_k8",
        "legacy_bc_rse_frozen",
        "legacy_rse_frozen",
        "singleton",
    ]
    structure_labels = [label for label in replay_labels if label not in {"anchor", "singleton"}]
    audit = write_json(
        root / "audit.json",
        {
            "protocol": ev.confirmation.PROTOCOL,
            "audit_accessed": True,
            "audit_reselection_performed": False,
            "audit_replayed_labels": replay_labels,
            "frozen_selection_sha256": ev.bcrse.sha256_file(frozen_path),
            "pair_gate_sha256": ev.bcrse.sha256_file(pair_gate),
            "primary_gate": {"primary_passed": True, "checks": {"structure_hash_restore_output_checks": True}},
            "structure_ok": True,
            "structure_receipts": {label: {"transports": 128, "integer_codes": 256} for label in structure_labels},
            "audit_input_receipt": {
                "manifest": manifest,
                "receipt": audit_receipt,
                "audit_inputs_sha256": audit_receipt["file_sha256"],
                "audit_input_ids_tensor_sha256": audit_receipt["input_ids_tensor_sha256"],
            },
            **ev.confirmation.source_hashes(),
        },
    )
    args = argparse.Namespace(
        selection_dir=selection_dir,
        audit=audit,
        pair_gate=pair_gate,
        source_manifest=source_manifest,
        base_candidates=base_candidates,
        legacy_rse_candidates=legacy_candidates,
        rule=None,
        allow_control_rule=False,
        output=root / "out",
        loader="transformers",
        gptq_backend="torch",
        dtype="bfloat16",
        batch_size=8,
        trust_remote_code=False,
        max_cuda_memory_gib=70.0,
    )
    return args


class FakeModule:
    def __init__(self):
        self.qweight = torch.zeros(1, dtype=torch.int32)
        self.infeatures = 128


class FakeModel:
    def __init__(self):
        self.module = FakeModule()

    def eval(self):
        return self

    def named_modules(self):
        return [("model.layers.0.self_attn.q_proj", self.module)]


def fake_six_main(six_args, *, model_bundle):
    task_metrics = {
        task: {"primary_metric": "acc,none", "primary_score": 0.5, "raw": {"acc,none": 0.5}}
        for task in ev.evaluate_six_tasks.TASKS
    }
    write_json(
        Path(six_args.output),
        {
            "task_metrics": task_metrics,
            "macro_average_accuracy": 0.5,
            "complete": True,
        },
    )


def patch_runtime(monkeypatch, *, fail_six: bool = False):
    calls = {"apply": 0, "restore": 0, "structure_labels": []}
    monkeypatch.setattr(ev.bcrse, "require_single_cuda", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(ev.bcrse, "validate_replay_structure", lambda **kwargs: (calls["structure_labels"].extend(kwargs["labels"]) or (True, {"ok": True})))

    def apply(_modules, transports, *, module_infeatures):
        calls["apply"] += 1
        calls["applied_transport_count"] = len(transports)
        return {"model.layers.0.self_attn.q_proj": torch.zeros(1, dtype=torch.int32)}, [{"applied": True, "transports": len(transports)}]

    def restore(_modules, originals):
        calls["restore"] += 1
        calls["restored_count"] = len(originals)
        return {"verified_equal": True, "qweight_tensors_restored": len(originals)}

    monkeypatch.setattr(ev.bcrse, "apply_transport_selection", apply)
    monkeypatch.setattr(ev.bcrse, "restore_transport_selection", restore)
    load_model = lambda _args: (object(), FakeModel(), None)

    def six_main(six_args, *, model_bundle):
        if fail_six:
            raise RuntimeError("lm_eval failed")
        fake_six_main(six_args, model_bundle=model_bundle)

    return calls, load_model, six_main


def test_runs_frozen_chosen_asre_without_reselection_and_restores(tmp_path, monkeypatch):
    args = make_fixture(tmp_path)
    calls, load_model, six_main = patch_runtime(monkeypatch)

    result = ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=six_main)

    assert result["rule"] == "asre_k16"
    assert result["chosen_asre_label"] == "asre_k16"
    assert result["selection_inside_evaluation"] is False
    assert result["transport_count"] == 128
    assert result["integer_code_edits"] == 256
    assert result["macro_average_accuracy"] == 0.5
    assert result["counts"]["candidate_materializations"] == 0
    assert result["counts"]["checkpoint_exports"] == 0
    assert calls["structure_labels"] == ["asre_k16"]
    assert calls["apply"] == 1 and calls["applied_transport_count"] == 128
    assert calls["restore"] == 1


def test_rejects_nonchosen_rule_by_default(tmp_path):
    args = make_fixture(tmp_path)
    args.rule = "fresh_bc_k1"

    with pytest.raises(ValueError, match="rule must equal frozen chosen ASRE"):
        ev.run_evaluation(args, load_model_fn=lambda _args: (None, None, None), six_main_fn=fake_six_main)


def test_rejects_hash_tamper_before_model_load(tmp_path):
    args = make_fixture(tmp_path)
    args.source_manifest.write_text(json.dumps({"source": "tampered"}), encoding="utf-8")

    def fail_load(_args):
        raise AssertionError("model load should not run after hash tamper")

    with pytest.raises(ValueError, match="source manifest hash mismatch"):
        ev.run_evaluation(args, load_model_fn=fail_load, six_main_fn=fake_six_main)


def test_rejects_legacy_candidate_same_id_tamper_before_model_load(tmp_path):
    args = make_fixture(tmp_path)
    payload = ev.read_json(args.legacy_rse_candidates)
    payload["candidates"][0]["proposal_score"] = 123.0
    write_json(args.legacy_rse_candidates, payload)

    def fail_load(_args):
        raise AssertionError("model load should not run after legacy candidate tamper")

    with pytest.raises(ValueError, match="legacy RSE candidate hash mismatch"):
        ev.run_evaluation(args, load_model_fn=fail_load, six_main_fn=fake_six_main)


def test_rejects_audit_structure_tamper_before_model_load(tmp_path):
    args = make_fixture(tmp_path)
    audit = ev.read_json(args.audit)
    audit["primary_gate"]["checks"]["structure_hash_restore_output_checks"] = False
    write_json(args.audit, audit)

    def fail_load(_args):
        raise AssertionError("model load should not run after audit structure tamper")

    with pytest.raises(ValueError, match="primary structure check"):
        ev.run_evaluation(args, load_model_fn=fail_load, six_main_fn=fake_six_main)


def test_exception_restores_and_writes_failure_artifact(tmp_path, monkeypatch):
    args = make_fixture(tmp_path)
    calls, load_model, six_main = patch_runtime(monkeypatch, fail_six=True)

    with pytest.raises(RuntimeError, match="lm_eval failed"):
        ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=six_main)

    assert calls["apply"] == 1
    assert calls["restore"] == 1
    assert (args.output / "restoration.json").is_file()
    failure = args.output.with_name(args.output.name + ".failure.json")
    assert failure.is_file()
    assert ev.read_json(failure)["restore_receipt"]["verified_equal"] is True


def test_safe_resume_requires_same_binding_and_reuses_task_checkpoint(tmp_path, monkeypatch):
    args = make_fixture(tmp_path)
    _calls, load_model, failing_six = patch_runtime(monkeypatch, fail_six=True)
    with pytest.raises(RuntimeError, match="lm_eval failed"):
        ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=failing_six)
    binding = ev.read_json(args.output / "protocol_binding.json")
    assert binding["complete"] is False

    calls, load_model, six_main = patch_runtime(monkeypatch)
    result = ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=six_main)

    assert result["rule"] == "asre_k16"
    assert calls["apply"] == 1
    assert ev.read_json(args.output / "protocol_binding.json")["complete"] is True


def test_resume_rejects_binding_mismatch(tmp_path, monkeypatch):
    args = make_fixture(tmp_path)
    _calls, load_model, failing_six = patch_runtime(monkeypatch, fail_six=True)
    with pytest.raises(RuntimeError, match="lm_eval failed"):
        ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=failing_six)
    args.batch_size = 4

    with pytest.raises(ValueError, match="binding differs"):
        ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=fake_six_main)


def test_completed_output_refuses_overwrite(tmp_path, monkeypatch):
    args = make_fixture(tmp_path)
    _calls, load_model, six_main = patch_runtime(monkeypatch)
    ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=six_main)

    with pytest.raises(FileExistsError, match="six_evaluation.json"):
        ev.run_evaluation(args, load_model_fn=load_model, six_main_fn=six_main)


def test_rejects_sealed_audit_receipt_tamper_before_model_load(tmp_path):
    args = make_fixture(tmp_path)
    input_manifest = ev.read_json(args.selection_dir / "frozen_selection.json")["input_manifest"]
    receipt_path = Path(ev.read_json(Path(input_manifest))["sealed_audit"]["receipt_path"])
    receipt = ev.read_json(receipt_path)
    receipt["selector_source_sha256"] = "0" * 64
    write_json(receipt_path, receipt)

    def fail_load(_args):
        raise AssertionError("model load should not run after receipt tamper")

    with pytest.raises(ValueError, match="selector_source_sha256 mismatch"):
        ev.run_evaluation(args, load_model_fn=fail_load, six_main_fn=fake_six_main)
