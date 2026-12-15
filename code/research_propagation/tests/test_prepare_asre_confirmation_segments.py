import json

import pytest
import torch
from safetensors.torch import load_file, save_file

import research_propagation.prepare_asre_confirmation_segments as asre


def source_ids(rows: int = asre.MIN_ROWS) -> torch.Tensor:
    return torch.arange(rows * asre.SEQLEN, dtype=torch.long).reshape(rows, asre.SEQLEN)


def write_source(path, ids):
    save_file({"input_ids": ids}, str(path))
    return path


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def make_frozen(path, *, gate=True):
    selection_dir = path.with_suffix("") if path.suffix else path
    frozen_path = selection_dir / "frozen_selection.json"
    score_bank_path = selection_dir / "score_bank.json"
    write_json(score_bank_path, {"protocol": "anchor_safe_reached_exchange_confirmation", "scores": True})
    score_bank_sha = asre.sha256_file(score_bank_path)
    hashes = asre.source_hashes()
    frozen = {
        "protocol": "anchor_safe_reached_exchange_confirmation",
        "protocol_report_hash": hashes["protocol_report_sha256"],
        "selector_source_hash": hashes["selector_source_sha256"],
        "preparer_source_hash": hashes["preparer_source_sha256"],
        "local_gate": {"passed": gate},
        "audit_accessed": False,
        "score_bank_sha256": score_bank_sha,
    }
    frozen_path = write_json(frozen_path, frozen)
    receipt = {
        "protocol": "anchor_safe_reached_exchange_confirmation",
        "frozen_selection_sha256": asre.sha256_file(frozen_path),
        "score_bank_sha256": score_bank_sha,
        "local_gate_passed": gate,
        "audit_accessed": False,
        "protocol_report_hash": hashes["protocol_report_sha256"],
        "selector_source_hash": hashes["selector_source_sha256"],
        "preparer_source_hash": hashes["preparer_source_sha256"],
    }
    write_json(selection_dir / "freeze_receipt.json", receipt)
    return frozen_path


def copy_peer_manifest(path, manifest_path):
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["anchor_tokenizer"] = "qwen3-8b"
    payload["tokenization"]["anchor_tokenizer"] = "qwen3-8b"
    payload["sealed_audit"]["path"] = str(path.parent / "peer_audit_30_31.safetensors")
    payload["sealed_audit"]["receipt_path"] = str(path.parent / "peer_audit_30_31_receipt.json")
    payload["sealed_audit"]["audit_result_target"] = str(path.parent / "peer_audit.json")
    return write_json(path, payload)


def make_peer_gate(
    path,
    *,
    manifest_path,
    frozen_paths,
    passed=True,
    gate_passed=True,
    manifest_sha=None,
    peer_manifest_path=None,
    target_overrides=None,
):
    peer_manifest_path = copy_peer_manifest(path.parent / "peer_manifest.json", manifest_path) if peer_manifest_path is None else peer_manifest_path
    current_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    peer_manifest = json.loads(peer_manifest_path.read_text(encoding="utf-8"))
    manifest_sha = asre.sha256_file(manifest_path) if manifest_sha is None else manifest_sha
    target_overrides = target_overrides or {}
    models = {
        "qwen3_4b": {
            "frozen_selection": str(frozen_paths[0]),
            "frozen_selection_sha256": asre.sha256_file(frozen_paths[0]),
            "input_manifest": str(manifest_path),
            "input_manifest_sha256": manifest_sha,
            "audit_tensor_target": current_manifest["sealed_audit"]["path"],
            "audit_receipt_target": current_manifest["sealed_audit"]["receipt_path"],
            "audit_result_target": current_manifest["sealed_audit"]["audit_result_target"],
            "local_gate_passed": gate_passed,
        },
        "qwen3_8b": {
            "frozen_selection": str(frozen_paths[1]),
            "frozen_selection_sha256": asre.sha256_file(frozen_paths[1]),
            "input_manifest": str(peer_manifest_path),
            "input_manifest_sha256": asre.sha256_file(peer_manifest_path),
            "audit_tensor_target": peer_manifest["sealed_audit"]["path"],
            "audit_receipt_target": peer_manifest["sealed_audit"]["receipt_path"],
            "audit_result_target": peer_manifest["sealed_audit"]["audit_result_target"],
            "local_gate_passed": gate_passed,
        },
    }
    for model_name, overrides in target_overrides.items():
        models[model_name].update(overrides)
    payload = {
        "protocol": asre.PEER_GATE_PROTOCOL,
        "passed": passed,
        "protocol_report_sha256": asre.sha256_file(asre.Path(asre.PROTOCOL_REPORT)),
        "preparer_source_sha256": asre.source_hashes()["preparer_source_sha256"],
        "selector_source_sha256": asre.source_hashes()["selector_source_sha256"],
        "k_grid": list(asre.K_GRID),
        "splits": {
            "construction": list(asre.CONSTRUCTION_LOGICAL_SEGMENTS),
            "calibration": list(asre.CALIBRATION_LOGICAL_SEGMENTS),
            "audit": list(asre.AUDIT_LOGICAL_SEGMENTS),
        },
        "models": models,
    }
    return write_json(path, payload)


def test_prepare_freeze_writes_only_construction_calibration_and_sealed_audit_spec(tmp_path):
    ids = source_ids(asre.FREEZE_MIN_ROWS)
    out = tmp_path / "asre"

    manifest = asre.write_freeze_manifest(input_ids=ids, output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["protocol"] == asre.PROTOCOL
    assert on_disk["construction"]["logical_segments"] == [26, 27]
    assert on_disk["calibration"]["logical_segments"] == [28, 29]
    assert on_disk["sealed_audit"]["logical_segments"] == [30, 31]
    assert on_disk["minimum_source_rows"] == asre.FREEZE_MIN_ROWS
    assert on_disk["freeze_source_rows"] == 30
    assert on_disk["audit_source_rows"] == 32
    assert on_disk["freeze_tokenization"]["source_rows"] == 30
    assert on_disk["audit_tokenization"]["source_rows"] == 32
    assert "file_sha256" not in on_disk["sealed_audit"]
    assert "input_ids_tensor_sha256" not in on_disk["sealed_audit"]
    assert not (out / "audit_30_31.safetensors").exists()
    assert not (out / "audit_30_31_receipt.json").exists()
    assert on_disk["dataset_fingerprint"] == asre.DATASET_FINGERPRINT
    assert on_disk["tokenization"]["add_special_tokens"] is False
    assert on_disk["tokenization"]["join_separator"] == "\n\n"
    asre.validate_freeze_manifest(manifest_path, anchor="qwen3-4b", verify_non_audit_files=True)


def test_prepare_freeze_requires_exactly_30_rows_and_refuses_overwrite(tmp_path):
    with pytest.raises(ValueError, match=r"exact shape \[30, 2048\]"):
        asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS - 1), output=tmp_path / "bad", anchor="a", source="unit")
    with pytest.raises(ValueError, match=r"exact shape \[30, 2048\]"):
        asre.write_freeze_manifest(input_ids=source_ids(asre.AUDIT_SOURCE_ROWS), output=tmp_path / "too_many", anchor="a", source="unit")
    assert not (tmp_path / "too_many" / "audit_30_31.safetensors").exists()
    assert not (tmp_path / "too_many" / "audit_30_31_receipt.json").exists()

    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="a", source="unit")
    with pytest.raises(FileExistsError):
        asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="a", source="unit")


def test_command_prepare_freeze_default_tokenizes_only_30_rows(tmp_path, monkeypatch):
    calls = []

    def fake_tokenize(anchor, *, rows=asre.MIN_ROWS):
        calls.append((anchor, rows))
        return source_ids(rows)

    monkeypatch.setattr(asre, "tokenize_wikitext_test", fake_tokenize)
    args = type("Args", (), {"output": tmp_path / "asre", "anchor": "qwen3-4b"})()

    manifest = asre.command_prepare_freeze(args)

    assert calls == [("qwen3-4b", asre.FREEZE_MIN_ROWS)]
    assert manifest["freeze_source_rows"] == 30
    assert not (args.output / "audit_30_31.safetensors").exists()


def test_validate_manifest_default_does_not_touch_audit_loader(tmp_path, monkeypatch):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="anchor", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sealed_audit"]["path"] = str(tmp_path / "missing_audit.safetensors")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    calls = {"read": 0}

    def fail_if_called(_path):
        calls["read"] += 1
        raise AssertionError("validator must not read audit tensors")

    monkeypatch.setattr(asre, "_read_input_ids", fail_if_called)

    checked = asre.validate_freeze_manifest(manifest_path, anchor="anchor")

    assert checked["sealed_audit"]["logical_segments"] == [30, 31]
    assert calls["read"] == 0


def test_materialize_audit_requires_peer_gate_and_writes_receipt_hashes(tmp_path):
    freeze_ids = source_ids(asre.FREEZE_MIN_ROWS)
    audit_source = source_ids(asre.AUDIT_SOURCE_ROWS)
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=freeze_ids, output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b])

    receipt = asre.materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate, input_ids=audit_source)

    audit_path = out / "audit_30_31.safetensors"
    receipt_path = out / "audit_30_31_receipt.json"
    audit_ids = load_file(str(audit_path), device="cpu")["input_ids"]
    assert torch.equal(audit_ids, audit_source[list(asre.AUDIT_LOGICAL_SEGMENTS)])
    assert receipt["file_sha256"] == asre.sha256_file(audit_path)
    assert receipt["input_ids_tensor_sha256"] == asre.tensor_sha256(audit_ids)
    assert receipt["preparer_source_sha256"] == asre.source_hashes()["preparer_source_sha256"]
    assert receipt["selector_source_sha256"] == asre.source_hashes()["selector_source_sha256"]
    assert receipt["sealed_audit_spec_sha256"] == asre.json_sha256(json.loads(manifest_path.read_text(encoding="utf-8"))["sealed_audit"])
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["manifest_sha256"] == asre.sha256_file(manifest_path)


def test_materialize_rejects_gate_false_before_creating_audit(tmp_path):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    peer_gate = make_peer_gate(
        tmp_path / "crossmodel_peer_gate.json",
        manifest_path=manifest_path,
        frozen_paths=[frozen_a, frozen_b],
        passed=False,
    )

    with pytest.raises(ValueError, match="did not pass"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate, input_ids=source_ids())

    assert not (out / "audit_30_31.safetensors").exists()
    assert not (out / "audit_30_31_receipt.json").exists()


def test_materialize_rejects_manifest_and_frozen_tamper_before_audit(tmp_path):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    bad_manifest_gate = make_peer_gate(
        tmp_path / "bad_manifest_gate.json",
        manifest_path=manifest_path,
        frozen_paths=[frozen_a, frozen_b],
        manifest_sha="0" * 64,
    )
    with pytest.raises(ValueError, match="input manifest hash mismatch"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=bad_manifest_gate, input_ids=source_ids())

    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b])
    frozen_a.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="frozen selection hash mismatch"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate, input_ids=source_ids())

    assert not (out / "audit_30_31.safetensors").exists()


def test_peer_gate_requires_exact_two_models_and_current_targets(tmp_path):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    bad_target = make_peer_gate(
        tmp_path / "bad_target_gate.json",
        manifest_path=manifest_path,
        frozen_paths=[frozen_a, frozen_b],
        target_overrides={"qwen3_4b": {"audit_tensor_target": str(tmp_path / "wrong.safetensors")}},
    )
    with pytest.raises(ValueError, match="audit tensor target mismatch"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=bad_target, input_ids=source_ids())

    gate = json.loads(bad_target.read_text(encoding="utf-8"))
    gate["models"].pop("qwen3_8b")
    missing_model = write_json(tmp_path / "missing_model_gate.json", gate)
    with pytest.raises(ValueError, match="exactly models"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=missing_model, input_ids=source_ids())

    bad_source = make_peer_gate(tmp_path / "bad_source_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b])
    payload = json.loads(bad_source.read_text(encoding="utf-8"))
    payload["selector_source_sha256"] = "0" * 64
    bad_source = write_json(tmp_path / "bad_source_gate.json", payload)
    with pytest.raises(ValueError, match="selector source hash"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=bad_source, input_ids=source_ids())


def test_materialize_rejects_local_gate_failure_and_output_overwrite(tmp_path):
    ids = source_ids(asre.AUDIT_SOURCE_ROWS)
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    bad_gate = make_peer_gate(
        tmp_path / "bad_gate.json",
        manifest_path=manifest_path,
        frozen_paths=[frozen_a, frozen_b],
        gate_passed=False,
    )
    with pytest.raises(ValueError, match="local gate failed"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=bad_gate, input_ids=ids)

    frozen_bad = make_frozen(tmp_path / "frozen_bad.json", gate=False)
    frozen_b = make_frozen(tmp_path / "frozen_b2.json")
    frozen_gate = make_peer_gate(
        tmp_path / "frozen_gate.json",
        manifest_path=manifest_path,
        frozen_paths=[frozen_bad, frozen_b],
    )
    with pytest.raises(ValueError, match="local calibration gate"):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=frozen_gate, input_ids=ids)

    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b])
    (out / "audit_30_31.safetensors").write_bytes(b"exists")
    with pytest.raises(FileExistsError):
        asre.materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate, input_ids=ids)


def test_command_failure_writes_failure_artifact_without_audit(tmp_path):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b], passed=False)
    source = write_source(tmp_path / "source.safetensors", source_ids())
    args = type(
        "Args",
        (),
        {
            "manifest": manifest_path,
            "peer_gate": peer_gate,
            "input_ids": source,
            "failure_output": out,
        },
    )()

    with pytest.raises(ValueError):
        asre.command_materialize_audit(args)

    failure = json.loads((out / "failure_materialize_audit.json").read_text(encoding="utf-8"))
    assert failure["phase"] == "materialize_audit"
    assert failure["audit_accessed"] is False
    assert not (out / "audit_30_31.safetensors").exists()


def test_command_materialize_gate_false_does_not_load_source(tmp_path, monkeypatch):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b], passed=False)
    calls = {"load": 0}

    def fail_if_called(_path):
        calls["load"] += 1
        raise AssertionError("source loader must not run before peer gate passes")

    monkeypatch.setattr(asre, "load_source_input_ids", fail_if_called)
    args = type(
        "Args",
        (),
        {"manifest": manifest_path, "peer_gate": peer_gate, "input_ids": tmp_path / "source.safetensors", "failure_output": out},
    )()

    with pytest.raises(ValueError, match="did not pass"):
        asre.command_materialize_audit(args)

    failure = json.loads((out / "failure_materialize_audit.json").read_text(encoding="utf-8"))
    assert calls["load"] == 0
    assert failure["audit_accessed"] is False
    assert not (out / "audit_30_31.safetensors").exists()


def test_command_materialize_source_failure_marks_audit_accessed(tmp_path, monkeypatch):
    out = tmp_path / "asre"
    asre.write_freeze_manifest(input_ids=source_ids(asre.FREEZE_MIN_ROWS), output=out, anchor="qwen3-4b", source="unit")
    manifest_path = out / "asre_confirmation_manifest.json"
    frozen_a = make_frozen(tmp_path / "frozen_a.json")
    frozen_b = make_frozen(tmp_path / "frozen_b.json")
    peer_gate = make_peer_gate(tmp_path / "crossmodel_peer_gate.json", manifest_path=manifest_path, frozen_paths=[frozen_a, frozen_b])

    def fail_source(_path):
        raise RuntimeError("source read started")

    monkeypatch.setattr(asre, "load_source_input_ids", fail_source)
    args = type(
        "Args",
        (),
        {"manifest": manifest_path, "peer_gate": peer_gate, "input_ids": tmp_path / "source.safetensors", "failure_output": out},
    )()

    with pytest.raises(RuntimeError, match="source read started"):
        asre.command_materialize_audit(args)

    failure = json.loads((out / "failure_materialize_audit.json").read_text(encoding="utf-8"))
    assert failure["audit_accessed"] is True
    assert not (out / "audit_30_31.safetensors").exists()


def test_command_materialize_corrupted_manifest_writes_failure_artifact(tmp_path):
    out = tmp_path / "asre"
    out.mkdir()
    manifest_path = out / "asre_confirmation_manifest.json"
    manifest_path.write_text("{not-json", encoding="utf-8")
    peer_gate = tmp_path / "crossmodel_peer_gate.json"
    peer_gate.write_text("{}", encoding="utf-8")
    args = type(
        "Args",
        (),
        {"manifest": manifest_path, "peer_gate": peer_gate, "input_ids": tmp_path / "source.safetensors", "failure_output": out},
    )()

    with pytest.raises(json.JSONDecodeError):
        asre.command_materialize_audit(args)

    failure = json.loads((out / "failure_materialize_audit.json").read_text(encoding="utf-8"))
    assert failure["audit_accessed"] is False
    assert failure["exception_type"] == "JSONDecodeError"


def test_cli_help_contains_two_stage_commands():
    parser = asre.build_parser()
    help_text = parser.format_help()
    assert "prepare-freeze" in help_text
    assert "materialize-audit" in help_text
