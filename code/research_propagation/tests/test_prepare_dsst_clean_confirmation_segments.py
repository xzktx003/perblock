import json
from pathlib import Path

import pytest
import torch

import research_propagation.prepare_dsst_clean_confirmation_segments as prep


def rows(n: int) -> torch.Tensor:
    return torch.arange(n * prep.SEQLEN, dtype=torch.long).reshape(n, prep.SEQLEN)


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def peer_gate(path: Path, manifest_path: Path) -> Path:
    manifest = prep.read_json(manifest_path)
    sealed = manifest["sealed_audit"]
    payload = {
        "protocol": prep.PEER_GATE_PROTOCOL,
        "passed": True,
        "models": {
            "qwen3_4b": {
                "input_manifest_sha256": prep.sha256_file(manifest_path),
                "audit_tensor_target": sealed["path"],
                "audit_receipt_target": sealed["receipt_path"],
                "audit_result_target": sealed["audit_result_target"],
            },
            "qwen3_8b": {
                "input_manifest_sha256": "8" * 64,
                "audit_tensor_target": str(path.parent / "peer.safetensors"),
                "audit_receipt_target": str(path.parent / "peer_receipt.json"),
                "audit_result_target": str(path.parent / "peer_audit.json"),
            },
        },
    }
    return write_json(path, payload)


def test_prepare_freeze_writes_no_audit_and_materialize_requires_peer_gate(tmp_path):
    out = tmp_path / "inputs"
    manifest = prep.write_freeze_manifest(input_ids=rows(36), output=out, anchor="anchor", source="unit")
    manifest_path = out / "dsst_clean_manifest.json"

    assert Path(manifest["construction"]["path"]).is_file()
    assert Path(manifest["calibration"]["path"]).is_file()
    assert not Path(manifest["sealed_audit"]["path"]).exists()
    assert "file_sha256" not in manifest["sealed_audit"]

    with pytest.raises(FileNotFoundError):
        prep.preflight_materialize_audit(manifest_path=manifest_path, peer_gate=tmp_path / "missing_gate.json")

    gate = peer_gate(tmp_path / "peer_gate.json", manifest_path)
    receipt = prep.materialize_audit(manifest_path=manifest_path, peer_gate=gate, input_ids=rows(38))
    assert Path(receipt["audit_path"]).is_file()
    assert receipt["logical_segments"] == [36, 37]


def test_materialize_rejects_prefix_mismatch(tmp_path):
    out = tmp_path / "inputs"
    prep.write_freeze_manifest(input_ids=rows(36), output=out, anchor="anchor", source="unit")
    manifest_path = out / "dsst_clean_manifest.json"
    gate = peer_gate(tmp_path / "peer_gate.json", manifest_path)
    bad = rows(38)
    bad[0, 0] = 999
    with pytest.raises(ValueError, match="first 36 rows"):
        prep.materialize_audit(manifest_path=manifest_path, peer_gate=gate, input_ids=bad)


def test_materialize_rejects_existing_audit_target_and_writes_failure(tmp_path):
    out = tmp_path / "inputs"
    manifest = prep.write_freeze_manifest(input_ids=rows(36), output=out, anchor="anchor", source="unit")
    manifest_path = out / "dsst_clean_manifest.json"
    gate = peer_gate(tmp_path / "peer_gate.json", manifest_path)
    Path(manifest["sealed_audit"]["path"]).write_text("preexisting", encoding="utf-8")

    with pytest.raises(ValueError, match="sealed audit target already exists"):
        prep.materialize_audit(manifest_path=manifest_path, peer_gate=gate, input_ids=rows(38))

    assert list(out.glob("materialize-audit.failure.*.json"))


def test_materialize_peer_fail_does_not_call_loader(tmp_path):
    out = tmp_path / "inputs"
    prep.write_freeze_manifest(input_ids=rows(36), output=out, anchor="anchor", source="unit")
    manifest_path = out / "dsst_clean_manifest.json"
    bad_gate = write_json(tmp_path / "bad_peer_gate.json", {"protocol": prep.PEER_GATE_PROTOCOL, "passed": False})
    called = False

    def loader(_manifest):
        nonlocal called
        called = True
        return rows(38)

    with pytest.raises(ValueError, match="peer gate not passed"):
        prep.materialize_audit_from_loader(manifest_path=manifest_path, peer_gate=bad_gate, load_source=loader)

    assert called is False
    assert list(out.glob("materialize-audit.failure.*.json"))


def test_rejects_float_source_before_cast(tmp_path):
    with pytest.raises(ValueError, match="integer dtype"):
        prep.write_freeze_manifest(input_ids=rows(36).float(), output=tmp_path / "inputs", anchor="anchor", source="unit")
