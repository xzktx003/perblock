import json

import pytest
import torch
from safetensors.torch import load_file, save_file

import research_propagation.prepare_bcrse_segments as bcrse
from research_propagation.prepare_bcrse_segments import (
    AUDIT_LOGICAL_SEGMENTS,
    CALIBRATION_LOGICAL_SEGMENTS,
    CONSTRUCTION_LOGICAL_SEGMENTS,
    MIN_ROWS,
    PROTOCOL,
    PROTOCOL_REPORT,
    SEQLEN,
    split_bcrse_segments,
    tensor_sha256,
    validate_bcrse_manifest,
    write_split_outputs,
)


def source_ids(rows: int = MIN_ROWS) -> torch.Tensor:
    return torch.arange(rows * SEQLEN, dtype=torch.long).reshape(rows, SEQLEN)


def test_split_requires_at_least_26_segments_and_2048_seqlen():
    with pytest.raises(ValueError, match="at least 26"):
        split_bcrse_segments(source_ids(MIN_ROWS - 1))
    with pytest.raises(ValueError, match="at least 26"):
        split_bcrse_segments(torch.zeros((MIN_ROWS, SEQLEN - 1), dtype=torch.long))


def test_split_uses_protocol_registered_contiguous_test_segments():
    ids = source_ids()

    splits = split_bcrse_segments(ids)

    assert torch.equal(splits["construction"], ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["calibration"], ids[list(CALIBRATION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["audit"], ids[list(AUDIT_LOGICAL_SEGMENTS)])


def test_write_outputs_are_physically_separate_and_precommit_audit(tmp_path):
    ids = source_ids()

    manifest = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_segments",
        anchor_tokenizer="qwen-anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "bcrse_segments" / "bcrse_segments_manifest.json"
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["protocol"] == PROTOCOL
    assert on_disk["protocol_report"] == PROTOCOL_REPORT
    assert on_disk["dataset"] == "wikitext/wikitext-2-raw-v1 test"
    assert on_disk["anchor_tokenizer"] == "qwen-anchor"
    assert on_disk["continuous_token_stream"] is True
    assert on_disk["physical_separation"] is True
    assert on_disk["minimum_source_rows"] == 26
    assert on_disk["construction"]["logical_segments"] == [20, 21]
    assert on_disk["calibration"]["logical_segments"] == [22, 23]
    assert on_disk["audit"]["logical_segments"] == [24, 25]
    paths = {on_disk[name]["path"] for name in ("construction", "calibration", "audit")}
    assert len(paths) == 3
    for name in ("construction", "calibration", "audit"):
        tensor = load_file(on_disk[name]["path"], device="cpu")["input_ids"]
        assert list(tensor.shape) == on_disk[name]["shape"]
        assert tensor_sha256(tensor) == on_disk[name]["input_ids_tensor_sha256"]
    validate_bcrse_manifest(manifest_path, anchor="qwen-anchor", strict=True)


def test_validate_manifest_default_does_not_touch_audit_loader(tmp_path, monkeypatch):
    ids = source_ids()
    write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_segments",
        anchor_tokenizer="anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "bcrse_segments" / "bcrse_segments_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit"]["path"] = str(tmp_path / "missing_audit.safetensors")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    calls = {"read": 0}

    def fail_if_called(_path):
        calls["read"] += 1
        raise AssertionError("validator default must not read split tensors")

    monkeypatch.setattr(bcrse, "_read_input_ids", fail_if_called)

    checked = validate_bcrse_manifest(manifest_path, anchor="anchor")

    assert checked["audit"]["logical_segments"] == [24, 25]
    assert calls["read"] == 0


def test_strict_validate_detects_file_and_tensor_tamper(tmp_path):
    ids = source_ids()
    write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_segments",
        anchor_tokenizer="anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "bcrse_segments" / "bcrse_segments_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    audit_path = manifest["audit"]["path"]
    save_file({"input_ids": torch.zeros((2, SEQLEN), dtype=torch.long)}, audit_path)

    validate_bcrse_manifest(manifest_path, anchor="anchor")
    with pytest.raises(ValueError, match="audit file hash mismatch"):
        validate_bcrse_manifest(manifest_path, anchor="anchor", strict=True)


def test_validate_manifest_detects_anchor_and_audit_commitment_tamper(tmp_path):
    ids = source_ids()
    write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_segments",
        anchor_tokenizer="anchor-4b",
        source="unit-test",
    )
    manifest_path = tmp_path / "bcrse_segments" / "bcrse_segments_manifest.json"

    with pytest.raises(ValueError, match="anchor/tokenizer"):
        validate_bcrse_manifest(manifest_path, anchor="anchor-8b")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit"]["input_ids_tensor_sha256"] = "0" * 64
    tampered_path = tmp_path / "bcrse_segments" / "tampered_manifest.json"
    tampered_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    validate_bcrse_manifest(tampered_path, anchor="anchor-4b")
    with pytest.raises(ValueError, match="audit tensor hash mismatch"):
        validate_bcrse_manifest(tampered_path, anchor="anchor-4b", strict=True)


def test_manifest_supports_distinct_4b_and_8b_anchor_bindings(tmp_path):
    ids = source_ids()
    manifest_4b = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_4b",
        anchor_tokenizer="qwen3-4b",
        source="unit-test",
    )
    manifest_8b = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "bcrse_8b",
        anchor_tokenizer="qwen3-8b",
        source="unit-test",
    )

    assert manifest_4b["anchor_tokenizer"] == "qwen3-4b"
    assert manifest_8b["anchor_tokenizer"] == "qwen3-8b"
    assert manifest_4b["audit"]["file_sha256"] == manifest_8b["audit"]["file_sha256"]
    validate_bcrse_manifest(tmp_path / "bcrse_4b" / "bcrse_segments_manifest.json", anchor="qwen3-4b")
    validate_bcrse_manifest(tmp_path / "bcrse_8b" / "bcrse_segments_manifest.json", anchor="qwen3-8b")
