import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from research_propagation.prepare_rse_segments import (
    AUDIT_LOGICAL_SEGMENTS,
    CALIBRATION_LOGICAL_SEGMENTS,
    CONSTRUCTION_LOGICAL_SEGMENTS,
    MIN_ROWS,
    PROPOSAL_LOGICAL_SEGMENTS,
    PROTOCOL,
    PROTOCOL_REPORT,
    SEQLEN,
    split_rse_segments,
    tensor_sha256,
    validate_rse_manifest,
    write_split_outputs,
)


def source_ids(rows: int = MIN_ROWS) -> torch.Tensor:
    return torch.arange(rows * SEQLEN, dtype=torch.long).reshape(rows, SEQLEN)


def test_split_requires_at_least_20_segments_and_2048_seqlen():
    with pytest.raises(ValueError, match="at least 20"):
        split_rse_segments(source_ids(MIN_ROWS - 1))
    with pytest.raises(ValueError, match="at least 20"):
        split_rse_segments(torch.zeros((MIN_ROWS, SEQLEN - 1), dtype=torch.long))


def test_split_uses_protocol_registered_contiguous_test_segments():
    ids = source_ids()

    splits = split_rse_segments(ids)

    assert torch.equal(splits["proposal"], ids[list(PROPOSAL_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["construction"], ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["calibration"], ids[list(CALIBRATION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["audit"], ids[list(AUDIT_LOGICAL_SEGMENTS)])


def test_write_outputs_are_physically_separate_and_precommit_audit(tmp_path):
    ids = source_ids()

    manifest = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "rse_segments",
        anchor_tokenizer="qwen-anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "rse_segments" / "rse_segments_manifest.json"
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["protocol"] == PROTOCOL
    assert on_disk["protocol_report"] == PROTOCOL_REPORT
    assert on_disk["dataset"] == "wikitext/wikitext-2-raw-v1 test"
    assert on_disk["anchor_tokenizer"] == "qwen-anchor"
    assert on_disk["continuous_token_stream"] is True
    assert on_disk["physical_separation"] is True
    assert on_disk["proposal"]["logical_segments"] == [13]
    assert on_disk["construction"]["logical_segments"] == [14, 15]
    assert on_disk["calibration"]["logical_segments"] == [16, 17]
    assert on_disk["audit"]["logical_segments"] == [18, 19]
    paths = {on_disk[name]["path"] for name in ("proposal", "construction", "calibration", "audit")}
    assert len(paths) == 4
    for name in ("proposal", "construction", "calibration", "audit"):
        tensor = load_file(on_disk[name]["path"], device="cpu")["input_ids"]
        assert list(tensor.shape) == on_disk[name]["shape"]
        assert tensor_sha256(tensor) == on_disk[name]["input_ids_tensor_sha256"]
    validate_rse_manifest(manifest_path, anchor="qwen-anchor")


def test_validate_manifest_detects_file_and_tensor_tamper(tmp_path):
    ids = source_ids()
    write_split_outputs(
        input_ids=ids,
        output=tmp_path / "rse_segments",
        anchor_tokenizer="anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "rse_segments" / "rse_segments_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    audit_path = manifest["audit"]["path"]
    save_file({"input_ids": torch.zeros((2, SEQLEN), dtype=torch.long)}, audit_path)

    with pytest.raises(ValueError, match="audit file hash mismatch"):
        validate_rse_manifest(manifest_path, anchor="anchor")


def test_validate_manifest_detects_anchor_and_audit_commitment_tamper(tmp_path):
    ids = source_ids()
    write_split_outputs(
        input_ids=ids,
        output=tmp_path / "rse_segments",
        anchor_tokenizer="anchor-4b",
        source="unit-test",
    )
    manifest_path = tmp_path / "rse_segments" / "rse_segments_manifest.json"

    with pytest.raises(ValueError, match="anchor/tokenizer"):
        validate_rse_manifest(manifest_path, anchor="anchor-8b")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit"]["input_ids_tensor_sha256"] = "0" * 64
    tampered_path = tmp_path / "rse_segments" / "tampered_manifest.json"
    tampered_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="audit tensor hash mismatch"):
        validate_rse_manifest(tampered_path, anchor="anchor-4b")


def test_manifest_supports_distinct_4b_and_8b_anchor_bindings(tmp_path):
    ids = source_ids()
    manifest_4b = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "rse_4b",
        anchor_tokenizer="qwen3-4b",
        source="unit-test",
    )
    manifest_8b = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "rse_8b",
        anchor_tokenizer="qwen3-8b",
        source="unit-test",
    )

    assert manifest_4b["anchor_tokenizer"] == "qwen3-4b"
    assert manifest_8b["anchor_tokenizer"] == "qwen3-8b"
    assert manifest_4b["audit"]["file_sha256"] == manifest_8b["audit"]["file_sha256"]
    validate_rse_manifest(tmp_path / "rse_4b" / "rse_segments_manifest.json", anchor="qwen3-4b")
    validate_rse_manifest(tmp_path / "rse_8b" / "rse_segments_manifest.json", anchor="qwen3-8b")
