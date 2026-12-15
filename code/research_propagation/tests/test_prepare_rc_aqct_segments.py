import torch
from safetensors.torch import load_file

from research_propagation.prepare_rc_aqct_segments import (
    AUDIT_LOGICAL_SEGMENTS,
    CALIBRATION_LOGICAL_SEGMENTS,
    CONSTRUCTION_LOGICAL_SEGMENTS,
    split_rc_aqct_segments,
    write_split_outputs,
)


def test_split_rc_aqct_segments_uses_physical_disjoint_files(tmp_path):
    ids = torch.arange(11 * 2048, dtype=torch.long).reshape(11, 2048)
    splits = split_rc_aqct_segments(ids)

    assert torch.equal(splits["construction"], ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["calibration"], ids[list(CALIBRATION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["audit"], ids[list(AUDIT_LOGICAL_SEGMENTS)])

    manifest = write_split_outputs(input_ids=ids, output=tmp_path / "out", anchor_tokenizer="anchor", source="unit")

    paths = {name: manifest[name]["path"] for name in ("construction", "calibration", "audit")}
    assert len(set(paths.values())) == 3
    assert manifest["protocol"] == "state_conditional_reliability_aqct"
    assert manifest["protocol_report"] == "report/state_conditional_reliability_aqct_protocol_20260914-201100.md"
    assert "created_at" in manifest
    assert manifest["physical_separation"] is True
    assert manifest["construction"]["shape"] == [3, 2048]
    assert manifest["calibration"]["shape"] == [2, 2048]
    assert manifest["audit"]["shape"] == [2, 2048]
    assert len(manifest["audit"]["input_ids_tensor_sha256"]) == 64
    assert torch.equal(load_file(paths["audit"])["input_ids"], ids[[9, 10]])


def test_split_requires_at_least_segment_10_and_2048_seqlen():
    bad = torch.zeros((10, 2048), dtype=torch.long)
    try:
        split_rc_aqct_segments(bad)
    except ValueError as exc:
        assert "at least 11" in str(exc)
    else:
        raise AssertionError("expected split failure")
