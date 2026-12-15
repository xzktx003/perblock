import json

import pytest
import torch
from safetensors.torch import load_file

from research_propagation.prepare_pex_aqct_segments import (
    AUDIT_LOGICAL_SEGMENTS,
    CALIBRATION_LOGICAL_SEGMENTS,
    CONSTRUCTION_LOGICAL_SEGMENTS,
    MIN_ROWS,
    PROTOCOL,
    SEQLEN,
    split_pex_aqct_segments,
    tensor_sha256,
    write_split_outputs,
)


def source_ids(rows: int = MIN_ROWS) -> torch.Tensor:
    return torch.arange(rows * SEQLEN, dtype=torch.long).reshape(rows, SEQLEN)


def test_split_requires_at_least_13_rows():
    with pytest.raises(ValueError, match="at least 13"):
        split_pex_aqct_segments(source_ids(MIN_ROWS - 1))


def test_split_uses_construction_calibration_and_new_audit_11_12():
    ids = source_ids()

    splits = split_pex_aqct_segments(ids)

    assert torch.equal(splits["construction"], ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["calibration"], ids[list(CALIBRATION_LOGICAL_SEGMENTS)])
    assert torch.equal(splits["audit"], ids[list(AUDIT_LOGICAL_SEGMENTS)])


def test_write_outputs_are_physically_separate_and_hashed(tmp_path):
    ids = source_ids()

    manifest = write_split_outputs(
        input_ids=ids,
        output=tmp_path / "pex_segments",
        anchor_tokenizer="anchor",
        source="unit-test",
    )
    manifest_path = tmp_path / "pex_segments" / "pex_aqct_segments_manifest.json"
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["protocol"] == PROTOCOL
    assert on_disk["physical_separation"] is True
    assert on_disk["construction"]["logical_segments"] == [4, 5, 6]
    assert on_disk["calibration"]["logical_segments"] == [7, 8]
    assert on_disk["audit"]["logical_segments"] == [11, 12]
    paths = {on_disk[name]["path"] for name in ("construction", "calibration", "audit")}
    assert len(paths) == 3
    for name in ("construction", "calibration", "audit"):
        tensor = load_file(on_disk[name]["path"], device="cpu")["input_ids"]
        assert list(tensor.shape) == on_disk[name]["shape"]
        assert tensor_sha256(tensor) == on_disk[name]["input_ids_tensor_sha256"]
