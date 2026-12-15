import json

import pytest
import torch
from safetensors.torch import load_file

from research_propagation.prepare_aqct_segments import SEQLEN, split_aqct_segments, write_aqct_segments


def test_split_aqct_segments_uses_frozen_disjoint_ranges():
    tokens = torch.arange(9 * SEQLEN).reshape(1, -1)
    construction, audit = split_aqct_segments(tokens)
    assert tuple(construction.shape) == (3, SEQLEN)
    assert tuple(audit.shape) == (2, SEQLEN)
    assert construction[:, 0].tolist() == [4 * SEQLEN, 5 * SEQLEN, 6 * SEQLEN]
    assert audit[:, 0].tolist() == [7 * SEQLEN, 8 * SEQLEN]
    assert not set(construction.flatten().tolist()) & set(audit.flatten().tolist())


def test_split_rejects_short_or_ambiguous_stream():
    with pytest.raises(ValueError, match="insufficient"):
        split_aqct_segments(torch.ones(1, 8 * SEQLEN, dtype=torch.long))
    with pytest.raises(ValueError, match="single flat"):
        split_aqct_segments(torch.ones(2, 9 * SEQLEN, dtype=torch.long))


def test_write_creates_physically_separate_hashed_files(tmp_path):
    construction = torch.arange(3 * SEQLEN).reshape(3, SEQLEN)
    audit = torch.arange(2 * SEQLEN).reshape(2, SEQLEN) + 100_000
    manifest = write_aqct_segments(
        tmp_path / "inputs",
        anchor="anchor",
        construction=construction,
        audit=audit,
    )
    construction_path = tmp_path / "inputs" / "construction_segments_4_5_6.safetensors"
    audit_path = tmp_path / "inputs" / "audit_segments_7_8.safetensors"
    assert load_file(str(construction_path))["input_ids"].equal(construction)
    assert load_file(str(audit_path))["input_ids"].equal(audit)
    assert manifest["construction"]["logical_segments"] == [4, 5, 6]
    assert manifest["audit"]["logical_segments"] == [7, 8]
    assert len(manifest["construction"]["file_sha256"]) == 64
    assert len(manifest["audit"]["file_sha256"]) == 64
    assert json.loads((tmp_path / "inputs" / "manifest.json").read_text())["seqlen"] == SEQLEN
    with pytest.raises(FileExistsError):
        write_aqct_segments(
            tmp_path / "inputs",
            anchor="anchor",
            construction=construction,
            audit=audit,
        )
