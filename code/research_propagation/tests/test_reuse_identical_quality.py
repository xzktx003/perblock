from pathlib import Path

import pytest

from research_propagation.reuse_identical_quality import file_sha256


def test_file_sha256_changes_with_content(tmp_path: Path):
    path = tmp_path / "artifact.json"
    path.write_text("a")
    first = file_sha256(path)
    path.write_text("b")
    assert file_sha256(path) != first


def test_inference_identity_helper_rejects_incomplete_checkpoint(tmp_path: Path):
    from research_propagation.evaluate_identical_sparse_pair import (
        inference_checkpoint_hashes,
    )

    with pytest.raises(FileNotFoundError):
        inference_checkpoint_hashes(tmp_path)
