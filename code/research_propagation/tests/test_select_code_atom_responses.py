import pytest
import torch

from research_propagation.select_code_atom_responses import phase_tensors


def test_phase_split_never_includes_other_phase_rows_or_labels():
    metadata = {"rows": [{"id": name, "phase": phase, "option_index": option}
                         for name, phase in (("a", "construction"), ("b", "audit")) for option in range(4)]}
    manifest = {"documents": [{"id": "a", "phase": "construction", "choices": [1]*4, "gold_index": 1},
                              {"id": "b", "phase": "audit", "choices": [1]*4, "gold_index": 3}]}
    tensors = {"scores": torch.arange(8).float(), "responses": torch.arange(24).reshape(8, 3).float()}
    scores, response, gold, ids = phase_tensors(metadata, tensors, manifest, "construction")
    assert ids == ["a"] and gold.tolist() == [1]
    assert scores.tolist() == [[0, 1, 2, 3]]
    assert torch.equal(response[0], tensors["responses"][:4].double())
    tensors["responses"][4:] = float("nan")
    manifest["documents"][1]["gold_index"] = -100
    assert torch.equal(phase_tensors(metadata, tensors, manifest, "construction")[1], response)
    metadata["rows"][0]["phase"] = "audit"
    with pytest.raises(ValueError, match="phase mismatch"):
        phase_tensors(metadata, tensors, manifest, "construction")
