import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.audit_code_atom_selection import apply_selection_actions, restore_selection_actions
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.confirm_code_atom_selection import (
    load_wiki_guard,
    shifted_nll_from_logits,
    validate_confirmation_manifests,
)


def _manifest(doc_ids, phases, anchor="anchor"):
    docs = []
    for doc_id, phase in zip(doc_ids, phases):
        docs.append({
            "id": doc_id,
            "phase": phase,
            "choices": ["A", "B", "C", "D"],
            "gold_index": 0,
            "encoded_options": [
                {"input_ids": [1, 2, 3], "context_tokens": 2, "choice_characters": 1},
                {"input_ids": [1, 2, 4], "context_tokens": 2, "choice_characters": 1},
                {"input_ids": [1, 2, 5], "context_tokens": 2, "choice_characters": 1},
                {"input_ids": [1, 2, 6], "context_tokens": 2, "choice_characters": 1},
            ],
        })
    return {"protocol": {"anchor": anchor, "task": "arc_challenge", "max_context": 16},
            "diagnostic_layers": [0], "documents": docs}


def test_validate_confirmation_manifests_requires_disjoint_confirmation_same_anchor():
    source = _manifest(["a", "b"], ["construction", "audit"])
    evaluation = _manifest(["c", "d"], ["confirmation", "confirmation"])
    checked_source, checked_eval = validate_confirmation_manifests(source, evaluation)
    assert len(checked_source["documents"]) == 2
    assert len(checked_eval["documents"]) == 2
    with pytest.raises(ValueError, match="overlap"):
        validate_confirmation_manifests(source, _manifest(["b"], ["confirmation"]))
    with pytest.raises(ValueError, match="phase='confirmation'"):
        validate_confirmation_manifests(source, _manifest(["e"], ["audit"]))
    with pytest.raises(ValueError, match="same anchor"):
        validate_confirmation_manifests(source, _manifest(["e"], ["confirmation"], anchor="other"))


def test_shifted_nll_from_logits_uses_next_token_targets():
    ids = torch.tensor([[0, 1, 2] + [0] * 2045])
    logits = torch.full((1, 2048, 3), -10.0)
    logits[0, 0, 1] = 10.0
    logits[0, 1, 2] = 10.0
    logits[0, 2:, 0] = 10.0
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 3), ids[:, 1:].reshape(-1), reduction="mean")
    assert shifted_nll_from_logits(logits, ids) == pytest.approx(float(expected))
    wrong = logits.clone()
    wrong[0, 0] = torch.tensor([10.0, -10.0, -10.0])
    assert shifted_nll_from_logits(wrong, ids) > shifted_nll_from_logits(logits, ids)


def test_load_wiki_guard_shape_and_key(tmp_path):
    path = tmp_path / "wiki.safetensors"
    save_file({"input_ids": torch.zeros(8, 2048, dtype=torch.long)}, str(path))
    assert tuple(load_wiki_guard(path).shape) == (8, 2048)
    bad = tmp_path / "bad.safetensors"
    save_file({"input_ids": torch.zeros(7, 2048, dtype=torch.long)}, str(bad))
    with pytest.raises(ValueError, match=r"\[8, 2048\]"):
        load_wiki_guard(bad)


class TinyPacked(torch.nn.Module):
    def __init__(self, codes):
        super().__init__()
        self.bits = 3
        self.group_size = 32
        self.infeatures = 32
        self.outfeatures = 1
        self.register_buffer("qweight", pack_weight_codes(codes))
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((1, 1), 3), bits=3, packed_words=1))
        self.register_buffer("scales", torch.tensor([[0.25]], dtype=torch.float32))


def test_confirmation_reuses_apply_restore_helpers():
    module = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    modules = {"model.layers.0.proj": module}
    bank = {"model.layers.0.proj.indices": torch.tensor([5]),
            "model.layers.0.proj.directions": torch.tensor([1])}
    originals, _checks = apply_selection_actions(modules, bank, expected_group_size=32)
    assert unpack_weight_codes(module.qweight)[0, 5] == 5
    restored = restore_selection_actions(modules, originals)
    assert restored["verified_equal"] is True
    assert (unpack_weight_codes(module.qweight) == 4).all()
