import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.probe_option_action_response import (
    aggregate_margin_metrics,
    apply_sparse_layer_actions,
    restore_qweights,
    sparse_action_displacement,
    summarize_audit_rows,
    validate_manifest,
    winner_and_margin_changes,
)


def _manifest():
    return {
        "protocol": {"anchor": "anchor", "task": "arc_challenge", "max_context": 16},
        "diagnostic_layers": [0, 7],
        "documents": [
            {
                "id": "doc0",
                "phase": "construction",
                "choices": ["A", "B"],
                "gold_index": 0,
                "encoded_options": [
                    {"input_ids": [1, 2, 3], "context_tokens": 2, "choice_characters": 1},
                    {"input_ids": [1, 2, 4], "context_tokens": 2, "choice_characters": 1},
                ],
            }
        ],
    }


def test_validate_manifest_rejects_duplicate_layers_and_truncation():
    valid = validate_manifest(_manifest())
    assert valid["anchor"] == "anchor"
    duplicate = _manifest()
    duplicate["diagnostic_layers"] = [0, 0]
    with pytest.raises(ValueError, match="unique"):
        validate_manifest(duplicate)
    truncated = _manifest()
    truncated["documents"][0]["encoded_options"][0]["input_ids"] = list(range(17))
    truncated["documents"][0]["encoded_options"][0]["context_tokens"] = 1
    with pytest.raises(ValueError, match="max_context"):
        validate_manifest(truncated)


def test_validate_manifest_rejects_malformed_options():
    bad = _manifest()
    bad["documents"][0]["encoded_options"][1]["choice_characters"] = 0
    with pytest.raises(ValueError, match="choice_characters"):
        validate_manifest(bad)
    bad = _manifest()
    bad["documents"].append(dict(bad["documents"][0]))
    with pytest.raises(ValueError, match="unique"):
        validate_manifest(bad)


def test_winner_margin_changes_include_non_runner_up_flips():
    row = winner_and_margin_changes([3.0, 2.0, 0.0], [0.0, 0.1, 4.0])
    assert row["anchor_winner"] == 0
    assert row["competitors"] == [1, 2]
    assert row["margin_changes"] == pytest.approx([-0.1, -4.0])
    assert row["flips"] == [False, True]


def test_winner_margin_changes_rejects_nonfinite_and_shape_mismatch():
    with pytest.raises(ValueError, match="matching"):
        winner_and_margin_changes([1.0, 0.0], [0.0])
    with pytest.raises(ValueError, match="finite"):
        winner_and_margin_changes([float("nan"), 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        winner_and_margin_changes([1.0, 0.0], [0.0, float("inf")])


def test_aggregate_margin_metrics_compare_prediction_to_zero_baseline_by_phase():
    rows = [
        {
            "layer": 0,
            "phase": "construction",
            "predicted_margin_changes": [1.0, -1.0],
            "actual_margin_changes": [0.5, -2.0],
            "predicted_flips": [False, True],
            "actual_flips": [False, False],
        },
        {
            "layer": 0,
            "phase": "audit",
            "predicted_margin_changes": [0.0],
            "actual_margin_changes": [2.0],
            "predicted_flips": [False],
            "actual_flips": [False],
        },
    ]
    metrics = aggregate_margin_metrics(rows)
    assert metrics["mae_predicted"] == pytest.approx((0.5 + 1.0 + 2.0) / 3)
    assert metrics["mae_zero_response"] == pytest.approx((0.5 + 2.0 + 2.0) / 3)
    assert metrics["actual_flip_count"] == 0
    assert metrics["predicted_flip_count"] == 1
    summary = summarize_audit_rows(rows)
    assert set(summary["by_phase"]) == {"audit", "construction"}
    assert summary["by_phase"]["audit"]["count"] == 1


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


def test_sparse_action_displacement_uses_bf16_dequantized_delta():
    module = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    delta = sparse_action_displacement(
        module,
        torch.tensor([5]),
        torch.tensor([1]),
        expected_group_size=32,
    ).to_dense()
    assert delta.shape == (1, 32)
    assert delta[0, 5].item() == pytest.approx(float(torch.tensor(0.25).to(torch.bfloat16)))
    assert delta.abs().sum().item() == pytest.approx(abs(delta[0, 5].item()))


def test_apply_sparse_layer_actions_restores_original_qweight():
    module = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    modules = {"model.layers.0.proj": module}
    bank = {
        "model.layers.0.proj.indices": torch.tensor([5, 9]),
        "model.layers.0.proj.directions": torch.tensor([1, -1]),
    }
    original = module.qweight.clone()
    originals = apply_sparse_layer_actions(modules, bank, 0, expected_group_size=32)
    edited_codes = unpack_weight_codes(module.qweight)
    assert edited_codes[0, 5] == 5
    assert edited_codes[0, 9] == 3
    assert restore_qweights(modules, originals) == 1
    assert torch.equal(module.qweight, original)


def test_apply_sparse_layer_actions_rejects_illegal_or_duplicate_codes():
    module = TinyPacked(torch.full((1, 32), 7, dtype=torch.long))
    modules = {"model.layers.0.proj": module}
    bank = {
        "model.layers.0.proj.indices": torch.tensor([5]),
        "model.layers.0.proj.directions": torch.tensor([1]),
    }
    with pytest.raises(ValueError, match="outside"):
        apply_sparse_layer_actions(modules, bank, 0, expected_group_size=32)
    bank["model.layers.0.proj.indices"] = torch.tensor([5, 5])
    bank["model.layers.0.proj.directions"] = torch.tensor([-1, -1])
    with pytest.raises(ValueError, match="duplicate"):
        apply_sparse_layer_actions(modules, bank, 0, expected_group_size=32)


def test_apply_sparse_layer_actions_rolls_back_mid_layer_failure():
    first = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    second = TinyPacked(torch.full((1, 32), 7, dtype=torch.long))
    modules = {
        "model.layers.0.first": first,
        "model.layers.0.second": second,
    }
    bank = {
        "model.layers.0.first.indices": torch.tensor([5]),
        "model.layers.0.first.directions": torch.tensor([1]),
        "model.layers.0.second.indices": torch.tensor([6]),
        "model.layers.0.second.directions": torch.tensor([1]),
    }
    first_original = first.qweight.clone()
    second_original = second.qweight.clone()
    with pytest.raises(ValueError, match="outside"):
        apply_sparse_layer_actions(modules, bank, 0, expected_group_size=32)
    assert torch.equal(first.qweight, first_original)
    assert torch.equal(second.qweight, second_original)
