from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: E402
    _parse_block_indices,
    _resolve_materialized_block_indices,
    aggregate_block_gains,
    adaptive_positive_train_gate,
    average_anchor_proximal_gradients,
    average_reconstruction_gradients,
    average_suffix_linear_gradients,
    block_one_step_lr,
    capture_layer_contexts_with_gradients,
    replay_frozen_suffix,
    sha256_tensor,
    suffix_counterfactual_nll,
    validate_probe_audit,
)


def _row(gain: float, *, anchor: float = 10.0) -> dict[str, float | int]:
    return {"nll_gain": gain, "anchor_nll": anchor, "counterfactual_nll": anchor - gain, "reconstruction_loss_before_step": 1.0, "reconstruction_loss_after_step": 0.5, "qdq_projection_calls": 2, "qdq_projected_calls": 1, "qdq_mean_projected_ratio": 0.03}


def test_sha256_tensor_supports_bfloat16_storage() -> None:
    tensor = torch.tensor([0.25, -1.5, 3.0], dtype=torch.bfloat16)
    expected = hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    assert sha256_tensor(tensor) == expected


def test_gain_aggregation_ranks_by_mean_minus_one_standard_error() -> None:
    summary, selected = aggregate_block_gains({0: [_row(1.0), _row(1.0)], 1: [_row(3.0), _row(-1.0)], 2: [_row(0.8), _row(0.8)]}, selected_count=2)
    scores = {row["block"]: row["acquisition_score"] for row in summary}
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(-1.0)
    assert selected == [0, 2]


def test_gain_aggregation_selects_at_most_k_strict_positive_scores() -> None:
    _, selected = aggregate_block_gains({0: [_row(0.2), _row(0.2)], 1: [_row(-0.5), _row(-0.5)], 2: [_row(0.0), _row(0.0)], 3: [_row(1.0), _row(1.0)]}, selected_count=3)
    assert selected == [3, 0]


def test_low_fidelity_aggregation_keeps_top_k_even_when_scores_are_negative() -> None:
    summary, selected = aggregate_block_gains({3: [_row(-0.3)], 7: [_row(-0.1)], 9: [_row(-0.2)]}, selected_count=2, allow_nonpositive=True)
    assert [row["block"] for row in summary] == [3, 7, 9]
    assert selected == [7, 9]


def test_block_subset_must_be_sorted_unique_and_in_range() -> None:
    assert _parse_block_indices(None, 4) == [0, 1, 2, 3]
    assert _parse_block_indices("1,3", 4) == [1, 3]
    with pytest.raises(ValueError, match="ascending"):
        _parse_block_indices("3,1", 4)
    with pytest.raises(ValueError, match="outside"):
        _parse_block_indices("4", 4)


def test_materialized_blocks_default_to_selected_blocks_for_legacy_export() -> None:
    assert _resolve_materialized_block_indices(None, probed_blocks=[2, 19, 36, 39], selected_blocks=[36]) == [36]
    assert _resolve_materialized_block_indices(None, probed_blocks=[15, 32, 36, 38], selected_blocks=[36, 32, 38, 15]) == [15, 32, 36, 38]


def test_explicit_materialized_blocks_must_be_sorted_unique_and_probed() -> None:
    assert _resolve_materialized_block_indices("2,19", probed_blocks=[2, 19, 36, 39], selected_blocks=[36]) == [2, 19]
    with pytest.raises(ValueError, match="ascending"):
        _resolve_materialized_block_indices("19,2", probed_blocks=[2, 19, 36, 39], selected_blocks=[36])
    with pytest.raises(ValueError, match="subset"):
        _resolve_materialized_block_indices("2,18", probed_blocks=[2, 19, 36, 39], selected_blocks=[36])


def test_gain_aggregation_allows_empty_selection_when_all_scores_nonpositive() -> None:
    _, selected = aggregate_block_gains({0: [_row(-0.1), _row(-0.1)], 1: [_row(0.0), _row(0.0)], 2: [_row(1.0), _row(-1.0)]}, selected_count=2)
    assert selected == []


def test_gain_aggregation_counts_shared_candidate_qdq_once_per_block() -> None:
    rows = []
    for gain in (0.2, 0.3, 0.4, 0.5):
        row = _row(gain)
        row["shared_candidate_across_folds"] = True
        rows.append(row)
    summary, _ = aggregate_block_gains({0: rows}, selected_count=1)
    assert summary[0]["qdq_projection_calls"] == 2
    assert summary[0]["qdq_projected_calls"] == 1


def test_adaptive_positive_train_gate_waits_for_soft_prefix_and_uses_train_lcb() -> None:
    rows = {
        2: [_row(0.20), _row(0.20)],
        6: [_row(0.10), _row(0.00)],
        28: [_row(0.40), _row(0.40)],
    }
    before_soft = adaptive_positive_train_gate({2: rows[2]}, {6: 1.0}, min_generate=2)
    assert before_soft["stop"] is False
    decision = adaptive_positive_train_gate(
        {2: rows[2], 6: rows[6]},
        {28: 0.5},
        min_generate=2,
        confidence_z=1.0,
    )
    assert decision["stop"] is True
    assert decision["positive_blocks"] == [2]
    assert decision["calibration"]["quality_metrics_read"] is False
    assert decision["calibration"]["heldout_or_test_read"] is False


def test_average_reconstruction_gradients_matches_mean_of_segment_gradients() -> None:
    block = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        block.weight.zero_()
    records = [{"args": (torch.tensor([[1.0]]),), "kwargs": {}, "output": torch.tensor([[2.0]])}, {"args": (torch.tensor([[3.0]]),), "kwargs": {}, "output": torch.tensor([[-3.0]])}]
    gradients, before = average_reconstruction_gradients(block, records, (block.weight,), device=torch.device("cpu"))
    assert before == pytest.approx(2.0)
    assert gradients[0] is not None
    assert gradients[0].item() == pytest.approx(1.0)


def test_average_anchor_proximal_gradients_targets_anchor_outputs() -> None:
    block = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        block.weight.fill_(1.0)
    records = [
        {"args": (torch.tensor([[2.0]]),), "kwargs": {}, "output": torch.tensor([[0.0]])},
        {"args": (torch.tensor([[4.0]]),), "kwargs": {}, "output": torch.tensor([[4.0]])},
    ]
    gradients, before = average_anchor_proximal_gradients(
        block,
        records,
        (block.weight,),
        device=torch.device("cpu"),
    )
    assert before == pytest.approx(0.75)
    assert gradients[0] is not None
    assert gradients[0].item() == pytest.approx(1.0)


def test_average_suffix_linear_gradients_uses_anchor_cotangent() -> None:
    block = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        block.weight.fill_(1.0)
    records = [
        {
            "args": (torch.tensor([[2.0]]),),
            "kwargs": {},
            "output": torch.tensor([[2.0]]),
            "cotangent": torch.tensor([[3.0]]),
        },
        {
            "args": (torch.tensor([[4.0]]),),
            "kwargs": {},
            "output": torch.tensor([[4.0]]),
            "cotangent": torch.tensor([[-1.0]]),
        },
    ]
    gradients, before = average_suffix_linear_gradients(
        block,
        records,
        (block.weight,),
        device=torch.device("cpu"),
    )
    assert before == pytest.approx(0.0)
    assert gradients[0] is not None
    assert gradients[0].item() == pytest.approx(1.0)


def test_block_one_step_lr_uses_last_lr_only_for_final_decoder_block() -> None:
    assert block_one_step_lr(0, depth=3, middle_lr=0.02, last_lr=0.01) == pytest.approx(0.02)
    assert block_one_step_lr(1, depth=3, middle_lr=0.02, last_lr=0.01) == pytest.approx(0.02)
    assert block_one_step_lr(2, depth=3, middle_lr=0.02, last_lr=0.01) == pytest.approx(0.01)


class _ToyLayer(torch.nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta
        self.calls: list[float | None] = []

    def forward(self, hidden: torch.Tensor, *, marker: float | None = None) -> tuple[torch.Tensor]:
        self.calls.append(marker)
        return (hidden + self.delta,)


class _ToyBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_ToyLayer(1.0), _ToyLayer(2.0), _ToyLayer(3.0)])
        self.norm = torch.nn.Identity()


class _ToyAnchor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _ToyBackbone()
        self.lm_head = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.tensor([[0.0], [1.0]]))


def test_suffix_replay_replaces_only_boundary_activation_and_passes_context() -> None:
    anchor = _ToyAnchor()
    logits = replay_frozen_suffix(anchor, block_index=0, replacement_hidden=torch.zeros(1, 3, 1), layer_kwargs={"marker": 7.0})
    assert torch.allclose(logits[..., 1], torch.full((1, 3), 5.0))
    assert anchor.model.layers[0].calls == []
    assert anchor.model.layers[1].calls == [7.0]
    assert anchor.model.layers[2].calls == [7.0]


def test_suffix_counterfactual_nll_uses_next_token_labels() -> None:
    anchor = _ToyAnchor()
    input_ids = torch.tensor([[0, 1, 1]])
    low = suffix_counterfactual_nll(anchor, block_index=2, replacement_hidden=torch.full((1, 3, 1), -8.0), input_ids=input_ids)
    high = suffix_counterfactual_nll(anchor, block_index=2, replacement_hidden=torch.full((1, 3, 1), 8.0), input_ids=input_ids)
    assert high < low


def test_audit_gate_rejects_checkpoint_or_validation_touch() -> None:
    valid = {"validation_or_test_input": None, "audit": {"model_checkpoint_written": False, "deployable_candidate_training_steps": 0, "ephemeral_optimizer_steps": 4}}
    validate_probe_audit(valid)
    invalid = dict(valid)
    invalid["audit"] = dict(valid["audit"], model_checkpoint_written=True)
    with pytest.raises(ValueError, match="checkpoint"):
        validate_probe_audit(invalid)


def test_audit_allows_materialization_without_replay_when_selection_tensors_are_reused() -> None:
    payload = {
        "validation_or_test_input": None,
        "configuration": {"probed_blocks": [2, 5]},
        "audit": {
            "model_checkpoint_written": True,
            "selected_candidate_materialized": True,
            "deployable_candidate_training_steps": 0,
            "ephemeral_optimizer_steps": 2,
            "selection_probe_optimizer_steps": 2,
            "optimizer_updates_executed": 2,
            "selected_candidate_replay_optimizer_steps": 0,
            "materialized_candidate_replay_optimizer_steps": 0,
            "selection_candidate_tensors_reused_for_materialization": True,
            "materialized_blocks": [5],
        },
    }
    validate_probe_audit(payload)


def test_audit_rejects_replay_count_that_ignores_selection_tensor_reuse_flag() -> None:
    payload = {
        "validation_or_test_input": None,
        "configuration": {"probed_blocks": [2, 5]},
        "audit": {
            "model_checkpoint_written": True,
            "selected_candidate_materialized": True,
            "deployable_candidate_training_steps": 0,
            "ephemeral_optimizer_steps": 3,
            "selection_probe_optimizer_steps": 2,
            "optimizer_updates_executed": 3,
            "selected_candidate_replay_optimizer_steps": 1,
            "materialized_candidate_replay_optimizer_steps": 1,
            "selection_candidate_tensors_reused_for_materialization": True,
            "materialized_blocks": [5],
        },
    }
    with pytest.raises(ValueError, match="candidate replay audit"):
        validate_probe_audit(payload)


class TinyLayer(torch.nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **_kwargs) -> torch.Tensor:
        return hidden_states + self.proj(hidden_states)


class TinyBackbone(torch.nn.Module):
    def __init__(self, depth: int, hidden: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([TinyLayer(hidden) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(hidden)


class TinyCausalLM(torch.nn.Module):
    def __init__(self, *, depth: int = 2, vocab: int = 7, hidden: int = 5) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.model = TinyBackbone(depth, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        del use_cache
        hidden_states = self.embed(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        hidden_states = self.model.norm(hidden_states)
        return SimpleNamespace(logits=self.lm_head(hidden_states))


def test_capture_layer_contexts_with_gradients_records_block_cotangents() -> None:
    torch.manual_seed(0)
    model = TinyCausalLM().eval()
    input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    anchor_nll, records = capture_layer_contexts_with_gradients(model, input_ids)
    assert anchor_nll > 0.0
    assert sorted(records) == [0, 1]
    for record in records.values():
        assert record["cotangent"].shape == record["output"].shape
        assert torch.isfinite(record["cotangent"]).all()
        assert abs(record["cotangent_nll"] - anchor_nll) < 1e-5
