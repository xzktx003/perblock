import torch

from research_propagation.probe_exact_reachable_candidates import (
    configure_w3_linears,
    score_source_block,
    score_transported_source_block,
    score_truncated_source_block,
    tree_detach_to,
)
from research_propagation.reachable_candidate_acquisition import select_reachable_blocks


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8, bias=False)

    def forward(self, hidden_states, **_kwargs):
        return (self.proj(hidden_states),)


def test_tree_detach_to_preserves_nested_structure():
    value = {"x": (torch.ones(1, requires_grad=True), [torch.zeros(1)])}
    moved = tree_detach_to(value, "cpu")
    assert isinstance(moved["x"], tuple) and isinstance(moved["x"][1], list)
    assert not moved["x"][0].requires_grad


def test_configure_w3_linears_sets_autoround_contract():
    block = TinyBlock()
    assert configure_w3_linears(block, bits=3, group_size=8) == 1
    assert block.proj.bits == 3
    assert block.proj.group_size == 8
    assert block.proj.data_type == "int"
    assert block.proj.act_bits == 16


def test_score_source_block_uses_quantizer_parameters_without_mutating_source():
    torch.manual_seed(0)
    block = TinyBlock().eval()
    before = {key: value.clone() for key, value in block.state_dict().items()}
    hidden = torch.randn(1, 3, 8)
    record = {
        "args": (hidden,),
        "kwargs": {},
        "gradient": torch.randn(1, 3, 8),
        "anchor_output": torch.randn(1, 3, 8),
    }
    row = score_source_block(
        block,
        record,
        device=torch.device("cpu"),
        bits=3,
        group_size=8,
        rounding_radius=0.1,
        scale_radius=0.1,
    )
    assert row["parameter_numel"] > 0
    assert row["rounding_parameter_numel"] == 64
    assert row["scale_parameter_numel"] > 0
    assert row["aligned_descent"] >= 0
    assert row["repair_upper_bound"] >= 0
    for key, value in block.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_truncated_probe_follows_disposable_optimizer_orbit():
    torch.manual_seed(1)
    block = TinyBlock().eval()
    before = {key: value.clone() for key, value in block.state_dict().items()}
    record = {
        "args": (torch.randn(1, 3, 8),),
        "kwargs": {},
        "gradient": torch.randn(1, 3, 8),
        "anchor_output": torch.randn(1, 3, 8),
    }
    row = score_truncated_source_block(
        block,
        record,
        device=torch.device("cpu"),
        bits=3,
        group_size=8,
        probe_steps=3,
        probe_lr=0.02,
        rounding_radius=0.1,
        scale_radius=0.1,
    )
    assert len(row["trajectory"]) == 4
    assert 0 <= row["best_probe_step"] <= 3
    assert row["truncated_reachable_improvement"] >= 0
    assert row["best_reconstruction_loss"] <= row["initial_reconstruction_loss"]
    for key, value in block.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_transported_probe_pairs_source_training_with_anchor_consumer():
    torch.manual_seed(2)
    block = TinyBlock().eval()
    before = {key: value.clone() for key, value in block.state_dict().items()}
    anchor_record = {
        "args": (torch.randn(1, 3, 8),),
        "kwargs": {},
        "gradient": torch.randn(1, 3, 8),
        "anchor_output": torch.randn(1, 3, 8),
    }
    source_hidden = torch.randn(1, 3, 8)
    with torch.no_grad():
        source_output = block(source_hidden)[0]
    source_record = {
        "args": (source_hidden,),
        "kwargs": {},
        "source_output": source_output,
    }
    row = score_transported_source_block(
        block,
        anchor_record,
        source_record,
        device=torch.device("cpu"),
        bits=3,
        group_size=8,
        rounding_radius=0.1,
        scale_radius=0.1,
    )
    assert row["parameter_numel"] > 0
    assert row["aligned_descent"] >= 0
    assert -1 <= row["transport_cosine"] <= 1
    assert row["training_reconstruction_loss"] >= 0
    assert row["deployment_reconstruction_loss"] >= 0
    for key, value in block.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_reachable_and_riub_rankings_can_select_different_blocks():
    rows = [
        {"block": 0, "acquisition_score": 0.1, "repair_upper_bound_mean": 9.0},
        {"block": 1, "acquisition_score": 0.9, "repair_upper_bound_mean": 1.0},
        {"block": 2, "acquisition_score": 0.2, "repair_upper_bound_mean": 8.0},
    ]
    assert select_reachable_blocks(rows, 2) == [1, 2]
    riub = sorted(
        row["block"]
        for row in sorted(
            rows,
            key=lambda row: (-row["repair_upper_bound_mean"], row["block"]),
        )[:2]
    )
    assert riub == [0, 2]
