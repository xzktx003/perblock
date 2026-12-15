from types import SimpleNamespace

import torch

from research_propagation.probe_reachable_candidates import (
    matched_riub_blocks,
    trainable_quantizer_entries,
)


class FakeWrapped(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(2))
        self.min_scale = torch.nn.Parameter(torch.ones(1))
        self.constant = torch.ones(1)
        self.params = {
            "value": self.value,
            "min_scale": self.min_scale,
            "constant": self.constant,
        }


def test_trainable_entries_expose_actual_rounding_and_scale_groups():
    block = torch.nn.Sequential(FakeWrapped())
    entries = trainable_quantizer_entries(block)
    assert [(name, group) for name, group, _ in entries] == [
        ("0.value", "rounding"),
        ("0.min_scale", "scale"),
    ]


def test_matched_riub_blocks_uses_frozen_count(tmp_path):
    path = tmp_path / "diagnostic.json"
    path.write_text(
        '{"records":[{"blocks":['
        '{"block":0,"correction_squared_norm":1,"gradient_squared_norm":1},'
        '{"block":1,"correction_squared_norm":9,"gradient_squared_norm":1},'
        '{"block":2,"correction_squared_norm":4,"gradient_squared_norm":1}'
        ']}]}'
    )
    assert matched_riub_blocks(path, 2, 3) == [1, 2]
