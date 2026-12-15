from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes, _unpack_zero_codes
from research_propagation.probe_code_pressure_sketch import (
    CPSProbeConfig,
    _capture_and_score_fold,
    _parse_block_indices,
    _summarize_selection,
    build_protocol,
    preflight,
    require_single_visible_gpu,
)


class FakePackedLinear(torch.nn.Module):
    def __init__(self, codes: torch.Tensor, *, scale: float = 0.25, zero: int = 4):
        super().__init__()
        self.register_buffer("qweight", pack_weight_codes(codes))
        groups = codes.shape[1] // 32
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((groups, codes.shape[0]), zero - 1), bits=3, packed_words=1))
        self.register_buffer("scales", torch.full((groups, codes.shape[0]), scale))

    def forward(self, x):
        codes = torch.as_tensor(codes_from_fake(self), device=x.device, dtype=x.dtype)
        zeros = _unpack_zero_codes(self.qzeros.detach().cpu(), bits=3, out_features=codes.shape[0]).to(x.device, x.dtype) + 1
        scales = self.scales.to(x.device, x.dtype)
        weight = scales.t().repeat_interleave(32, dim=1) * (codes - zeros.t().repeat_interleave(32, dim=1))
        return x @ weight.t()


def codes_from_fake(module: FakePackedLinear) -> torch.Tensor:
    from research_propagation.anchor_code_repair import unpack_weight_codes

    return unpack_weight_codes(module.qweight)


class FakeLayer(torch.nn.Module):
    def __init__(self, codes: torch.Tensor):
        super().__init__()
        self.q_proj = FakePackedLinear(codes)

    def forward(self, x):
        return torch.tanh(self.q_proj(x))


class FakeSourceLayer(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.q_proj = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(weight)


class FakeAnchor(torch.nn.Module):
    def __init__(self, codes: torch.Tensor):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([FakeLayer(codes)])
        self.embed = torch.nn.Embedding(40, codes.shape[1])
        self.lm_head = torch.nn.Linear(codes.shape[0], 40, bias=False)
        with torch.no_grad():
            self.embed.weight.fill_(0.01)
            self.lm_head.weight.fill_(0.02)

    def parameters(self, recurse: bool = True):
        return super().parameters(recurse=recurse)

    def forward(self, input_ids, use_cache=False):
        del use_cache
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(x))


def small_config(tmp_path: Path) -> CPSProbeConfig:
    return CPSProbeConfig(
        source=str(tmp_path / "source"),
        anchor=str(tmp_path / "anchor"),
        output=str(tmp_path / "probe.json"),
        segments=1,
        selected_count=1,
        group_size=32,
        sketch_count=2,
        event_budget=2,
        row_group_budget=2,
        pool_multiplier=2,
        response_chunk_size=2,
        row_chunk_size=1,
        control_mode="all",
    )


def test_protocol_records_real_runner_controls(tmp_path):
    config = small_config(tmp_path)
    payload = build_protocol(config)
    assert payload["method"].endswith("code-pressure-response-sketch-gate0")
    assert payload["forbidden_paths"]["model_checkpoint_written"] is False
    assert "task_only_same_budget_train_fold_only" in payload["matched_controls_to_report"]
    assert payload["audit"]["pool_multiplier"] == 4 or payload["audit"]["pool_multiplier"] == config.pool_multiplier


def test_preflight_checks_paths_without_cuda_or_model_load(tmp_path):
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    source.mkdir()
    anchor.mkdir()
    config = small_config(tmp_path)
    payload = preflight(config)
    assert payload["status"] == "preflight"
    assert payload["source_exists"] is True
    assert payload["anchor_exists"] is True
    assert payload["ready_for_probe"] is True


def test_single_gpu_contract_rejects_missing_or_multiple(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match="exactly one"):
        require_single_visible_gpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="exactly one"):
        require_single_visible_gpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert require_single_visible_gpu() == "3"


def test_parse_block_indices_validation():
    assert _parse_block_indices("0,2", 3) == [0, 2]
    with pytest.raises(ValueError):
        _parse_block_indices("2,0", 3)
    with pytest.raises(ValueError):
        _parse_block_indices("3", 3)


def test_capture_and_score_fold_streams_fake_qlinear_hooks(tmp_path):
    codes = torch.full((4, 32), 4, dtype=torch.int64)
    anchor = FakeAnchor(codes)
    source_weight = torch.full((4, 32), -0.5)
    source_layers = torch.nn.ModuleList([FakeSourceLayer(source_weight)])
    input_ids = torch.arange(8).reshape(1, 8)
    config = small_config(tmp_path)

    loss, rows = _capture_and_score_fold(
        anchor=anchor,
        source_layers=source_layers,
        input_ids=input_ids,
        fold=0,
        blocks={0},
        config=config,
        event_cache={},
    )

    assert loss > 0
    assert 0 in rows
    assert rows[0]["module_rows"]
    module_row = rows[0]["module_rows"][0]
    assert module_row["module"] == "q_proj"
    assert module_row["event_pool_size"] <= config.event_budget * config.sketch_count * config.pool_multiplier
    assert module_row["coverage"]["sketch_count"] == config.sketch_count
    assert module_row["event_audit"]["qzeros_real_zero_offset"].endswith("+1_test_fallback")
    assert "task_only_same_budget_train_fold_only" in module_row["control_scores"]
    assert rows[0]["edited_codes"] > 0

    summaries, selected = _summarize_selection(
        fold_rows={0: [rows[0]]},
        selected_count=1,
        standard_error_weight=1.0,
    )
    assert selected == [0]
    assert summaries[0]["folds"] == 1


def test_event_bundle_cache_reuses_first_fold_pool(tmp_path):
    codes = torch.full((4, 32), 4, dtype=torch.int64)
    anchor = FakeAnchor(codes)
    source_layers = torch.nn.ModuleList([FakeSourceLayer(torch.full((4, 32), -0.5))])
    config = small_config(tmp_path)
    cache = {}

    _, first_rows = _capture_and_score_fold(
        anchor=anchor,
        source_layers=source_layers,
        input_ids=torch.arange(8).reshape(1, 8),
        fold=0,
        blocks={0},
        config=config,
        event_cache=cache,
    )
    _, second_rows = _capture_and_score_fold(
        anchor=anchor,
        source_layers=source_layers,
        input_ids=torch.arange(8, 16).reshape(1, 8),
        fold=1,
        blocks={0},
        config=config,
        event_cache=cache,
    )

    assert len(cache) == 1
    assert first_rows[0]["module_rows"][0]["event_cache_created"] is True
    assert second_rows[0]["module_rows"][0]["event_cache_created"] is False
