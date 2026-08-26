from types import SimpleNamespace

import torch

import quantize_adaptive as qa
from auto_round.compressors.base import BaseCompressor


def _patch_adaptive(mode, lalw_weights, min_scale=0.25, max_scale=4.0, scale_mode="raw", rho=1.0):
    qa.patch_adaptive_loq(
        last_block_name="model.layers.35",
        middle_objective="huber",
        last_objective="band_rkl_kl_joint",
        topk=64,
        temperature=0.65,
        lambda_fwd_kl=0.1,
        gamma_cos=0.1,
        huber_delta=1.0,
        probe_dim=256,
        middle_lr=1.0,
        last_lr=0.5,
        adaptive_mode=mode,
        lalw_weights=lalw_weights,
        als_selection={},
        lalr_min_scale=min_scale,
        lalr_max_scale=max_scale,
        lalr_scale_mode=scale_mode,
        lalr_rho=rho,
    )


def test_lalr_mode_is_registered():
    assert "lalr" in qa.ADAPTIVE_MODES
    assert "lalr_als" in qa.ADAPTIVE_MODES


def test_lalr_adjusts_middle_layer_lr_and_clips_scale(monkeypatch):
    original_quantize_block = BaseCompressor._quantize_block
    original_get_loss = BaseCompressor._get_loss
    calls = []

    def fake_quantize_block(self, block, input_ids, input_others, q_input=None, device="cpu", auto_offload=True):
        calls.append((block.tmp_name, self.lr))
        return "ok"

    monkeypatch.setattr(BaseCompressor, "_quantize_block", fake_quantize_block)
    try:
        _patch_adaptive(
            "lalr",
            {
                "model.layers.0": {"alpha_weight": 3.0},
                "model.layers.1": {"alpha_weight": 0.1},
            },
            min_scale=0.25,
            max_scale=2.0,
        )
        compressor = SimpleNamespace(lr=99.0)
        BaseCompressor._quantize_block(compressor, SimpleNamespace(tmp_name="model.layers.0"), None, None)
        assert compressor.lr == 99.0
        BaseCompressor._quantize_block(compressor, SimpleNamespace(tmp_name="model.layers.1"), None, None)
        assert compressor.lr == 99.0
        BaseCompressor._quantize_block(compressor, SimpleNamespace(tmp_name="model.layers.35"), None, None)
        assert compressor.lr == 99.0
    finally:
        monkeypatch.setattr(BaseCompressor, "_quantize_block", original_quantize_block)
        monkeypatch.setattr(BaseCompressor, "_get_loss", original_get_loss)

    assert calls == [
        ("model.layers.0", 2.0),
        ("model.layers.1", 0.25),
        ("model.layers.35", 0.5),
    ]


def test_lalr_sqrt_scale_mode_compresses_alpha_range():
    weights = {
        "model.layers.0": {"alpha_weight": 4.0},
        "model.layers.1": {"alpha_weight": 0.04},
        "model.layers.2": {"alpha_weight": 1.44},
    }

    assert qa.resolve_lalr_scale("model.layers.0", weights, 0.5, 2.0, "sqrt") == 2.0
    assert qa.resolve_lalr_scale("model.layers.1", weights, 0.5, 2.0, "sqrt") == 0.5
    assert qa.resolve_lalr_scale("model.layers.2", weights, 0.5, 2.0, "sqrt") == 1.2


def test_lalr_rho_mix_scale_mode_interpolates_toward_one():
    weights = {
        "model.layers.0": {"alpha_weight": 2.0},
        "model.layers.1": {"alpha_weight": 0.5},
    }

    assert qa.resolve_lalr_scale("model.layers.0", weights, 0.5, 2.0, "rho_mix", rho=0.25) == 1.25
    assert qa.resolve_lalr_scale("model.layers.1", weights, 0.5, 2.0, "rho_mix", rho=0.25) == 0.875


def test_lalr_does_not_apply_lalw_loss_scaling(monkeypatch):
    original_quantize_block = BaseCompressor._quantize_block
    original_get_loss = BaseCompressor._get_loss

    def fake_hidden_loss(*_args, **_kwargs):
        return torch.tensor(3.0)

    monkeypatch.setattr(qa, "compute_hidden_loss", fake_hidden_loss)
    try:
        _patch_adaptive("lalr", {"model.layers.0": {"alpha_weight": 5.0}})
        compressor = SimpleNamespace(_active_output_distribution_block_name="model.layers.0", attention_mask=None)
        lalr_loss = BaseCompressor._get_loss(compressor, None, None, None, None)

        _patch_adaptive("lalw", {"model.layers.0": {"alpha_weight": 5.0}})
        lalw_loss = BaseCompressor._get_loss(compressor, None, None, None, None)
    finally:
        monkeypatch.setattr(BaseCompressor, "_quantize_block", original_quantize_block)
        monkeypatch.setattr(BaseCompressor, "_get_loss", original_get_loss)

    assert lalr_loss.item() == 3.0
    assert lalw_loss.item() == 15.0
