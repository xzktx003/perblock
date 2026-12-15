from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000 import (  # noqa: E402
    EXPECTED_SEQLEN,
    EXPECTED_SEGMENTS,
    EXPECTED_TOKENS,
    apply_global_hidden_permutation,
    compute_global_channel_order,
    evaluate_gate,
)


class ToyLayer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.ModuleDict(
            {
                name: nn.Linear(hidden, hidden, bias=True)
                for name in ("q_proj", "k_proj", "v_proj", "o_proj")
            }
        )
        self.mlp = nn.ModuleDict(
            {
                name: nn.Linear(hidden, hidden, bias=True)
                for name in ("gate_proj", "up_proj", "down_proj")
            }
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self.input_layernorm(hidden)
        attention = sum(
            self.self_attn[name](normalized) for name in ("q_proj", "k_proj", "v_proj")
        )
        hidden = hidden + self.self_attn["o_proj"](attention)
        normalized = self.post_attention_layernorm(hidden)
        mlp = self.mlp["gate_proj"](normalized) * torch.sigmoid(
            self.mlp["up_proj"](normalized)
        )
        return hidden + self.mlp["down_proj"](mlp)


class ToyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(ToyLayer(hidden) for _ in range(depth))
        self.norm = nn.LayerNorm(hidden)


class ToyLM(nn.Module):
    def __init__(
        self,
        vocab: int = 16,
        hidden: int = 8,
        depth: int = 2,
        *,
        tied: bool = True,
    ) -> None:
        super().__init__()
        self.model = ToyBackbone(vocab, hidden, depth)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.config = SimpleNamespace(hidden_size=hidden, tie_word_embeddings=tied)
        with torch.no_grad():
            for index, parameter in enumerate(self.parameters()):
                values = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
                parameter.copy_((torch.sin(values * 0.17 + index) * 0.04).to(parameter.dtype))
            for module in (self.model.norm, *[layer.input_layernorm for layer in self.model.layers],
                           *[layer.post_attention_layernorm for layer in self.model.layers]):
                module.weight.fill_(1.0)
                module.bias.zero_()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return self.lm_head(self.model.norm(hidden))


def _ppl_result(perplexity: float) -> dict[str, object]:
    mean_nll = math.log(perplexity)
    return {
        "dataset": "wikitext-2-raw-v1:validation",
        "seqlen": EXPECTED_SEQLEN,
        "segments": EXPECTED_SEGMENTS,
        "tokens": EXPECTED_TOKENS,
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": "1",
        "visible_gpu_count": 1,
        "segment_results": [
            {
                "segment": index,
                "tokens": EXPECTED_SEQLEN - 1,
                "nll_sum": mean_nll * (EXPECTED_SEQLEN - 1),
                "input_sha256": f"{index:064x}",
            }
            for index in range(EXPECTED_SEGMENTS)
        ],
    }


def _transform_metadata(depth: int = 2) -> dict[str, object]:
    return {
        "embedding_head_were_tied": True,
        "embedding_head_remain_same_parameter": True,
        "embedding_head_remain_same_storage": True,
        "permutation_applied_to_embedding_and_lm_head": True,
        "permutation_applied_to_all_residual_space_paths": True,
        "input_linear_count": 5 * depth,
        "output_linear_count": 2 * depth,
    }


def test_global_permutation_preserves_tied_toy_model_function() -> None:
    model = ToyLM().eval()
    input_ids = torch.tensor([[1, 3, 4, 7, 2]])
    with torch.inference_mode():
        reference = model(input_ids)
    order, metadata = compute_global_channel_order(model, group_size=4)
    transform = apply_global_hidden_permutation(model, order)
    with torch.inference_mode():
        actual = model(input_ids)

    assert metadata["input_linear_count"] == 10
    assert transform["input_linear_count"] == 10
    assert transform["output_linear_count"] == 4
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)


def test_global_permutation_preserves_untied_toy_model_function() -> None:
    model = ToyLM(tied=False).eval()
    input_ids = torch.tensor([[1, 3, 4, 7, 2]])
    with torch.inference_mode():
        reference = model(input_ids)
    order, _ = compute_global_channel_order(model, group_size=4, allow_untied_head=True)
    transform = apply_global_hidden_permutation(model, order, allow_untied_head=True)
    with torch.inference_mode():
        actual = model(input_ids)

    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    assert transform["permutation_applied_to_embedding_and_lm_head"] is True
    assert transform["embedding_head_remain_same_parameter"] is False
    assert transform["embedding_head_remain_same_storage"] is False
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)


def test_untied_model_requires_explicit_opt_in() -> None:
    model = ToyLM(tied=False).eval()

    with pytest.raises(ValueError, match="must already tie"):
        compute_global_channel_order(model, group_size=4)


def test_permutation_is_deterministic_and_channel_complete() -> None:
    model = ToyLM().eval()
    first, first_meta = compute_global_channel_order(model, group_size=4)
    second, second_meta = compute_global_channel_order(model, group_size=4)

    assert torch.equal(first, second)
    assert first_meta["order_sha256"] == second_meta["order_sha256"]
    assert torch.equal(torch.sort(first).values, torch.arange(8))


def test_gate_passes_for_same_tokens_and_small_ppl_delta() -> None:
    result = evaluate_gate(
        _ppl_result(7.8),
        _ppl_result(7.805),
        _transform_metadata(),
    )

    assert result["passed"] is True
    assert result["checks"]["same_token_windows"] is True
    assert result["checks"]["embedding_and_head_remain_tied"] is True


def test_gate_fails_when_ppl_delta_exceeds_frozen_limit() -> None:
    result = evaluate_gate(
        _ppl_result(7.8),
        _ppl_result(7.82),
        _transform_metadata(),
    )

    assert result["passed"] is False
    assert result["checks"]["within_ppl_limit"] is False


def test_gate_fails_if_any_input_window_differs() -> None:
    baseline = _ppl_result(7.8)
    permuted = _ppl_result(7.8)
    permuted["segment_results"][2]["input_sha256"] = "f" * 64  # type: ignore[index]

    result = evaluate_gate(baseline, permuted, _transform_metadata())

    assert result["passed"] is False
    assert result["checks"]["same_token_windows"] is False
