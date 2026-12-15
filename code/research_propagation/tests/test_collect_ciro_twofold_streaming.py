from __future__ import annotations

from dataclasses import dataclass
import inspect

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import RootPair
from research_propagation.collect_ciro_twofold_streaming import (
    collect_ciro_twofold_streaming_roots,
    per_lane_causal_mean_nll,
)


class Output:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class FakeQuantModule(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.infeatures = in_features
        self.outfeatures = out_features
        weight = torch.arange(in_features * out_features, dtype=torch.float32).reshape(in_features, out_features)
        self.register_buffer("weight", (weight + 1.0) / 17.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.weight)


class FakeModel(torch.nn.Module):
    def __init__(self, vocab: int = 7, in_features: int = 5, out_features: int = 4):
        super().__init__()
        self.target = FakeQuantModule(in_features, out_features)
        self.vocab = vocab
        self.forward_calls = 0
        embed = torch.arange(vocab * in_features, dtype=torch.float32).reshape(vocab, in_features)
        head = torch.arange(out_features * vocab, dtype=torch.float32).reshape(out_features, vocab)
        self.register_buffer("embed", torch.sin(embed / 5.0))
        self.register_buffer("head", torch.cos(head / 7.0))

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        self.forward_calls += 1
        x = self.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        y = self.target(x)
        return Output(y.matmul(self.head))


def quant_state(_module: FakeQuantModule):
    codes = torch.full((_module.outfeatures, _module.infeatures), 2, dtype=torch.long)
    zeros = torch.zeros((_module.outfeatures, 1), dtype=torch.long)
    scales = torch.ones((_module.outfeatures, 1), dtype=torch.float32)
    return {"codes": codes, "zeros": zeros, "scales": scales}


def root(module: str, row: int, score: float = -1.0) -> RootPair:
    return RootPair(
        id=f"{module}|r{row:05d}|g0000|recv000000|send000001",
        module=module,
        row=row,
        group=0,
        receiver_col=0,
        supplier_col=1,
        delta=1.0,
        fold_linear=(score, score),
        robust_cost=score,
        mean_cost=score,
        stable_pair_id=f"{module}|r{row:05d}|g0000|d3ff0000000000000|recv000000|send000001",
    )


def serial_terms_and_losses(model: FakeModel, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    terms = []
    losses = []
    for lane in range(2):
        holder = {}

        def hook(_module, inputs, output):
            holder["activation"] = inputs[0].detach()
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient):
                holder["gradient"] = gradient.detach()
                return gradient

            output.register_hook(backward)

        handle = model.target.register_forward_hook(hook)
        try:
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids[lane : lane + 1], use_cache=False)
            loss = per_lane_causal_mean_nll(out.logits.repeat(2, 1, 1), ids[lane : lane + 1].repeat(2, 1))[0]
            loss.backward()
            activation = holder["activation"]
            gradient = holder["gradient"]
            terms.append(torch.einsum("bto,bti->boi", gradient.float(), activation.float())[0])
            losses.append(float(loss.detach()))
        finally:
            handle.remove()
    return torch.stack(terms, dim=0), torch.tensor(losses)


def test_per_lane_causal_mean_nll_matches_serial_lanes() -> None:
    logits = torch.randn(2, 6, 11, generator=torch.Generator().manual_seed(4))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=torch.long)
    per_lane = per_lane_causal_mean_nll(logits, ids)
    serial = torch.stack([per_lane_causal_mean_nll(logits[i : i + 1].repeat(2, 1, 1), ids[i : i + 1].repeat(2, 1))[0] for i in range(2)])
    assert per_lane.shape == (2,)
    assert torch.allclose(per_lane, serial, atol=1e-7)
    with pytest.raises(ValueError, match=r"\[2,T\]"):
        per_lane_causal_mean_nll(logits[:1], ids[:1])


def test_streaming_collector_preserves_batch_lane_terms_and_chunks() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    expected_terms, expected_losses = serial_terms_and_losses(model, ids)
    oracle_calls = []

    def oracle(**kwargs):
        oracle_calls.append(kwargs)
        row_start = int(kwargs["row_start"])
        rows = int(kwargs["codes"].shape[0])
        return {
            "row_roots": [root(kwargs["module_name"], row_start + offset, score=-10.0 + row_start + offset) for offset in range(rows)],
            "stats": {
                "materialized_pairs": 0,
                "row_roots": rows,
                "visited_row_groups": rows,
                "visited_endpoints": rows * 2,
                "tensor_sort_calls": 1,
                "logical_bucket_sorts": rows,
                "queries": rows,
            },
        }

    model.forward_calls = 0
    result = collect_ciro_twofold_streaming_roots(
        model=model,
        modules={"target": model.target},
        input_ids=ids,
        device=torch.device("cpu"),
        budget=2,
        row_chunk=2,
        oracle=oracle,
        quant_state_loader=quant_state,
    )
    assert model.forward_calls == 1
    assert result["receipt"]["forward_passes"] == 1
    assert result["receipt"]["backward_passes"] == 1
    assert result["receipt"]["hooks_removed"] is True
    assert result["receipt"]["batch_lanes_preserved"] is True
    assert result["receipt"]["dense_full_model_terms_stored"] is False
    assert result["receipt"]["max_chunk_shape"] == [2, 2, model.target.infeatures]
    assert result["receipt"]["materialized_pairs0"] is True
    assert result["receipt"]["visited_modules"] == ["target"]
    assert len(oracle_calls) == 2
    reconstructed = torch.cat([call["fold_terms"].detach() for call in oracle_calls], dim=1)
    assert torch.allclose(reconstructed, expected_terms, atol=1e-6)
    assert result["receipt"]["per_fold_nll"] == pytest.approx(expected_losses.tolist(), abs=1e-6)
    assert result["receipt"]["objective"] == pytest.approx(float(expected_losses.sum()), abs=1e-6)
    assert result["selected_ids"] == [root("target", 0, -10.0).id, root("target", 1, -9.0).id]
    assert result["selection_receipt"]["materialized_pairs"] == 0


def test_underfill_safe_rows_hard_fails_and_removes_hooks() -> None:
    model = FakeModel(out_features=1)
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    def oracle(**kwargs):
        return {
            "row_roots": [root(kwargs["module_name"], int(kwargs["row_start"]))],
            "stats": {"materialized_pairs": 0},
        }

    with pytest.raises(ValueError, match="not enough safe row roots"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=2,
            row_chunk=1,
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0


def test_exception_cleans_hooks_and_holders() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    def boom(**_kwargs):
        raise RuntimeError("oracle failed")

    with pytest.raises(RuntimeError, match="oracle failed"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            row_chunk=2,
            oracle=boom,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0


def test_requires_every_requested_module_exactly_once() -> None:
    model = FakeModel()
    unused = FakeQuantModule(model.target.infeatures, model.target.outfeatures)
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    def oracle(**kwargs):
        rows = int(kwargs["codes"].shape[0])
        return {
            "row_roots": [root(kwargs["module_name"], int(kwargs["row_start"]) + offset) for offset in range(rows)],
            "stats": {"materialized_pairs": 0},
        }

    with pytest.raises(ValueError, match=r"missing=\['unused'\]"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target, "unused": unused},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0
    assert len(unused._forward_hooks) == 0

    original_forward = model.forward

    def double_forward(*, input_ids, use_cache=False):
        first = original_forward(input_ids=input_ids, use_cache=use_cache)
        x = model.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        return Output(first.logits + model.target(x).matmul(model.head))

    model.forward = double_forward
    with pytest.raises(ValueError, match=r"duplicate=\['target'\]"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0


def test_materialized_pair_count_is_a_hard_failure() -> None:
    model = FakeModel(out_features=1)
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    def pair_materializing_oracle(**kwargs):
        return {
            "row_roots": [root(kwargs["module_name"], int(kwargs["row_start"]))],
            "stats": {"materialized_pairs": 1},
        }

    with pytest.raises(ValueError, match="materialized_pairs == 0"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            oracle=pair_materializing_oracle,
            quant_state_loader=quant_state,
        )


def test_rejects_unfrozen_params_and_bad_inputs() -> None:
    model = FakeModel()
    model.extra = torch.nn.Parameter(torch.ones(()))
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    with pytest.raises(ValueError, match="parameters must be frozen"):
        collect_ciro_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            oracle=lambda **_kwargs: {"row_roots": [], "stats": {"materialized_pairs": 0}},
            quant_state_loader=quant_state,
        )
    frozen = FakeModel()
    with pytest.raises(ValueError, match=r"\[2, seqlen\]"):
        collect_ciro_twofold_streaming_roots(
            model=frozen,
            modules={"target": frozen.target},
            input_ids=ids[:1],
            device=torch.device("cpu"),
            budget=1,
            oracle=lambda **_kwargs: {"row_roots": [], "stats": {"materialized_pairs": 0}},
            quant_state_loader=quant_state,
        )


def test_source_has_no_audit_argument_or_batch_flatten_terms() -> None:
    signature = inspect.signature(collect_ciro_twofold_streaming_roots)
    assert "audit" not in "".join(signature.parameters)
    source = inspect.getsource(collect_ciro_twofold_streaming_roots)
    assert "audit" not in source
    assert "reshape(-1" not in source
    assert 'einsum("bto,bti->boi"' in source
