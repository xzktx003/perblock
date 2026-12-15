from __future__ import annotations

import inspect
import math

import pytest
import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.collect_ciro_curvature_twofold_streaming import (
    collect_ciro_curvature_twofold_streaming_roots,
)
from research_propagation.collect_ciro_twofold_streaming import per_lane_causal_mean_nll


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


def quant_state(module: FakeQuantModule):
    codes = torch.full((module.outfeatures, module.infeatures), 2, dtype=torch.long)
    zeros = torch.zeros((module.outfeatures, 1), dtype=torch.long)
    scales = torch.ones((module.outfeatures, 1), dtype=torch.float32)
    return {"codes": codes, "zeros": zeros, "scales": scales}


def curvature_root(module: str, row: int, majorized: float = -1.0, penalty: float = 0.25) -> CurvatureRootPair:
    linear = majorized - penalty
    return CurvatureRootPair(
        id=f"{module}|r{row:05d}|g0000|recv000000|send000001",
        module=module,
        row=row,
        group=0,
        receiver_col=0,
        supplier_col=1,
        delta=1.0,
        fold_linear=(linear, linear),
        fold_quadratic_energy=(1.0, 1.0),
        fold_penalty=(penalty, penalty),
        fold_majorized=(majorized, majorized),
        robust_cost=majorized,
        mean_cost=majorized,
        stable_pair_id=f"{module}|r{row:05d}|g0000|d3ff0000000000000|recv000000|send000001",
    )


def serial_terms_energy_and_losses(model: FakeModel, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    terms = []
    energies = []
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
            energies.append(activation.float().square().sum(dim=1)[0])
            losses.append(float(loss.detach()))
        finally:
            handle.remove()
    return torch.stack(terms, dim=0), torch.stack(energies, dim=0), torch.tensor(losses)


def test_curvature_streaming_preserves_serial_terms_energy_nll_and_betas() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    expected_terms, expected_energies, expected_losses = serial_terms_energy_and_losses(model, ids)
    oracle_calls = []

    def oracle(**kwargs):
        oracle_calls.append(kwargs)
        row_start = int(kwargs["row_start"])
        rows = int(kwargs["codes"].shape[0])
        assert kwargs["betas"] == (0.25, 0.5)
        assert kwargs["fold_energies"].shape == kwargs["fold_terms"].shape
        assert kwargs["fold_energies"].stride()[1] == 0
        return {
            "row_roots": [
                curvature_root(kwargs["module_name"], row_start + offset, majorized=-10.0 + row_start + offset)
                for offset in range(rows)
            ],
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
    result = collect_ciro_curvature_twofold_streaming_roots(
        model=model,
        modules={"target": model.target},
        input_ids=ids,
        device=torch.device("cpu"),
        budget=2,
        betas=(0.25, 0.5),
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
    assert result["receipt"]["full_row_root_list_materialized"] is False
    assert result["receipt"]["streaming_total_row_roots"] == model.target.outfeatures
    assert result["receipt"]["streaming_root_records_retained_max"] <= 3
    assert result["receipt"]["streaming_root_records_bound"] == 3
    assert "row_roots" not in result
    assert result["receipt"]["fold_energy_row_expand_view"] is True
    assert result["receipt"]["fold_energy_row_expand_stride0"] is True
    assert result["receipt"]["max_term_shape"] == [2, 2, model.target.infeatures]
    assert result["receipt"]["max_energy_shape"] == [2, model.target.infeatures]
    assert result["receipt"]["max_oracle_energy_shape"] == [2, 2, model.target.infeatures]
    assert result["receipt"]["materialized_pairs0"] is True
    assert result["receipt"]["visited_modules"] == ["target"]
    assert len(oracle_calls) == 2
    reconstructed_terms = torch.cat([call["fold_terms"].detach() for call in oracle_calls], dim=1)
    assert torch.allclose(reconstructed_terms, expected_terms, atol=1e-6)
    for call in oracle_calls:
        assert torch.allclose(call["fold_energies"][:, 0, :].detach(), expected_energies, atol=1e-6)
        assert torch.allclose(call["fold_energies"][:, -1, :].detach(), expected_energies, atol=1e-6)
    assert result["receipt"]["per_fold_nll"] == pytest.approx(expected_losses.tolist(), abs=1e-6)
    assert result["receipt"]["objective"] == pytest.approx(float(expected_losses.sum()), abs=1e-6)
    assert result["selected_ids"] == [
        curvature_root("target", 0, -10.0).id,
        curvature_root("target", 1, -9.0).id,
    ]
    assert result["selection_receipt"]["selected_majorized_fold_sums"] == pytest.approx([-19.0, -19.0])
    assert result["selection_receipt"]["selected_quadratic_energy_fold_sums"] == pytest.approx([2.0, 2.0])
    assert result["selection_receipt"]["selected_penalty_fold_sums"] == pytest.approx([0.5, 0.5])
    assert result["receipt"]["selection_certificate"]["selected_U_majorized"] == pytest.approx(-19.0)


def test_underfill_materialized_pairs_and_bad_inputs_hard_fail() -> None:
    model = FakeModel(out_features=1)
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)

    def one_root(**kwargs):
        return {
            "row_roots": [curvature_root(kwargs["module_name"], int(kwargs["row_start"]))],
            "stats": {"materialized_pairs": 0},
        }

    with pytest.raises(ValueError, match="not enough safe curvature row roots"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=2,
            betas=(0.0, 0.0),
            row_chunk=1,
            oracle=one_root,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0

    def materialized(**kwargs):
        return {
            "row_roots": [curvature_root(kwargs["module_name"], int(kwargs["row_start"]))],
            "stats": {"materialized_pairs": 1},
        }

    materialized_model = FakeModel(out_features=1)
    with pytest.raises(ValueError, match="materialized_pairs == 0"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=materialized_model,
            modules={"target": materialized_model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=materialized,
            quant_state_loader=quant_state,
        )
    with pytest.raises(ValueError, match=r"\[2, seqlen\]"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=FakeModel(),
            modules={"target": FakeModel().target},
            input_ids=ids[:1],
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=one_root,
            quant_state_loader=quant_state,
        )
    with pytest.raises(ValueError, match="betas"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=FakeModel(),
            modules={"target": FakeModel().target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(math.nan, 0.0),
            oracle=one_root,
            quant_state_loader=quant_state,
        )
    relaxed_model = FakeModel(out_features=1)
    with pytest.raises(ValueError, match="reject_cross_row_conflicts=True"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=relaxed_model,
            modules={"target": relaxed_model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=one_root,
            quant_state_loader=quant_state,
            reject_cross_row_conflicts=False,
        )


def test_exception_missing_duplicate_and_unfrozen_cleanup() -> None:
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    model = FakeModel()

    def boom(**_kwargs):
        raise RuntimeError("oracle failed")

    with pytest.raises(RuntimeError, match="oracle failed"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            row_chunk=2,
            oracle=boom,
            quant_state_loader=quant_state,
        )
    assert len(model.target._forward_hooks) == 0

    unused_model = FakeModel()
    unused = FakeQuantModule(unused_model.target.infeatures, unused_model.target.outfeatures)

    def oracle(**kwargs):
        rows = int(kwargs["codes"].shape[0])
        return {
            "row_roots": [curvature_root(kwargs["module_name"], int(kwargs["row_start"]) + offset) for offset in range(rows)],
            "stats": {"materialized_pairs": 0},
        }

    with pytest.raises(ValueError, match=r"missing=\['unused'\]"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=unused_model,
            modules={"target": unused_model.target, "unused": unused},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(unused_model.target._forward_hooks) == 0
    assert len(unused._forward_hooks) == 0

    duplicate_model = FakeModel()
    original_forward = duplicate_model.forward

    def double_forward(*, input_ids, use_cache=False):
        first = original_forward(input_ids=input_ids, use_cache=use_cache)
        x = duplicate_model.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        return Output(first.logits + duplicate_model.target(x).matmul(duplicate_model.head))

    duplicate_model.forward = double_forward
    with pytest.raises(ValueError, match=r"duplicate=\['target'\]"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=duplicate_model,
            modules={"target": duplicate_model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(duplicate_model.target._forward_hooks) == 0

    unfrozen = FakeModel()
    unfrozen.extra = torch.nn.Parameter(torch.ones(()))
    with pytest.raises(ValueError, match="parameters must be frozen"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=unfrozen,
            modules={"target": unfrozen.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert len(unfrozen.target._forward_hooks) == 0


def test_duplicate_physical_module_aliases_fail_before_oracle_or_hooks() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    oracle_calls = 0

    def oracle(**_kwargs):
        nonlocal oracle_calls
        oracle_calls += 1
        raise AssertionError("oracle must not run after physical-module alias rejection")

    with pytest.raises(ValueError, match=r"duplicate aliases=\['a', 'b'\]"):
        collect_ciro_curvature_twofold_streaming_roots(
            model=model,
            modules={"a": model.target, "b": model.target},
            input_ids=ids,
            device=torch.device("cpu"),
            budget=1,
            betas=(0.0, 0.0),
            oracle=oracle,
            quant_state_loader=quant_state,
        )
    assert oracle_calls == 0
    assert len(model.target._forward_hooks) == 0


def test_source_has_no_audit_argument_or_batch_flatten_terms() -> None:
    signature = inspect.signature(collect_ciro_curvature_twofold_streaming_roots)
    assert "audit" not in "".join(signature.parameters)
    source = inspect.getsource(collect_ciro_curvature_twofold_streaming_roots)
    assert "audit" not in source
    assert "reshape(-1" not in source
    assert 'einsum("bto,bti->boi"' in source
    assert ".expand(-1, row_stop - row_start, -1)" in source
