from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.collect_ciro_twofold_streaming import per_lane_causal_mean_nll
from research_propagation.collect_fapo_foldwise_signatures import collect_fapo_foldwise_signatures, single_lane_causal_mean_nll
from research_propagation.foldwise_activation_position_overlap import select_foldwise_activation_position_overlap


class Output:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class FakeLinear(torch.nn.Module):
    def __init__(self, in_features: int = 4, out_features: int = 3):
        super().__init__()
        self.infeatures = in_features
        self.outfeatures = out_features
        weight = torch.arange(in_features * out_features, dtype=torch.float32).reshape(in_features, out_features)
        self.register_buffer("weight", torch.sin((weight + 1.0) / 5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.weight)


class FakeModel(torch.nn.Module):
    def __init__(self, *, vocab: int = 9, repeated: bool = False, nan_endpoint: bool = False):
        super().__init__()
        self.target = FakeLinear()
        self.repeated = repeated
        self.nan_endpoint = nan_endpoint
        embed = torch.arange(vocab * self.target.infeatures, dtype=torch.float32).reshape(vocab, self.target.infeatures)
        embed = torch.cos((embed + 1.0) / 7.0)
        if nan_endpoint:
            embed[0, 0] = float("nan")
        head = torch.arange(self.target.outfeatures * vocab, dtype=torch.float32).reshape(self.target.outfeatures, vocab)
        self.register_buffer("embed", embed)
        self.register_buffer("head", torch.sin((head + 1.0) / 11.0))

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        x = self.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        y = self.target(x)
        if self.repeated:
            y = y + self.target(-x)
        return Output(y.matmul(self.head))


class BadShapeModel(FakeModel):
    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        x = self.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        y = self.target(x)
        _short = self.target(x[:, :-1, :])
        return Output(y.matmul(self.head))


class UnpairedModel(FakeModel):
    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        x = self.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        _unused = self.target(x)
        logits = torch.zeros((*input_ids.shape, self.embed.shape[0]), dtype=torch.float32, requires_grad=True)
        return Output(logits)


class FutureGraphModel(FakeModel):
    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        x = self.embed.index_select(0, input_ids.reshape(-1)).reshape(*input_ids.shape, -1)
        y = self.target(x)
        logits = y.matmul(self.head)
        future = torch.zeros_like(logits)
        future[:, 1:, :] = y[:, :-1, 0:1] * self.head[0].reshape(1, 1, -1)
        return Output(logits + future)


def quant_state(module: FakeLinear):
    groups = 2
    codes = torch.full((module.outfeatures, module.infeatures), 3, dtype=torch.long)
    zeros = torch.zeros((module.outfeatures, groups), dtype=torch.long)
    scales = torch.ones((module.outfeatures, groups), dtype=torch.float32)
    return {"codes": codes, "zeros": zeros, "scales": scales}


def root(linear: tuple[float, float], *, module: str = "target", row: int = 0, recv: int = 0, send: int = 1) -> CurvatureRootPair:
    q = (-1.0, -1.0)
    return CurvatureRootPair(
        id=f"{module}|r{row:05d}|g0000|recv{recv:06d}|send{send:06d}",
        module=module,
        row=row,
        group=0,
        receiver_col=recv,
        supplier_col=send,
        delta=1.0,
        fold_linear=linear,
        fold_quadratic_energy=(0.0, 0.0),
        fold_penalty=(0.0, 0.0),
        fold_majorized=q,
        robust_cost=max(q),
        mean_cost=sum(q) / 2.0,
        stable_pair_id=f"{module}|r{row:05d}|g0000|d3ff0000000000000|recv{recv:06d}|send{send:06d}",
    )


def linears_for(model: torch.nn.Module, ids: torch.Tensor, *, row: int = 0, recv: int = 0, send: int = 1) -> tuple[tuple[float, float], list[torch.Tensor]]:
    values = torch.zeros((2,), dtype=torch.float64)
    grads: list[torch.Tensor] = []
    for lane in range(2):
        records: list[tuple[torch.Tensor, torch.Tensor]] = []

        def hook(_module, inputs, output):
            if not output.requires_grad:
                output.requires_grad_(True)
            x = inputs[0].detach()

            def backward(gradient):
                records.append((x, gradient.detach()))
                return gradient

            output.register_hook(backward)

        handle = model.target.register_forward_hook(hook)
        try:
            model.zero_grad(set_to_none=True)
            lane_ids = ids[lane : lane + 1]
            out = model(input_ids=lane_ids, use_cache=False)
            loss = per_lane_causal_mean_nll(out.logits.repeat(2, 1, 1), lane_ids.repeat(2, 1))[0]
            loss.backward()
        finally:
            handle.remove()
        for x, gradient in records:
            grads.append(gradient)
            values[lane] += (gradient[0, :, row].double() * (x[0, :, recv].double() - x[0, :, send].double())).sum()
    return (float(values[0].item()), float(values[1].item())), grads


def serial_losses(model: torch.nn.Module, ids: torch.Tensor) -> list[float]:
    losses = []
    for lane in range(2):
        out = model(input_ids=ids[lane : lane + 1], use_cache=False)
        loss = per_lane_causal_mean_nll(out.logits.repeat(2, 1, 1), ids[lane : lane + 1].repeat(2, 1))[0]
        losses.append(float(loss.detach()))
    return losses


def test_single_call_collects_compact_records_and_receipt() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long)
    linear, _grads = linears_for(model, ids)
    candidate = root(linear)

    result = collect_fapo_foldwise_signatures(
        model=model,
        modules={"target": model.target},
        input_ids=ids,
        pool_roots=[candidate],
        device=torch.device("cpu"),
        quant_state_loader=quant_state,
        expected_group_size=2,
    )

    assert result.original_roots == (candidate,)
    assert result.roots[0].receiver_col == 0
    assert result.roots[0].supplier_col == 1
    assert result.calls[0].inputs.shape == (2, 5, 2)
    assert result.calls[0].output_grads.shape == (2, 5, 1)
    assert result.receipt["execution_mode"] == "serial_twofold"
    assert result.receipt["F"] == 2
    assert result.receipt["B"] == 2
    assert result.receipt["forward_passes"] == 2
    assert result.receipt["backward_passes"] == 2
    assert result.receipt["real_quantized_batch_serial_equivalence_validated"] is False
    assert result.receipt["batch2_used"] is False
    assert result.receipt["call_counts"] == {"target": 2}
    assert result.receipt["full_activation_bank_stored"] is False
    assert result.receipt["candidate_models"] == 0
    assert result.receipt["checkpoints0"] is True
    assert result.receipt["heldout"] is False
    assert len(model.target._forward_hooks) == 0

    selected = select_foldwise_activation_position_overlap(roots=result.roots, calls=result.calls, budget=1)
    assert selected.selected[0].stable_pair_id == candidate.stable_pair_id


def test_repeated_module_calls_aggregate_raw_u_before_relu() -> None:
    model = FakeModel(repeated=True)
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, _grads = linears_for(model, ids)
    candidate = root(linear)
    assert linear == pytest.approx((0.0, 0.0), abs=1e-7)

    result = collect_fapo_foldwise_signatures(
        model=model,
        modules={"target": model.target},
        input_ids=ids,
        pool_roots=[candidate],
        device=torch.device("cpu"),
        quant_state_loader=quant_state,
        expected_group_size=2,
    )

    assert result.receipt["call_counts"] == {"target": 4}
    selected = select_foldwise_activation_position_overlap(roots=result.roots, calls=result.calls, budget=1)
    assert selected.common_scale == 0.0
    assert result.receipt["raw_u_summed_before_relu"] is True


def test_shape_and_mask_mismatch_hard_fail_and_remove_hooks() -> None:
    model = BadShapeModel()
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, _grads = linears_for(FakeModel(), ids)
    candidate = root(linear)
    with pytest.raises(ValueError, match="position mismatch"):
        collect_fapo_foldwise_signatures(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            pool_roots=[candidate],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
        )
    assert len(model.target._forward_hooks) == 0

    mask_model = FakeModel()
    with pytest.raises(ValueError, match="valid_position_mask"):
        collect_fapo_foldwise_signatures(
            model=mask_model,
            modules={"target": mask_model.target},
            input_ids=ids,
            pool_roots=[candidate],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            valid_position_mask=torch.ones((2, 3), dtype=torch.bool),
            expected_group_size=2,
        )


def test_unpaired_hook_nan_and_linear_mismatch_hard_fail() -> None:
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, _grads = linears_for(FakeModel(), ids)
    candidate = root(linear)

    unpaired = UnpairedModel()
    with pytest.raises(ValueError, match="unpaired FAPO hooks"):
        collect_fapo_foldwise_signatures(
            model=unpaired,
            modules={"target": unpaired.target},
            input_ids=ids,
            pool_roots=[candidate],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
        )
    assert len(unpaired.target._forward_hooks) == 0

    nan_model = FakeModel(nan_endpoint=True)
    with pytest.raises(ValueError, match="nonfinite endpoint activation"):
        collect_fapo_foldwise_signatures(
            model=nan_model,
            modules={"target": nan_model.target},
            input_ids=ids,
            pool_roots=[candidate],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
        )

    bad = replace(candidate, fold_linear=(linear[0] + 1.0, linear[1]))
    mismatch_model = FakeModel()
    with pytest.raises(ValueError, match="fold_linear mismatch"):
        collect_fapo_foldwise_signatures(
            model=mismatch_model,
            modules={"target": mismatch_model.target},
            input_ids=ids,
            pool_roots=[bad],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
        )


def test_causal_future_graph_position_contribution_is_captured() -> None:
    model = FutureGraphModel()
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, grads = linears_for(model, ids)
    candidate = root(linear)
    assert any(float(gradient[:, 0, 0].abs().sum().item()) > 0.0 for gradient in grads)

    result = collect_fapo_foldwise_signatures(
        model=model,
        modules={"target": model.target},
        input_ids=ids,
        pool_roots=[candidate],
        device=torch.device("cpu"),
        quant_state_loader=quant_state,
        expected_group_size=2,
    )

    assert result.roots[0].fold_linear == pytest.approx(linear, abs=1e-6)
    assert result.receipt["call_counts"] == {"target": 2}


def test_batch_twofold_matches_serial_normalization() -> None:
    ids = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long)
    model = FakeModel()
    linear, _grads = linears_for(model, ids)
    candidate = root(linear)
    expected_losses = serial_losses(FakeModel(), ids)

    collect_model = FakeModel()
    result = collect_fapo_foldwise_signatures(
        model=collect_model,
        modules={"target": collect_model.target},
        input_ids=ids,
        pool_roots=[candidate],
        device=torch.device("cpu"),
        quant_state_loader=quant_state,
        expected_group_size=2,
    )

    assert result.receipt["per_fold_nll"] == pytest.approx(expected_losses, abs=1e-6)


def test_single_lane_causal_mean_nll_matches_repeat_reference_without_copying() -> None:
    logits = torch.randn(1, 6, 11, generator=torch.Generator().manual_seed(7))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    direct = single_lane_causal_mean_nll(logits, ids)
    repeated = per_lane_causal_mean_nll(logits.repeat(2, 1, 1), ids.repeat(2, 1))[0]
    assert direct == pytest.approx(float(repeated), abs=1e-7)


def test_serial_collector_does_not_repeat_logits_or_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long)
    model = FakeModel()
    linear, _grads = linears_for(model, ids)
    candidate = root(linear)
    expected_losses = serial_losses(FakeModel(), ids)

    def forbidden_repeat(self: torch.Tensor, *sizes: object) -> torch.Tensor:
        raise AssertionError(f"Tensor.repeat forbidden in serial collector path: {sizes}")

    collect_model = FakeModel()
    monkeypatch.setattr(torch.Tensor, "repeat", forbidden_repeat)
    result = collect_fapo_foldwise_signatures(
        model=collect_model,
        modules={"target": collect_model.target},
        input_ids=ids,
        pool_roots=[candidate],
        device=torch.device("cpu"),
        quant_state_loader=quant_state,
        expected_group_size=2,
    )

    assert result.receipt["execution_mode"] == "serial_twofold"
    assert result.receipt["forward_passes"] == 2
    assert result.receipt["backward_passes"] == 2
    assert result.receipt["per_fold_nll"] == pytest.approx(expected_losses, abs=1e-6)


def test_batch2_algebra_requires_explicit_equivalence_validation_and_no_hook_leak() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, _grads = linears_for(model, ids)
    candidate = root(linear)

    with pytest.raises(ValueError, match="batch2_equivalence_validated"):
        collect_fapo_foldwise_signatures(
            model=model,
            modules={"target": model.target},
            input_ids=ids,
            pool_roots=[candidate],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
            execution_mode="batch2_algebra",
        )
    assert len(model.target._forward_hooks) == 0


def test_physical_module_alias_hard_fails_before_hooks() -> None:
    model = FakeModel()
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    linear, _grads = linears_for(model, ids)
    left = root(linear, module="left", row=0)
    right = root(linear, module="right", row=1)

    with pytest.raises(ValueError, match="alias the same physical module"):
        collect_fapo_foldwise_signatures(
            model=model,
            modules={"left": model.target, "right": model.target},
            input_ids=ids,
            pool_roots=[left, right],
            device=torch.device("cpu"),
            quant_state_loader=quant_state,
            expected_group_size=2,
        )
    assert len(model.target._forward_hooks) == 0
