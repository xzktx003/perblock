from __future__ import annotations

import hashlib
from typing import Any, Mapping, cast

import pytest
import torch

from research_propagation.fold_synchronous_layerwise_adjoint import (
    FSLASLayerSpec,
    FSLASLocalTensors,
    FSLASQuantCall,
    _tensor_sha256,
    quant_like_linear_terms,
    run_fold_synchronous_layerwise_adjoint,
)


class ResidualLinearBlock(torch.nn.Module):
    def __init__(self, features: int, *, scale: float) -> None:
        super().__init__()
        grid = torch.arange(features * features, dtype=torch.float64).reshape(features, features)
        weight = torch.sin((grid + 1.0) * scale) / features
        bias = torch.cos(torch.arange(features, dtype=torch.float64) * scale) / 10.0
        self.weight = torch.nn.Parameter(weight)
        self.bias = torch.nn.Parameter(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(x.matmul(self.weight.T) + self.bias)


class QuantLinear(torch.nn.Module):
    def __init__(self, features: int, *, scale: float) -> None:
        super().__init__()
        grid = torch.arange(features * features, dtype=torch.float64).reshape(features, features)
        self.weight = torch.nn.Parameter(torch.cos((grid + 1.0) * scale) / features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.weight.T)


class MaskedTupleBlock(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.q_a = QuantLinear(features, scale=0.19)
        self.q_b = QuantLinear(features, scale=0.31)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        meta: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.to(dtype=x.dtype).unsqueeze(-1) * float(meta["position_scale"])
        masked = x * attention_mask.to(dtype=x.dtype).unsqueeze(-1) + pos
        first = self.q_a(masked)
        second = self.q_b(torch.tanh(first))
        third = self.q_a(second + masked)
        hidden = x + torch.tanh(first + second + third)
        aux = (first + second + third).mean(dim=-1)
        return hidden, aux


class UnusedQuantBlock(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.used = QuantLinear(features, scale=0.17)
        self.unused = QuantLinear(features, scale=0.23)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _unused = self.unused(x)
        return x + self.used(x)


class MissingQuantBlock(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.used = QuantLinear(features, scale=0.17)
        self.never_called = QuantLinear(features, scale=0.23)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.used(x)


class BranchOrderBlock(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.q_a = QuantLinear(features, scale=0.17)
        self.q_b = QuantLinear(features, scale=0.23)

    def forward(self, x: torch.Tensor, *, swap_order: bool) -> torch.Tensor:
        if swap_order:
            first = self.q_b(x)
            second = self.q_a(torch.tanh(first))
        else:
            first = self.q_a(x)
            second = self.q_b(torch.tanh(first))
        return x + torch.tanh(first + second)


def _fake_stack() -> tuple[tuple[FSLASLayerSpec, ...], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(123)
    blocks = (
        ResidualLinearBlock(5, scale=0.17),
        ResidualLinearBlock(5, scale=0.29),
        ResidualLinearBlock(5, scale=0.41),
    )
    for block in blocks:
        for parameter in block.parameters():
            parameter.requires_grad_(False)
    layers = tuple(FSLASLayerSpec(f"block_{index}", block) for index, block in enumerate(blocks))
    fold_inputs = (
        torch.linspace(-1.2, 0.8, steps=20, dtype=torch.float64).reshape(1, 4, 5),
        torch.linspace(0.9, -0.7, steps=20, dtype=torch.float64).reshape(1, 4, 5),
    )
    targets = (
        torch.linspace(0.2, -0.4, steps=20, dtype=torch.float64).reshape(1, 4, 5),
        torch.linspace(-0.3, 0.5, steps=20, dtype=torch.float64).reshape(1, 4, 5),
    )
    return layers, fold_inputs, targets


def _loss_fn_for(targets: tuple[torch.Tensor, torch.Tensor]):
    def loss_fn(output: torch.Tensor, fold: int) -> torch.Tensor:
        residual = output - targets[fold]
        return (residual.square().mean() + 0.07 * output[..., 0].sum())

    return loss_fn


def _freeze(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def _hidden_from_tuple(output: Any) -> torch.Tensor:
    assert isinstance(output, tuple)
    hidden = output[0]
    assert isinstance(hidden, torch.Tensor)
    return hidden


def _serial_reference(
    layers: tuple[FSLASLayerSpec, ...],
    fold_inputs: tuple[torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    losses: list[float] = []
    input_adjoints: list[torch.Tensor] = []
    terms = {spec.name: torch.zeros(2, dtype=torch.float64) for spec in layers}
    energies = {spec.name: torch.zeros(2, dtype=torch.float64) for spec in layers}
    loss_fn = _loss_fn_for(targets)
    for fold in range(2):
        records: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []
        for spec in layers:
            module = spec.layer

            def make_hook(name: str):
                def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    activation = inputs[0].detach()

                    def backward(gradient: torch.Tensor) -> torch.Tensor:
                        records[name] = (activation, gradient.detach())
                        return gradient

                    output.register_hook(backward)

                return hook

            assert isinstance(module, torch.nn.Module)
            handles.append(module.register_forward_hook(make_hook(spec.name)))
        try:
            x = fold_inputs[fold].detach().clone().requires_grad_(True)
            y = x
            for spec in layers:
                y = spec.layer(y)
            loss = loss_fn(y, fold)
            losses.append(float(loss.detach()))
            loss.backward()
            assert x.grad is not None
            input_adjoints.append(x.grad.detach().clone())
        finally:
            for handle in handles:
                handle.remove()
        for spec in layers:
            activation, gradient = records[spec.name]
            terms[spec.name][fold] = (
                gradient[..., 2].double() * (activation[..., 1].double() - activation[..., 3].double())
            ).sum()
            energies[spec.name][fold] = gradient.double().square().sum() + activation.double().square().sum()
    return {
        "losses": tuple(losses),
        "input_adjoints": tuple(input_adjoints),
        "terms": {key: tuple(float(v) for v in value.tolist()) for key, value in terms.items()},
        "energies": {key: tuple(float(v) for v in value.tolist()) for key, value in energies.items()},
    }


def test_fslas_matches_two_serial_1f1b_terms_energies_and_input_adjoints() -> None:
    layers, fold_inputs, targets = _fake_stack()
    reference = _serial_reference(layers, fold_inputs, targets)
    observed_terms: dict[str, tuple[float, float]] = {}
    observed_energies: dict[str, tuple[float, float]] = {}
    callback_order: list[str] = []

    def callback(local: FSLASLocalTensors) -> None:
        callback_order.append(local.layer_name)
        observed_terms[local.layer_name] = quant_like_linear_terms(local, row=2, receiver_col=1, supplier_col=3)
        observed_energies[local.layer_name] = cast(
            tuple[float, float],
            tuple(
                float(local.fold_output_adjoints[fold].double().square().sum() + local.fold_inputs[fold].double().square().sum())
                for fold in range(2)
            ),
        )

    result = run_fold_synchronous_layerwise_adjoint(
        layers=layers,
        fold_inputs=fold_inputs,
        loss_fn=_loss_fn_for(targets),
        layer_callback=callback,
    )

    assert result.losses == pytest.approx(reference["losses"], abs=1e-12)
    assert observed_terms == pytest.approx(reference["terms"], abs=1e-12)
    assert observed_energies == pytest.approx(reference["energies"], abs=1e-12)
    expected_adjoints = cast(tuple[torch.Tensor, torch.Tensor], reference["input_adjoints"])
    for actual, expected in zip(result.input_adjoints, expected_adjoints, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    assert callback_order == ["block_2", "block_1", "block_0"]
    assert result.receipt["canonical_objective"] == "two independent batch=1 folds"
    assert result.receipt["batch2_used"] is False
    assert result.receipt["dense_full_model_term_bank_stored"] is False
    assert result.receipt["forward_passes"] == 4
    assert result.receipt["backward_passes"] == 2
    assert result.receipt["equivalent_pass_accounting"].endswith("4F+2B")
    assert result.receipt["max_local_bytes"] > 0
    assert result.receipt["checkpoint_resident_peak_bytes"] >= result.receipt["max_local_bytes"]
    assert result.receipt["checkpoint_final_resident_bytes"] == 0
    assert result.receipt["checkpoint_chain_form"] == "one L+1 hidden chain per fold"
    assert result.receipt["checkpoint_duplicates_input_output"] is False
    assert result.receipt["terminal_objective_forward_calls"] == 2
    assert result.receipt["terminal_objective_vjp_calls"] == 2
    assert result.receipt["hooks_registered"] == 0
    assert result.receipt["hooks_removed"] is True
    assert result.receipt["local_buffers_released"] == len(layers)
    assert result.receipt["max_checkpoint_abs_error"] == 0.0
    assert len(result.receipt["per_layer_fold_recompute_errors"]) == 2 * len(layers)


def test_rejects_batch2_and_trainable_parameters() -> None:
    layers, fold_inputs, targets = _fake_stack()
    with pytest.raises(ValueError, match="batch=1"):
        run_fold_synchronous_layerwise_adjoint(
            layers=layers,
            fold_inputs=(torch.cat(fold_inputs, dim=0), fold_inputs[1]),
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )
    trainable = ResidualLinearBlock(5, scale=0.13)
    with pytest.raises(ValueError, match="parameters must be frozen"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[("trainable", trainable)],
            fold_inputs=fold_inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )


def test_failure_cleans_local_state_and_next_call_is_deterministic() -> None:
    layers, fold_inputs, targets = _fake_stack()
    calls_before_failure: list[str] = []

    def failing_callback(local: FSLASLocalTensors) -> None:
        calls_before_failure.append(local.layer_name)
        raise RuntimeError("synthetic callback failure")

    with pytest.raises(RuntimeError, match="synthetic callback failure"):
        run_fold_synchronous_layerwise_adjoint(
            layers=layers,
            fold_inputs=fold_inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=failing_callback,
        )
    assert calls_before_failure == ["block_2"]

    digests: list[str] = []
    for _ in range(2):
        observed: list[tuple[str, tuple[float, float]]] = []

        def callback(local: FSLASLocalTensors) -> None:
            observed.append((local.layer_name, quant_like_linear_terms(local, row=1, receiver_col=0, supplier_col=4)))

        result = run_fold_synchronous_layerwise_adjoint(
            layers=layers,
            fold_inputs=fold_inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=callback,
        )
        payload = repr((observed, result.losses, [tensor.tolist() for tensor in result.input_adjoints])).encode()
        digests.append(hashlib.sha256(payload).hexdigest())
        assert result.receipt["local_callbacks"] == len(layers)
        assert result.receipt["local_buffers_released"] == len(layers)
    assert digests[0] == digests[1]


def test_checkpoint_gate_detects_nondeterministic_layer_output() -> None:
    class DriftLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("_offset_tensor", torch.zeros(1, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            offset = self._buffers["_offset_tensor"]
            assert isinstance(offset, torch.Tensor)
            offset.add_(1.0)
            return x + offset

    layer = DriftLayer()
    inputs = (torch.zeros(1, 2, 3, dtype=torch.float64), torch.ones(1, 2, 3, dtype=torch.float64))
    targets = (torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]))
    with pytest.raises(RuntimeError, match="checkpoint recompute mismatch"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[("drift", layer)],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )


def _masked_kwargs() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {
            "attention_mask": torch.tensor([[1, 1, 0, 1]], dtype=torch.bool),
            "position_ids": torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            "meta": {"position_scale": 0.013, "tags": ("fold", 0)},
        },
        {
            "attention_mask": torch.tensor([[1, 0, 1, 1]], dtype=torch.bool),
            "position_ids": torch.tensor([[3, 2, 1, 0]], dtype=torch.long),
            "meta": {"position_scale": 0.017, "tags": ("fold", 1)},
        },
    )


def _serial_quant_reference(
    spec: FSLASLayerSpec,
    fold_inputs: tuple[torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    loss_fn = _loss_fn_for(targets)
    terms: dict[tuple[str, int], list[float]] = {}
    energies: dict[tuple[str, int], list[float]] = {}
    losses: list[float] = []
    input_adjoints: list[torch.Tensor] = []
    for fold in range(2):
        records: dict[str, list[list[torch.Tensor | None]]] = {name: [] for name in spec.quant_modules}
        handles = []

        def make_hook(name: str):
            def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                activation = inputs[0].detach()
                out = output.detach()
                record: list[torch.Tensor | None] = [activation, out, None]
                records[name].append(record)

                def backward(gradient: torch.Tensor) -> torch.Tensor:
                    record[2] = gradient.detach()
                    return gradient

                output.register_hook(backward)

            return hook

        for name, module in spec.quant_modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        try:
            x = fold_inputs[fold].detach().clone().requires_grad_(True)
            hidden = spec.output_extractor(spec.layer(x, **dict(spec.fold_kwargs[fold])))
            loss = loss_fn(hidden, fold)
            losses.append(float(loss.detach()))
            loss.backward()
            assert x.grad is not None
            input_adjoints.append(x.grad.detach().clone())
        finally:
            for handle in handles:
                handle.remove()
        for name, per_name in records.items():
            for call_index, record in enumerate(per_name):
                activation, _out, gradient = record
                assert isinstance(activation, torch.Tensor)
                assert isinstance(gradient, torch.Tensor)
                key = (name, call_index)
                terms.setdefault(key, []).append(
                    float((gradient[..., 2].double() * (activation[..., 1].double() - activation[..., 3].double())).sum())
                )
                energies.setdefault(key, []).append(float(gradient.double().square().sum() + activation.double().square().sum()))
    return {
        "terms": {key: (value[0], value[1]) for key, value in terms.items()},
        "energies": {key: (value[0], value[1]) for key, value in energies.items()},
        "losses": (losses[0], losses[1]),
        "input_adjoints": (input_adjoints[0], input_adjoints[1]),
    }


def test_kwargs_structured_output_and_quant_submodule_calls_match_serial_full_backward() -> None:
    block = MaskedTupleBlock(features=5)
    _freeze(block)
    fold_inputs = (
        torch.linspace(-0.8, 0.9, steps=20, dtype=torch.float64).reshape(1, 4, 5),
        torch.linspace(0.7, -0.6, steps=20, dtype=torch.float64).reshape(1, 4, 5),
    )
    targets = (
        torch.linspace(0.1, -0.2, steps=20, dtype=torch.float64).reshape(1, 4, 5),
        torch.linspace(-0.2, 0.3, steps=20, dtype=torch.float64).reshape(1, 4, 5),
    )
    spec = FSLASLayerSpec(
        "masked",
        block,
        fold_kwargs=_masked_kwargs(),
        output_extractor=_hidden_from_tuple,
        quant_modules={"q_a": block.q_a, "q_b": block.q_b},
    )
    reference = _serial_quant_reference(spec, fold_inputs, targets)
    observed_terms: dict[tuple[str, int], tuple[float, float]] = {}
    observed_energies: dict[tuple[str, int], tuple[float, float]] = {}

    def callback(local: FSLASLocalTensors) -> None:
        assert local.layer_name == "masked"
        calls: tuple[FSLASQuantCall, ...] = local.quant_calls
        assert [(call.quant_module_name, call.call_index, call.global_call_index) for call in calls] == [
            ("q_a", 0, 0),
            ("q_b", 0, 1),
            ("q_a", 1, 2),
        ]
        for call in local.quant_calls:
            key = (call.quant_module_name, call.call_index)
            observed_terms[key] = quant_like_linear_terms(call, row=2, receiver_col=1, supplier_col=3)
            observed_energies[key] = cast(
                tuple[float, float],
                tuple(
                    float(call.fold_output_adjoints[fold].double().square().sum() + call.fold_inputs[fold].double().square().sum())
                    for fold in range(2)
                ),
            )

    result = run_fold_synchronous_layerwise_adjoint(
        layers=[spec],
        fold_inputs=fold_inputs,
        loss_fn=_loss_fn_for(targets),
        layer_callback=callback,
    )

    assert result.losses == pytest.approx(reference["losses"], abs=1e-12)
    assert observed_terms == pytest.approx(reference["terms"], abs=1e-12)
    assert observed_energies == pytest.approx(reference["energies"], abs=1e-12)
    expected_adjoints = cast(tuple[torch.Tensor, torch.Tensor], reference["input_adjoints"])
    for actual, expected in zip(result.input_adjoints, expected_adjoints, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    assert result.receipt["quant_call_counts"] == {"masked.q_a": 2, "masked.q_b": 1}
    assert result.receipt["hooks_registered"] == 4
    assert result.receipt["hooks_removed"] is True
    assert result.receipt["checkpoint_final_resident_bytes"] == 0


def test_cross_module_dynamic_branch_order_mismatch_hard_fails() -> None:
    block = BranchOrderBlock(features=5)
    _freeze(block)
    inputs = (torch.zeros(1, 4, 5, dtype=torch.float64), torch.ones(1, 4, 5, dtype=torch.float64))
    targets = (torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]))
    spec = FSLASLayerSpec(
        "branch",
        block,
        fold_kwargs=({"swap_order": False}, {"swap_order": True}),
        quant_modules={"q_a": block.q_a, "q_b": block.q_b},
    )
    with pytest.raises(RuntimeError, match="global quant call sequence mismatch"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[spec],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )


def test_kwargs_are_required_and_mutation_is_hash_guarded() -> None:
    block = MaskedTupleBlock(features=5)
    _freeze(block)
    inputs = (torch.zeros(1, 4, 5, dtype=torch.float64), torch.ones(1, 4, 5, dtype=torch.float64))
    targets = (torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]))
    with pytest.raises(TypeError, match="attention_mask"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[FSLASLayerSpec("missing_kwargs", block, output_extractor=_hidden_from_tuple)],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )

    kwargs = _masked_kwargs()

    class MutatingKwargBlock(MaskedTupleBlock):
        def forward(self, x: torch.Tensor, **inner_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
            inner_kwargs["attention_mask"].logical_not_()
            return super().forward(x, **inner_kwargs)

    mutating = MutatingKwargBlock(features=5)
    _freeze(mutating)
    with pytest.raises(RuntimeError, match="fold kwargs changed"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[
                FSLASLayerSpec(
                    "mutating",
                    mutating,
                    fold_kwargs=kwargs,
                    output_extractor=_hidden_from_tuple,
                    quant_modules={"q_a": mutating.q_a, "q_b": mutating.q_b},
                )
            ],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )


def test_quant_alias_missing_unpaired_and_exception_cleanup() -> None:
    inputs = (torch.zeros(1, 4, 5, dtype=torch.float64), torch.ones(1, 4, 5, dtype=torch.float64))
    targets = (torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]))
    block = MissingQuantBlock(features=5)
    _freeze(block)
    with pytest.raises(ValueError, match="physical alias"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[FSLASLayerSpec("alias", block, quant_modules={"a": block.used, "b": block.used})],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )
    with pytest.raises(RuntimeError, match="missing quant module calls"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[FSLASLayerSpec("missing", block, quant_modules={"used": block.used, "never": block.never_called})],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )
    assert len(block.used._forward_hooks) == 0
    assert len(block.never_called._forward_hooks) == 0

    unused = UnusedQuantBlock(features=5)
    _freeze(unused)
    with pytest.raises(RuntimeError, match="unpaired quant hook"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[FSLASLayerSpec("unpaired", unused, quant_modules={"used": unused.used, "unused": unused.unused})],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: None,
        )
    assert len(unused.used._forward_hooks) == 0
    assert len(unused.unused._forward_hooks) == 0

    normal = ResidualLinearBlock(5, scale=0.21)
    _freeze(normal)
    result = run_fold_synchronous_layerwise_adjoint(
        layers=[("normal", normal)],
        fold_inputs=inputs,
        loss_fn=_loss_fn_for(targets),
        layer_callback=lambda _local: None,
    )
    assert result.receipt["local_callbacks"] == 1


def test_callback_exception_removes_quant_hooks_and_next_run_succeeds() -> None:
    block = MaskedTupleBlock(features=5)
    _freeze(block)
    inputs = (torch.zeros(1, 4, 5, dtype=torch.float64), torch.ones(1, 4, 5, dtype=torch.float64))
    targets = (torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]))
    spec = FSLASLayerSpec(
        "masked",
        block,
        fold_kwargs=_masked_kwargs(),
        output_extractor=_hidden_from_tuple,
        quant_modules={"q_a": block.q_a, "q_b": block.q_b},
    )

    with pytest.raises(RuntimeError, match="callback boom"):
        run_fold_synchronous_layerwise_adjoint(
            layers=[spec],
            fold_inputs=inputs,
            loss_fn=_loss_fn_for(targets),
            layer_callback=lambda _local: (_ for _ in ()).throw(RuntimeError("callback boom")),
        )
    assert len(block.q_a._forward_hooks) == 0
    assert len(block.q_b._forward_hooks) == 0

    result = run_fold_synchronous_layerwise_adjoint(
        layers=[spec],
        fold_inputs=inputs,
        loss_fn=_loss_fn_for(targets),
        layer_callback=lambda _local: None,
    )
    assert result.receipt["hooks_removed"] is True
    assert result.receipt["local_callbacks"] == 1


def test_bfloat16_hash_uses_raw_uint16_bytes() -> None:
    tensor = torch.tensor([1.0, -2.5, 0.0, float("inf")], dtype=torch.bfloat16)
    expected = hashlib.sha256(tensor.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()
    assert _tensor_sha256(tensor) == expected
