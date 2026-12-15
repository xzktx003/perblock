from __future__ import annotations

from typing import Any

import pytest
import torch

from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation import streaming_dual_state_transport_synthesis as dsst


class HookableModule(torch.nn.Module):
    def __init__(self, name: str, offset: float = 0.0) -> None:
        super().__init__()
        self.name = name
        self.offset = offset
        self.removed_handles = 0

    def register_forward_hook(self, hook):
        handle = super().register_forward_hook(hook)
        original_remove = handle.remove

        def remove():
            self.removed_handles += 1
            original_remove()

        handle.remove = remove  # type: ignore[method-assign]
        return handle

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset


class DummyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class DummyModel(torch.nn.Module):
    def __init__(self, modules: dict[str, HookableModule], order: list[str] | None = None) -> None:
        super().__init__()
        self.modules_map = modules
        self.order = order or list(modules)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> DummyOutput:
        x = input_ids.float().unsqueeze(-1)
        for name in self.order:
            x = self.modules_map[name](x)
        logits = torch.cat([x, x + 0.5], dim=-1)
        return DummyOutput(logits)


def packed(module: str, row: int, group: int, recv: int, send: int, score: float) -> PackedTransport:
    return PackedTransport(
        id=f"{module}|r{row:05d}|g{group:04d}|recv{recv:06d}|send{send:06d}",
        module=module,
        row=row,
        group=group,
        receiver_col=recv,
        supplier_col=send,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.125,
        supplier_delta_bf16=-0.125,
        proposal_score=score,
        response_energy=1.0,
        fold_linear=(score, score),
        fold_lowrank_features=((0.1,), (0.1,)),
    )


@pytest.fixture()
def patched_runtime(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_terms(activations: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return torch.ones((1, 1), dtype=torch.float32)

    def fake_builder(
        *,
        module_name: str,
        module: HookableModule,
        terms: torch.Tensor,
        activations: torch.Tensor,
        endpoints_per_sign: int,
        max_module_candidates: int,
        expected_group_size: int,
    ):
        calls.append(module_name)
        count = min(max_module_candidates, 20)
        proposals = [
            packed(module_name, index, 0, 10 + index, 40 + index, module.offset + index / 100.0)
            for index in range(count)
        ]
        return proposals, {"fake_reject": 1}

    monkeypatch.setattr(dsst, "module_response_terms_from_tensors", fake_terms)
    monkeypatch.setattr(dsst, "build_proposal_candidates_for_module", fake_builder)
    monkeypatch.setattr(dsst, "causal_shift_mean_nll", lambda logits, ids: logits.sum() * 0.0 + 1.25)
    return calls


def make_modules() -> dict[str, HookableModule]:
    return {
        "model.layers.0.self_attn.q_proj": HookableModule("q", 0.3),
        "model.layers.0.self_attn.k_proj": HookableModule("k", 0.2),
        "model.layers.0.self_attn.v_proj": HookableModule("v", 0.1),
        "model.layers.0.self_attn.o_proj": HookableModule("o", -10.0),
        "model.layers.0.mlp.gate_proj": HookableModule("gate", 0.4),
        "model.layers.0.mlp.up_proj": HookableModule("up", 0.0),
        "model.layers.0.mlp.down_proj": HookableModule("down", -20.0),
    }


def test_heap_is_bounded_and_sorted(patched_runtime) -> None:
    modules = make_modules()
    model = DummyModel(modules)
    result = dsst.collect_bounded_reached_proposals(
        model,
        modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        per_module_cap=16,
        global_cap=7,
    )
    assert len(result["proposals"]) == 7
    assert result["heap_peak"] == 7
    assert result["local_peak"] == 16
    assert result["combined_peak"] <= 23
    assert result["combined_peak_bound"] == 23
    assert result["combined_peak_bound_satisfied"] is True
    scores = [row["proposal_score"] for row in result["proposals"]]
    assert scores == sorted(scores)
    assert result["candidate_generated"] == 5 * 16
    assert result["heap_offered"] == 5 * 16
    assert result["candidate_examined"] == result["heap_offered"]
    assert result["base_coordinate_conflict_rejected"] == 0
    assert result["forward_passes"] == 1
    assert result["backward_passes"] == 1


def test_heap_retains_exact_global_top_k_across_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    modules = make_modules()
    model = DummyModel(modules)
    generated: list[PackedTransport] = []
    per_module_scores = {
        "model.layers.0.self_attn.q_proj": [0.70, -0.20, 0.10, -0.05],
        "model.layers.0.self_attn.k_proj": [-0.30, 0.80, -0.10, 0.20],
        "model.layers.0.self_attn.v_proj": [0.00, -0.25, 0.15, -0.15],
    }

    def fake_builder(
        *,
        module_name: str,
        module: HookableModule,
        terms: torch.Tensor,
        activations: torch.Tensor,
        endpoints_per_sign: int,
        max_module_candidates: int,
        expected_group_size: int,
    ):
        proposals = [
            packed(module_name, index, 0, 10 + index, 40 + index, score)
            for index, score in enumerate(per_module_scores[module_name][:max_module_candidates])
        ]
        generated.extend(proposals)
        return proposals, {}

    monkeypatch.setattr(dsst, "module_response_terms_from_tensors", lambda a, g: torch.ones((1, 1)))
    monkeypatch.setattr(dsst, "build_proposal_candidates_for_module", fake_builder)
    monkeypatch.setattr(dsst, "causal_shift_mean_nll", lambda logits, ids: logits.sum() * 0.0 + 1.0)
    result = dsst.collect_bounded_reached_proposals(
        model,
        modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        allowed_suffixes=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        per_module_cap=4,
        global_cap=5,
    )
    expected = [
        candidate.id
        for candidate in sorted(generated, key=lambda item: (item.proposal_score, item.id))[:5]
    ]
    assert result["proposal_ids"] == expected
    assert result["candidate_generated"] == 12
    assert result["heap_offered"] == 12


def test_equal_score_tie_breaks_by_id_independent_of_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    base_modules = {
        "model.layers.0.self_attn.q_proj": HookableModule("q", 0.0),
        "model.layers.0.self_attn.k_proj": HookableModule("k", 0.0),
        "model.layers.0.self_attn.v_proj": HookableModule("v", 0.0),
    }

    def fake_builder(
        *,
        module_name: str,
        module: HookableModule,
        terms: torch.Tensor,
        activations: torch.Tensor,
        endpoints_per_sign: int,
        max_module_candidates: int,
        expected_group_size: int,
    ):
        row_base = {"model.layers.0.self_attn.q_proj": 30, "model.layers.0.self_attn.k_proj": 10, "model.layers.0.self_attn.v_proj": 20}[module_name]
        return [
            packed(module_name, row_base + index, 0, 10 + index, 40 + index, -0.5)
            for index in range(min(max_module_candidates, 3))
        ], {}

    monkeypatch.setattr(dsst, "module_response_terms_from_tensors", lambda a, g: torch.ones((1, 1)))
    monkeypatch.setattr(dsst, "build_proposal_candidates_for_module", fake_builder)
    monkeypatch.setattr(dsst, "causal_shift_mean_nll", lambda logits, ids: logits.sum() * 0.0 + 1.0)
    forward = dsst.collect_bounded_reached_proposals(
        DummyModel(base_modules, order=list(base_modules)),
        base_modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        per_module_cap=3,
        global_cap=4,
    )
    reversed_modules = dict(reversed(list(base_modules.items())))
    reverse = dsst.collect_bounded_reached_proposals(
        DummyModel(reversed_modules, order=list(reversed_modules)),
        reversed_modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        per_module_cap=3,
        global_cap=4,
    )
    all_ids = [
        packed(module_name, row_base + index, 0, 10 + index, 40 + index, -0.5).id
        for module_name, row_base in {
            "model.layers.0.self_attn.q_proj": 30,
            "model.layers.0.self_attn.k_proj": 10,
            "model.layers.0.self_attn.v_proj": 20,
        }.items()
        for index in range(3)
    ]
    assert forward["proposal_ids"] == sorted(all_ids)[:4]
    assert reverse["proposal_ids"] == forward["proposal_ids"]


def test_module_filter_and_hook_cleanup_on_success(patched_runtime) -> None:
    modules = make_modules()
    model = DummyModel(modules)
    result = dsst.collect_bounded_reached_proposals(
        model,
        modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        allowed_suffixes=("self_attn.v_proj",),
        per_module_cap=4,
        global_cap=10,
    )
    assert result["eligible_modules"] == ["model.layers.0.self_attn.v_proj"]
    assert result["visited_modules"] == ["model.layers.0.self_attn.v_proj"]
    assert patched_runtime == ["model.layers.0.self_attn.v_proj"]
    assert modules["model.layers.0.self_attn.v_proj"].removed_handles == 1
    assert modules["model.layers.0.self_attn.q_proj"].removed_handles == 0


def test_base_coordinate_conflict_filter(patched_runtime) -> None:
    modules = make_modules()
    model = DummyModel(modules)
    base = [packed("model.layers.0.self_attn.v_proj", 0, 0, 10, 40, -1.0)]
    result = dsst.collect_bounded_reached_proposals(
        model,
        modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        allowed_suffixes=("self_attn.v_proj",),
        per_module_cap=3,
        global_cap=5,
        base_candidates=base,
    )
    assert result["candidate_generated"] == 3
    assert result["base_coordinate_conflict_rejected"] == 1
    assert result["heap_offered"] == 2
    assert result["candidate_examined"] == 2
    assert result["rejects"]["base_coordinate_conflict"] == 1
    assert all(row["receiver_col"] != 10 for row in result["proposals"])


def test_order_determinism_independent_of_module_mapping_order(patched_runtime) -> None:
    modules = make_modules()
    forward = dsst.collect_bounded_reached_proposals(
        DummyModel(modules, order=list(modules)),
        modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        per_module_cap=5,
        global_cap=9,
    )
    reversed_modules = dict(reversed(list(modules.items())))
    reverse = dsst.collect_bounded_reached_proposals(
        DummyModel(reversed_modules, order=list(reversed_modules)),
        reversed_modules,
        torch.ones((1, 4), dtype=torch.long),
        torch.device("cpu"),
        per_module_cap=5,
        global_cap=9,
    )
    assert forward["proposal_ids"] == reverse["proposal_ids"]


def test_exception_cleans_registered_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    modules = make_modules()
    model = DummyModel(modules)

    def boom(**kwargs: Any):
        raise RuntimeError("builder exploded")

    monkeypatch.setattr(dsst, "module_response_terms_from_tensors", lambda a, g: torch.ones((1, 1)))
    monkeypatch.setattr(dsst, "build_proposal_candidates_for_module", boom)
    monkeypatch.setattr(dsst, "causal_shift_mean_nll", lambda logits, ids: logits.sum() * 0.0 + 1.0)
    with pytest.raises(RuntimeError, match="builder exploded"):
        dsst.collect_bounded_reached_proposals(
            model,
            modules,
            torch.ones((1, 4), dtype=torch.long),
            torch.device("cpu"),
            allowed_suffixes=("self_attn.q_proj", "self_attn.v_proj"),
        )
    assert modules["model.layers.0.self_attn.q_proj"].removed_handles == 1
    assert modules["model.layers.0.self_attn.v_proj"].removed_handles == 1


def test_caps_must_be_positive(patched_runtime) -> None:
    modules = make_modules()
    model = DummyModel(modules)
    with pytest.raises(ValueError, match="per_module_cap must be a positive integer"):
        dsst.collect_bounded_reached_proposals(
            model,
            modules,
            torch.ones((1, 4), dtype=torch.long),
            torch.device("cpu"),
            per_module_cap=0,
        )
    with pytest.raises(ValueError, match="global_cap must be a positive integer"):
        dsst.collect_bounded_reached_proposals(
            model,
            modules,
            torch.ones((1, 4), dtype=torch.long),
            torch.device("cpu"),
            global_cap=0,
        )


def test_emitted_structure_validation_rejects_nonzero_sum(monkeypatch: pytest.MonkeyPatch) -> None:
    modules = make_modules()
    model = DummyModel(modules)

    def bad_builder(**kwargs: Any):
        candidate = packed("model.layers.0.self_attn.v_proj", 0, 0, 10, 40, -1.0)
        row = candidate.to_dict()
        row["supplier_delta_bf16"] = -0.0625
        return [PackedTransport.from_dict(row)], {}

    monkeypatch.setattr(dsst, "module_response_terms_from_tensors", lambda a, g: torch.ones((1, 1)))
    monkeypatch.setattr(dsst, "build_proposal_candidates_for_module", bad_builder)
    monkeypatch.setattr(dsst, "causal_shift_mean_nll", lambda logits, ids: logits.sum() * 0.0 + 1.0)
    with pytest.raises(ValueError, match="exact zero-sum"):
        dsst.collect_bounded_reached_proposals(
            model,
            modules,
            torch.ones((1, 4), dtype=torch.long),
            torch.device("cpu"),
            allowed_suffixes=("self_attn.v_proj",),
            global_cap=1,
        )


def test_proposal_stage_structure_validation_accepts_unscored_candidate() -> None:
    row = packed("model.layers.0.self_attn.v_proj", 0, 0, 10, 40, -1.0).to_dict()
    row["fold_linear"] = []
    row["fold_lowrank_features"] = []

    dsst._validate_emitted_proposal(PackedTransport.from_dict(row), expected_group_size=128)
