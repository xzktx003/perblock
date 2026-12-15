from __future__ import annotations

import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.compose_gptq_blocks import _pack_zero_codes
import research_propagation.run_ciro_curvature_construction as rcc


class FakePacked(torch.nn.Module):
    def __init__(self, rows: int = 128, cols: int = 128) -> None:
        super().__init__()
        self.bits = 3
        self.group_size = 128
        self.infeatures = cols
        self.outfeatures = rows
        codes = torch.full((rows, cols), 4, dtype=torch.long)
        self.register_buffer("qweight", pack_weight_codes(codes))
        zero_codes = torch.full((cols // 128, rows), 3, dtype=torch.long)
        self.register_buffer("qzeros", _pack_zero_codes(zero_codes, bits=3, packed_words=rows * 3 // 32))
        self.register_buffer("scales", torch.ones(cols // 128, rows, dtype=torch.float32))


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = FakePacked()
        self.parameter = torch.nn.Parameter(torch.ones(()))

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        del use_cache
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8, device=input_ids.device)
        return type("Output", (), {"logits": logits})()


class NoStateFakeModel(FakeModel):
    def state_dict(self, *args, **kwargs):
        raise AssertionError("runner must not hash full state tensors")


def construction_input() -> torch.Tensor:
    return torch.zeros((2, 2048), dtype=torch.long)


def root(row: int, *, beta: tuple[float, float] = (0.0, 0.0), delta: float = 1.0) -> CurvatureRootPair:
    quadratic = (1.0, 1.0)
    linear = (-1.0, -1.0)
    penalty = (beta[0] * quadratic[0], beta[1] * quadratic[1])
    majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
    root_id = rcc._legacy_transport_id("proj", row, 0, 0, 1)
    stable_id = rcc._stable_pair_id("proj", row, 0, delta, 0, 1)
    return CurvatureRootPair(
        id=root_id,
        module="proj",
        row=row,
        group=0,
        receiver_col=0,
        supplier_col=1,
        delta=delta,
        fold_linear=linear,
        fold_quadratic_energy=quadratic,
        fold_penalty=penalty,
        fold_majorized=majorized,
        robust_cost=max(majorized),
        mean_cost=sum(majorized) / 2.0,
        stable_pair_id=stable_id,
        conflict_keys=(f"proj:{row}",),
    )


def selected128(beta: tuple[float, float] = (0.0, 0.0), *, delta: float = 1.0) -> list[CurvatureRootPair]:
    return [root(row, beta=beta, delta=delta) for row in range(128)]


def selected128_dynamic_negative(beta: tuple[float, float]) -> list[CurvatureRootPair]:
    roots = []
    for item in selected128(beta):
        linear = (-(beta[0] + 1.0), -(beta[1] + 1.0))
        majorized = (linear[0] + item.fold_penalty[0], linear[1] + item.fold_penalty[1])
        roots.append(
            replace(
                item,
                fold_linear=linear,
                fold_majorized=majorized,
                robust_cost=max(majorized),
                mean_cost=sum(majorized) / 2.0,
            )
        )
    return roots


def collector_payload(beta: tuple[float, float]) -> dict:
    return {
        "selected": selected128(beta),
        "selected_ids": [item.id for item in selected128(beta)],
        "certificate": {},
        "selection_receipt": {"total_row_roots": 128, "max_retained": 129},
        "receipt": {
            "forward_passes": 1,
            "backward_passes": 1,
            "combined_stats": {"materialized_pairs": 0},
        },
    }


def bad_collector_payload(beta: tuple[float, float], mutator):
    payload = collector_payload(beta)
    mutator(payload)
    return payload


def module_resolver(model: FakeModel):
    return {"proj": model.proj}


def test_success_accepts_after_one_beta_update_and_writes_frozen_selection(monkeypatch, tmp_path: Path):
    calls = {"loader": 0, "collector": 0, "nll": 0}

    def loader():
        calls["loader"] += 1
        return FakeModel()

    def collector(**kwargs):
        calls["collector"] += 1
        return collector_payload(tuple(kwargs["betas"]))

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        # anchor, round0 replay forces mandatory floor update, round1 replay accepts.
        if calls["nll"] == 1:
            return [1.0, 1.0], 0.01
        return [-199.0, -199.0], 0.02

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    receipt = rcc.run_ciro_curvature_construction(
        input_ids=construction_input(),
        model_loader=loader,
        output_dir=tmp_path / "run",
        module_resolver=module_resolver,
        collector=collector,
        expected_module_names=("proj",),
    )

    assert receipt["status"] == "accepted"
    assert receipt["completed_beta_updates"] == 1
    assert calls == {"loader": 1, "collector": 2, "nll": 3}
    assert receipt["iterations"][0]["collector_forward_passes"] == 1
    assert receipt["iterations"][0]["collector_backward_passes"] == 1
    assert receipt["iterations"][0]["total_row_roots"] == 128
    assert receipt["iterations"][0]["max_retained_b_plus_1"] == 129
    assert receipt["iterations"][0]["materialized_pairs0"] is True
    assert (tmp_path / "run" / "round_00_selected128.json").exists()
    assert (tmp_path / "run" / "round_01_receipt.json").exists()
    assert (tmp_path / "run" / "final_receipt.json").exists()
    assert (tmp_path / "run" / "frozen_selection.json").exists()
    assert receipt["freeze_hash"] == json.loads((tmp_path / "run" / "frozen_selection.json").read_text())[
        "selected128_sha256"
    ]
    assert receipt["totals"] == {
        "collector_forward_passes": 2,
        "collector_backward_passes": 2,
        "replay_forward_passes": 2,
    }


def test_exhausted_negative_result_after_three_updates(monkeypatch, tmp_path: Path):
    def fake_nll(_model, _input_ids, _device):
        return [1.0, 1.0], 0.01

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    receipt = rcc.run_ciro_curvature_construction(
        input_ids=construction_input(),
        model_loader=FakeModel,
        output_dir=tmp_path / "run",
        module_resolver=module_resolver,
        collector=lambda **kwargs: {**collector_payload(tuple(kwargs["betas"])), "selected": selected128_dynamic_negative(tuple(kwargs["betas"]))},
        expected_module_names=("proj",),
    )

    assert receipt["status"] == "exhausted"
    assert receipt["completed_beta_updates"] == 3
    assert len(receipt["iterations"]) == 4
    assert receipt["freeze_hash"] is None
    assert not (tmp_path / "run" / "frozen_selection.json").exists()


def test_underfill_fails_explicitly(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(rcc, "forward_twofold_nll", lambda *_args: ([1.0, 1.0], 0.0))

    def underfill(**kwargs):
        payload = collector_payload(tuple(kwargs["betas"]))
        payload["selected"] = payload["selected"][:-1]
        return payload

    with pytest.raises(ValueError, match="underfilled selected128"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=underfill,
            expected_module_names=("proj",),
        )
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["phase"] == "validate_collector_round_00"
    assert failure["audit"] is False
    assert failure["apply_started"] is False
    assert failure["round_selection_written"] is False
    assert failure["official_freeze_written"] is False


def test_apply_restore_exception_path_leaves_qweight_equal(monkeypatch):
    model = FakeModel()
    before = model.proj.qweight.detach().cpu().clone()

    def fail_pack(_codes):
        raise RuntimeError("synthetic pack failure")

    monkeypatch.setattr(rcc, "pack_weight_codes", fail_pack)
    with pytest.raises(RuntimeError, match="synthetic pack failure"):
        rcc.apply_selected_roots({"proj": model.proj}, selected128())
    torch.testing.assert_close(model.proj.qweight, before)


def test_default_quant_state_uses_real_packed_int32_qzeros_and_scales():
    model = FakeModel()
    assert model.proj.qzeros.dtype == torch.int32
    state = rcc.validate_selected_roots_for_replay({"proj": model.proj}, selected128(), betas=(0.0, 0.0))
    assert tuple(state["proj"]["codes"].shape) == (128, 128)
    assert tuple(state["proj"]["zeros"].shape) == (128, 1)
    assert tuple(state["proj"]["scales"].shape) == (128, 1)


def test_positive_majorized_root_rejected_before_round_selection(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(rcc, "forward_twofold_nll", lambda *_args: ([1.0, 1.0], 0.0))
    bad = selected128()
    bad[0] = replace(
        bad[0],
        fold_linear=(1.0, 1.0),
        fold_majorized=(1.0, 1.0),
        robust_cost=1.0,
        mean_cost=1.0,
    )

    with pytest.raises(ValueError, match="majorized folds to be negative"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **_kw: {**collector_payload((0.0, 0.0)), "selected": bad},
            expected_module_names=("proj",),
        )
    assert not (tmp_path / "run" / "round_00_selected128.json").exists()
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["phase"] == "validate_round_00"
    assert failure["round_selection_written"] is False


def test_fake_robust_and_mean_rejected_before_round_selection(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(rcc, "forward_twofold_nll", lambda *_args: ([1.0, 1.0], 0.0))
    bad_robust = selected128()
    bad_robust[0] = replace(bad_robust[0], robust_cost=0.0)
    with pytest.raises(ValueError, match="robust_cost"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "robust",
            module_resolver=module_resolver,
            collector=lambda **_kw: {**collector_payload((0.0, 0.0)), "selected": bad_robust},
            expected_module_names=("proj",),
        )
    assert not (tmp_path / "robust" / "round_00_selected128.json").exists()

    bad_mean = selected128()
    bad_mean[0] = replace(bad_mean[0], mean_cost=0.0)
    with pytest.raises(ValueError, match="mean_cost"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "mean",
            module_resolver=module_resolver,
            collector=lambda **_kw: {**collector_payload((0.0, 0.0)), "selected": bad_mean},
            expected_module_names=("proj",),
        )
    assert not (tmp_path / "mean" / "round_00_selected128.json").exists()


def test_actual_delta_mismatch_is_rejected_without_editing():
    model = FakeModel()
    before = model.proj.qweight.detach().cpu().clone()
    bad = selected128(delta=2.0)
    with pytest.raises(ValueError, match="actual BF16 code delta"):
        rcc.apply_selected_roots({"proj": model.proj}, bad)
    torch.testing.assert_close(model.proj.qweight, before)


def test_duplicate_row_is_rejected_without_editing():
    model = FakeModel()
    before_codes = unpack_weight_codes(model.proj.qweight).clone()
    roots = selected128()
    duplicate = root(0)
    roots[1] = replace(
        duplicate,
        supplier_col=2,
        id=rcc._legacy_transport_id("proj", 0, 0, 0, 2),
        stable_pair_id=rcc._stable_pair_id("proj", 0, 0, 1.0, 0, 2),
    )
    with pytest.raises(ValueError, match="more than one root"):
        rcc.apply_selected_roots({"proj": model.proj}, roots)
    torch.testing.assert_close(unpack_weight_codes(model.proj.qweight), before_codes)


def test_replay_forward_exception_restores_and_writes_failure(monkeypatch, tmp_path: Path):
    calls = {"nll": 0}
    captured_model = {}

    def loader():
        model = FakeModel()
        captured_model["model"] = model
        return model

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        if calls["nll"] == 1:
            return [1.0, 1.0], 0.0
        raise RuntimeError("synthetic replay failure")

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    with pytest.raises(RuntimeError, match="synthetic replay failure"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=loader,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **kw: collector_payload(tuple(kw["betas"])),
            expected_module_names=("proj",),
        )
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["phase"] == "replay_round_00"
    assert failure["apply_started"] is True
    assert failure["restore_receipt"] == {"qweight_tensors_restored": 1, "verified_equal": True}
    assert failure["round_selection_written"] is True
    assert failure["official_freeze_written"] is False
    restored = unpack_weight_codes(captured_model["model"].proj.qweight)
    assert torch.equal(restored, torch.full((128, 128), 4, dtype=torch.long))


def test_primary_and_restore_failure_receipt_marks_restore_false(monkeypatch, tmp_path: Path):
    captured_model = {}
    calls = {"nll": 0}

    def loader():
        model = FakeModel()
        captured_model["model"] = model
        return model

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        if calls["nll"] == 1:
            return [1.0, 1.0], 0.0
        raise RuntimeError("synthetic primary replay failure")

    def failing_restore(_modules, _originals):
        raise RuntimeError("synthetic restore failure")

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    monkeypatch.setattr(rcc, "restore_selected_roots", failing_restore)
    with pytest.raises(RuntimeError, match="synthetic restore failure"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=loader,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **kw: collector_payload(tuple(kw["betas"])),
            expected_module_names=("proj",),
        )
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["exception"] == "synthetic restore failure"
    assert failure["primary_exception"] == "synthetic primary replay failure"
    assert failure["restore_failed"] is True
    assert failure["restore_exception"] == "synthetic restore failure"
    assert failure["restore_receipt"]["verified_equal"] is False
    assert failure["restore_receipt"]["qweight_tensors_restored"] == 0
    changed = unpack_weight_codes(captured_model["model"].proj.qweight)
    assert not torch.equal(changed, torch.full((128, 128), 4, dtype=torch.long))


@pytest.mark.parametrize(
    ("name", "mutator", "match"),
    [
        ("missing_forward", lambda p: p["receipt"].pop("forward_passes"), "forward_passes/backward_passes"),
        ("bad_forward", lambda p: p["receipt"].update({"forward_passes": 2}), "exactly one forward"),
        ("bool_backward", lambda p: p["receipt"].update({"backward_passes": True}), "explicit integer"),
        ("nonzero_materialized", lambda p: p["receipt"]["combined_stats"].update({"materialized_pairs": 1}), "materialized_pairs must be exactly 0"),
        ("bool_materialized", lambda p: p["receipt"]["combined_stats"].update({"materialized_pairs": False}), "explicit integer"),
        ("contradict_materialized0", lambda p: p["receipt"].update({"materialized_pairs0": False}), "materialized_pairs0"),
        ("missing_total", lambda p: p["selection_receipt"].pop("total_row_roots"), "total_row_roots/max_retained"),
        ("small_total", lambda p: p["selection_receipt"].update({"total_row_roots": 127}), "total_row_roots"),
        ("bad_retained", lambda p: p["selection_receipt"].update({"max_retained": 130}), "max_retained"),
    ],
)
def test_collector_schema_counterexamples_fail_before_round_artifacts(
    monkeypatch,
    tmp_path: Path,
    name,
    mutator,
    match,
):
    del name
    monkeypatch.setattr(rcc, "forward_twofold_nll", lambda *_args: ([1.0, 1.0], 0.0))

    with pytest.raises(ValueError, match=match):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **kw: bad_collector_payload(tuple(kw["betas"]), mutator),
            expected_module_names=("proj",),
        )
    assert not (tmp_path / "run" / "round_00_selected128.json").exists()
    assert not (tmp_path / "run" / "round_00_receipt.json").exists()
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["phase"] == "validate_collector_round_00"


def test_output_directory_is_exclusive(monkeypatch, tmp_path: Path):
    calls = {"nll": 0}

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        if calls["nll"] in (1, 4):
            return [1.0, 1.0], 0.0
        return [-199.0, -199.0], 0.0

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    kwargs = dict(
        input_ids=construction_input(),
        model_loader=FakeModel,
        output_dir=tmp_path / "run",
        module_resolver=module_resolver,
        collector=lambda **kw: collector_payload(tuple(kw["betas"])),
        expected_module_names=("proj",),
    )
    rcc.run_ciro_curvature_construction(**kwargs)
    with pytest.raises(FileExistsError):
        rcc.run_ciro_curvature_construction(**kwargs)


def test_preflight_does_not_load_model_or_cuda(tmp_path: Path):
    def loader():
        raise AssertionError("loader must not be called during preflight")

    receipt = rcc.run_ciro_curvature_construction(
        input_ids=construction_input(),
        model_loader=loader,
        output_dir=tmp_path / "unused",
        preflight_only=True,
    )

    assert receipt["preflight_only"] is True
    assert receipt["input"]["shape"] == [2, 2048]
    assert not (tmp_path / "unused").exists()


def test_hash_mismatch_fails_before_model_load(tmp_path: Path):
    def loader():
        raise AssertionError("loader must not be called after hash mismatch")

    closure = rcc.source_hash_closure()
    bad = {"protocol": rcc.PROTOCOL, "files": {**closure["files"], "runner": "bad"}}
    with pytest.raises(ValueError, match="source hash mismatch"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=loader,
            output_dir=tmp_path / "run",
            expected_hashes=bad,
        )
    assert not (tmp_path / "run").exists()


def test_expected_hash_partial_and_extra_key_fail_before_model_load(tmp_path: Path):
    calls = {"loader": 0}

    def loader():
        calls["loader"] += 1
        return FakeModel()

    closure = rcc.source_hash_closure()
    partial = {"protocol": rcc.PROTOCOL, "files": dict(closure["files"])}
    partial["files"].pop(next(iter(partial["files"])))
    with pytest.raises(ValueError, match="key set mismatch"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=loader,
            output_dir=tmp_path / "partial",
            expected_hashes=partial,
        )
    extra = {"protocol": rcc.PROTOCOL, "files": dict(closure["files"]), "unexpected": "x"}
    with pytest.raises(ValueError, match="exact protocol/files"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=loader,
            output_dir=tmp_path / "extra",
            expected_hashes=extra,
        )
    assert calls["loader"] == 0


def test_accepted_peak_cap_failure_has_no_official_freeze(monkeypatch, tmp_path: Path):
    calls = {"nll": 0}

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        if calls["nll"] == 1:
            return [1.0, 1.0], 0.0
        return [-199.0, -199.0], 0.0

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    with pytest.raises(RuntimeError, match="CUDA peak memory"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **kw: collector_payload(tuple(kw["betas"])),
            expected_module_names=("proj",),
            max_cuda_gib=1.0,
            peak_memory_reader=lambda _device: 2 * 1024**3,
        )
    assert not (tmp_path / "run" / "frozen_selection.json").exists()
    failure = json.loads((tmp_path / "run" / "failure_receipt.json").read_text())
    assert failure["phase"] == "peak_memory_gate"
    assert failure["round_selection_written"] is True
    assert failure["official_freeze_written"] is False
    assert failure["freeze_success"] is False


def test_failure_receipt_write_failure_preserves_original_exception(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(rcc, "forward_twofold_nll", lambda *_args: (_ for _ in ()).throw(RuntimeError("original")))
    monkeypatch.setattr(rcc, "_write_failure_receipt", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("writer")))
    with pytest.raises(RuntimeError, match="original"):
        rcc.run_ciro_curvature_construction(
            input_ids=construction_input(),
            model_loader=FakeModel,
            output_dir=tmp_path / "run",
            module_resolver=module_resolver,
            collector=lambda **kw: collector_payload(tuple(kw["betas"])),
            expected_module_names=("proj",),
        )


def test_runner_does_not_hash_full_state_tensors(monkeypatch, tmp_path: Path):
    calls = {"nll": 0}

    def fake_nll(_model, _input_ids, _device):
        calls["nll"] += 1
        if calls["nll"] == 1:
            return [1.0, 1.0], 0.0
        return [-199.0, -199.0], 0.0

    monkeypatch.setattr(rcc, "forward_twofold_nll", fake_nll)
    receipt = rcc.run_ciro_curvature_construction(
        input_ids=construction_input(),
        model_loader=NoStateFakeModel,
        output_dir=tmp_path / "run",
        module_resolver=module_resolver,
        collector=lambda **kw: collector_payload(tuple(kw["betas"])),
        expected_module_names=("proj",),
    )
    assert receipt["status"] == "accepted"
    assert "runtime_model_identity" in receipt


def test_production_single_gpu_gate_and_exact252_validation_fail(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        rcc.validate_single_cuda_runtime()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="exactly one logical CUDA"):
        rcc.validate_single_cuda_runtime()
    with pytest.raises(ValueError, match="exact252"):
        rcc.validate_runtime_quant_modules({"proj": FakePacked()})


def test_cli_expected_hashes_requires_model_identity(tmp_path: Path):
    from safetensors.torch import save_file

    input_path = tmp_path / "input.safetensors"
    save_file({"input_ids": construction_input()}, str(input_path))
    expected_path = tmp_path / "expected.json"
    expected_path.write_text(json.dumps(rcc.source_hash_closure()))

    with pytest.raises(ValueError, match="model_identity"):
        rcc.main(
            [
                "--model-dir",
                str(tmp_path),
                "--input",
                str(input_path),
                "--output",
                str(tmp_path / "run"),
                "--expected-hashes",
                str(expected_path),
                "--preflight-only",
            ]
        )


def test_runner_has_no_audit_interface():
    signature = inspect.signature(rcc.run_ciro_curvature_construction)
    assert all("audit" not in name for name in signature.parameters)
    fields = rcc.ConstructionRunConfig.__dataclass_fields__
    assert all("audit" not in name for name in fields)
