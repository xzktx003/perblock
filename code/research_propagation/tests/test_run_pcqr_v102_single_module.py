from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    MGDAResult,
    SliceState,
    TrialKind,
    build_direct_proximal_trial,
    materialize_w3_slice_from_storage,
    tensor_sha256,
)
from research_propagation.run_pcqr_v102_single_module import (
    RunnerConfig,
    audit_real_packed_kernel,
    canonical_json_hash,
    enforce_postconditions,
    run_cpu_preflight,
    run_fake_transaction_for_tests,
    sparse_transaction_payload,
)


def _anchor() -> AnchorW3:
    codes = torch.full((1, 32), 3, dtype=torch.int64)
    scales = torch.ones((1, 1), dtype=torch.float16)
    qzeros = torch.full((1, 1), 3, dtype=torch.int64)
    return AnchorW3(codes=codes, scales=scales, qzeros=qzeros, group_size=32, deployment_dtype=torch.bfloat16)


def _state() -> SliceState:
    anchor = _anchor()
    current = materialize_w3_slice_from_storage(anchor, anchor.codes, anchor.scales, anchor.qzeros)
    return SliceState(anchor, current, materialize_w3_slice_from_storage(anchor, anchor.codes, anchor.scales, anchor.qzeros))


def _trial(state: SliceState):
    direction = torch.zeros(state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel())
    direction[0] = 1.0
    mgda = MGDAResult(
        accepted=True,
        reason="test",
        lambd=0.5,
        direction=direction,
        combined_gradient=-direction,
        g_r_dot_d=-1.0,
        g_t_dot_d=-1.0,
        denominator=1.0,
        kkt_stationarity=0.0,
        kkt_checked=True,
        common_descent=True,
    )
    return build_direct_proximal_trial(state, mgda, alpha=1.0, continuous_terminal_delta=-1.0)


class FakeQuantLinear(torch.nn.Module):
    def __init__(self, anchor: AnchorW3, *, corrupt_forward: bool = False) -> None:
        super().__init__()
        self.qweight = torch.nn.Parameter(pack_weight_codes(anchor.codes), requires_grad=False)
        self.scales = torch.nn.Parameter(anchor.scales.t().clone(), requires_grad=False)
        self.qzeros = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.int32), requires_grad=False)
        self.corrupt_forward = corrupt_forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = unpack_weight_codes(self.qweight)
        weight = (codes.float() - 3.0) * self.scales.t().float().repeat_interleave(32, dim=1)
        out = x.float() @ weight.t()
        return out + 1.0 if self.corrupt_forward else out


class BufferOnlyFakeQuantLinear(FakeQuantLinear):
    def __init__(self, anchor: AnchorW3) -> None:
        torch.nn.Module.__init__(self)
        self.register_buffer("qweight", pack_weight_codes(anchor.codes))
        self.register_buffer("scales", anchor.scales.t().clone())
        self.register_buffer("qzeros", torch.zeros((1, 1), dtype=torch.int32))
        self.corrupt_forward = False


def _x() -> torch.Tensor:
    x = torch.zeros((2, 32))
    x[:, 0] = 1.0
    return x


def test_wrong_physical_gpu_rejected_before_file_access(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        run_cpu_preflight(RunnerConfig(anchor_model_dir=tmp_path / "missing"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_output_directory_must_not_already_exist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_cpu_preflight(RunnerConfig(anchor_model_dir=tmp_path / "missing"), out)


def test_manifest_hash_mismatch_is_hard_preflight_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "construction": {
                    "file_sha256": "bad",
                    "input_ids_tensor_sha256": "9ffbb9a5f6923dfc9503b592eccce3dc07eff2b81fe85624ee1a77bcc2676523",
                    "shape": [3, 2048],
                    "logical_segments": [4, 5, 6],
                    "path": str(tmp_path / "construction.safetensors"),
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="construction file hash"):
        run_cpu_preflight(RunnerConfig(manifest_path=manifest, anchor_model_dir=tmp_path / "missing"), tmp_path / "out")


def test_config_rejects_nonfinite_scale_limits():
    with pytest.raises(ValueError, match="max_abs_log_scale_step"):
        RunnerConfig(max_abs_log_scale_step=float("inf"))
    with pytest.raises(ValueError, match="fractions"):
        RunnerConfig(max_scale_fraction=2.0)


def test_sparse_payload_contains_exact_scale_bytes_and_hashes():
    state = _state()
    trial = _trial(state)
    payload = sparse_transaction_payload(trial)
    assert payload["selected_code_flat_indices"] == [0]
    assert payload["selected_code_directions"] == [1]
    assert payload["selected_scale_group_indices"] == []
    assert payload["source_current_hash"] == trial.source_current_hash
    assert payload["trial_hash"] == trial.trial_hash
    assert payload["trial_scales_tensor_sha256"] == tensor_sha256(trial.materialized.scales)
    assert payload["trial_scales_raw_encoding"] == "fp16_uint16_little_endian_base64"


def test_fake_transaction_commit_counts_payload_restore_and_artifact_bytes(tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)
    original = {name: tensor_sha256(param.detach().cpu()) for name, param in module.named_parameters()}

    def tx(trial, true_terminal_risk):
        true_terminal_risk(trial.materialized)
        return SimpleNamespace(kind=TrialKind.NONZERO, success=True, true_terminal_calls=1)

    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=tx,
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "nonzero_commit"
    assert result["counts"]["proposal_attempt"] == 1
    assert result["counts"]["proposal_returned"] == 1
    assert result["counts"]["materialization"] == 1
    assert result["counts"]["replay_attempt"] == 1
    assert result["counts"]["true_terminal_calls"] == 1
    assert result["counts"]["replay_forward"] == 3
    assert result["counts"]["full_forward"] == 3
    assert result["counts"]["local_kernel_forward"] == 2
    assert result["restored"] is True
    assert result["exact_transaction_payload"]["selected_code_flat_indices"] == [0]
    assert "exact full raw storage bytes" in result["exact_transaction_payload"]["note"]
    assert result["artifact_bytes"]["receipt_json"] > 0
    assert result["artifact_bytes"]["candidate_checkpoint"] == 0
    without_selfhash = {key: value for key, value in result.items() if key != "selfhash"}
    assert result["selfhash"] == canonical_json_hash(without_selfhash)
    assert {name: tensor_sha256(param.detach().cpu()) for name, param in module.named_parameters()} == original


@pytest.mark.parametrize("kind", [TrialKind.ZERO, TrialKind.REJECT])
def test_zero_and_reject_do_not_report_replay(kind: TrialKind, tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)

    def tx(_trial, _true_terminal_risk):
        return SimpleNamespace(kind=kind, success=False, true_terminal_calls=0)

    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=tx,
        x_for_kernel=_x(),
        output_dir=tmp_path / kind.value,
    )
    assert result["status"] == ("zero" if kind is TrialKind.ZERO else "reject")
    assert result["counts"]["replay_attempt"] == 0
    assert result["counts"]["true_terminal_calls"] == 0
    assert result["counts"]["local_kernel_forward"] == 1
    assert result["restored"] is True


def test_callback_exception_restores_module(tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)
    before = {name: tensor_sha256(param.detach().cpu()) for name, param in module.named_parameters()}

    def tx(_trial, _true_terminal_risk):
        raise RuntimeError("boom")

    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=tx,
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "hard_fail"
    assert result["restored"] is True
    assert {name: tensor_sha256(param.detach().cpu()) for name, param in module.named_parameters()} == before


def test_rollback_callback_path_restores_module_and_counts_replay(tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)

    def tx(trial, true_terminal_risk):
        true_terminal_risk(trial.materialized)
        return SimpleNamespace(kind=TrialKind.ROLLBACK, success=False, true_terminal_calls=1)

    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=tx,
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "rollback"
    assert result["counts"]["replay_attempt"] == 1
    assert result["counts"]["replay_forward"] == 3
    assert result["restored"] is True


def test_restore_noop_forces_hard_fail_even_after_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import research_propagation.run_pcqr_v102_single_module as runner

    state = _state()
    module = FakeQuantLinear(state.anchor_spec)

    def noop_restore(_module, _snapshot):
        return None

    def tx(trial, true_terminal_risk):
        true_terminal_risk(trial.materialized)
        return SimpleNamespace(kind=TrialKind.NONZERO, success=True, true_terminal_calls=1)

    monkeypatch.setattr(runner, "restore_module_qparams", noop_restore)
    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=tx,
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "hard_fail"
    assert result["restored"] is False
    assert "postcondition_restore_hash_mismatch" in result["failure"]
    without_selfhash = {key: value for key, value in result.items() if key != "selfhash"}
    assert result["selfhash"] == canonical_json_hash(without_selfhash)


def test_disk_hash_mismatch_postcondition_forces_hard_fail():
    result = {
        "status": "nonzero_commit",
        "failure": None,
        "restored": True,
        "disk_hashes_pre": {"a": "1"},
        "disk_hashes_post": {"a": "2"},
    }
    enforce_postconditions(result, require_restore=True, require_disk_hashes=True)
    assert result["status"] == "hard_fail"
    assert result["disk_hashes_equal"] is False
    assert "postcondition_disk_hash_mismatch_or_empty" in result["failure"]


def test_empty_disk_hash_postcondition_forces_hard_fail():
    result = {
        "status": "nonzero_commit",
        "failure": None,
        "restored": True,
        "disk_hashes_pre": {},
        "disk_hashes_post": {},
    }
    enforce_postconditions(result, require_restore=True, require_disk_hashes=True)
    assert result["status"] == "hard_fail"
    assert result["disk_hashes_equal"] is False


def test_kernel_mismatch_hard_fails_before_proposal(tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec, corrupt_forward=True)
    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: _trial(state),
        transaction_runner=lambda _trial, _true_terminal_risk: SimpleNamespace(kind=TrialKind.NONZERO, success=True, true_terminal_calls=1),
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "hard_fail"
    assert result["counts"]["proposal_attempt"] == 0
    assert result["counts"]["replay_attempt"] == 0
    assert result["restored"] is True


def test_builder_value_error_is_zero_or_reject_not_hard_fail(tmp_path: Path):
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)
    result = run_fake_transaction_for_tests(
        module=module,
        state=state,
        trial_builder=lambda: (_ for _ in ()).throw(ValueError("MGDA did not produce common descent")),
        transaction_runner=lambda _trial, _true_terminal_risk: SimpleNamespace(kind=TrialKind.NONZERO, success=True, true_terminal_calls=1),
        x_for_kernel=_x(),
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "zero"
    assert result["counts"]["proposal_attempt"] == 1
    assert result["counts"]["proposal_returned"] == 0
    assert result["counts"]["materialization"] == 0
    assert result["counts"]["replay_attempt"] == 0
    assert result["restored"] is True


def test_audit_real_packed_kernel_accepts_registered_tolerance():
    state = _state()
    module = FakeQuantLinear(state.anchor_spec)
    row = audit_real_packed_kernel(module, _x(), state.current.hard_weight, atol=2e-2, rtol=2e-2)
    assert row["passed"] is True


def test_kernel_audit_uses_qweight_device_for_buffer_only_fake():
    state = _state()
    module = BufferOnlyFakeQuantLinear(state.anchor_spec)
    row = audit_real_packed_kernel(module, _x().to(torch.bfloat16), state.current.hard_weight, atol=2e-2, rtol=2e-2)
    assert row["passed"] is True


def test_static_cuda_path_invariants_are_registered():
    source = Path("code/research_propagation/run_pcqr_v102_single_module.py").read_text(encoding="utf-8")
    assert "torch.stack(terminal_grads).mean(dim=0).to(\"cuda:0\")" in source
    assert "torch.stack(terminal_grads).sum(dim=0)" not in source
    assert "captured_x_raw" in source
    assert "captured_x_algo" in source
    assert "x = torch.cat(captured_x_algo, dim=0).to(\"cuda:0\")" in source
    assert "fp_weight = _load_one_tensor" in source and ".to(\"cuda:0\").float()" in source
    assert source.index("def true_terminal_risk") < source.index("apply_materialized_to_module(module, materialized)")
    assert "apply_materialized_to_module(module, trial.materialized)" not in source


def test_runner_does_not_import_safetensors_save_or_torch_save():
    source = Path("code/research_propagation/run_pcqr_v102_single_module.py").read_text(encoding="utf-8")
    assert "save_file" not in source
    assert "torch.save" not in source
