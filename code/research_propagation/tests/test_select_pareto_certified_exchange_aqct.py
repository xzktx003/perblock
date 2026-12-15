import json
from argparse import Namespace
from pathlib import Path

import pytest

import research_propagation.select_pareto_certified_exchange_aqct as pex
from research_propagation.prepare_pex_aqct_segments import sha256_file
from research_propagation.select_activation_quotient_code_transport import PackedTransport
from research_propagation.select_pareto_certified_exchange_aqct import (
    PREFIX_K,
    audit_p0_gate,
    audit_preflight_then_load,
    build_pex_prefix_and_control_selections,
    calibration_entry_gate,
    command_audit,
    command_freeze,
    choose_calibrated_pex_prefix,
    checkpoint_loader_source_sha256,
    core_source_sha256,
    rc_evaluator_source_sha256,
    require_calibration_entry_before_audit,
    require_exactly_one_visible_gpu,
    segment_preparer_source_sha256,
    source_sha256,
    validate_pex_input_manifest,
    validate_selection_budget_layout,
    validate_v1_freeze_binding,
    write_pex_freeze,
)


HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
HEX_E = "e" * 64
HEX_F = "f" * 64


def transport(
    id_: str,
    *,
    row: int,
    linear: tuple[float, float],
    features: tuple[tuple[float, ...], tuple[float, ...]],
) -> PackedTransport:
    return PackedTransport(
        id=id_,
        module="m",
        row=row,
        group=0,
        receiver_col=2 * row,
        supplier_col=2 * row + 1,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.5,
        supplier_delta_bf16=-0.5,
        proposal_score=-1.0,
        response_energy=1.0,
        fold_linear=linear,
        fold_lowrank_features=features,
    )


def candidate_pool():
    return [
        transport("a", row=0, linear=(-10.0, -10.0), features=((10.0,), (10.0,))),
        transport("b", row=1, linear=(-9.0, -9.0), features=((0.0,), (0.0,))),
        transport("c", row=2, linear=(-8.0, -8.0), features=((-10.0,), (-10.0,))),
        transport("d", row=3, linear=(-1.0, -1.0), features=((0.0,), (0.0,))),
    ]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def input_manifest_payload(anchor="anchor"):
    return {
        "protocol": "pareto_certified_exchange_aqct",
        "protocol_report": "report/pareto_certified_exchange_aqct_protocol_20260914-223000.md",
        "dataset": "wikitext/wikitext-2-raw-v1 train",
        "anchor_tokenizer": anchor,
        "seqlen": 2048,
        "physical_separation": True,
        "source_sha256": segment_preparer_source_sha256(),
        "construction": {
            "path": "construction.safetensors",
            "logical_segments": [4, 5, 6],
            "shape": [3, 2048],
            "file_sha256": HEX_A,
            "input_ids_tensor_sha256": HEX_B,
        },
        "calibration": {
            "path": "calibration.safetensors",
            "logical_segments": [7, 8],
            "shape": [2, 2048],
            "file_sha256": HEX_C,
            "input_ids_tensor_sha256": HEX_D,
        },
        "audit": {
            "path": "audit_11_12.safetensors",
            "logical_segments": [11, 12],
            "shape": [2, 2048],
            "file_sha256": HEX_E,
            "input_ids_tensor_sha256": HEX_F,
        },
    }


def source_manifest_payload():
    return {"protocol": "pareto_certified_exchange_aqct", "created_for": "test"}


def write_v1_binding_files(tmp_path, candidates_path, source_manifest_path):
    selection_dir = tmp_path / "v1_selection"
    selection_dir.mkdir()
    frozen = {
        "anchor": "anchor",
        "candidates_sha256": sha256_file(candidates_path),
        "manifest_sha256": sha256_file(source_manifest_path),
        "construction_inputs_sha256": HEX_A,
        "expected_audit_inputs_sha256": HEX_C,
        "singleton_baseline_commitment": {"method": "nll_gradient", "code_budget": 256, "hash": HEX_A},
    }
    frozen_path = write_json(selection_dir / "frozen_selection.json", frozen)
    receipt = {
        "frozen_selection_sha256": sha256_file(frozen_path),
        "freeze_completed_before_audit": True,
        "audit_segments_loaded": False,
    }
    write_json(selection_dir / "freeze_receipt.json", receipt)
    return selection_dir


def freeze_fixture(tmp_path, *, calibration_passed=True, chosen_k=1):
    candidates = candidate_pool()
    candidates_path = write_json(tmp_path / "candidates.json", {"candidates": [row.to_dict() for row in candidates]})
    source_manifest = write_json(tmp_path / "source_manifest.json", source_manifest_payload())
    input_manifest = write_json(tmp_path / "input_manifest.json", input_manifest_payload())
    manifest = validate_pex_input_manifest(input_manifest, anchor="anchor")
    v1_selection = write_v1_binding_files(tmp_path, candidates_path, source_manifest)
    v1_binding = validate_v1_freeze_binding(
        anchor="anchor",
        v1_candidates=candidates_path,
        v1_selection=v1_selection,
        source_manifest=source_manifest,
        pex_input_manifest=manifest,
    )
    selections = build_pex_prefix_and_control_selections(candidates, budget=2)
    calibration = {label: [10.0, 10.0] for label in selections["selections"]}
    calibration["linear"] = [9.0, 9.0]
    chosen = {"label": f"pex_k{chosen_k}", "K": chosen_k, "average_nll": 8.0, "segment_nll": [8.0, 8.0]}
    gate = {"passed": calibration_passed, "checks": {"test": calibration_passed}}
    frozen = write_pex_freeze(
        output=tmp_path / "pex_selection",
        anchor="anchor",
        input_manifest_path=input_manifest,
        input_manifest=manifest,
        source_manifest=source_manifest,
        v1_candidates=candidates_path,
        v1_binding=v1_binding,
        singleton_commitment={"method": "nll_gradient", "code_budget": 256, "hash": HEX_A},
        candidates=candidates,
        selection_payload=selections,
        calibration_nll=calibration,
        chosen=chosen,
        calibration_entry=gate,
        timing={"forward_passes": 4, "cpu_selection": 0.25, "calibration": 1.5, "total": 2.25},
        peak_memory_gib=12.0,
    )
    return {
        "frozen": frozen,
        "selection_dir": tmp_path / "pex_selection",
        "input_manifest": input_manifest,
        "source_manifest": source_manifest,
        "candidates": candidates_path,
    }


def test_validate_manifest_requires_new_audit11_12_hashes(tmp_path):
    path = write_json(tmp_path / "manifest.json", input_manifest_payload())
    manifest = validate_pex_input_manifest(path, anchor="anchor")
    assert manifest["construction"]["logical_segments"] == [4, 5, 6]
    assert manifest["calibration"]["logical_segments"] == [7, 8]
    assert manifest["audit"]["logical_segments"] == [11, 12]
    assert manifest["audit"]["file_sha256"] == HEX_E
    bad = input_manifest_payload()
    bad["audit"]["logical_segments"] = [9, 10]
    bad_path = write_json(tmp_path / "bad.json", bad)
    with pytest.raises(ValueError, match="audit split"):
        validate_pex_input_manifest(bad_path)
    bad_source = input_manifest_payload()
    bad_source["source_sha256"] = "0" * 64
    bad_source_path = write_json(tmp_path / "bad_source.json", bad_source)
    with pytest.raises(ValueError, match="preparer source hash"):
        validate_pex_input_manifest(bad_source_path)


def test_v1_binding_requires_frozen_singleton_and_matching_hashes(tmp_path):
    candidates_path = write_json(tmp_path / "candidates.json", {"candidates": [row.to_dict() for row in candidate_pool()]})
    source_manifest = write_json(tmp_path / "source_manifest.json", source_manifest_payload())
    manifest = input_manifest_payload()
    selection_dir = write_v1_binding_files(tmp_path, candidates_path, source_manifest)

    binding = validate_v1_freeze_binding(
        anchor="anchor",
        v1_candidates=candidates_path,
        v1_selection=selection_dir,
        source_manifest=source_manifest,
        pex_input_manifest=manifest,
    )

    assert binding["v1_candidates_sha256"] == sha256_file(candidates_path)
    frozen = json.loads((selection_dir / "frozen_selection.json").read_text())
    frozen.pop("singleton_baseline_commitment")
    write_json(selection_dir / "frozen_selection.json", frozen)
    receipt = json.loads((selection_dir / "freeze_receipt.json").read_text())
    receipt["frozen_selection_sha256"] = sha256_file(selection_dir / "frozen_selection.json")
    write_json(selection_dir / "freeze_receipt.json", receipt)
    with pytest.raises(ValueError, match="singleton-256"):
        validate_v1_freeze_binding(
            anchor="anchor",
            v1_candidates=candidates_path,
            v1_selection=selection_dir,
            source_manifest=source_manifest,
            pex_input_manifest=manifest,
        )


def test_build_prefixes_controls_budget_and_layout():
    payload = build_pex_prefix_and_control_selections(candidate_pool(), budget=2)
    selections = payload["selections"]

    assert set(PREFIX_K) == {0, 1, 2, 4, 8, 16}
    assert selections["pex_k0"]["transport_ids"] == selections["linear"]["transport_ids"]
    assert selections["pex_k1"]["transport_ids"] != selections["linear"]["transport_ids"]
    assert selections["pex_k16"]["applied_exchanges"] == 1
    assert payload["checkpoint_exports"] == 0
    assert validate_selection_budget_layout(selections, budget=2)["pex_k1"] == 4


def test_calibration_tie_picks_smaller_positive_k_and_entry_gate():
    calibration = {
        "pex_k0": [10.0, 10.0],
        "pex_k1": [8.0, 8.0],
        "pex_k2": [7.0, 9.0],
        "pex_k4": [9.0, 9.0],
        "pex_k8": [9.0, 9.0],
        "pex_k16": [9.0, 9.0],
        "linear": [8.5, 8.5],
    }
    chosen = choose_calibrated_pex_prefix(calibration)
    assert chosen["K"] == 1
    gate = calibration_entry_gate(
        chosen=chosen,
        calibration_nll=calibration,
        anchor_nll=[9.0, 9.0],
        structure_ok=True,
        hash_ok=True,
    )
    assert gate["passed"] is True
    failed = calibration_entry_gate(
        chosen={**chosen, "K": 0, "label": "pex_k0"},
        calibration_nll=calibration,
        anchor_nll=[9.0, 9.0],
        structure_ok=True,
        hash_ok=True,
    )
    assert failed["checks"]["chosen_k_positive"] is False


def test_failed_calibration_blocks_audit_before_loader(tmp_path):
    fixture = freeze_fixture(tmp_path, calibration_passed=False)
    calls = {"loader": 0}

    def loader(_section):
        calls["loader"] += 1
        raise AssertionError("audit tensor loader must not be called")

    with pytest.raises(ValueError, match="must remain unaccessed"):
        audit_preflight_then_load(
            selection_dir=fixture["selection_dir"],
            input_manifest_path=fixture["input_manifest"],
            source_manifest=fixture["source_manifest"],
            v1_candidates=fixture["candidates"],
            audit_loader=loader,
        )
    assert calls["loader"] == 0
    with pytest.raises(ValueError, match="must remain unaccessed"):
        require_calibration_entry_before_audit({"calibration_entry_gate": {"passed": False}, "chosen_K": 1})


def test_audit_preflight_validates_hashes_before_first_audit_load(tmp_path):
    fixture = freeze_fixture(tmp_path, calibration_passed=True)
    calls = {"loader": 0}

    def loader(section):
        calls["loader"] += 1
        return section["logical_segments"]

    assert audit_preflight_then_load(
        selection_dir=fixture["selection_dir"],
        input_manifest_path=fixture["input_manifest"],
        source_manifest=fixture["source_manifest"],
        v1_candidates=fixture["candidates"],
        audit_loader=loader,
    ) == [11, 12]
    assert calls["loader"] == 1

    tampered = json.loads(fixture["input_manifest"].read_text())
    tampered["audit"]["file_sha256"] = "0" * 64
    write_json(fixture["input_manifest"], tampered)
    with pytest.raises(ValueError, match="input manifest hash mismatch"):
        audit_preflight_then_load(
            selection_dir=fixture["selection_dir"],
            input_manifest_path=fixture["input_manifest"],
            source_manifest=fixture["source_manifest"],
            v1_candidates=fixture["candidates"],
            audit_loader=loader,
        )


def test_write_freeze_receipt_contains_budget_hashes_and_no_exports(tmp_path):
    fixture = freeze_fixture(tmp_path, calibration_passed=True)
    frozen = fixture["frozen"]
    receipt = json.loads((fixture["selection_dir"] / "freeze_receipt.json").read_text())
    summary = json.loads((fixture["selection_dir"] / "summary.json").read_text())

    assert frozen["checkpoint_exports"] == receipt["checkpoint_exports"] == summary["checkpoint_exports"] == 0
    assert frozen["actual_code_counts"]["pex_k1"] == 4
    assert frozen["expected_audit11_12_file_sha256"] == HEX_E
    assert frozen["expected_audit11_12_tensor_sha256"] == HEX_F
    assert frozen["orchestrator_source_sha256"] == source_sha256()
    assert frozen["core_source_sha256"] == core_source_sha256()
    assert frozen["segment_preparer_source_sha256"] == segment_preparer_source_sha256()
    assert frozen["rc_evaluator_source_sha256"] == rc_evaluator_source_sha256()
    assert frozen["checkpoint_loader_source_sha256"] == checkpoint_loader_source_sha256()
    assert frozen["protocol_report_sha256"] == sha256_file(Path("report/pareto_certified_exchange_aqct_protocol_20260914-223000.md"))
    assert frozen["transport_budget"] == 2
    assert frozen["code_budget"] == 4
    assert frozen["candidate_count"] == 4
    assert frozen["prefix_K"] == [0, 1, 2, 4, 8, 16]
    assert frozen["pex_exchange_path"]["exchange_history"][0]["out_id"] == "b"
    assert frozen["pex_exchange_path"]["prefix_selections"]["1"]["transport_ids"] == ["a", "c"]
    assert frozen["pex_exchange_path"]["stopped_reason"] == "no_certified_exchange"
    assert receipt["frozen_selection_sha256"] == sha256_file(fixture["selection_dir"] / "frozen_selection.json")
    assert frozen["timing_seconds"]["total_to_freeze"] == pytest.approx(2.25)
    assert frozen["counts"]["forward_passes"] == 4
    assert summary["forward_passes"] == 4
    assert summary["cpu_selection_seconds"] == pytest.approx(0.25)
    assert summary["calibration_seconds"] == pytest.approx(1.5)
    assert summary["total_to_freeze_seconds"] == pytest.approx(2.25)
    assert summary["entry_gate_passed"] is True
    assert summary["exchange_count"] == 1
    assert summary["peak_memory_gib"] == pytest.approx(12.0)


def test_audit_p0_gate_checks_all_preregistered_conditions():
    selections = {
        "pex_k1": {"transport_ids": ["a", "c"]},
        "linear": {"transport_ids": ["a", "b"]},
    }
    gate = audit_p0_gate(
        chosen_label="pex_k1",
        audit_nll={"pex_k1": [8.0, 8.1], "linear": [8.2, 8.2]},
        anchor_nll=[9.0, 9.0],
        singleton_nll=[8.06, 8.06],
        control_oracle_nll={"alpha0": [8.0, 8.1], "scr": [8.04, 8.05]},
        selections=selections,
        structure_ok=True,
        freeze_ok=True,
        hash_ok=True,
    )
    assert gate["passed"] is True
    bad = audit_p0_gate(
        chosen_label="pex_k1",
        audit_nll={"pex_k1": [8.3, 8.1], "linear": [8.2, 8.2]},
        anchor_nll=[9.0, 9.0],
        singleton_nll=[8.06, 8.06],
        control_oracle_nll={"alpha0": [8.0, 8.1]},
        selections=selections,
        structure_ok=True,
        freeze_ok=True,
        hash_ok=True,
    )
    assert bad["checks"]["pex_avg_strictly_beats_linear"] is False
    assert bad["passed"] is False


def test_exactly_one_visible_gpu_check_is_injectable(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert require_exactly_one_visible_gpu(lambda: 1) == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="exactly one"):
        require_exactly_one_visible_gpu(lambda: 2)


def test_command_audit_failed_entry_blocks_before_model_and_audit_load(tmp_path, monkeypatch):
    fixture = freeze_fixture(tmp_path, calibration_passed=False)
    calls = {"checkpoint": 0, "audit_loader": 0}
    monkeypatch.setattr(pex, "require_exactly_one_visible_gpu", lambda device_count=None: "0")

    def fake_checkpoint(*_args, **_kwargs):
        calls["checkpoint"] += 1
        raise AssertionError("model loader must not be called")

    def fake_audit_loader(*_args, **_kwargs):
        calls["audit_loader"] += 1
        raise AssertionError("audit tensor loader must not be called")

    monkeypatch.setattr(pex, "load_checkpoint", fake_checkpoint)
    monkeypatch.setattr(pex, "load_audit_inputs", fake_audit_loader)
    args = Namespace(
        anchor="anchor",
        selection_dir=fixture["selection_dir"],
        input_manifest=fixture["input_manifest"],
        source_manifest=fixture["source_manifest"],
        v1_candidates=fixture["candidates"],
        v1_selection=tmp_path / "v1_selection",
        singleton_responses=tmp_path / "singleton_responses",
        singleton_selection=tmp_path / "singleton_selection",
        audit_inputs=tmp_path / "audit_11_12.safetensors",
        output=tmp_path / "audit_out",
        loader="transformers",
        gptq_backend="torch",
        max_cuda_memory_gib=None,
    )

    with pytest.raises(ValueError, match="must remain unaccessed"):
        command_audit(args)
    assert calls == {"checkpoint": 0, "audit_loader": 0}


def test_command_audit_records_first_audit_access_before_hash_and_load(tmp_path, monkeypatch):
    fixture = freeze_fixture(tmp_path, calibration_passed=True)
    frozen_path = fixture["selection_dir"] / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    frozen["selection_frozen_at_unix"] = 99.0
    write_json(frozen_path, frozen)
    receipt = json.loads((fixture["selection_dir"] / "freeze_receipt.json").read_text())
    receipt["frozen_selection_sha256"] = sha256_file(frozen_path)
    write_json(fixture["selection_dir"] / "freeze_receipt.json", receipt)
    events = []
    monkeypatch.setattr(pex, "require_exactly_one_visible_gpu", lambda device_count=None: "0")
    monkeypatch.setattr(pex, "validate_v1_freeze_binding", lambda **_kwargs: {})
    monkeypatch.setattr(pex, "validate_and_commit_singleton_baseline", lambda **_kwargs: fixture["frozen"]["singleton_baseline_commitment"])
    monkeypatch.setattr(pex, "load_v1_candidates", lambda _path: candidate_pool())
    monkeypatch.setattr(pex, "_configure_cuda_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pex.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(pex.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(pex, "load_checkpoint", lambda *_args, **_kwargs: (_FakeModel(), None))
    monkeypatch.setattr(pex, "_modules", lambda _model: {})
    monkeypatch.setattr(pex, "audit_packed_replay_structure", lambda _modules, _transports: {"integer_codes": 256})
    monkeypatch.setattr(pex, "evaluate_unique_selection_nlls", lambda **_kwargs: ({
        "pex_k1": {"segment_nll": [8.0, 8.0], "anchor_segment_nll": [9.0, 9.0]},
        "linear": {"segment_nll": [8.2, 8.2], "anchor_segment_nll": [9.0, 9.0]},
        "alpha0": {"segment_nll": [8.0, 8.0], "anchor_segment_nll": [9.0, 9.0]},
        "alpha0p125": {"segment_nll": [8.0, 8.0], "anchor_segment_nll": [9.0, 9.0]},
        "alpha1": {"segment_nll": [8.0, 8.0], "anchor_segment_nll": [9.0, 9.0]},
        "scr": {"segment_nll": [8.0, 8.0], "anchor_segment_nll": [9.0, 9.0]},
    }, {"anchor_forward_passes": 2, "unique_policy_forward_passes": 12}))
    monkeypatch.setattr(pex, "load_committed_singleton_bank", lambda *_args, **_kwargs: ({}, {"method": "singleton"}))
    monkeypatch.setattr(pex, "apply_selection_actions", lambda *_args, **_kwargs: ({}, []))
    monkeypatch.setattr(pex, "restore_selection_actions", lambda *_args, **_kwargs: {"verified_equal": True})
    monkeypatch.setattr(pex, "mean_nll_segments", lambda *_args, **_kwargs: 8.03)

    real_time = pex.time.time
    times = iter([100.0, 101.0])
    monkeypatch.setattr(pex.time, "time", lambda: next(times, real_time()))

    def fake_sha(path):
        if Path(path) == Path("audit_11_12.safetensors"):
            events.append("hash_audit_file")
            return HEX_E
        return sha256_file(Path(path))

    def fake_loader(path):
        events.append("load_audit_tensor")
        assert Path(path) == Path("audit_11_12.safetensors")
        return object()

    monkeypatch.setattr(pex, "sha256_file", fake_sha)
    monkeypatch.setattr(pex, "load_audit_inputs", fake_loader)
    monkeypatch.setattr(pex, "tensor_sha256", lambda _tensor: HEX_F)
    monkeypatch.setattr(pex, "audit_batches", lambda _tensor: ["seg11", "seg12"])
    args = Namespace(
        anchor="anchor",
        selection_dir=fixture["selection_dir"],
        input_manifest=fixture["input_manifest"],
        source_manifest=fixture["source_manifest"],
        v1_candidates=fixture["candidates"],
        v1_selection=tmp_path / "v1_selection",
        singleton_responses=tmp_path / "singleton_responses",
        singleton_selection=tmp_path / "singleton_selection",
        audit_inputs=Path("audit_11_12.safetensors"),
        output=tmp_path / "audit_out",
        loader="transformers",
        gptq_backend="torch",
        max_cuda_memory_gib=None,
    )

    payload = command_audit(args)

    assert events == ["hash_audit_file", "load_audit_tensor"]
    assert payload["audit_data_access_started_at_unix"] == pytest.approx(100.0)
    assert payload["full_evaluation_allowed"] is True


class _FakeModel:
    def eval(self):
        return self

    def parameters(self):
        return []


def test_command_freeze_rejects_existing_output_before_gpu(monkeypatch, tmp_path):
    output = tmp_path / "exists"
    output.mkdir()
    calls = {"gpu": 0}

    def fake_gpu(_device_count=None):
        calls["gpu"] += 1
        return "0"

    monkeypatch.setattr(pex, "require_exactly_one_visible_gpu", fake_gpu)
    args = Namespace(output=output)

    with pytest.raises(FileExistsError):
        command_freeze(args)
    assert calls["gpu"] == 0
