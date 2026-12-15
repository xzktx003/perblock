from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import research_propagation.run_streaming_cold_start_pilot as pilot


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def packed_row(candidate_id: str, row: int, *, proposal_score: float) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "module": "model.layers.0.self_attn.v_proj",
        "row": row,
        "group": 0,
        "receiver_col": 2,
        "supplier_col": 3,
        "receiver_direction": 1,
        "supplier_direction": -1,
        "receiver_delta_bf16": 0.5,
        "supplier_delta_bf16": -0.5,
        "proposal_score": proposal_score,
        "response_energy": 0.0,
        "fold_linear": [],
        "fold_lowrank_features": [],
    }


def make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pilot.PilotConfig:
    root = tmp_path / "fixture"
    source = write_json(root / "source.json", {"source": True})
    construction = write(root / "construction.safetensors", "construction")
    calibration = write(root / "calibration.safetensors", "calibration")
    input_manifest = write_json(
        root / "manifest.json",
        {
            "source_manifest_sha256": pilot.sha256_file(source),
            "dataset": "wikitext/wikitext-2-raw-v1 test",
            "anchor_tokenizer": "anchor",
            "join": "\n\n",
            "add_special_tokens": False,
            "construction": {
                "logical_segments": [26, 27],
                "path": str(construction),
                "file_sha256": pilot.sha256_file(construction),
                "input_ids_tensor_sha256": "tensorhash",
                "shape": [2, 2048],
            },
            "calibration": {
                "logical_segments": [28, 29],
                "path": str(calibration),
                "file_sha256": pilot.sha256_file(calibration),
                "input_ids_tensor_sha256": "tensorhash",
                "shape": [2, 2048],
            },
        },
    )
    inherited_rows = [packed_row(f"pex{i:03d}", 1000 + i, proposal_score=0.0) for i in range(128)]
    old_rows = [packed_row(f"old{i:03d}", 2000 + i, proposal_score=0.0) for i in range(128)]
    patch = write_json(
        root / "reference_patch.json",
        {
            "source_manifest_sha256": pilot.sha256_file(source),
            "input_manifest_sha256": pilot.sha256_file(input_manifest),
            "base_k0": {"transport_ids": [row["id"] for row in inherited_rows], "transports": inherited_rows},
            "old_asre_k16": {"transport_ids": [row["id"] for row in old_rows], "transports": old_rows},
        },
    )
    receipt = write_json(
        root / "reference_patch_receipt.json",
        {
            "reference_patch_sha256": pilot.sha256_file(patch),
            "source_manifest_sha256": pilot.sha256_file(source),
            "input_manifest_sha256": pilot.sha256_file(input_manifest),
        },
    )
    monkeypatch.setitem(
        pilot.MODEL_BINDINGS,
        "4b",
        {
            "input_manifest_sha256": pilot.sha256_file(input_manifest),
            "anchor": "anchor",
            "construction_sha256": pilot.sha256_file(construction),
            "calibration_sha256": pilot.sha256_file(calibration),
            "reference_patch_sha256": pilot.sha256_file(patch),
            "reference_patch_receipt_sha256": pilot.sha256_file(receipt),
            "reference_patch_path": str(patch),
            "reference_patch_receipt_path": str(receipt),
            "historical_build_seconds": 999.0,
        },
    )
    return pilot.PilotConfig(
        model_key="4b",
        anchor="anchor",
        source_manifest=source,
        input_manifest=input_manifest,
        construction_inputs=construction,
        calibration_inputs=calibration,
        reference_patch=patch,
        reference_patch_receipt=receipt,
        output=tmp_path / "out",
    )


def patch_common(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(pilot.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(pilot.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pilot, "_tensor_sha256", lambda _path: "tensorhash")
    monkeypatch.setattr(
        pilot,
        "load_file",
        lambda *_args, **_kwargs: {"input_ids": torch.zeros((2, 2048), dtype=torch.long)},
    )


def make_success_hooks(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> pilot.PilotHooks:
    rows = [packed_row(f"c{i:03d}", i, proposal_score=float(i)) for i in range(130)]

    def collect_proposals(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("collect_proposals")
        assert kwargs["base_candidates"] is None
        assert kwargs["global_cap"] == 512
        assert kwargs["per_module_cap"] == 16
        return {
            "proposals": rows,
            "proposal_ids": [row["id"] for row in rows],
            "candidate_generated": 130,
            "base_coordinate_conflict_rejected": 0,
            "heap_offered": 130,
            "candidate_examined": 130,
            "heap_peak": 130,
            "local_peak": 16,
            "combined_peak": 146,
            "combined_peak_bound": 528,
            "combined_peak_bound_satisfied": True,
            "global_cap": 512,
            "per_module_cap": 16,
            "forward_passes": 1,
            "backward_passes": 1,
            "eligible_modules": ["m0", "m1"],
            "visited_modules": ["m0", "m1"],
            "candidate_emitted": len(rows),
        }

    def collect_scores(state: str, **_kwargs: Any) -> dict[str, Any]:
        events.append(f"score:{state}")
        return {
            "scores_by_id": {row["id"]: (-1.0, -1.0) for row in rows},
            "forward_passes": 2,
            "backward_passes": 2,
            "apply_receipts": ([{"applied": 128}] if state == "reached_base" else []),
            "restore_receipt": {"verified_equal": True},
        }

    def fake_asre(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("asre")
        final = [f"c{i:03d}" for i in range(1, 129)]
        return {
            "asre_path": {
                "exchange_history": [
                    {
                        "step": 0,
                        "out_id": "c000",
                        "in_id": "c128",
                        "four_delta": {"flat": [-0.1, -0.1, -0.1, -0.1]},
                    }
                ],
                "final_transport_ids": final,
            },
            "receipt": {
                "final_exact_budget_unique": True,
                "same_bank_closure_verified": True,
                "max_exchanges_within_cap": kwargs["max_exchanges"] <= 16,
            },
        }

    monkeypatch.setattr(pilot, "run_cold_start_asre", fake_asre)

    def load_patch(path: Path, receipt: Path) -> dict[str, Any]:
        events.append("load_reference_patch")
        return pilot._default_load_reference_patch(path, receipt)

    def evaluate(**kwargs: Any) -> dict[str, Any]:
        events.append("calibration")
        assert list(kwargs["labels"]) == [
            "anchor",
            "proposal_score_greedy_safe",
            "cold_base",
            "cold_asre",
            "inherited_pex",
            "old_asre",
        ]
        return {
            "anchor": {"average_nll": 1.20, "segment_nll": [1.20, 1.20]},
            "proposal_score_greedy_safe": {"average_nll": 1.00, "segment_nll": [1.00, 1.00]},
            "cold_base": {"average_nll": 0.99, "segment_nll": [0.99, 0.99]},
            "cold_asre": {"average_nll": 0.98, "segment_nll": [0.98, 0.98]},
            "inherited_pex": {"average_nll": 0.98, "segment_nll": [0.98, 0.98]},
            "old_asre": {"average_nll": 0.98, "segment_nll": [0.98, 0.98]},
            "_replay_receipts": {
                "anchor": {"restore_receipt": {"verified_equal": True}},
                "proposal_score_greedy_safe": {"restore_receipt": {"verified_equal": True}},
                "cold_base": {"restore_receipt": {"verified_equal": True}},
                "cold_asre": {"restore_receipt": {"verified_equal": True}},
                "inherited_pex": {"restore_receipt": {"verified_equal": True}},
                "old_asre": {"restore_receipt": {"verified_equal": True}},
            },
            "_forward_counts": {"physical_model_forwards": 12},
        }

    def validate_structure(**_kwargs: Any) -> dict[str, Any]:
        events.append("bcrse_structure")
        return {"ok": True, "receipt": {"mock": True}}

    return pilot.PilotHooks(
        load_model=lambda _config: object(),
        runtime_modules=lambda _model: {},
        load_construction_inputs=lambda _path: torch.ones((2, 4), dtype=torch.long),
        collect_proposals=collect_proposals,
        collect_signed_scores=collect_scores,
        apply_selection=lambda *_args, **_kwargs: {"applied": True},
        restore_selection=lambda *_args, **_kwargs: {"verified_equal": True},
        validate_replay_structure=validate_structure,
        evaluate_calibration=evaluate,
        load_reference_patch=load_patch,
        max_memory_allocated=lambda: 0,
    )


def test_success_writes_hash_bound_outputs_and_single_streaming_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    result = pilot.run_pilot(config, make_success_hooks(monkeypatch, events))

    assert events.count("collect_proposals") == 1
    assert events.index("asre") < events.index("load_reference_patch")
    assert result["gate"]["passed"] is True
    assert result["phase_order_evidence"]["reference_patch_loaded_after_cold_selection"] is True
    assert result["counts"]["candidate_bank_16k_reads"] == 0
    assert result["counts"]["checkpoint_exports"] == 0
    assert result["inherited_fallback"] is False
    assert len(result["streaming_candidates"]) == 130
    assert result["cold_core_result"]["budget"] == 128
    assert result["asre_path"]["exchange_history"]
    assert (config.output / "result.json").is_file()
    assert (config.output / "receipt.json").is_file()
    summary = json.loads((config.output / "summary.json").read_text(encoding="utf-8"))
    assert summary["result_sha256"] == pilot.sha256_file(config.output / "result.json")
    assert summary["receipt_sha256"] == pilot.sha256_file(config.output / "receipt.json")


def test_cold_failure_does_not_open_reference_patch_or_second_bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def bad_scores(state: str, **_kwargs: Any) -> dict[str, Any]:
        events.append(f"score:{state}")
        return {
            "scores_by_id": {f"c{i:03d}": ((1.0, 1.0) if i < 130 else (-1.0, -1.0)) for i in range(130)},
            "forward_passes": 2,
            "backward_passes": 2,
            "apply_receipts": [],
            "restore_receipt": {"verified_equal": True},
        }

    hooks = replace_hooks(hooks, collect_signed_scores=bad_scores)
    with pytest.raises(ValueError, match="cold-start base could not fill exact budget"):
        pilot.run_pilot(config, hooks)
    assert events.count("collect_proposals") == 1
    assert "load_reference_patch" not in events
    assert all(event != "calibration" for event in events)


def test_command_run_file_exists_writes_sibling_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    config.output.mkdir()
    args = SimpleNamespace(
        model_key=config.model_key,
        anchor=config.anchor,
        source_manifest=config.source_manifest,
        input_manifest=config.input_manifest,
        construction_inputs=config.construction_inputs,
        calibration_inputs=config.calibration_inputs,
        reference_patch=config.reference_patch,
        reference_patch_receipt=config.reference_patch_receipt,
        output=config.output,
        loader="transformers",
        backend="torch",
        max_cuda_memory_gib=None,
    )
    with pytest.raises(FileExistsError):
        pilot.command_run(args, hooks=make_success_hooks(monkeypatch, []))
    failures = list(tmp_path.glob("out_failure_*.json"))
    assert failures
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["audit_accessed"] is False


def test_preflight_rejects_budget_override_and_wrong_manifest_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    bad_budget = pilot.PilotConfig(**{**config.__dict__, "budget": 64})
    with pytest.raises(ValueError, match="budget/cap must match"):
        pilot.run_pilot(bad_budget, make_success_hooks(monkeypatch, []))
    manifest = json.loads(config.input_manifest.read_text(encoding="utf-8"))
    manifest["construction"]["logical_segments"] = [20, 21]
    config.input_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setitem(
        pilot.MODEL_BINDINGS["4b"],
        "input_manifest_sha256",
        pilot.sha256_file(config.input_manifest),
    )
    with pytest.raises(ValueError, match="construction segments must be \\[26, 27\\]"):
        pilot.run_pilot(config, make_success_hooks(monkeypatch, []))


def test_streaming_payload_invariant_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def bad_collect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = hooks.collect_proposals(*args, **kwargs)
        payload["candidate_examined"] = 129
        return payload

    with pytest.raises(ValueError, match="candidate_examined must equal heap_offered"):
        pilot.run_pilot(config, replace_hooks(hooks, collect_proposals=bad_collect))
    assert "load_reference_patch" not in events


def test_manifest_input_ids_tensor_sha256_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    manifest = json.loads(config.input_manifest.read_text(encoding="utf-8"))
    manifest["construction"]["input_ids_tensor_sha256"] = "bad"
    config.input_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setitem(pilot.MODEL_BINDINGS["4b"], "input_manifest_sha256", pilot.sha256_file(config.input_manifest))
    monkeypatch.setattr(pilot, "_tensor_sha256", lambda _path: "good")
    with pytest.raises(ValueError, match="construction tensor_sha256 mismatch"):
        pilot.run_pilot(config, make_success_hooks(monkeypatch, []))


def test_reference_patch_schema_rejected_after_asre_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    patch = json.loads(config.reference_patch.read_text(encoding="utf-8"))
    patch.pop("base_k0")
    config.reference_patch.write_text(json.dumps(patch), encoding="utf-8")
    monkeypatch.setitem(pilot.MODEL_BINDINGS["4b"], "reference_patch_sha256", pilot.sha256_file(config.reference_patch))
    # Receipt hash can intentionally allow the read to reach schema validation.
    receipt = json.loads(config.reference_patch_receipt.read_text(encoding="utf-8"))
    receipt["reference_patch_sha256"] = pilot.sha256_file(config.reference_patch)
    config.reference_patch_receipt.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setitem(
        pilot.MODEL_BINDINGS["4b"],
        "reference_patch_receipt_sha256",
        pilot.sha256_file(config.reference_patch_receipt),
    )
    events: list[str] = []
    with pytest.raises(ValueError, match="reference patch missing base_k0"):
        pilot.run_pilot(config, make_success_hooks(monkeypatch, events))
    assert "asre" in events
    assert "calibration" not in events


def test_fake_restore_receipt_cannot_pass_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def evaluate_bad_restore(**kwargs: Any) -> dict[str, Any]:
        payload = hooks.evaluate_calibration(**kwargs)
        payload["_replay_receipts"]["cold_asre"]["restore_receipt"] = {"verified_equal": False}
        return payload

    result = pilot.run_pilot(config, replace_hooks(hooks, evaluate_calibration=evaluate_bad_restore))
    assert result["gate"]["checks"]["restore_verified"] is False
    assert result["gate"]["passed"] is False


def test_missing_or_extra_calibration_receipt_labels_cannot_pass_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def evaluate_bad_labels(**kwargs: Any) -> dict[str, Any]:
        payload = hooks.evaluate_calibration(**kwargs)
        payload["_replay_receipts"].pop("old_asre")
        payload["_replay_receipts"]["unexpected"] = {"restore_receipt": {"verified_equal": True}}
        return payload

    result = pilot.run_pilot(config, replace_hooks(hooks, evaluate_calibration=evaluate_bad_labels))
    assert result["structure_apply_restore"]["restore_status"]["passed"] is False
    assert result["structure_apply_restore"]["restore_status"]["reason"] == "calibration replay labels mismatch"
    assert result["gate"]["checks"]["restore_verified"] is False
    assert result["gate"]["passed"] is False


def test_bcrse_structure_validation_false_hard_fails_before_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def bad_structure(**_kwargs: Any) -> dict[str, Any]:
        events.append("bcrse_structure")
        return {"ok": False, "receipt": {"error": "bad"}}

    with pytest.raises(ValueError, match="bcrse structure validation failed"):
        pilot.run_pilot(config, replace_hooks(hooks, validate_replay_structure=bad_structure))
    assert "bcrse_structure" in events
    assert "calibration" not in events


def test_manifest_requires_exact_tensor_shape_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    monkeypatch.setattr(
        pilot,
        "load_file",
        lambda *_args, **_kwargs: {"input_ids": torch.zeros((32, 2048), dtype=torch.long)},
    )
    with pytest.raises(ValueError, match="construction tensor shape must be \\[2, 2048\\]"):
        pilot.run_pilot(config, make_success_hooks(monkeypatch, []))


def test_manifest_requires_anchor_tokenizer_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    manifest = json.loads(config.input_manifest.read_text(encoding="utf-8"))
    manifest.pop("anchor_tokenizer")
    manifest["tokenizer"] = config.anchor
    config.input_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setitem(pilot.MODEL_BINDINGS["4b"], "input_manifest_sha256", pilot.sha256_file(config.input_manifest))
    with pytest.raises(ValueError, match="anchor tokenizer is required"):
        pilot.run_pilot(config, make_success_hooks(monkeypatch, []))


def test_reference_patch_exact_bound_path_rejects_same_hash_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    alias_dir = tmp_path / "alias"
    alias_patch = write(alias_dir / "reference_patch.json", config.reference_patch.read_text(encoding="utf-8"))
    alias_receipt = write(
        alias_dir / "reference_patch_receipt.json",
        config.reference_patch_receipt.read_text(encoding="utf-8"),
    )
    copied_config = pilot.PilotConfig(**{**config.__dict__, "reference_patch": alias_patch, "reference_patch_receipt": alias_receipt})
    with pytest.raises(ValueError, match="reference patch path does not match protocol binding"):
        pilot.run_pilot(copied_config, make_success_hooks(monkeypatch, []))


def test_bcrse_orchestrator_hash_is_hard_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pilot,
        "source_hashes",
        lambda: {
            "protocol_report_sha256": pilot.EXPECTED_PROTOCOL_REPORT_SHA256,
            "runner_source_sha256": "runner",
            "cold_core_sha256": pilot.EXPECTED_COLD_CORE_SHA256,
            "streaming_core_sha256": pilot.EXPECTED_STREAMING_CORE_SHA256,
            "asre_core_sha256": pilot.EXPECTED_ASRE_CORE_SHA256,
            "bcrse_orchestrator_sha256": "bad",
        },
    )
    with pytest.raises(ValueError, match="bcrse_orchestrator_sha256 mismatch"):
        pilot.verify_protocol_and_core_hashes()


def test_asre_without_four_endpoint_certificate_cannot_pass_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_common(monkeypatch)
    config = make_config(tmp_path, monkeypatch)
    events: list[str] = []
    hooks = make_success_hooks(monkeypatch, events)

    def unsafe_asre(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "asre_path": {
                "exchange_history": [{"step": 0, "out_id": "c000", "in_id": "c128"}],
                "final_transport_ids": [f"c{i:03d}" for i in range(1, 129)],
            },
            "receipt": {},
        }

    monkeypatch.setattr(pilot, "run_cold_start_asre", unsafe_asre)
    result = pilot.run_pilot(config, hooks)
    assert result["gate"]["checks"]["asre_four_endpoint_safe"] is False
    assert result["gate"]["passed"] is False


def replace_hooks(hooks: pilot.PilotHooks, **updates: Any) -> pilot.PilotHooks:
    data = {
        "load_model": hooks.load_model,
        "runtime_modules": hooks.runtime_modules,
        "load_construction_inputs": hooks.load_construction_inputs,
        "collect_proposals": hooks.collect_proposals,
        "collect_signed_scores": hooks.collect_signed_scores,
        "apply_selection": hooks.apply_selection,
        "restore_selection": hooks.restore_selection,
        "validate_replay_structure": hooks.validate_replay_structure,
        "evaluate_calibration": hooks.evaluate_calibration,
        "load_reference_patch": hooks.load_reference_patch,
        "max_memory_allocated": hooks.max_memory_allocated,
    }
    data.update(updates)
    return pilot.PilotHooks(**data)
