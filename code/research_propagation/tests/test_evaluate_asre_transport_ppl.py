from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from research_propagation import evaluate_asre_transport_ppl as ppl
from research_propagation import prepare_asre_confirmation_segments as preparer
from research_propagation import select_anchor_safe_reached_confirmation_aqct as selector
from research_propagation import select_base_conditioned_rse_aqct as bcrse
from research_propagation.select_activation_quotient_code_transport import PackedTransport


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ids(prefix: str, count: int = 128) -> list[str]:
    return [f"{prefix}_{index:03d}" for index in range(count)]


def candidate(candidate_id: str) -> PackedTransport:
    return PackedTransport(
        id=candidate_id,
        module="layer",
        row=0,
        group=0,
        receiver_col=0,
        supplier_col=1,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.0,
        supplier_delta_bf16=0.0,
        proposal_score=0.0,
        response_energy=0.0,
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


@pytest.fixture()
def fake_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    selection_dir = tmp_path / "selection"
    peer_dir = tmp_path / "peer"
    source_manifest = tmp_path / "source.json"
    input_manifest = tmp_path / "input_manifest.json"
    base_candidates = tmp_path / "base_candidates.json"
    full_inputs = tmp_path / "full_inputs.safetensors"
    audit_inputs = tmp_path / "audit.safetensors"
    audit_receipt = tmp_path / "audit_receipt.json"
    confirmation_audit = tmp_path / "audit.json"
    pair_gate = tmp_path / "crossmodel_peer_gate.json"
    legacy_rse = tmp_path / "legacy_rse"
    legacy_rse.mkdir()
    write_json(source_manifest, {"anchor": "fake-anchor"})
    write_json(base_candidates, {"candidates": []})
    write_json(full_inputs, {"not": "real safetensors"})
    monkeypatch.setattr(ppl, "EXPECTED_FULL_INPUTS_SHA256", bcrse.sha256_file(full_inputs))
    write_json(legacy_rse / "candidates.json", {"candidates": []})
    legacy_candidates_sha = bcrse.sha256_file(legacy_rse / "candidates.json")
    for path in (audit_inputs, audit_receipt):
        write_json(path, {"placeholder": True})

    selections = {
        "base_k0": {"transport_ids": ids("base")},
        "asre_k16": {"transport_ids": ids("asre")},
        "fresh_bc_k1": {"transport_ids": ids("bc")},
        "fresh_stale_k16": {"transport_ids": ids("stale")},
        "fresh_shre_k8": {"transport_ids": ids("shre")},
        "legacy_bc_rse_frozen": {"transport_ids": ids("legacy_bc")},
        "legacy_rse_frozen": {"transport_ids": ids("legacy_rse")},
    }
    write_json(selection_dir / "score_bank.json", {})
    score_bank_sha = bcrse.sha256_file(selection_dir / "score_bank.json")
    frozen = {
        "protocol": selector.PROTOCOL,
        "anchor": "fake-anchor",
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": bcrse.sha256_file(source_manifest),
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": "patched-after-write",
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": bcrse.sha256_file(base_candidates),
        "legacy_rse_selection": str(legacy_rse),
        "legacy_rse_candidates": str(legacy_rse / "candidates.json"),
        "legacy_rse_candidates_sha256": legacy_candidates_sha,
        "chosen": {
            "asre": {"label": "asre_k16", "k": 16},
            "fresh_bc": {"label": "fresh_bc_k1", "k": 1},
            "fresh_stale": {"label": "fresh_stale_k16", "k": 16},
            "fresh_shre": {"label": "fresh_shre_k8", "k": 8},
        },
        "selections": selections,
        "local_gate": {"passed": True},
        "audit_accessed": False,
        "score_bank_sha256": score_bank_sha,
        **selector.source_hashes(),
    }
    manifest = {
        "protocol": preparer.PROTOCOL,
        "anchor": "fake-anchor",
        "sealed_audit": {
            "path": str(audit_inputs),
            "receipt_path": str(audit_receipt),
            "audit_result_target": str(confirmation_audit),
            "logical_segments": [30, 31],
        },
    }
    write_json(input_manifest, manifest)
    frozen["input_manifest_sha256"] = bcrse.sha256_file(input_manifest)
    write_json(selection_dir / "frozen_selection.json", frozen)
    frozen_sha = bcrse.sha256_file(selection_dir / "frozen_selection.json")
    receipt = {
        "protocol": selector.PROTOCOL,
        "frozen_selection_sha256": frozen_sha,
        "score_bank_sha256": frozen["score_bank_sha256"],
        "local_gate_passed": True,
        "audit_accessed": False,
        **selector.source_hashes(),
    }
    write_json(selection_dir / "freeze_receipt.json", receipt)

    peer_frozen = dict(frozen)
    peer_frozen["input_manifest"] = str(input_manifest)
    write_json(peer_dir / "frozen_selection.json", peer_frozen)
    peer_sha = bcrse.sha256_file(peer_dir / "frozen_selection.json")
    peer_receipt = dict(receipt)
    peer_receipt["frozen_selection_sha256"] = peer_sha
    write_json(peer_dir / "freeze_receipt.json", peer_receipt)

    pair_payload = {
        "protocol": preparer.PEER_GATE_PROTOCOL,
        "passed": True,
        "protocol_report_sha256": selector.source_hashes()["protocol_report_hash"],
        "selector_source_sha256": selector.source_hashes()["selector_source_hash"],
        "preparer_source_sha256": selector.source_hashes()["preparer_source_hash"],
        "models": {
            "qwen3_4b": {
                "frozen_selection": str(selection_dir / "frozen_selection.json"),
                "frozen_selection_sha256": frozen_sha,
                "input_manifest": str(input_manifest),
                "input_manifest_sha256": bcrse.sha256_file(input_manifest),
                "audit_tensor_target": str(audit_inputs),
                "audit_receipt_target": str(audit_receipt),
                "audit_result_target": str(confirmation_audit),
                "local_gate_passed": True,
            },
            "qwen3_8b": {
                "frozen_selection": str(peer_dir / "frozen_selection.json"),
                "frozen_selection_sha256": peer_sha,
                "input_manifest": str(input_manifest),
                "input_manifest_sha256": bcrse.sha256_file(input_manifest),
                "audit_tensor_target": str(tmp_path / "peer_audit.safetensors"),
                "audit_receipt_target": str(tmp_path / "peer_audit_receipt.json"),
                "audit_result_target": str(tmp_path / "peer_audit.json"),
                "local_gate_passed": True,
            },
        },
    }
    write_json(pair_gate, pair_payload)
    audit_payload = {
        "protocol": selector.PROTOCOL,
        "frozen_selection_sha256": frozen_sha,
        "pair_gate_sha256": bcrse.sha256_file(pair_gate),
        "audit_accessed": True,
        "audit_reselection_performed": False,
        "audit_replayed_labels": [
            "anchor",
            "base_k0",
            "asre_k16",
            "fresh_bc_k1",
            "fresh_stale_k16",
            "fresh_shre_k8",
            "legacy_bc_rse_frozen",
            "legacy_rse_frozen",
            "singleton",
        ],
        "structure_ok": True,
        "structure_receipts": {
            "base_k0": {},
            "asre_k16": {},
            "fresh_bc_k1": {},
            "fresh_stale_k16": {},
            "fresh_shre_k8": {},
            "legacy_bc_rse_frozen": {},
            "legacy_rse_frozen": {},
        },
        "primary_gate": {"primary_passed": True, "checks": {"structure_hash_restore_output_checks": True}},
    }
    write_json(confirmation_audit, audit_payload)

    monkeypatch.setattr(preparer, "validate_freeze_manifest", lambda path, **kwargs: dict(manifest))
    monkeypatch.setattr(
        selector,
        "validate_audit_manifest_and_receipt",
        lambda *args, **kwargs: {"audit_inputs_sha256": bcrse.sha256_file(audit_inputs)},
    )
    return {
        "selection_dir": selection_dir,
        "confirmation_audit": confirmation_audit,
        "pair_gate": pair_gate,
        "source_manifest": source_manifest,
        "base_candidates": base_candidates,
        "legacy_rse": legacy_rse,
        "legacy_rse_candidates_sha256": legacy_candidates_sha,
        "full_inputs": full_inputs,
        "frozen": frozen,
        "selections": selections,
    }


def args_for(artifacts: dict[str, Any], output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        selection_dir=artifacts["selection_dir"],
        confirmation_audit=artifacts["confirmation_audit"],
        pair_gate=artifacts["pair_gate"],
        source_manifest=artifacts["source_manifest"],
        base_candidates=artifacts["base_candidates"],
        legacy_rse_candidate_bank=artifacts["legacy_rse"],
        full_inputs=artifacts["full_inputs"],
        output=output,
        loader="transformers",
        gptq_backend="torch",
        max_cuda_memory_gib=1.0,
    )


def install_success_runtime_mocks(
    artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_eval_after: int | None = None,
) -> dict[str, Any]:
    all_ids = sorted({item for selection in artifacts["selections"].values() for item in selection["transport_ids"]})
    monkeypatch.setattr(ppl, "load_v1_candidates", lambda path: [candidate(item) for item in all_ids])
    monkeypatch.setattr(selector, "load_replay_candidate_union", lambda base, legacy: ({item.id: item for item in base}, {"legacy_rse_candidates_sha256": artifacts["legacy_rse_candidates_sha256"]}))
    monkeypatch.setattr(ppl, "load_ppl_inputs", lambda path: {"wiki": torch.zeros((146, 2048), dtype=torch.long), "c4": torch.zeros((128, 2048), dtype=torch.long)})
    monkeypatch.setattr(bcrse, "require_single_cuda", lambda cap: torch.device("cpu"))

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.param = torch.nn.Parameter(torch.zeros(()))

        def named_modules(self, *args: Any, **kwargs: Any):
            return iter(())

    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(bcrse, "validate_replay_structure", lambda **kwargs: (True, {"ok": True}))
    apply_calls: list[list[str]] = []
    restore_calls: list[dict[str, torch.Tensor]] = []
    monkeypatch.setattr(bcrse, "runtime_modules", lambda model: {})
    monkeypatch.setattr(bcrse, "module_infeatures", lambda modules: {})

    def fake_apply(modules, transports, *, module_infeatures):
        apply_calls.append([transport.id for transport in transports])
        return {}, [{"applied": True, "transports": len(transports)}]

    def fake_restore(modules, originals):
        restore_calls.append(originals)
        return {"qweight_tensors_restored": len(originals), "verified_equal": True}

    monkeypatch.setattr(bcrse, "apply_transport_selection", fake_apply)
    monkeypatch.setattr(bcrse, "restore_transport_selection", fake_restore)
    eval_calls: list[int] = []

    def fake_evaluate(model, inputs, device):
        eval_calls.append(1)
        if fail_eval_after is not None and len(eval_calls) > fail_eval_after:
            raise RuntimeError("synthetic eval failure")
        return {"wiki": {"perplexity": 1.0}, "c4": {"perplexity": 1.0}}

    monkeypatch.setattr(ppl, "evaluate_state", fake_evaluate)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    return {"eval_calls": eval_calls, "apply_calls": apply_calls, "restore_calls": restore_calls}


def test_state_specs_freeze_chosen_labels(fake_artifacts: dict[str, Any]) -> None:
    specs = ppl.build_state_specs(fake_artifacts["frozen"])
    assert [item["state"] for item in specs] == list(ppl.STATE_ALIASES)
    assert specs[2]["selection_label"] == "asre_k16"
    assert specs[3]["selection_label"] == "fresh_bc_k1"
    assert len(specs) == 8


def test_full_ppl_dedups_and_restores(fake_artifacts: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    frozen = fake_artifacts["frozen"]
    frozen["selections"]["fresh_bc_k1"] = dict(frozen["selections"]["asre_k16"])
    write_json(fake_artifacts["selection_dir"] / "frozen_selection.json", frozen)
    receipt = json.loads((fake_artifacts["selection_dir"] / "freeze_receipt.json").read_text())
    receipt["frozen_selection_sha256"] = bcrse.sha256_file(fake_artifacts["selection_dir"] / "frozen_selection.json")
    write_json(fake_artifacts["selection_dir"] / "freeze_receipt.json", receipt)
    pair_gate = json.loads(fake_artifacts["pair_gate"].read_text())
    pair_gate["models"]["qwen3_4b"]["frozen_selection_sha256"] = receipt["frozen_selection_sha256"]
    write_json(fake_artifacts["pair_gate"], pair_gate)
    audit = json.loads(fake_artifacts["confirmation_audit"].read_text())
    audit["frozen_selection_sha256"] = receipt["frozen_selection_sha256"]
    audit["pair_gate_sha256"] = bcrse.sha256_file(fake_artifacts["pair_gate"])
    write_json(fake_artifacts["confirmation_audit"], audit)

    all_ids = sorted({item for selection in frozen["selections"].values() for item in selection["transport_ids"]})
    monkeypatch.setattr(ppl, "load_v1_candidates", lambda path: [candidate(item) for item in all_ids])
    monkeypatch.setattr(selector, "load_replay_candidate_union", lambda base, legacy: ({item.id: item for item in base}, {"legacy_rse_candidates_sha256": fake_artifacts["legacy_rse_candidates_sha256"]}))
    monkeypatch.setattr(ppl, "load_ppl_inputs", lambda path: {"wiki": torch.zeros((146, 2048), dtype=torch.long), "c4": torch.zeros((128, 2048), dtype=torch.long)})
    monkeypatch.setattr(bcrse, "require_single_cuda", lambda cap: torch.device("cpu"))

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.param = torch.nn.Parameter(torch.zeros(()))

        def named_modules(self, *args: Any, **kwargs: Any):
            return iter(())

    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(bcrse, "validate_replay_structure", lambda **kwargs: (True, {"ok": True}))
    apply_calls: list[list[str]] = []
    restore_calls: list[dict[str, torch.Tensor]] = []
    monkeypatch.setattr(bcrse, "runtime_modules", lambda model: {})
    monkeypatch.setattr(bcrse, "module_infeatures", lambda modules: {})

    def fake_apply(modules, transports, *, module_infeatures):
        apply_calls.append([transport.id for transport in transports])
        return {}, [{"applied": True, "transports": len(transports)}]

    def fake_restore(modules, originals):
        restore_calls.append(originals)
        return {"qweight_tensors_restored": len(originals), "verified_equal": True}

    monkeypatch.setattr(bcrse, "apply_transport_selection", fake_apply)
    monkeypatch.setattr(bcrse, "restore_transport_selection", fake_restore)
    eval_calls: list[int] = []
    monkeypatch.setattr(ppl, "evaluate_state", lambda model, inputs, device: eval_calls.append(1) or {"wiki": {"perplexity": 1.0}, "c4": {"perplexity": 1.0}})
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)

    result = ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "out"))

    assert result["selection_inside"] is False
    assert result["counts"]["logical_states"] == 8
    assert result["counts"]["physical_states"] == 7
    assert result["counts"]["logical_model_forwards"] == 8 * 274
    assert result["counts"]["physical_model_forwards"] == 7 * 274
    assert len(eval_calls) == 7
    assert len(apply_calls) == 6
    assert len(restore_calls) == 6
    assert result["state_results"]["fresh_bc"]["deduplicated_from"] == "asre"
    assert result["preparation_peak_cuda_allocated_bytes"] == 0
    assert result["replay_peak_cuda_allocated_bytes"] == 0
    progress = json.loads((tmp_path / "out" / "progress.json").read_text())
    assert progress["status"] == "complete"
    assert len(progress["completed_physical_results"]) == 7
    assert (tmp_path / "out" / "ppl_evaluation.json").is_file()


def test_audit_gate_fail_blocks_model_and_writes_failure(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audit = json.loads(fake_artifacts["confirmation_audit"].read_text())
    audit["primary_gate"]["primary_passed"] = False
    write_json(fake_artifacts["confirmation_audit"], audit)
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded before audit gate"))
    with pytest.raises(ValueError, match="primary gate"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "blocked"))
    assert (tmp_path / "blocked.failure.json").is_file()


def test_full_inputs_sha_is_fixed_and_blocks_model(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(ppl, "EXPECTED_FULL_INPUTS_SHA256", "9" * 64)
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded after full-input hash mismatch"))
    with pytest.raises(ValueError, match="full PPL inputs SHA256 mismatch"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "bad_full_inputs"))
    assert (tmp_path / "bad_full_inputs.failure.json").is_file()


def test_audit_replay_label_mismatch_blocks_model(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audit = json.loads(fake_artifacts["confirmation_audit"].read_text())
    audit["audit_replayed_labels"] = ["anchor", "base_k0"]
    write_json(fake_artifacts["confirmation_audit"], audit)
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded after audit replay mismatch"))
    with pytest.raises(ValueError, match="replay labels mismatch"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "bad_audit_labels"))
    assert (tmp_path / "bad_audit_labels.failure.json").is_file()


def test_legacy_rse_candidate_path_mismatch_blocks_model(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wrong_legacy = tmp_path / "wrong_legacy"
    wrong_legacy.mkdir()
    write_json(wrong_legacy / "candidates.json", {"candidates": []})
    args = args_for(fake_artifacts, tmp_path / "bad_legacy_path")
    args.legacy_rse_candidate_bank = wrong_legacy
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded after legacy path mismatch"))
    with pytest.raises(ValueError, match="legacy RSE candidate bank path mismatch"):
        ppl.evaluate_full_ppl(args)
    assert (tmp_path / "bad_legacy_path.failure.json").is_file()


def test_legacy_rse_candidate_hash_tamper_blocks_model(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    write_json(fake_artifacts["legacy_rse"] / "candidates.json", {"candidates": [{"id": "tampered"}]})
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded after legacy candidate tamper"))
    with pytest.raises(ValueError, match="legacy RSE candidates hash mismatch"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "bad_legacy_hash"))
    assert (tmp_path / "bad_legacy_hash.failure.json").is_file()


def test_progress_preserves_completed_results_and_resumes(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "resume"
    first = install_success_runtime_mocks(fake_artifacts, monkeypatch, fail_eval_after=2)
    with pytest.raises(RuntimeError, match="synthetic eval failure"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, output))
    progress = json.loads((output / "progress.json").read_text())
    assert progress["status"] == "failed"
    assert len(progress["completed_physical_results"]) == 2
    assert len(first["eval_calls"]) == 3

    monkeypatch.undo()
    # Restore fixture-level monkeypatches undone above.
    manifest = {
        "protocol": preparer.PROTOCOL,
        "anchor": "fake-anchor",
        "sealed_audit": {
            "path": str(Path(json.loads(fake_artifacts["pair_gate"].read_text())["models"]["qwen3_4b"]["audit_tensor_target"])),
            "receipt_path": str(Path(json.loads(fake_artifacts["pair_gate"].read_text())["models"]["qwen3_4b"]["audit_receipt_target"])),
            "audit_result_target": str(fake_artifacts["confirmation_audit"]),
            "logical_segments": [30, 31],
        },
    }
    monkeypatch.setattr(ppl, "EXPECTED_FULL_INPUTS_SHA256", bcrse.sha256_file(fake_artifacts["full_inputs"]))
    monkeypatch.setattr(preparer, "validate_freeze_manifest", lambda path, **kwargs: dict(manifest))
    monkeypatch.setattr(
        selector,
        "validate_audit_manifest_and_receipt",
        lambda *args, **kwargs: {"audit_inputs_sha256": bcrse.sha256_file(Path(manifest["sealed_audit"]["path"]))},
    )
    second = install_success_runtime_mocks(fake_artifacts, monkeypatch)
    result = ppl.evaluate_full_ppl(args_for(fake_artifacts, output))
    assert result["counts"]["physical_states"] == 8
    assert len(second["eval_calls"]) == 6
    resumed_progress = json.loads((output / "progress.json").read_text())
    assert resumed_progress["status"] == "complete"
    assert len(resumed_progress["completed_physical_results"]) == 8


def test_output_exists_refused_before_model(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "exists"
    output.mkdir()
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: pytest.fail("model loaded despite existing output"))
    with pytest.raises(FileExistsError):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, output))
    assert (output / "failure.json").is_file()


def test_structure_failure_before_ppl(
    fake_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    all_ids = sorted({item for selection in fake_artifacts["selections"].values() for item in selection["transport_ids"]})
    monkeypatch.setattr(ppl, "load_v1_candidates", lambda path: [candidate(item) for item in all_ids])
    monkeypatch.setattr(selector, "load_replay_candidate_union", lambda base, legacy: ({item.id: item for item in base}, {"legacy_rse_candidates_sha256": fake_artifacts["legacy_rse_candidates_sha256"]}))
    monkeypatch.setattr(ppl, "load_ppl_inputs", lambda path: {"wiki": torch.zeros((146, 2048), dtype=torch.long), "c4": torch.zeros((128, 2048), dtype=torch.long)})
    monkeypatch.setattr(bcrse, "require_single_cuda", lambda cap: torch.device("cpu"))
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Linear(1, 1))
    monkeypatch.setattr(bcrse, "validate_replay_structure", lambda **kwargs: (False, {"error": "bad"}))
    monkeypatch.setattr(ppl, "evaluate_state", lambda *args, **kwargs: pytest.fail("PPL forward ran after structure failure"))
    with pytest.raises(RuntimeError, match="structure validation failed"):
        ppl.evaluate_full_ppl(args_for(fake_artifacts, tmp_path / "bad_structure"))
    assert (tmp_path / "bad_structure" / "failure.json").is_file()
