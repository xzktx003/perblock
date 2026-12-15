import json
from pathlib import Path

import pytest
import torch

import research_propagation.run_dsst_streaming_onpolicy_pilot as pilot


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def input_rows(rows: int) -> torch.Tensor:
    return torch.arange(rows * pilot.preparer.SEQLEN, dtype=torch.long).reshape(rows, pilot.preparer.SEQLEN)


def candidate_row(id_: str, row: int, *, proposal_score: float = 0.0) -> dict:
    return {
        "id": id_,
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
        "fold_linear": [0.0, 0.0],
        "fold_lowrank_features": [[0.0], [0.0]],
    }


def make_patch_fixture(tmp_path: Path):
    root = tmp_path / "fixture"
    source = write_json(root / "source.json", {"source": True})
    pilot.preparer.write_freeze_manifest(
        input_ids=input_rows(pilot.preparer.FREEZE_MIN_ROWS),
        output=root / "inputs",
        anchor="qwen3_4b_anchor",
        source="unit",
    )
    manifest = root / "inputs" / "asre_confirmation_manifest.json"
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    construction = Path(manifest_payload["construction"]["path"])
    calibration = Path(manifest_payload["calibration"]["path"])
    base_rows = [candidate_row(f"b{i:03d}", i) for i in range(128)]
    old_rows = [candidate_row(f"o{i:03d}", 300 + i) for i in range(128)]
    patch = {
        "protocol": pilot.PATCH_PROTOCOL,
        "anchor": "qwen3_4b_anchor",
        "frozen_selection_sha256": "f" * 64,
        "base_candidates_sha256": "b" * 64,
        "source_manifest": str(source),
        "source_manifest_sha256": pilot.sha256_file(source),
        "input_manifest": str(manifest),
        "input_manifest_sha256": pilot.sha256_file(manifest),
        "base_k0": {"transport_ids": [row["id"] for row in base_rows], "transports": base_rows},
        "old_asre_k16": {"transport_ids": [row["id"] for row in old_rows], "transports": old_rows},
    }
    patch_path = write_json(root / "reference_patch.json", patch)
    write_json(
        root / "reference_patch_receipt.json",
        {
            "protocol": pilot.PATCH_PROTOCOL,
            "reference_patch_sha256": pilot.sha256_file(patch_path),
            "frozen_selection_sha256": patch["frozen_selection_sha256"],
            "base_candidates_sha256": patch["base_candidates_sha256"],
            "source_manifest_sha256": patch["source_manifest_sha256"],
            "input_manifest_sha256": patch["input_manifest_sha256"],
            **pilot.patch_source_hashes(),
        },
    )
    return source, manifest, construction, calibration, patch_path


def args_for(tmp_path: Path, fixture):
    source, manifest, construction, calibration, patch = fixture
    return type(
        "Args",
        (),
        {
            "anchor": "qwen3_4b_anchor",
            "source_manifest": source,
            "input_manifest": manifest,
            "reference_patch": patch,
            "construction_inputs": construction,
            "calibration_inputs": calibration,
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()


def patch_runtime(monkeypatch):
    calls = {"streaming": 0, "score_states": [], "eval_labels": None}
    monkeypatch.setattr(pilot.bcrse, "require_single_cuda", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(pilot.bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(pilot.bcrse, "runtime_modules", lambda _model: {})
    monkeypatch.setattr(pilot.bcrse, "module_infeatures", lambda _modules: {})
    monkeypatch.setattr(pilot.bcrse, "apply_transport_selection", lambda _modules, transports, **kwargs: ({}, [{"applied": len(transports)}]))
    monkeypatch.setattr(pilot.bcrse, "restore_transport_selection", lambda _modules, _originals: {"verified_equal": True})
    monkeypatch.setattr(pilot.bcrse.torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)

    def synthesize(*args, **kwargs):
        calls["streaming"] += 1
        assert kwargs["global_cap"] == 512
        assert kwargs["per_module_cap"] == 16
        assert kwargs["allowed_suffixes"] == pilot.ALLOWED_MODULE_SUFFIXES
        assert tuple(kwargs["input_ids"].shape) == (2, pilot.preparer.SEQLEN)
        assert len(kwargs["base_candidates"]) == 128
        rows = [candidate_row(f"p{i:03d}", i, proposal_score=-float(i)) for i in range(16)]
        for row in rows:
            row["fold_linear"] = []
            row["fold_lowrank_features"] = []
        return {
            "proposals": rows,
            "proposal_ids": [row["id"] for row in rows],
            "candidate_emitted": 16,
            "eligible_modules": ["m0", "m1"],
            "visited_modules": ["m0", "m1"],
            "candidate_generated": 32,
            "base_coordinate_conflict_rejected": 3,
            "heap_offered": 29,
            "candidate_examined": 29,
            "heap_peak": 16,
            "local_peak": 16,
            "combined_peak": 32,
            "combined_peak_bound": 528,
            "combined_peak_bound_satisfied": True,
            "global_cap": 512,
            "per_module_cap": 16,
        }

    monkeypatch.setattr(pilot, "collect_bounded_reached_proposals", synthesize)

    def collect(state, *, candidates, base_ids=None, **kwargs):
        calls["score_states"].append(state)
        scores = {}
        for candidate in candidates:
            if candidate.id.startswith("p"):
                scores[candidate.id] = (-2.0, -2.0)
            else:
                scores[candidate.id] = (0.0, 0.0)
        return {
            "scores_by_id": scores,
            "nll": [1.0, 1.0],
            "forward_passes": 2,
            "backward_passes": 2,
            "timing_seconds": 0.01,
            "apply_receipts": ([{"base": True}] if state == "base" else []),
            "restore_receipt": {"verified_equal": True},
        }

    monkeypatch.setattr(pilot.bcrse, "collect_signed_scores", collect)
    monkeypatch.setattr(pilot.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"labels": list(kwargs["labels"])}))

    def evaluate(*args, labels, **kwargs):
        calls["eval_labels"] = list(labels)
        return {
            "anchor": {"segment_nll": [1.2, 1.2], "average_nll": 1.2},
            "base_k0": {"segment_nll": [1.1, 1.1], "average_nll": 1.1},
            "dsst_k16": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
            "old_asre_reference": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
        }

    monkeypatch.setattr(pilot.bcrse, "evaluate_named_selections", evaluate)
    return calls


def test_runner_calls_streaming_core_and_writes_pilot_result(tmp_path, monkeypatch):
    fixture = make_patch_fixture(tmp_path)
    calls = patch_runtime(monkeypatch)

    payload = pilot.command_run(args_for(tmp_path, fixture))

    assert calls["streaming"] == 1
    assert calls["score_states"] == ["anchor", "base"]
    assert calls["eval_labels"] == ["anchor", "base_k0", "dsst_k16", "old_asre_reference"]
    assert payload["gate"]["passed"] is True
    assert payload["counts"]["candidate_bank_16k_reads"] == 0
    assert payload["counts"]["checkpoint_exports"] == 0
    assert payload["streaming_synthesis_receipt"]["candidate_examined"] == 29
    assert payload["counts"]["candidate_generated"] == 32
    assert payload["counts"]["base_coordinate_conflict_rejected"] == 3
    assert payload["gate"]["averages"]["ppl"]["dsst_k16"] == pytest.approx(torch.exp(torch.tensor(1.0)).item())
    output = args_for(tmp_path, fixture).output
    assert (output / "dsst_pilot_result.json").is_file()
    assert (output / "result_receipt.json").is_file()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["dsst_pilot_result_sha256"] == pilot.sha256_file(output / "dsst_pilot_result.json")
    assert len(payload["synthesized_proposals"]) == 16
    assert set(payload["base_proposal_score_bank"]) >= {"anchor_scores_by_id", "base_scores_by_id"}
    assert payload["compact_selected_nonbase_ids"]
    assert len(payload["frozen_dsst_transports"]) == 128


def test_runner_rejects_reference_patch_hash_tamper_before_model(tmp_path, monkeypatch):
    fixture = make_patch_fixture(tmp_path)
    patch = fixture[-1]
    payload = json.loads(patch.read_text(encoding="utf-8"))
    payload["base_k0"]["transport_ids"][0] = "bad"
    write_json(patch, payload)
    loaded = {"model": False}
    monkeypatch.setattr(pilot.bcrse, "load_runtime_model", lambda *args, **kwargs: loaded.__setitem__("model", True))

    with pytest.raises(ValueError, match="reference patch receipt hash mismatch"):
        pilot.command_run(args_for(tmp_path, fixture))
    assert loaded["model"] is False


def test_runner_rejects_reference_patch_receipt_tamper_before_model(tmp_path, monkeypatch):
    fixture = make_patch_fixture(tmp_path)
    receipt = fixture[-1].with_name("reference_patch_receipt.json")
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["patch_exporter_source_sha256"] = "0" * 64
    write_json(receipt, payload)
    loaded = {"model": False}
    monkeypatch.setattr(pilot.bcrse, "load_runtime_model", lambda *args, **kwargs: loaded.__setitem__("model", True))

    with pytest.raises(ValueError, match="reference patch receipt patch_exporter_source_sha256 mismatch"):
        pilot.command_run(args_for(tmp_path, fixture))
    assert loaded["model"] is False


def test_streaming_schema_inconsistency_rejected():
    rows = [candidate_row("p000", 0)]
    payload = {
        "proposals": rows,
        "proposal_ids": ["different"],
        "eligible_modules": ["m0"],
        "visited_modules": ["m0"],
        "candidate_generated": 1,
        "base_coordinate_conflict_rejected": 0,
        "heap_offered": 1,
        "candidate_examined": 1,
        "heap_peak": 1,
        "local_peak": 1,
        "combined_peak": 2,
        "combined_peak_bound": 528,
        "combined_peak_bound_satisfied": True,
        "global_cap": 512,
        "per_module_cap": 16,
    }
    with pytest.raises(ValueError, match="proposal_ids"):
        pilot.normalize_streaming_payload(payload)

    payload["proposal_ids"] = ["p000"]
    payload["candidate_generated"] = 2
    with pytest.raises(ValueError, match="candidate_generated"):
        pilot.normalize_streaming_payload(payload)


def test_runner_output_overwrite_rejected(tmp_path, monkeypatch):
    fixture = make_patch_fixture(tmp_path)
    args = args_for(tmp_path, fixture)
    args.output.mkdir()

    with pytest.raises(FileExistsError):
        pilot.command_run(args)


def test_real_streaming_core_is_statically_imported():
    assert pilot.collect_bounded_reached_proposals.__module__ == (
        "research_propagation.streaming_dual_state_transport_synthesis"
    )
    assert pilot.source_hashes()["streaming_core_source_sha256"] != "missing"


def test_pilot_manifest_validation_does_not_open_or_reject_prior_audit(tmp_path):
    fixture = make_patch_fixture(tmp_path)
    _source, manifest, construction, calibration, _patch = fixture
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    sealed = manifest_payload["sealed_audit"]
    for key in ("path", "receipt_path", "audit_result_target"):
        audit_artifact = Path(sealed[key])
        audit_artifact.parent.mkdir(parents=True, exist_ok=True)
        audit_artifact.write_bytes(b"historical audit: deliberately not a safetensors file")

    checked = pilot.validate_pilot_manifest(
        manifest,
        anchor="qwen3_4b_anchor",
        construction_inputs=construction,
        calibration_inputs=calibration,
    )

    assert checked["construction"]["logical_segments"] == [26, 27]
    assert checked["calibration"]["logical_segments"] == [28, 29]


def test_failure_artifact_binds_phase_inputs_and_restore_state(tmp_path):
    fixture = make_patch_fixture(tmp_path)
    args = args_for(tmp_path, fixture)
    args._runtime_state = {
        "phase": "streaming_synthesis",
        "streaming_restore_verified": True,
        "score_restore_verified": None,
    }

    failure_path = pilot.write_failure_artifact(args, RuntimeError("synthetic OOM"))
    failure = json.loads(failure_path.read_text(encoding="utf-8"))

    assert failure["phase"] == "streaming_synthesis"
    assert failure["exception_type"] == "RuntimeError"
    assert failure["runtime_state"]["streaming_restore_verified"] is True
    assert failure["reference_patch_sha256"] == pilot.sha256_file(args.reference_patch)
    assert failure["audit_accessed"] is False


def test_merge_accepts_score_metadata_change_but_rejects_replay_change():
    old = pilot.PackedTransport.from_dict(candidate_row("shared", 7, proposal_score=-1.0))
    new_row = candidate_row("shared", 7, proposal_score=-2.0)
    new_row["fold_linear"] = []
    new_row["fold_lowrank_features"] = []
    new = pilot.PackedTransport.from_dict(new_row)

    assert pilot.merge_transports([old], [new])["shared"] == old

    conflicting_row = dict(new_row)
    conflicting_row["receiver_delta_bf16"] = 0.25
    conflicting = pilot.PackedTransport.from_dict(conflicting_row)
    with pytest.raises(ValueError, match="conflicting replay geometry"):
        pilot.merge_transports([old], [conflicting])
