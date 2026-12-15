import json
from pathlib import Path

import pytest
import torch

import research_propagation.prepare_dsst_clean_confirmation_segments as prep
import research_propagation.select_dsst_clean_confirmation as sel


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def source_rows(n: int) -> torch.Tensor:
    return torch.arange(n * prep.SEQLEN, dtype=torch.long).reshape(n, prep.SEQLEN)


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


def make_reference_patch(tmp_path: Path, source: Path) -> Path:
    old_manifest = write_json(tmp_path / "old_manifest.json", {"old": True})
    base = [candidate_row(f"b{i:03d}", i) for i in range(128)]
    old = [candidate_row(f"o{i:03d}", 300 + i) for i in range(128)]
    patch = {
        "protocol": sel.pilot.PATCH_PROTOCOL,
        "anchor": "qwen3_4b_anchor",
        "frozen_selection_sha256": "f" * 64,
        "base_candidates_sha256": "b" * 64,
        "source_manifest": str(source),
        "source_manifest_sha256": sel.sha256_file(source),
        "input_manifest": str(old_manifest),
        "input_manifest_sha256": sel.sha256_file(old_manifest),
        "base_k0": {"transport_ids": [r["id"] for r in base], "transports": base},
        "old_asre_k16": {"transport_ids": [r["id"] for r in old], "transports": old},
    }
    patch_path = write_json(tmp_path / "reference_patch.json", patch)
    write_json(
        tmp_path / "reference_patch_receipt.json",
        {
            "protocol": sel.pilot.PATCH_PROTOCOL,
            "reference_patch_sha256": sel.sha256_file(patch_path),
            "frozen_selection_sha256": patch["frozen_selection_sha256"],
            "base_candidates_sha256": patch["base_candidates_sha256"],
            "source_manifest_sha256": patch["source_manifest_sha256"],
            "input_manifest_sha256": patch["input_manifest_sha256"],
            **sel.pilot.patch_source_hashes(),
        },
    )
    return patch_path


def make_fixture(tmp_path: Path):
    source = write_json(tmp_path / "source.json", {"source": True})
    prep.write_freeze_manifest(input_ids=source_rows(36), output=tmp_path / "inputs", anchor="qwen3_4b_anchor", source="unit")
    manifest = tmp_path / "inputs" / "dsst_clean_manifest.json"
    m = prep.read_json(manifest)
    patch = make_reference_patch(tmp_path, source)
    return source, manifest, Path(m["construction"]["path"]), Path(m["calibration"]["path"]), patch


def args_for_freeze(tmp_path: Path, fixture, output: Path):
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
            "output": output,
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()


def patch_freeze_runtime(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(sel.bcrse, "require_single_cuda", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(sel.bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Module())

    def streaming(**kwargs):
        proposals = [sel.PackedTransport.from_dict(candidate_row(f"p{i:03d}", i, proposal_score=-float(i))) for i in range(16)]
        receipt = {
            "candidate_generated": 32,
            "base_coordinate_conflict_rejected": 3,
            "heap_offered": 29,
            "candidate_examined": 29,
            "candidate_emitted": 16,
            "heap_peak": 16,
            "local_peak": 16,
            "combined_peak": 32,
            "combined_peak_bound": 528,
            "combined_peak_bound_satisfied": True,
            "eligible_modules": ["m0"],
            "visited_modules": ["m0"],
        }
        return proposals, receipt, [{"applied": True}], {"verified_equal": True}, 0.01

    monkeypatch.setattr(sel.pilot, "run_streaming_synthesis", streaming)

    def collect(state, *, candidates, **kwargs):
        return {
            "scores_by_id": {c.id: ((-2.0, -2.0) if c.id.startswith("p") else (0.0, 0.0)) for c in candidates},
            "nll": [1.0, 1.0],
            "forward_passes": 2,
            "backward_passes": 2,
            "timing_seconds": 0.01,
            "apply_receipts": ([{"base": True}] if state == "base" else []),
            "restore_receipt": {"verified_equal": True},
        }

    monkeypatch.setattr(sel.bcrse, "collect_signed_scores", collect)
    monkeypatch.setattr(sel.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"labels": list(kwargs["labels"])}))
    def eval_with_restore(*, labels, **kwargs):
        return {
            "anchor": {"segment_nll": [1.2, 1.2], "average_nll": 1.2},
            "base_k0": {"segment_nll": [1.1, 1.1], "average_nll": 1.1},
            "dsst_k16": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
            "old_asre_reference": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
        }, {"physical_forwards": 8, "all_restore_verified": True, "labels": {label: {"restore_verified": True} for label in labels}}

    monkeypatch.setattr(sel, "evaluate_named_selections_with_restore", eval_with_restore)


def make_peer_gate(tmp_path: Path, selection_dir: Path, manifest: Path) -> Path:
    result = sel.read_json(selection_dir / "dsst_clean_result.json")
    sealed = prep.read_json(manifest)["sealed_audit"]
    peer = tmp_path / "peer_selection"
    peer.mkdir()
    peer_manifest = tmp_path / "peer_manifest.json"
    peer_manifest_payload = {**prep.read_json(manifest), "anchor_tokenizer": "qwen3_8b_anchor"}
    peer_manifest_payload["freeze_tokenization"] = prep.tokenization_spec("qwen3_8b_anchor", source_rows=prep.FREEZE_MIN_ROWS)
    peer_manifest_payload["audit_tokenization"] = prep.tokenization_spec("qwen3_8b_anchor", source_rows=prep.AUDIT_SOURCE_ROWS)
    peer_manifest_payload["sealed_audit"] = {
        **peer_manifest_payload["sealed_audit"],
        "path": str(tmp_path / "peer_audit.safetensors"),
        "receipt_path": str(tmp_path / "peer_audit_receipt.json"),
        "audit_result_target": str(tmp_path / "peer_audit.json"),
        "tokenization": prep.tokenization_spec("qwen3_8b_anchor", source_rows=prep.AUDIT_SOURCE_ROWS),
    }
    write_json(peer_manifest, peer_manifest_payload)
    peer_result_payload = {
        **result,
        "anchor": "qwen3_8b_anchor",
        "input_manifest": str(peer_manifest),
        "input_manifest_sha256": sel.sha256_file(peer_manifest),
    }
    peer_result = write_json(peer / "dsst_clean_result.json", peer_result_payload)
    write_json(peer / "freeze_receipt.json", {**sel.read_json(selection_dir / "freeze_receipt.json"), "dsst_clean_result_sha256": sel.sha256_file(peer_result)})
    out = tmp_path / "peer_gate.json"
    sel.command_peer_gate(
        type(
            "Args",
            (),
            {
                "qwen3_4b_selection": selection_dir,
                "qwen3_4b_manifest": manifest,
                "qwen3_8b_selection": peer,
                "qwen3_8b_manifest": peer_manifest,
                "output": out,
            },
        )()
    )
    assert not Path(sealed["path"]).exists()
    return out


def test_freeze_peer_gate_and_audit_replay_without_reselection(tmp_path, monkeypatch):
    fixture = make_fixture(tmp_path)
    monkeypatch.setitem(
        sel.REFERENCE_PATCHES,
        "4b",
        {
            "path": str(fixture[4]),
            "patch_sha256": sel.sha256_file(fixture[4]),
            "receipt_sha256": sel.sha256_file(fixture[4].with_name("reference_patch_receipt.json")),
            "origin_frozen_selection_sha256": "f" * 64,
        },
    )
    monkeypatch.setitem(
        sel.REFERENCE_PATCHES,
        "8b",
        {
            "path": str(fixture[4]),
            "patch_sha256": sel.sha256_file(fixture[4]),
            "receipt_sha256": sel.sha256_file(fixture[4].with_name("reference_patch_receipt.json")),
            "origin_frozen_selection_sha256": "f" * 64,
        },
    )
    patch_freeze_runtime(monkeypatch)
    selection = tmp_path / "selection"
    result = sel.command_freeze(args_for_freeze(tmp_path, fixture, selection))
    assert result["local_gate"]["passed"] is True
    assert result["audit_accessed"] is False

    peer_gate = make_peer_gate(tmp_path, selection, fixture[1])
    receipt = prep.materialize_audit(manifest_path=fixture[1], peer_gate=peer_gate, input_ids=source_rows(38))
    monkeypatch.setattr(sel.bcrse, "require_single_cuda", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(sel.bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(sel.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"labels": list(kwargs["labels"])}))
    audit = sel.command_audit(
        type(
            "Args",
            (),
            {
                "selection_dir": selection,
                "peer_gate": peer_gate,
                "input_manifest": fixture[1],
                "audit_inputs": Path(receipt["audit_path"]),
                "audit_receipt": Path(prep.read_json(fixture[1])["sealed_audit"]["receipt_path"]),
                "source_manifest": fixture[0],
                "reference_patch": fixture[4],
                "output": Path(prep.read_json(fixture[1])["sealed_audit"]["audit_result_target"]),
                "loader": "transformers",
                "gptq_backend": "torch",
                "max_cuda_memory_gib": 70.0,
            },
        )()
    )
    assert audit["audit_reselection_performed"] is False
    assert audit["audit_gate"]["primary_passed"] is True
    assert sel.audit_gate(audit["audit_rows"], reselection_performed=True, all_restore_verified=True)["primary_passed"] is False
    assert sel.audit_gate(audit["audit_rows"], reselection_performed=False, all_restore_verified=False)["primary_passed"] is False


def test_audit_tamper_writes_failure(tmp_path, monkeypatch):
    fixture = make_fixture(tmp_path)
    monkeypatch.setitem(
        sel.REFERENCE_PATCHES,
        "4b",
        {
            "path": str(fixture[4]),
            "patch_sha256": sel.sha256_file(fixture[4]),
            "receipt_sha256": sel.sha256_file(fixture[4].with_name("reference_patch_receipt.json")),
            "origin_frozen_selection_sha256": "f" * 64,
        },
    )
    monkeypatch.setitem(
        sel.REFERENCE_PATCHES,
        "8b",
        {
            "path": str(fixture[4]),
            "patch_sha256": sel.sha256_file(fixture[4]),
            "receipt_sha256": sel.sha256_file(fixture[4].with_name("reference_patch_receipt.json")),
            "origin_frozen_selection_sha256": "f" * 64,
        },
    )
    patch_freeze_runtime(monkeypatch)
    selection = tmp_path / "selection"
    sel.command_freeze(args_for_freeze(tmp_path, fixture, selection))
    peer_gate = make_peer_gate(tmp_path, selection, fixture[1])
    receipt = prep.materialize_audit(manifest_path=fixture[1], peer_gate=peer_gate, input_ids=source_rows(38))
    bad_receipt = Path(prep.read_json(fixture[1])["sealed_audit"]["receipt_path"])
    data = prep.read_json(bad_receipt)
    data["file_sha256"] = "0" * 64
    write_json(bad_receipt, data)
    out = Path(prep.read_json(fixture[1])["sealed_audit"]["audit_result_target"])
    with pytest.raises(ValueError, match="audit tensor file hash mismatch"):
        sel.command_audit(
            type(
                "Args",
                (),
                {
                    "selection_dir": selection,
                    "peer_gate": peer_gate,
                    "input_manifest": fixture[1],
                    "audit_inputs": Path(receipt["audit_path"]),
                    "audit_receipt": bad_receipt,
                    "source_manifest": fixture[0],
                    "reference_patch": fixture[4],
                    "output": out,
                    "loader": "transformers",
                    "gptq_backend": "torch",
                    "max_cuda_memory_gib": 70.0,
                },
            )()
        )
    assert list(out.parent.glob("audit.audit.failure.*.json"))


def test_freeze_output_exists_writes_timestamped_sibling_failure(tmp_path, monkeypatch):
    fixture = make_fixture(tmp_path)
    patch_freeze_runtime(monkeypatch)
    output = tmp_path / "selection"
    output.mkdir()

    with pytest.raises(FileExistsError):
        sel.command_freeze(args_for_freeze(tmp_path, fixture, output))

    failures = list(tmp_path.glob("selection.freeze.failure.*.json"))
    assert failures
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["wall_time_seconds"] is not None
    assert payload["audit_accessed"] is False


def bind_test_reference_patch(monkeypatch, patch: Path) -> None:
    for key in ("4b", "8b"):
        monkeypatch.setitem(
            sel.REFERENCE_PATCHES,
            key,
            {
                "path": str(patch),
                "patch_sha256": sel.sha256_file(patch),
                "receipt_sha256": sel.sha256_file(patch.with_name("reference_patch_receipt.json")),
                "origin_frozen_selection_sha256": "f" * 64,
            },
        )


def make_audit_args(selection: Path, peer_gate: Path, fixture, receipt: dict, output: Path):
    return type(
        "Args",
        (),
        {
            "selection_dir": selection,
            "peer_gate": peer_gate,
            "input_manifest": fixture[1],
            "audit_inputs": Path(receipt["audit_path"]),
            "audit_receipt": Path(prep.read_json(fixture[1])["sealed_audit"]["receipt_path"]),
            "source_manifest": fixture[0],
            "reference_patch": fixture[4],
            "output": output,
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()


def prepared_audit_fixture(tmp_path, monkeypatch):
    fixture = make_fixture(tmp_path)
    bind_test_reference_patch(monkeypatch, fixture[4])
    patch_freeze_runtime(monkeypatch)
    selection = tmp_path / "selection"
    sel.command_freeze(args_for_freeze(tmp_path, fixture, selection))
    peer_gate = make_peer_gate(tmp_path, selection, fixture[1])
    receipt = prep.materialize_audit(manifest_path=fixture[1], peer_gate=peer_gate, input_ids=source_rows(38))
    monkeypatch.setattr(sel.bcrse, "require_single_cuda", lambda _cap: torch.device("cpu"))
    monkeypatch.setattr(sel.bcrse, "load_runtime_model", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(sel.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"labels": list(kwargs["labels"])}))
    return fixture, selection, peer_gate, receipt


def test_audit_restore_false_cannot_primary_pass(tmp_path, monkeypatch):
    fixture, selection, peer_gate, receipt = prepared_audit_fixture(tmp_path, monkeypatch)

    def eval_restore_false(*, labels, **kwargs):
        return {
            "anchor": {"segment_nll": [1.2, 1.2], "average_nll": 1.2},
            "base_k0": {"segment_nll": [1.1, 1.1], "average_nll": 1.1},
            "dsst_k16": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
            "old_asre_reference": {"segment_nll": [1.0, 1.0], "average_nll": 1.0},
        }, {"physical_forwards": 8, "all_restore_verified": False, "labels": {label: {"restore_verified": False} for label in labels}}

    monkeypatch.setattr(sel, "evaluate_named_selections_with_restore", eval_restore_false)
    out = Path(prep.read_json(fixture[1])["sealed_audit"]["audit_result_target"])
    audit = sel.command_audit(make_audit_args(selection, peer_gate, fixture, receipt, out))
    assert audit["audit_gate"]["checks"]["all_restore_verified"] is False
    assert audit["audit_gate"]["primary_passed"] is False
    assert sel.read_json(out.with_suffix(out.suffix + ".receipt.json"))["primary_passed"] is False


def test_audit_receipt_output_exists_fails_before_result_write(tmp_path, monkeypatch):
    fixture, selection, peer_gate, receipt = prepared_audit_fixture(tmp_path, monkeypatch)
    out = Path(prep.read_json(fixture[1])["sealed_audit"]["audit_result_target"])
    receipt_out = out.with_suffix(out.suffix + ".receipt.json")
    receipt_out.write_text("preexisting", encoding="utf-8")

    with pytest.raises(FileExistsError):
        sel.command_audit(make_audit_args(selection, peer_gate, fixture, receipt, out))

    assert not out.exists()
    failures = list(out.parent.glob("audit.audit.failure.*.json"))
    assert failures
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["audit_accessed"] is False
