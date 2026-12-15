import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import research_propagation.select_anchor_safe_reached_confirmation_aqct as sel


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def input_rows(rows: int | None = None) -> torch.Tensor:
    rows = sel.preparer.FREEZE_MIN_ROWS if rows is None else rows
    return torch.arange(rows * sel.preparer.SEQLEN, dtype=torch.long).reshape(
        rows,
        sel.preparer.SEQLEN,
    )


def make_manifest(root: Path):
    manifest = sel.preparer.write_freeze_manifest(input_ids=input_rows(), output=root, anchor="anchor", source="unit")
    return root / "asre_confirmation_manifest.json", Path(manifest["construction"]["path"]), Path(manifest["calibration"]["path"])


def materialize_audit(manifest_path: Path, peer_gate: Path) -> tuple[Path, Path, dict]:
    receipt = sel.preparer.materialize_audit_after_preflight(
        manifest=sel.preparer.validate_freeze_manifest(manifest_path),
        manifest_path=manifest_path,
        peer_gate=peer_gate,
        input_ids=input_rows(sel.preparer.AUDIT_SOURCE_ROWS),
    )
    return Path(receipt["audit_path"]), Path(sel.read_json(manifest_path)["sealed_audit"]["receipt_path"]), receipt


def ids(prefix="t"):
    return [f"{prefix}{i:03d}" for i in range(128)]


def path_payload(method: str):
    prefixes = {}
    base = ids()
    for k in sel.K_GRID:
        current = list(base)
        if k:
            current[0] = f"{method}_in{k}"
        prefixes[str(k)] = {"transport_ids": current, "applied_exchanges": min(k, 1)}
    return {"prefix_selections": prefixes, "exchange_history": [{"step": 0}]}


def rows_for(labels):
    rows = {}
    for label in labels:
        value = 3.4
        if label == "anchor":
            value = 5.0
        elif label == "base_k0":
            value = 4.0
        elif label == "asre_k4":
            value = 3.0
        elif label.startswith("asre_"):
            value = 3.8
        elif label == "fresh_bc_k1":
            value = 3.001
        elif label.startswith("fresh_bc_"):
            value = 3.9
        elif label == "fresh_stale_k1":
            value = 3.5
        elif label.startswith("fresh_stale_"):
            value = 3.9
        elif label == "fresh_shre_k1":
            value = 3.6
        elif label.startswith("fresh_shre_"):
            value = 3.9
        elif label == "legacy_bc_rse_frozen":
            value = 3.2
        elif label == "legacy_rse_frozen":
            value = 3.3
        rows[label] = {"segment_nll": [value, value], "average_nll": value}
    return rows


def patch_freeze_runtime(monkeypatch):
    monkeypatch.setattr(sel.bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(sel.bcrse, "load_runtime_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(sel.bcrse, "load_inherited_base_selection", lambda *args, **kwargs: {"label": "pex_k0", "transport_ids": ids(), "frozen": {"anchor": "anchor"}, "frozen_sha256": "a" * 64, "receipt_sha256": "b" * 64})
    monkeypatch.setattr(sel.bcrse, "validate_base_candidate_binding", lambda *args, **kwargs: None)
    monkeypatch.setattr(sel.bcrse, "parse_aqct_summary_costs", lambda *args, **kwargs: {"total_to_freeze_seconds": 1.0})
    monkeypatch.setattr(sel.bcrse, "parse_pex_summary_costs", lambda *args, **kwargs: {"total_to_freeze_seconds": 2.0})
    monkeypatch.setattr(sel, "load_legacy_bc_selection", lambda path: {"label": "bc", "transport_ids": ids(), "frozen_sha256": "c" * 64, "receipt_sha256": "d" * 64, "path": str(path)})
    monkeypatch.setattr(sel.bcrse, "load_prior_rse_control", lambda path: {"label": "rse_k16", "transport_ids": ids("r"), "frozen_sha256": "e" * 64, "receipt_sha256": "f" * 64})
    monkeypatch.setattr(sel.bcrse, "validate_and_commit_singleton_baseline", lambda **kwargs: {"responses_dir": str(kwargs["responses_dir"]), "selection_dir": str(kwargs["selection_dir"])})
    monkeypatch.setattr(sel.bcrse, "load_committed_singleton_bank", lambda *args, **kwargs: ({}, {"singleton": "ok"}))
    monkeypatch.setattr(sel, "load_v1_candidates", lambda path: [])
    monkeypatch.setattr(sel, "load_replay_candidate_union", lambda candidates, legacy: ({}, {"legacy_rse_candidates": str(legacy / "candidates.json"), "legacy_rse_candidates_sha256": "1" * 64}))
    monkeypatch.setattr(sel.bcrse, "collect_signed_scores", lambda state, **kwargs: {"scores_by_id": {}, "nll": [1.0, 1.0], "forward_passes": 2, "backward_passes": 2, "timing_seconds": 0.1, "apply_receipts": ([{"applied": True}] if state == "base" else []), "restore_receipt": {"verified_equal": True}})
    monkeypatch.setattr(sel, "build_fresh_paths", lambda *args, **kwargs: {method: path_payload(method) for method in sel.FRESH_METHODS})
    monkeypatch.setattr(sel.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"checked": True}))
    monkeypatch.setattr(sel.bcrse, "evaluate_named_selections", lambda *args, labels, **kwargs: rows_for(labels))
    monkeypatch.setattr(sel.bcrse.torch.cuda, "max_memory_allocated", lambda: 0)


def freeze_args(tmp_path: Path):
    manifest, construction, calibration = make_manifest(tmp_path / "inputs")
    source = write_json(tmp_path / "source.json", {"source": True})
    base_candidates = write_json(tmp_path / "candidates.json", {"candidates": []})
    aqct = write_json(tmp_path / "aqct_summary.json", {"protocol": "activation_quotient_code_transport"})
    pex_dir = tmp_path / "pex"
    pex_dir.mkdir()
    pex = write_json(pex_dir / "summary.json", {"protocol": "pareto_certified_exchange_aqct"})
    return type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "source_manifest": source,
            "input_manifest": manifest,
            "construction_inputs": construction,
            "calibration_inputs": calibration,
            "base_candidates": base_candidates,
            "base_selection": tmp_path / "base_selection",
            "base_aqct_summary": aqct,
            "base_pex_summary": pex,
            "legacy_bc_rse_selection": tmp_path / "legacy_bc",
            "legacy_rse_selection": tmp_path / "legacy_rse",
            "singleton_responses": tmp_path / "singleton_responses",
            "singleton_selection": tmp_path / "singleton_selection",
            "output": tmp_path / "freeze",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()


def test_freeze_uses_preparer_manifest_and_writes_audit_accessed_false(tmp_path, monkeypatch):
    patch_freeze_runtime(monkeypatch)
    frozen = sel.command_freeze(freeze_args(tmp_path))

    assert frozen["local_gate"]["passed"] is True
    assert frozen["audit_accessed"] is False
    assert frozen["sealed_audit"]["status"] == "sealed_not_materialized"
    assert frozen["chosen"]["asre"]["label"] == "asre_k4"
    assert frozen["timing_seconds"]["model_load"] >= 0
    assert frozen["timing_seconds"]["anchor_score"] >= 0
    assert frozen["timing_seconds"]["base_score"] >= 0
    assert frozen["costs"]["fresh_shared_score_passes"] == {"forward": 4, "backward": 4}


def test_freeze_rejects_materialized_audit_target(tmp_path):
    manifest, construction, calibration = make_manifest(tmp_path / "inputs")
    sealed = sel.read_json(manifest)["sealed_audit"]
    save_file({"input_ids": torch.zeros((2, sel.preparer.SEQLEN), dtype=torch.long)}, sealed["path"])

    with pytest.raises(ValueError, match="already exists"):
        sel.validate_confirmation_manifest_freeze(manifest, anchor="anchor", construction_inputs=construction, calibration_inputs=calibration)


def minimal_frozen_dir(path: Path, *, manifest: Path, source: Path | None = None, base_candidates: Path | None = None, passed: bool = True):
    score_bank = write_json(path / "score_bank.json", {"scores": True})
    source_hashes = sel.source_hashes()
    calibration = {
        "asre_k4": {"segment_nll": [3.0, 3.0]},
        "fresh_bc_k1": {"segment_nll": [3.001, 3.001]},
        "fresh_stale_k1": {"segment_nll": [3.5, 3.5]},
        "fresh_shre_k1": {"segment_nll": [3.6, 3.6]},
    }
    frozen = {
        "protocol": sel.PROTOCOL,
        "input_manifest": str(manifest),
        "source_manifest": str(source) if source else str(path / "source_manifest.json"),
        "source_manifest_sha256": sel.bcrse.sha256_file(source) if source else "0" * 64,
        "base_candidates": str(base_candidates) if base_candidates else str(path / "base_candidates.json"),
        "input_manifest_sha256": sel.bcrse.sha256_file(manifest),
        "base_candidates_sha256": sel.bcrse.sha256_file(base_candidates) if base_candidates else "1" * 64,
        "legacy_rse_selection": str(path / "legacy_rse"),
        "audit_accessed": False,
        "local_gate": {"passed": passed},
        "calibration": calibration,
        "selections": {
            "base_k0": {"transport_ids": ids()},
            "asre_k4": {"transport_ids": ["asre_in", *ids()[1:]]},
            "fresh_bc_k1": {"transport_ids": ["bc_in", *ids()[1:]]},
            "fresh_stale_k1": {"transport_ids": ["stale_in", *ids()[1:]]},
            "fresh_shre_k1": {"transport_ids": ["shre_in", *ids()[1:]]},
            "legacy_bc_rse_frozen": {"transport_ids": ids()},
            "legacy_rse_frozen": {"transport_ids": ids("r")},
        },
        "chosen": {
            "asre": {"label": "asre_k4", "k": 4},
            "fresh_bc": {"label": "fresh_bc_k1", "k": 1},
            "fresh_stale": {"label": "fresh_stale_k1", "k": 1},
            "fresh_shre": {"label": "fresh_shre_k1", "k": 1},
        },
        "singleton_baseline_commitment": {"ok": True},
        "score_bank_sha256": sel.bcrse.sha256_file(score_bank),
        **source_hashes,
    }
    frozen_path = write_json(path / "frozen_selection.json", frozen)
    write_json(
        path / "freeze_receipt.json",
        {
            "protocol": sel.PROTOCOL,
            "frozen_selection_sha256": sel.bcrse.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": passed,
            "audit_accessed": False,
            **source_hashes,
        },
    )
    return path


def pair_args(tmp_path: Path, manifest_a: Path, manifest_b: Path, a: Path, b: Path):
    sealed_a = sel.read_json(manifest_a)["sealed_audit"]
    sealed_b = sel.read_json(manifest_b)["sealed_audit"]
    return type(
        "Args",
        (),
        {
            "qwen3_4b_selection": a,
            "qwen3_4b_input_manifest": manifest_a,
            "qwen3_4b_audit_tensor_target": Path(sealed_a["path"]),
            "qwen3_4b_audit_receipt_target": Path(sealed_a["receipt_path"]),
            "qwen3_4b_audit_result_target": Path(sealed_a["audit_result_target"]),
            "qwen3_8b_selection": b,
            "qwen3_8b_input_manifest": manifest_b,
            "qwen3_8b_audit_tensor_target": Path(sealed_b["path"]),
            "qwen3_8b_audit_receipt_target": Path(sealed_b["receipt_path"]),
            "qwen3_8b_audit_result_target": Path(sealed_b["audit_result_target"]),
            "output": tmp_path / "crossmodel_peer_gate.json",
        },
    )()


def test_pair_gate_schema_and_preparer_preflight(tmp_path):
    manifest_a, _c, _cal = make_manifest(tmp_path / "a")
    manifest_b, _c2, _cal2 = make_manifest(tmp_path / "b")
    a = minimal_frozen_dir(tmp_path / "a_freeze", manifest=manifest_a)
    b = minimal_frozen_dir(tmp_path / "b_freeze", manifest=manifest_b)

    payload = sel.command_pair_gate(pair_args(tmp_path, manifest_a, manifest_b, a, b))

    assert payload["protocol"] == sel.preparer.PEER_GATE_PROTOCOL
    assert payload["passed"] is True
    assert set(payload["models"]) == {"qwen3_4b", "qwen3_8b"}
    assert payload["checks"]["splits_match_preparer"] is True
    assert payload["control_oracle_labels"] == list(sel.CONTROL_ORACLE_LABELS)
    sel.preparer.preflight_materialize_audit(manifest_path=manifest_a, peer_gate=tmp_path / "crossmodel_peer_gate.json")


def test_load_confirmation_frozen_rejects_source_hash_tamper(tmp_path):
    manifest, _c, _cal = make_manifest(tmp_path / "inputs")
    directory = minimal_frozen_dir(tmp_path / "freeze", manifest=manifest)
    frozen_path = directory / "frozen_selection.json"
    frozen = sel.read_json(frozen_path)
    frozen["selector_source_hash"] = "0" * 64
    write_json(frozen_path, frozen)
    receipt_path = directory / "freeze_receipt.json"
    receipt = sel.read_json(receipt_path)
    receipt["frozen_selection_sha256"] = sel.bcrse.sha256_file(frozen_path)
    write_json(receipt_path, receipt)

    with pytest.raises(ValueError, match="selector_source_hash mismatch"):
        sel.load_confirmation_frozen(directory)


def test_pair_gate_rejects_frozen_manifest_path_mismatch(tmp_path):
    manifest_a, _c, _cal = make_manifest(tmp_path / "a")
    manifest_b, _c2, _cal2 = make_manifest(tmp_path / "b")
    manifest_wrong, _cw, _calw = make_manifest(tmp_path / "wrong")
    a = minimal_frozen_dir(tmp_path / "a_freeze", manifest=manifest_wrong)
    b = minimal_frozen_dir(tmp_path / "b_freeze", manifest=manifest_b)

    with pytest.raises(ValueError, match="input manifest hash mismatch|input manifest path mismatch"):
        sel.command_pair_gate(pair_args(tmp_path, manifest_a, manifest_b, a, b))


def test_pair_gate_failure_writes_failure_artifact(tmp_path):
    manifest_a, _c, _cal = make_manifest(tmp_path / "a")
    manifest_b, _c2, _cal2 = make_manifest(tmp_path / "b")
    a = minimal_frozen_dir(tmp_path / "a_freeze", manifest=manifest_a)
    b = minimal_frozen_dir(tmp_path / "b_freeze", manifest=manifest_b)
    args = pair_args(tmp_path, manifest_a, manifest_b, a, b)
    Path(sel.read_json(manifest_a)["sealed_audit"]["path"]).write_text("materialized", encoding="utf-8")

    with pytest.raises(ValueError, match="already exists"):
        sel.command_pair_gate(args)
    assert (tmp_path / "crossmodel_peer_gate.failure.json").is_file()


def test_audit_receipt_rejects_source_and_sealed_spec_tamper(tmp_path):
    manifest_a, _c, _cal = make_manifest(tmp_path / "a")
    manifest_b, _c2, _cal2 = make_manifest(tmp_path / "b")
    a = minimal_frozen_dir(tmp_path / "a_freeze", manifest=manifest_a)
    b = minimal_frozen_dir(tmp_path / "b_freeze", manifest=manifest_b)
    gate = tmp_path / "crossmodel_peer_gate.json"
    sel.command_pair_gate(pair_args(tmp_path, manifest_a, manifest_b, a, b))
    audit, receipt_path, receipt = materialize_audit(manifest_a, gate)
    receipt["selector_source_sha256"] = "0" * 64
    write_json(receipt_path, receipt)

    with pytest.raises(ValueError, match="selector_source_sha256 mismatch"):
        sel.validate_audit_manifest_and_receipt(
            manifest_a,
            anchor="anchor",
            audit_inputs=audit,
            audit_receipt=receipt_path,
            peer_gate=gate,
        )

    receipt["selector_source_sha256"] = sel.preparer.source_hashes()["selector_source_sha256"]
    receipt["sealed_audit_spec_sha256"] = "0" * 64
    write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match="sealed_audit_spec_sha256 mismatch"):
        sel.validate_audit_manifest_and_receipt(
            manifest_a,
            anchor="anchor",
            audit_inputs=audit,
            audit_receipt=receipt_path,
            peer_gate=gate,
        )


def test_static_imports_no_importlib():
    source = Path(sel.__file__).read_text(encoding="utf-8")
    assert "importlib" not in source
    assert sel.anchor_safe_reached_exchange_path.__module__ == "research_propagation.anchor_safe_reached_exchange"
    assert sel.state_hull_exchange_path.__module__ == "research_propagation.state_hull_exchange"
    assert sel.reached_state_exchange_path.__module__ == "research_propagation.reached_state_exchange"


def test_audit_validates_preparer_receipt_and_replays_frozen_labels(tmp_path, monkeypatch):
    manifest, _construction, _calibration = make_manifest(tmp_path / "m")
    peer_manifest, _peer_construction, _peer_calibration = make_manifest(tmp_path / "peer_m")
    source = write_json(tmp_path / "source.json", {"source": True})
    base_candidates = write_json(tmp_path / "candidates.json", {"candidates": []})
    current = minimal_frozen_dir(tmp_path / "current", manifest=manifest, source=source, base_candidates=base_candidates)
    peer = minimal_frozen_dir(tmp_path / "peer", manifest=peer_manifest, source=source, base_candidates=base_candidates)
    gate_payload = {
        "protocol": sel.preparer.PEER_GATE_PROTOCOL,
        "passed": True,
        "protocol_report_sha256": sel.bcrse.sha256_file(Path(sel.PROTOCOL_REPORT)),
        "selector_source_sha256": sel.bcrse.sha256_file(Path(sel.__file__)),
        "preparer_source_sha256": sel.bcrse.sha256_file(Path(sel.preparer.__file__)),
        "k_grid": list(sel.K_GRID),
        "splits": {"construction": [26, 27], "calibration": [28, 29], "audit": [30, 31]},
        "control_oracle_labels": list(sel.CONTROL_ORACLE_LABELS),
        "models": {},
    }
    sealed = sel.read_json(manifest)["sealed_audit"]
    peer_sealed = sel.read_json(peer_manifest)["sealed_audit"]
    for name, directory, entry_manifest, entry_sealed in (
        ("qwen3_4b", current, manifest, sealed),
        ("qwen3_8b", peer, peer_manifest, peer_sealed),
    ):
        gate_payload["models"][name] = {
            "frozen_selection": str(directory / "frozen_selection.json"),
            "frozen_selection_sha256": sel.bcrse.sha256_file(directory / "frozen_selection.json"),
            "input_manifest": str(entry_manifest),
            "input_manifest_sha256": sel.bcrse.sha256_file(entry_manifest),
            "audit_tensor_target": str(entry_sealed["path"]),
            "audit_receipt_target": str(entry_sealed["receipt_path"]),
            "audit_result_target": str(entry_sealed["audit_result_target"]),
            "local_gate_passed": True,
        }
    gate = write_json(tmp_path / "crossmodel_peer_gate.json", gate_payload)
    audit, receipt, _receipt_payload = materialize_audit(manifest, gate)
    seen = {}
    monkeypatch.setattr(sel.bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(sel.bcrse, "load_runtime_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(sel, "load_v1_candidates", lambda path: [])
    monkeypatch.setattr(sel, "load_replay_candidate_union", lambda candidates, legacy: ({}, {}))
    monkeypatch.setattr(sel.bcrse, "load_committed_singleton_bank", lambda *args, **kwargs: ({}, {"singleton": "ok"}))
    monkeypatch.setattr(sel.bcrse, "validate_replay_structure", lambda **kwargs: (True, {"checked": True}))

    def evaluate(*args, labels, **kwargs):
        seen["labels"] = list(labels)
        return rows_for(labels)

    monkeypatch.setattr(sel.bcrse, "evaluate_named_selections", evaluate)
    monkeypatch.setattr(sel.bcrse.torch.cuda, "max_memory_allocated", lambda: 0)
    args = type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "selection_dir": current,
            "peer_selection_dir": peer,
            "pair_gate": gate,
            "source_manifest": source,
            "input_manifest": manifest,
            "audit_inputs": audit,
            "audit_receipt": receipt,
            "base_candidates": base_candidates,
            "output": Path(sealed["audit_result_target"]),
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()
    payload = sel.command_audit(args)

    assert payload["audit_reselection_performed"] is False
    assert "asre_k4" in seen["labels"]
    assert all(not label.startswith("asre_k") or label == "asre_k4" for label in seen["labels"])


def test_audit_cpu_preflight_hashes_before_cuda_gate(tmp_path, monkeypatch):
    manifest, _construction, _calibration = make_manifest(tmp_path / "m")
    peer_manifest, _peer_construction, _peer_calibration = make_manifest(tmp_path / "peer_m")
    source = write_json(tmp_path / "source.json", {"source": True})
    base_candidates = write_json(tmp_path / "candidates.json", {"candidates": []})
    current = minimal_frozen_dir(tmp_path / "current", manifest=manifest, source=source, base_candidates=base_candidates)
    peer = minimal_frozen_dir(tmp_path / "peer", manifest=peer_manifest, source=source, base_candidates=base_candidates)
    gate = tmp_path / "crossmodel_peer_gate.json"
    sel.command_pair_gate(pair_args(tmp_path, manifest, peer_manifest, current, peer))
    source.write_text(json.dumps({"source": "tampered"}), encoding="utf-8")

    def fail_cuda(_cap):
        raise AssertionError("CUDA gate should not run before CPU hash preflight")

    monkeypatch.setattr(sel.bcrse, "require_single_cuda", fail_cuda)
    sealed = sel.read_json(manifest)["sealed_audit"]
    args = type(
        "Args",
        (),
        {
            "anchor": "anchor",
            "selection_dir": current,
            "peer_selection_dir": peer,
            "pair_gate": gate,
            "source_manifest": source,
            "input_manifest": manifest,
            "audit_inputs": Path(sealed["path"]),
            "audit_receipt": Path(sealed["receipt_path"]),
            "base_candidates": base_candidates,
            "output": Path(sealed["audit_result_target"]),
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()

    with pytest.raises(ValueError, match="source manifest hash mismatch"):
        sel.command_audit(args)
