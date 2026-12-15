import json
from pathlib import Path

import pytest

import research_propagation.freeze_dsst_reference_patch as patcher


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def candidate_row(id_: str, row: int) -> dict:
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
        "proposal_score": 0.0,
        "response_energy": 0.0,
        "fold_linear": [0.0, 0.0],
        "fold_lowrank_features": [[0.0], [0.0]],
    }


def make_confirmation_fixture(tmp_path: Path) -> tuple[Path, Path]:
    selection_dir = tmp_path / "selection"
    rows = [candidate_row(f"t{i:03d}", i) for i in range(144)]
    base_candidates = write_json(tmp_path / "base_candidates.json", {"candidates": rows})
    source = write_json(tmp_path / "source.json", {"source": True})
    manifest = write_json(tmp_path / "manifest.json", {"manifest": True})
    base_ids = [f"t{i:03d}" for i in range(128)]
    asre_ids = [f"t{i:03d}" for i in range(16, 144)]
    score_bank = write_json(selection_dir / "score_bank.json", {"scores": True})
    frozen = {
        "protocol": patcher.confirmation.PROTOCOL,
        "anchor": "anchor",
        "source_manifest": str(source),
        "source_manifest_sha256": patcher.sha256_file(source),
        "input_manifest": str(manifest),
        "input_manifest_sha256": patcher.sha256_file(manifest),
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": patcher.sha256_file(base_candidates),
        "audit_accessed": False,
        "local_gate": {"passed": True},
        "chosen": {"asre": {"label": "asre_k16", "k": 16}},
        "selections": {
            "base_k0": {"transport_ids": base_ids},
            "asre_k16": {"transport_ids": asre_ids},
        },
        "score_bank_sha256": patcher.sha256_file(score_bank),
        **patcher.confirmation.source_hashes(),
    }
    frozen_path = write_json(selection_dir / "frozen_selection.json", frozen)
    write_json(
        selection_dir / "freeze_receipt.json",
        {
            "protocol": patcher.confirmation.PROTOCOL,
            "frozen_selection_sha256": patcher.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": True,
            "audit_accessed": False,
            **patcher.confirmation.source_hashes(),
        },
    )
    return selection_dir, base_candidates


def test_exports_reference_patch_and_receipt(tmp_path):
    selection_dir, base_candidates = make_confirmation_fixture(tmp_path)
    output = tmp_path / "patch"

    payload = patcher.command_export(
        type("Args", (), {"selection_dir": selection_dir, "base_candidates": base_candidates, "output": output})()
    )

    patch_path = output / "reference_patch.json"
    receipt_path = output / "reference_patch_receipt.json"
    assert patch_path.is_file()
    assert receipt_path.is_file()
    assert payload["protocol"] == patcher.PROTOCOL
    assert len(payload["base_k0"]["transports"]) == 128
    assert len(payload["old_asre_k16"]["transports"]) == 128
    assert payload["counts"]["source_bank_records_read"] == 144
    assert payload["counts"]["source_bank_records_materialized"] == 144
    assert payload["counts"]["patch_transport_records_written"] == 256
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["reference_patch_sha256"] == patcher.sha256_file(patch_path)


def test_base_candidate_hash_tamper_rejected(tmp_path):
    selection_dir, base_candidates = make_confirmation_fixture(tmp_path)
    data = json.loads(base_candidates.read_text(encoding="utf-8"))
    data["candidates"][0]["row"] = 99
    write_json(base_candidates, data)

    with pytest.raises(ValueError, match="base candidates hash mismatch"):
        patcher.extract_patch(selection_dir, base_candidates)


def test_output_overwrite_rejected(tmp_path):
    selection_dir, base_candidates = make_confirmation_fixture(tmp_path)
    output = tmp_path / "patch"
    output.mkdir()

    with pytest.raises(FileExistsError):
        patcher.command_export(
            type("Args", (), {"selection_dir": selection_dir, "base_candidates": base_candidates, "output": output})()
        )
