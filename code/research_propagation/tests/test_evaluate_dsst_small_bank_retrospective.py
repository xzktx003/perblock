import json
from pathlib import Path

import pytest

import research_propagation.evaluate_dsst_small_bank_retrospective as dsst


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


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


def base_id(index: int) -> str:
    return f"t{index:03d}"


def add_id(index: int) -> str:
    return f"a{index:03d}"


def make_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    selection_dir = tmp_path / "selection"
    base_rows = [candidate_row(base_id(i), i) for i in range(128)]
    # These 16 are exactly recoverable by ASRE: each shares only its matching
    # base row and has strictly lower anchor/base scores on both folds.
    additions = [candidate_row(add_id(i), i, proposal_score=float(i)) for i in range(16)]
    distractors = [candidate_row(f"d{i:03d}", 200 + i, proposal_score=-1000.0 + i) for i in range(140)]
    base_candidates = write_json(tmp_path / "base_candidates.json", {"candidates": [*base_rows, *additions, *distractors]})
    legacy_candidates = write_json(
        tmp_path / "legacy_candidates.json",
        {
            "fresh_candidates": [
                *base_rows,
                candidate_row("legacy_extra", 999, proposal_score=-200.0),
            ]
        },
    )
    anchor_scores = {}
    base_scores = {}
    for row in [*base_rows, *additions, *distractors, candidate_row("legacy_extra", 999)]:
        anchor_scores[row["id"]] = [0.0, 0.0]
        base_scores[row["id"]] = [0.0, 0.0]
    for i in range(16):
        # reached-first ranks a000..a015 ahead of all distractors; proposal
        # ranks distractors first, exercising the matched-control path.
        anchor_scores[add_id(i)] = [-1.0 - i * 0.001, -1.0 - i * 0.001]
        base_scores[add_id(i)] = [-2.0 - i * 0.001, -2.0 - i * 0.001]
    for i in range(140):
        anchor_scores[f"d{i:03d}"] = [-0.1, -0.1]
        base_scores[f"d{i:03d}"] = [-0.1, -0.1]
    anchor_scores["legacy_extra"] = [-0.2, -0.2]
    base_scores["legacy_extra"] = [-0.2, -0.2]
    score_bank = write_json(
        selection_dir / "score_bank.json",
        {
            "protocol": "unit",
            "anchor_scores_by_id": anchor_scores,
            "base_scores_by_id": base_scores,
        },
    )
    source = write_json(tmp_path / "source.json", {"source": True})
    manifest = write_json(tmp_path / "manifest.json", {"manifest": True})
    frozen = {
        "protocol": dsst.confirmation.PROTOCOL,
        "anchor": "anchor",
        "source_manifest": str(source),
        "source_manifest_sha256": dsst.sha256_file(source),
        "input_manifest": str(manifest),
        "input_manifest_sha256": dsst.sha256_file(manifest),
        "base_candidates": str(base_candidates),
        "base_candidates_sha256": dsst.sha256_file(base_candidates),
        "legacy_rse_candidates": str(legacy_candidates),
        "legacy_rse_candidates_sha256": dsst.sha256_file(legacy_candidates),
        "audit_accessed": False,
        "local_gate": {"passed": True},
        "chosen": {"asre": {"label": "asre_k16", "k": 16}},
        "selections": {
            "base_k0": {"transport_ids": [base_id(i) for i in range(128)]},
            "asre_k16": {"transport_ids": [add_id(i) for i in range(16)] + [base_id(i) for i in range(16, 128)]},
        },
        "score_bank_sha256": dsst.sha256_file(score_bank),
        **dsst.confirmation.source_hashes(),
    }
    frozen_path = write_json(selection_dir / "frozen_selection.json", frozen)
    write_json(
        selection_dir / "freeze_receipt.json",
        {
            "protocol": dsst.confirmation.PROTOCOL,
            "frozen_selection_sha256": dsst.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": True,
            "audit_accessed": False,
            **dsst.confirmation.source_hashes(),
        },
    )
    return selection_dir, base_candidates, legacy_candidates


def args_for(tmp_path: Path, fixture: tuple[Path, Path, Path]):
    selection_dir, base_candidates, legacy_candidates = fixture
    return type(
        "Args",
        (),
        {
            "selection_dir": selection_dir,
            "base_candidates": base_candidates,
            "legacy_candidates": legacy_candidates,
            "output": tmp_path / "results" / "dsst.json",
        },
    )()


def use_fast_grid(monkeypatch):
    monkeypatch.setattr(dsst, "H_GRID", (128,))


def test_retrospective_recovers_full_asre_and_records_small_bank_stats(tmp_path, monkeypatch):
    use_fast_grid(monkeypatch)
    fixture = make_fixture(tmp_path)

    payload = dsst.evaluate_retrospective(args_for(tmp_path, fixture))

    assert payload["reference_replay"]["base_only"]["reproduces_frozen_asre_k16"] is True
    assert payload["reference_replay"]["full_scored_union"]["reproduces_frozen_asre_k16"] is True
    row = payload["rows"]["reached_first_h128"]
    assert row["exchange_count"] == 16
    assert row["final_overlap_with_frozen_asre"] == 128
    assert row["addition_recall"] == 1.0
    assert row["surrogate_sums_strictly_lower_than_base_k0"] is True
    assert payload["counts"] == {
        "candidate_materializations": 0,
        "checkpoint_exports": 0,
        "model_loads": 0,
        "gpu_forwards": 0,
    }
    assert Path(args_for(tmp_path, fixture).output).is_file()


def test_candidate_hash_tamper_rejected_before_output(tmp_path):
    fixture = make_fixture(tmp_path)
    selection_dir, base_candidates, legacy_candidates = fixture
    data = json.loads(base_candidates.read_text(encoding="utf-8"))
    data["candidates"][0]["row"] = 77
    write_json(base_candidates, data)

    with pytest.raises(ValueError, match="base candidates hash mismatch"):
        dsst.evaluate_retrospective(args_for(tmp_path, (selection_dir, base_candidates, legacy_candidates)))


def test_output_overwrite_rejected(tmp_path):
    fixture = make_fixture(tmp_path)
    args = args_for(tmp_path, fixture)
    write_json(args.output, {"existing": True})

    with pytest.raises(FileExistsError):
        dsst.evaluate_retrospective(args)


def test_rank_controls_are_distinct_and_proposal_can_lag_reached(tmp_path, monkeypatch):
    use_fast_grid(monkeypatch)
    fixture = make_fixture(tmp_path)
    payload = dsst.evaluate_retrospective(args_for(tmp_path, fixture))

    reached = payload["rows"]["reached_first_h128"]
    proposal = payload["rows"]["proposal_h128"]
    assert reached["addition_recall"] > proposal["addition_recall"]


def test_evaluator_calls_core_compact_bank_and_preserves_receipt(tmp_path, monkeypatch):
    use_fast_grid(monkeypatch)
    fixture = make_fixture(tmp_path)
    original = dsst.build_compact_transport_bank
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(kwargs["policy"])
        payload = original(*args, **kwargs)
        payload["receipt"] = {**payload["receipt"], "unit_marker": kwargs["policy"]}
        return payload

    monkeypatch.setattr(dsst, "build_compact_transport_bank", wrapped)

    payload = dsst.evaluate_retrospective(args_for(tmp_path, fixture))

    assert calls == list(dsst.RANK_CONTROLS)
    assert payload["rows"]["reached_first_h128"]["compact_bank_receipt"]["protocol"] == "state_safe_transport_synthesis"
    assert payload["rows"]["proposal_h128"]["compact_bank_receipt"]["unit_marker"] == "proposal"


def test_missing_scores_are_reported_not_silently_counted(tmp_path, monkeypatch):
    use_fast_grid(monkeypatch)
    fixture = make_fixture(tmp_path)
    selection_dir, base_candidates, legacy_candidates = fixture
    score_path = selection_dir / "score_bank.json"
    score_bank = json.loads(score_path.read_text(encoding="utf-8"))
    score_bank["anchor_scores_by_id"].pop("legacy_extra")
    score_bank["base_scores_by_id"].pop("legacy_extra")
    write_json(score_path, score_bank)
    frozen_path = selection_dir / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen["score_bank_sha256"] = dsst.sha256_file(score_path)
    write_json(frozen_path, frozen)
    write_json(
        selection_dir / "freeze_receipt.json",
        {
            "protocol": dsst.confirmation.PROTOCOL,
            "frozen_selection_sha256": dsst.sha256_file(frozen_path),
            "score_bank_sha256": frozen["score_bank_sha256"],
            "local_gate_passed": True,
            "audit_accessed": False,
            **dsst.confirmation.source_hashes(),
        },
    )

    payload = dsst.evaluate_retrospective(args_for(tmp_path, (selection_dir, base_candidates, legacy_candidates)))

    assert payload["score_bank"]["unscored_candidate_count"] == 1
