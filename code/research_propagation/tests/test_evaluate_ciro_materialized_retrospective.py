from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from research_propagation.evaluate_ciro_materialized_retrospective import (
    candidate_rank_key,
    proposal_first_bank,
    row_oracles,
    run,
    uniform_module_bank,
)


def candidate(candidate_id: str, module: str, row: int, folds: tuple[float, float], proposal: float) -> dict:
    return {
        "id": candidate_id,
        "module": module,
        "row": row,
        "group": 0,
        "receiver_col": row * 2,
        "supplier_col": row * 2 + 1,
        "receiver_delta_bf16": 0.5,
        "supplier_delta_bf16": -0.5,
        "fold_linear": list(folds),
        "proposal_score": proposal,
    }


def test_row_oracle_uses_robust_mean_id_and_rejects_unsafe() -> None:
    rows = [
        candidate("worse", "model.layers.0.self_attn.v_proj", 0, (-3.0, -1.0), -9.0),
        candidate("best", "model.layers.0.self_attn.v_proj", 0, (-2.0, -2.0), -1.0),
        candidate("unsafe", "model.layers.0.self_attn.v_proj", 1, (-4.0, 0.0), -10.0),
        candidate("other", "model.layers.1.mlp.up_proj", 2, (-1.0, -1.0), -2.0),
    ]
    result = row_oracles(rows)
    assert [row["id"] for row in result] == ["best", "other"]
    assert candidate_rank_key(result[0]) == (-2.0, -2.0, "best")


def test_matched_controls_have_fixed_bank_and_budget() -> None:
    rows = []
    for index in range(12):
        suffix = "v_proj" if index < 8 else "up_proj"
        rows.append(
            candidate(
                f"c{index:02d}",
                f"model.layers.{index % 3}.{'self_attn' if suffix == 'v_proj' else 'mlp'}.{suffix}",
                index,
                (-20.0 + index, -20.0 + index),
                float(11 - index),
            )
        )
    roots = row_oracles(rows)
    uniform_bank, uniform_selected = uniform_module_bank(roots, retain=8, budget=4)
    proposal_bank, proposal_selected = proposal_first_bank(rows, retain=8, budget=4)
    assert len(uniform_bank) == len(proposal_bank) == 8
    assert len(uniform_selected) == len(proposal_selected) == 4
    assert {row["module"].rsplit(".", 1)[-1] for row in uniform_bank} == {"v_proj", "up_proj"}


def test_run_marks_materialized_scope_and_reference_recall(tmp_path: Path) -> None:
    candidates = [
        candidate("pex0", "model.layers.0.self_attn.v_proj", 0, (-3.0, -3.0), -1.0),
        candidate("pex1", "model.layers.1.mlp.up_proj", 1, (-2.0, -2.0), -2.0),
        candidate("c2", "model.layers.2.self_attn.q_proj", 2, (-1.0, -1.0), -3.0),
    ]
    paths = {
        "candidates": tmp_path / "candidates.json",
        "summary": tmp_path / "summary.json",
        "asre": tmp_path / "asre.json",
        "scst": tmp_path / "scst.json",
    }
    paths["candidates"].write_text(json.dumps({"candidates": candidates}))
    paths["summary"].write_text(json.dumps({"selected": {"linear": ["pex0", "pex1"]}}))
    paths["asre"].write_text(
        json.dumps({"chosen": {"asre": {"label": "asre_k1"}}, "selections": {"asre_k1": {"transport_ids": ["pex1", "c2"]}}})
    )
    paths["scst"].write_text(
        json.dumps({"cold_core_result": {"selected_ids": ["c2"]}, "asre_path": {"final_transport_ids": ["c2"]}})
    )
    args = argparse.Namespace(
        candidates=str(paths["candidates"]),
        aqct_summary=str(paths["summary"]),
        asre_selection=str(paths["asre"]),
        scst_result=str(paths["scst"]),
        budget=2,
        retain=3,
    )
    result = run(args)
    assert result["not_a_full_root_oracle_result"] is True
    assert result["hidden_audit_accessed"] is False
    robust = result["routes"]["robust_row_oracle_top_b"]
    assert robust["reference_overlap"]["pex_linear_base"]["overlap_count"] == 2
    assert robust["U"] == pytest.approx(-5.0)
