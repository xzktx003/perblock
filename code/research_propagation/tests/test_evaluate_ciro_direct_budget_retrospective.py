from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_propagation.evaluate_ciro_direct_budget_retrospective import run


def candidate(candidate_id: str, module: str, row: int, score: float, proposal: float) -> dict:
    return {
        "id": candidate_id,
        "module": module,
        "row": row,
        "group": 0,
        "fold_linear": [score, score],
        "proposal_score": proposal,
        "receiver_delta_bf16": 0.5,
        "supplier_delta_bf16": -0.5,
    }


def test_direct_budget_reports_underfill_and_four_x_upper(tmp_path: Path) -> None:
    rows = []
    for index in range(12):
        suffix = "v_proj" if index < 8 else "up_proj"
        scope = "self_attn" if suffix == "v_proj" else "mlp"
        # Best global roots concentrate in v_proj; uniform direct must omit some.
        rows.append(
            candidate(
                f"c{index:02d}",
                f"model.layers.{index % 3}.{scope}.{suffix}",
                index if index < 8 else 99,
                -20.0 + index,
                -float(index),
            )
        )
    paths = {
        "candidates": tmp_path / "candidates.json",
        "summary": tmp_path / "summary.json",
        "asre": tmp_path / "asre.json",
        "scst": tmp_path / "scst.json",
    }
    paths["candidates"].write_text(json.dumps({"candidates": rows}))
    paths["summary"].write_text(json.dumps({"selected": {"linear": ["c00", "c01", "c02", "c03"]}}))
    paths["asre"].write_text(
        json.dumps({"chosen": {"asre": {"label": "asre"}}, "selections": {"asre": {"transport_ids": ["c00"]}}})
    )
    paths["scst"].write_text(
        json.dumps({"cold_core_result": {"selected_ids": ["c11"]}, "asre_path": {"final_transport_ids": ["c11"]}})
    )
    args = argparse.Namespace(
        candidates=str(paths["candidates"]),
        aqct_summary=str(paths["summary"]),
        asre_selection=str(paths["asre"]),
        scst_result=str(paths["scst"]),
        budget=4,
        upper_records=8,
    )
    result = run(args)
    assert result["passed"] is True
    assert result["routes"]["ciro_direct"]["persistent_materialized_records"] == 4
    assert result["routes"]["uniform_4x_upper"]["persistent_materialized_records"] == 8
    assert result["routes"]["proposal_direct"]["exact_budget_filled"] is False
    assert result["not_a_model_quality_result"] is True
    assert result["gates"]["ciro_recovers_full_pex_linear_base"] is True
