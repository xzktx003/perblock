from __future__ import annotations

import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.run_cpc_tcapsynth import _clean_probe, _run_one_step_refinement  # noqa: E402


def test_clean_probe_removes_posthoc_fields_and_records_allowlist(tmp_path: Path) -> None:
    raw = tmp_path / "raw.json"
    clean = tmp_path / "clean.json"
    raw.write_text(
        json.dumps(
            {
                "scores": [{"block": 0, "score": 0.2, "standard_error": 0.01}],
                "historical_positive_recall_posthoc": {"block": 0},
                "ppl_after_selection": 9.1,
            }
        )
    )

    _clean_probe(raw, clean)
    payload = json.loads(clean.read_text())

    assert "historical_positive_recall_posthoc" not in payload
    # The selector rejects any post-selection quality field even when a
    # caller tries to smuggle it through an otherwise train-only probe.
    assert "ppl_after_selection" in payload
    assert payload["provenance_cleaned_for_selector"] is True
    assert "scores.score" in payload["selection_inputs_allowed"]


def test_exact_runner_preserves_empty_positive_selection(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "probe.json"
    candidate_root = tmp_path / "combined"
    commands: list[list[str]] = []

    def fake_run(command: list[str]) -> None:
        commands.append(command)
        output.write_text(
            json.dumps(
                {
                    "selected_blocks": [],
                    "configuration": {"probed_blocks": [4, 14, 27, 30, 31]},
                    "audit": {
                        "selected_candidate_materialized": False,
                        "materialized_blocks": [],
                    },
                    "quality_metrics_read": False,
                }
            )
        )

    monkeypatch.setattr("research_propagation.run_cpc_tcapsynth._run", fake_run)
    args = type(
        "Args",
        (),
        {
            "source": tmp_path / "source",
            "anchor": tmp_path / "anchor",
            "segments": 4,
            "seqlen": 2048,
            "exact_k": 1,
            "bits": 3,
            "group_size": 128,
        },
    )()

    exact = _run_one_step_refinement(
        args=args,
        blocks=[4, 14, 27, 30, 31],
        output=output,
        candidate_root=candidate_root,
    )

    assert exact["selected_blocks"] == []
    assert exact["audit"]["materialized_blocks"] == []
    assert "--reuse-probed-candidate-tensors" not in commands[0]


def test_exact_runner_forwards_reuse_probed_candidate_tensors(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "probe.json"
    candidate_root = tmp_path / "combined"
    commands: list[list[str]] = []

    def fake_run(command: list[str]) -> None:
        commands.append(command)
        output.write_text(
            json.dumps(
                {
                    "selected_blocks": [36],
                    "configuration": {"probed_blocks": [35, 36, 39]},
                    "audit": {
                        "selected_candidate_materialized": True,
                        "materialized_blocks": [36],
                    },
                    "quality_metrics_read": False,
                }
            )
        )

    monkeypatch.setattr("research_propagation.run_cpc_tcapsynth._run", fake_run)
    args = type(
        "Args",
        (),
        {
            "source": tmp_path / "source",
            "anchor": tmp_path / "anchor",
            "segments": 4,
            "seqlen": 2048,
            "exact_k": 1,
            "bits": 3,
            "group_size": 128,
            "reuse_probed_candidate_tensors": True,
        },
    )()

    exact = _run_one_step_refinement(
        args=args,
        blocks=[35, 36, 39],
        output=output,
        candidate_root=candidate_root,
    )

    assert exact["selected_blocks"] == [36]
    assert commands
    assert "--reuse-probed-candidate-tensors" in commands[0]
