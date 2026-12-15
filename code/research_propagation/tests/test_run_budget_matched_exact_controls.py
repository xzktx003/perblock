from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation import run_budget_matched_exact_controls as runner  # noqa: E402


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    controls = tmp_path / "controls.json"
    raw_probe = tmp_path / "raw_probe.json"
    controls.write_text(
        json.dumps(
            {
                "sets": {
                    "lane_a": [9, 2, 7, 4],
                    "lane_b": [5, 1, 3],
                }
            }
        ),
        encoding="utf-8",
    )
    raw_probe.write_text(
        json.dumps(
            {
                "timing": {"elapsed_seconds": 12.5},
                "input_audit": {"heldout_or_test_read": False},
                "audit": {"heldout_or_test_read": False},
            }
        ),
        encoding="utf-8",
    )
    return controls, raw_probe


def _invoke_main(tmp_path: Path, monkeypatch, extra_args: list[str]) -> Path:
    controls, raw_probe = _write_inputs(tmp_path)
    run_dir = tmp_path / "run"
    argv = [
        "run_budget_matched_exact_controls.py",
        "--source",
        str(tmp_path / "source"),
        "--anchor",
        str(tmp_path / "anchor"),
        "--control-json",
        str(controls),
        "--raw-probe",
        str(raw_probe),
        "--run-dir",
        str(run_dir),
        "--lanes",
        "lane_a,lane_b",
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return run_dir


def test_budget_prefix_preserves_control_order(tmp_path: Path, monkeypatch) -> None:
    observed_blocks: dict[str, list[int]] = {}
    observed_k: dict[str, int] = {}

    def fake_run(command: list[str]) -> None:
        lane = Path(command[command.index("--output") + 1]).parent.name
        blocks = [int(block) for block in command[command.index("--blocks") + 1].split(",")]
        observed_blocks[lane] = blocks
        observed_k[lane] = int(command[command.index("--k") + 1])
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(
                {
                    "selected_blocks": blocks[:1],
                    "configuration": {"probed_blocks": blocks},
                    "audit": {
                        "selected_candidate_materialized": True,
                        "materialized_blocks": blocks[:1],
                    },
                    "cost": {"elapsed_seconds": 3.0},
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(runner, "_run", fake_run)
    run_dir = _invoke_main(tmp_path, monkeypatch, ["--budget", "2"])

    runner.main()

    freeze = json.loads(
        (run_dir / "frozen" / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    assert observed_blocks == {"lane_a": [2, 9], "lane_b": [1, 5]}
    assert observed_k == {"lane_a": 2, "lane_b": 2}
    assert freeze["control_sets"]["lane_a"] == [9, 2, 7, 4]
    assert freeze["budget_matched_control_sets"] == {"lane_a": [9, 2], "lane_b": [5, 1]}
    assert freeze["frozen_control_order"] == {"lane_a": [9, 2], "lane_b": [5, 1]}
    assert freeze["budget"] == 2
    assert freeze["selection_frozen_before_exact_probe"] is True


def test_empty_exact_selection_is_recorded_as_no_positive_candidate(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(command: list[str]) -> None:
        blocks = [int(block) for block in command[command.index("--blocks") + 1].split(",")]
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(
                {
                    "selected_blocks": [],
                    "configuration": {"probed_blocks": blocks},
                    "audit": {
                        "selected_candidate_materialized": False,
                        "materialized_blocks": [],
                    },
                    "cost": {"elapsed_seconds": 2.0},
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(runner, "_run", fake_run)
    run_dir = _invoke_main(tmp_path, monkeypatch, ["--selected-count", "1"])

    runner.main()

    lane_summary = json.loads(
        (run_dir / "exact" / "lane_a" / "result_summary.json").read_text(encoding="utf-8")
    )
    root_summary = json.loads((run_dir / "result_summary.json").read_text(encoding="utf-8"))
    assert lane_summary["status"] == "no_positive_candidate"
    assert lane_summary["frozen_control_order"] == [9]
    assert lane_summary["frozen_blocks"] == [9]
    assert lane_summary["exact_selected_blocks"] == []
    assert lane_summary["materialized_blocks"] == []
    assert root_summary["status"] == "no_positive_candidate"


def test_budget_k_is_capped_by_short_prefix_length(tmp_path: Path, monkeypatch) -> None:
    observed_blocks: dict[str, list[int]] = {}
    observed_k: dict[str, int] = {}

    def fake_run(command: list[str]) -> None:
        lane = Path(command[command.index("--output") + 1]).parent.name
        blocks = [int(block) for block in command[command.index("--blocks") + 1].split(",")]
        observed_blocks[lane] = blocks
        observed_k[lane] = int(command[command.index("--k") + 1])
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(
                {
                    "selected_blocks": blocks[:1],
                    "configuration": {"probed_blocks": blocks},
                    "audit": {
                        "selected_candidate_materialized": True,
                        "materialized_blocks": blocks[:1],
                    },
                    "cost": {"elapsed_seconds": 3.0},
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(runner, "_run", fake_run)
    run_dir = _invoke_main(tmp_path, monkeypatch, ["--budget", "5"])

    runner.main()

    lane_b_summary = json.loads(
        (run_dir / "exact" / "lane_b" / "result_summary.json").read_text(encoding="utf-8")
    )
    assert observed_blocks["lane_a"] == [2, 4, 7, 9]
    assert observed_blocks["lane_b"] == [1, 3, 5]
    assert observed_k == {"lane_a": 4, "lane_b": 3}
    assert lane_b_summary["frozen_control_order"] == [5, 1, 3]
    assert lane_b_summary["frozen_blocks"] == [1, 3, 5]
    assert lane_b_summary["cost"]["exact_probe_k"] == 3
