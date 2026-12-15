from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.probe_code_pressure_tcap import (  # noqa: E402
    GATE0_PREP_SECONDS_TARGET,
    aggregate_block_modules,
    parse_args,
    parse_historical_positive_blocks,
    require_exactly_one_visible_gpu,
    topk_overlap_report,
    validate_args,
)


def _module_row(
    *,
    block: int = 8,
    lower: float = 4.0,
    upper: float = 6.0,
    mean: float = 5.0,
    se: float = 1.0,
    response: float = 16.0,
    selected: int = 3,
    positive: int = 7,
    legal: int = 10,
    budget: int = 5,
) -> dict[str, object]:
    return {
        "module": f"model.layers.{block}.self_attn.q_proj",
        "block": block,
        "code_budget": budget,
        "summary": {
            "lower_pressure_bound": lower,
            "upper_pressure_bound": upper,
            "mean_fold_gain": mean,
            "standard_error": se,
            "selected_response_energy": response,
            "selected_action_count": selected,
            "positive_actions": positive,
            "legal_actions": legal,
        },
    }


def test_block_aggregation_uses_sum_lower_bound_and_response_normalization() -> None:
    row = aggregate_block_modules(
        [
            _module_row(lower=4.0, response=16.0, se=3.0),
            _module_row(lower=5.0, response=9.0, se=4.0, budget=2),
        ],
        eps=0.0,
    )
    assert row["block"] == 8
    assert row["module_count"] == 2
    assert row["block_lower_pressure_bound"] == pytest.approx(9.0)
    assert row["block_stable_score"] == pytest.approx(9.0 / 5.0)
    assert row["block_standard_error_l2"] == pytest.approx(5.0)
    assert row["module_code_budget"] == 7


def test_historical_positive_blocks_are_manifest_only(tmp_path: Path) -> None:
    path = tmp_path / "positives.json"
    path.write_text(json.dumps({"historical_positive_blocks": [34, 8, 29, 8]}), encoding="utf-8")
    positives = parse_historical_positive_blocks(path)
    assert positives == [8, 29, 34]
    report = topk_overlap_report([35, 29, 8, 0], positives, topk_values=[2, 4])
    assert report[0]["hits"] == [29]
    assert report[0]["recall"] == pytest.approx(1 / 3)
    assert report[1]["hits"] == [29, 8]


def test_gpu_guard_requires_one_visible_physical_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert require_exactly_one_visible_gpu() == "2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="exactly one visible"):
        require_exactly_one_visible_gpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="exactly one visible"):
        require_exactly_one_visible_gpu()


def test_registered_gate0_args_reject_non_w3g128_and_heldout_like_sizes() -> None:
    args = SimpleNamespace(
        segments=4,
        seqlen=2048,
        selected_count=6,
        bits=3,
        group_size=128,
        code_fraction=1e-4,
        reconstruction_weight=1.0,
        standard_error_weight=1.0,
        eps=1e-12,
        action_preview_limit=3,
    )
    validate_args(args)
    args.seqlen = 1024
    with pytest.raises(ValueError, match="seqlen=2048"):
        validate_args(args)
    args.seqlen = 2048
    args.group_size = 64
    with pytest.raises(ValueError, match="W3/G128"):
        validate_args(args)


def test_cli_help_is_cpu_only_and_documents_forbidden_candidate_paths() -> None:
    script = CODE_ROOT / "research_propagation" / "probe_code_pressure_tcap.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert "Candidate-free Code-Pressure Gate-0" in completed.stdout
    # argparse may wrap the two words at an 80-column boundary; both tokens
    # must still be visible in the CPU-only CLI contract.
    assert "candidate" in completed.stdout and "checkpoints" in completed.stdout
    assert "--historical-positive-blocks-json" in completed.stdout


def test_parse_args_defaults_bind_gate0_contract() -> None:
    args = parse_args(["--source", "src", "--anchor", "anc", "--output-dir", "out"])
    assert args.segments == 4
    assert args.seqlen == 2048
    assert args.bits == 3
    assert args.group_size == 128
    assert args.selected_count == 6
    assert GATE0_PREP_SECONDS_TARGET == 120.0
