from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.rauba_tcap_cascade_utils import (  # noqa: E402
    fixed_shortlist_from_probe,
    probe_command,
    validate_cascade_probes,
    write_cascade_pilot_manifest,
)


def _probe(*, segments: int, probed: list[int], selected: list[int]) -> dict:
    return {
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "configuration": {
            "segments": segments,
            "probed_blocks": probed,
        },
        "selected_blocks": selected,
        "summary": [
            {
                "block": block,
                "acquisition_score": 100.0 - rank,
            }
            for rank, block in enumerate(probed)
        ],
        "cost": {"elapsed_seconds": 1.25 * segments},
        "synthesis_replay_max_abs_gain_delta": 0.0,
        "audit": {
            "deployable_candidate_training_steps": 0,
            "parent_candidates_materialized": len(selected),
        },
    }


def test_fixed_shortlist_keeps_exact_top_m_even_when_scores_are_negative() -> None:
    probe = {
        "summary": [
            {"block": 0, "acquisition_score": -3.0},
            {"block": 1, "acquisition_score": -1.0},
            {"block": 2, "acquisition_score": -2.0},
        ],
        "selected_blocks": [1, 2],
    }

    assert fixed_shortlist_from_probe(probe, top_m=2) == [1, 2]


def test_validate_cascade_requires_frozen_shortlist_and_no_parent_training() -> None:
    low = _probe(segments=1, probed=[0, 1, 2, 3], selected=[0, 1])
    high = _probe(segments=4, probed=[0, 1], selected=[1])

    shortlist, selected = validate_cascade_probes(
        low_probe=low, high_probe=high, top_m=2, final_k=1
    )

    assert shortlist == [0, 1]
    assert selected == [1]

    bad_high = _probe(segments=4, probed=[0, 2], selected=[2])
    with pytest.raises(ValueError, match="frozen low-fidelity shortlist"):
        validate_cascade_probes(low_probe=low, high_probe=bad_high, top_m=2, final_k=1)

    bad_parent = _probe(segments=4, probed=[0, 1], selected=[1])
    bad_parent["audit"]["deployable_candidate_training_steps"] = 50
    with pytest.raises(ValueError, match="parent candidate training"):
        validate_cascade_probes(low_probe=low, high_probe=bad_parent, top_m=2, final_k=1)


def test_write_pilot_manifest_is_hash_bound_and_historical_free(tmp_path: Path) -> None:
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    candidate = tmp_path / "candidate"
    source.mkdir()
    anchor.mkdir()
    candidate.mkdir()
    (candidate / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (candidate / "weights.safetensors").write_text("fake", encoding="utf-8")
    low_path = tmp_path / "low.json"
    high_path = tmp_path / "high.json"
    low_path.write_text(
        json.dumps(
            {
                **_probe(segments=1, probed=[0, 1, 2, 3], selected=[0, 1]),
                "source": str(source),
                "anchor": str(anchor),
            }
        ),
        encoding="utf-8",
    )
    high_path.write_text(
        json.dumps(
            {
                **_probe(segments=4, probed=[0, 1], selected=[1]),
                "source": str(source),
                "anchor": str(anchor),
            }
        ),
        encoding="utf-8",
    )

    manifest = write_cascade_pilot_manifest(
        source=source,
        anchor=anchor,
        low_probe_path=low_path,
        high_probe_path=high_path,
        candidate=candidate,
        pilot_dir=tmp_path / "pilot",
        top_m=2,
        final_k=1,
        low_seconds=11.0,
        high_seconds=22.0,
    )

    assert manifest["lanes"] == {"tcap_cascade": [1]}
    assert manifest["low_fidelity_shortlist"] == [0, 1]
    assert manifest["candidate_parent_models"] == 0
    assert manifest["historical_metrics_used_for_selection"] is False
    assert "historical_full_probe" not in manifest
    assert (tmp_path / "pilot/tcap_cascade/combined").is_symlink()
    selection = json.loads((tmp_path / "pilot/tcap_cascade/selection.json").read_text())
    assert selection["accepted_blocks"] == [1]
    assert selection["historical_metrics_used_for_selection"] is False


def test_probe_command_encodes_low_and_high_fidelity_flags(tmp_path: Path) -> None:
    low = probe_command(
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        output=tmp_path / "low.json",
        segments=1,
        seqlen=2048,
        selected_count=10,
        bits=3,
        group_size=128,
        blocks=list(range(40)),
        allow_nonpositive_topk=True,
    )
    assert "--segments" in low and low[low.index("--segments") + 1] == "1"
    assert "--allow-nonpositive-topk" in low
    assert low[low.index("--blocks") + 1].startswith("0,1,2")

    high = probe_command(
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        output=tmp_path / "high.json",
        segments=4,
        seqlen=2048,
        selected_count=4,
        bits=3,
        group_size=128,
        blocks=[1, 5, 9],
        materialize_root=tmp_path / "combined",
    )
    assert "--segments" in high and high[high.index("--segments") + 1] == "4"
    assert "--allow-nonpositive-topk" not in high
    assert high[high.index("--blocks") + 1] == "1,5,9"
    assert "--materialize-selected-candidate-root" in high
