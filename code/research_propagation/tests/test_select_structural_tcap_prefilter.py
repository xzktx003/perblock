from pathlib import Path
import hashlib
import json

import pytest

from research_propagation.run_structural_tcapsynth import _validate_policy_binding
from research_propagation.select_structural_tcap_prefilter import select


def _probe():
    return {
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "block_linear_displacement_gain": [0.2, 0.9, 0.3, 0.9],
        "residual_norm": [0.1, 0.2, 0.3, 0.4],
        "input_audit": {"heldout_or_test_read": False},
        "audit": {"heldout_or_test_read": False},
        "cost": {
            "heldout_reads": 0,
            "candidate_checkpoint_written": 0,
            "candidate_checkpoints_written": 0,
            "full_code_tensors_materialized": 0,
        },
    }


def test_structural_selector_is_deterministic_and_tie_safe():
    result = select(_probe(), shortlist_size=2)
    assert result["selected_blocks"] == [1, 3]
    assert result["proxy_is_not_deployment_decision"] is True
    assert result["exact_downstream_gate"]


def test_structural_selector_rejects_quality_or_materialization():
    quality = _probe()
    quality["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality metrics"):
        select(quality)

    materialized = _probe()
    materialized["cost"]["candidate_checkpoint_written"] = 1
    with pytest.raises(ValueError, match="forbidden cost"):
        select(materialized)

    plural_materialized = _probe()
    plural_materialized["cost"]["candidate_checkpoints_written"] = 1
    with pytest.raises(ValueError, match="forbidden cost"):
        select(plural_materialized)


def test_structural_selector_restricts_score_schema():
    with pytest.raises(ValueError, match="allowlisted"):
        select(_probe(), score_key="wikitext2_ppl")


def test_runner_requires_policy_probe_binding(tmp_path: Path):
    probe_path = tmp_path / "probe.json"
    probe_path.write_text(
        '{"timing":{"elapsed_seconds":12.5},"source":"/tmp/source","anchor":"/tmp/anchor",'
        '"input_audit":{"heldout_or_test_read":false},"audit":{"heldout_or_test_read":false},'
        '"cost":{"heldout_reads":0,"candidate_checkpoint_written":0,'
        '"candidate_checkpoints_written":0,"full_code_tensors_materialized":0}}',
        encoding="utf-8",
    )
    policy = {
        "selected_blocks": [1, 2],
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "probe": str(probe_path),
        "probe_sha256": "wrong",
        "screening_elapsed_seconds": 12.5,
    }
    with pytest.raises(SystemExit, match="probe hash mismatch"):
        _validate_policy_binding(
            policy,
            structural_probe_path=probe_path,
            structural_probe={
                "timing": {"elapsed_seconds": 12.5},
                "input_audit": {"heldout_or_test_read": False},
                "audit": {"heldout_or_test_read": False},
                "cost": {
                    "heldout_reads": 0,
                    "candidate_checkpoint_written": 0,
                    "candidate_checkpoints_written": 0,
                    "full_code_tensors_materialized": 0,
                },
            },
            source=Path("/tmp/source"),
            anchor=Path("/tmp/anchor"),
            exact_k=1,
        )


def test_orcf_runner_rejects_populated_historical_provenance(tmp_path: Path):
    probe = {
        "timing": {"elapsed_seconds": 12.5},
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "block_linear_displacement_gain": [1.0, 0.5],
        "residual_norm": [0.5, 1.0],
        "historical_positive_recall_posthoc": {"accepted": [1]},
        "input_audit": {"heldout_or_test_read": False},
        "audit": {"heldout_or_test_read": False},
        "cost": {
            "heldout_reads": 0,
            "candidate_checkpoint_written": 0,
            "candidate_checkpoints_written": 0,
            "full_code_tensors_materialized": 0,
        },
    }
    probe_path = tmp_path / "probe.json"
    probe_path.write_text(json.dumps(probe), encoding="utf-8")
    policy = {
        "method": "RAUBA-orthogonal-rank-fusion-containment-TCAP-Synth",
        "selector_audit_version": "orcf-train-only-v1",
        "forbidden_posthoc_key_scan": True,
        "selected_blocks": [0],
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "probe": str(probe_path),
        "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
        "screening_elapsed_seconds": 12.5,
    }
    with pytest.raises(ValueError, match="forbidden post-selection"):
        _validate_policy_binding(
            policy,
            structural_probe_path=probe_path,
            structural_probe=probe,
            source=Path("/tmp/source"),
            anchor=Path("/tmp/anchor"),
            exact_k=1,
        )


def test_pear_runner_rejects_populated_historical_provenance(tmp_path: Path):
    probe = {
        "timing": {"elapsed_seconds": 12.5},
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "scores": [
            {"block": 0, "score": 1.0, "event_gain_upper_bound": 2.0, "blocked_events": 0, "potential_events": 1},
        ],
        "historical_positive_recall_posthoc": {"accepted": [0]},
        "input_audit": {"heldout_or_test_read": False},
        "audit": {"heldout_or_test_read": False},
        "cost": {"heldout_reads": 0, "candidate_checkpoint_written": 0, "candidate_checkpoints_written": 0},
    }
    probe_path = tmp_path / "probe.json"
    probe_path.write_text(json.dumps(probe), encoding="utf-8")
    policy = {
        "method": "RAUBA-PEAR-CIRS-event-acceptance-risk-TCAP-Synth",
        "selector_audit_version": "pear-cirs-train-only-v1",
        "forbidden_posthoc_key_scan": True,
        "selected_blocks": [0],
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "source": "/tmp/source",
        "anchor": "/tmp/anchor",
        "probe": str(probe_path),
        "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
        "screening_elapsed_seconds": 12.5,
    }
    with pytest.raises(ValueError, match="forbidden post-selection"):
        _validate_policy_binding(
            policy,
            structural_probe_path=probe_path,
            structural_probe=probe,
            source=Path("/tmp/source"),
            anchor=Path("/tmp/anchor"),
            exact_k=1,
        )
