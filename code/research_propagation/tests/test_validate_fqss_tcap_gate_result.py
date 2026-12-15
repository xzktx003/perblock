from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.validate_fqss_tcap_gate_result import (  # noqa: E402
    REQUIRED_CODE_HASHES,
    SCHEMA_VERSION,
    _validate_result,
)


TASKS = ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"]
BASELINES = {
    "wikitext2_ppl": 11.184046,
    "c4_ppl": 16.779006,
    "six_task_macro": 0.689843,
    "effective_bits": 5.101838,
}


def _write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _quality_artifacts(tmp_path: Path, *, complete_tasks: bool = True) -> dict:
    identities = {
        "wikitext2_dataset": True,
        "wikitext2_seqlen": True,
        "c4_dataset": True,
        "c4_seqlen": True,
        "c4_segments": True,
        "c4_tokens": True,
        "six_task_complete": complete_tasks,
        "six_task_completed_count": complete_tasks,
        "six_task_exact_set": complete_tasks,
    }
    outputs = {
        "wikitext2_ppl_full": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048, "perplexity": 11.184046},
        "c4_ppl_128x2048": {
            "dataset": "allenai/c4:validation", "seqlen": 2048, "segments": 128,
            "tokens": 128 * 2048, "perplexity": 16.779006,
        },
        "six_tasks_full": {
            "tasks": TASKS,
            "task_metrics": {task: {"primary_score": 0.689843} for task in (TASKS if complete_tasks else TASKS[:5])},
            "complete": complete_tasks,
            "completed_tasks": 6 if complete_tasks else 5,
            "macro_average_accuracy": 0.689843,
        },
        "effective_bitwidth": {"algorithmic": {"effective_average_bits": 5.101838}},
        "quality_gate": {
            "baselines": BASELINES,
            "identity_checks": identities,
            "metrics": {
                "wikitext2_ppl": {"passed": True},
                "c4_ppl": {"passed": True},
                "six_task_macro": {"passed": True},
                "effective_bits": {"passed": True},
            },
            "passed": True,
        },
    }
    entries = {}
    for name, payload in outputs.items():
        path = tmp_path / f"{name}.json"
        digest = _write_json(path, payload)
        entries[name] = {"reached": True, "path": str(path), "sha256": digest, "payload": payload}
    return entries


def _aggregate(tmp_path: Path, *, completed: bool = False, complete_tasks: bool = True) -> Path:
    positives = [8, 29, 33, 34] if completed else []
    fqss = {
        "schema_version": "fqss_tcap_recall_screen_v1",
        "fqss": {
            "top8_blocks": [8, 29, 33, 34, 0, 1, 2, 3],
            "top8_hits": positives,
        },
        "layer_score_count": 36,
        "audit": {
            "checkpoint_writes": 0,
            "validation_or_test_reads": 0,
            "parent_candidates_materialized": 0,
            "deployable_candidate_training_steps": 0,
        },
        "gpu": {"exactly_one_visible_gpu": True},
    }
    fqss_path = tmp_path / "fqss.json"
    _write_json(fqss_path, fqss)
    outcome = "completed_quality" if completed else "killed_recall"
    result = {
        "schema_version": SCHEMA_VERSION,
        "outcome": outcome,
        "status": outcome,
        "hashes": {
            "source_config_sha256": "source",
            "anchor_config_sha256": "anchor",
            "launcher_sha256": "launcher",
            "code_sha256": {key: "hash" for key in REQUIRED_CODE_HASHES},
        },
        "fqss": {"path": str(fqss_path), "top8_hit_count": len(positives)},
        "stages": {"exact_tcap": "passed" if completed else "not_reached"},
        "prep_to_cirs_wall_seconds": 250.0 if completed else None,
        "prep_to_cirs_budget_seconds": 256.001,
    }
    if completed:
        exact_path = tmp_path / "exact.json"
        _write_json(exact_path, {"selected_blocks": [8, 29, 33, 34]})
        cirs_path = tmp_path / "cirs.json"
        _write_json(cirs_path, {"accepted_blocks": [8, 29, 33, 34]})
        result["exact_tcap"] = {"path": str(exact_path)}
        result["cirs"] = {"selection_path": str(cirs_path)}
        result["quality"] = _quality_artifacts(tmp_path, complete_tasks=complete_tasks)
    path = tmp_path / "experiment_result.json"
    _write_json(path, result)
    return path


def test_negative_recall_gate_is_a_validated_scientific_outcome(tmp_path: Path) -> None:
    result = _validate_result(_aggregate(tmp_path))
    assert result["passed"] is True
    assert result["method_gate_status"] == "negative"
    assert result["outcome"] == "killed_recall"


def test_completed_quality_gate_rechecks_dataset_identity_and_metrics(tmp_path: Path) -> None:
    result = _validate_result(_aggregate(tmp_path, completed=True))
    assert result["passed"] is True
    assert result["method_gate_status"] == "passed"


def test_completed_quality_gate_rejects_incomplete_task_artifact(tmp_path: Path) -> None:
    result = _validate_result(_aggregate(tmp_path, completed=True, complete_tasks=False))
    assert result["passed"] is False
    assert any("dataset/task identities" in failure for failure in result["failures"])


def test_recall_kill_cannot_claim_full_recall(tmp_path: Path) -> None:
    result_path = _aggregate(tmp_path)
    payload = json.loads(result_path.read_text())
    payload["fqss"]["top8_hit_count"] = 4
    _write_json(result_path, payload)
    result = _validate_result(result_path)
    assert result["passed"] is False
    assert any("recall kill outcome" in failure for failure in result["failures"])
