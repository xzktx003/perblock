from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_propagation.evaluate_tfqc_context_risk_profile_gate0d1_20260918_211255 import (
    EXPECTED_TASKS,
    evaluate_gate0d1,
)
from research_propagation.prepare_tfqc_context_risk_profile_gate0d1_20260918_211255 import (
    _require_cuda_headroom,
)


def _compact_sha(values: list[int]) -> str:
    payload = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ppl(dataset: str, segments: int, ppl: float) -> dict:
    signature = [
        {
            "segment": index,
            "tokens": 2047,
            "input_sha256": f"{index + 1:064x}",
        }
        for index in range(segments)
    ]
    return {
        "dataset": dataset,
        "seqlen": 2048,
        "segments": segments,
        "tokens": segments * 2047,
        "perplexity": ppl,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": "1",
        "segment_results": signature,
    }


def _six(scores: dict[str, float]) -> dict:
    primary_metrics = {
        "arc_challenge": "acc_norm,none",
        "arc_easy": "acc_norm,none",
        "hellaswag": "acc_norm,none",
        "lambada_openai": "acc,none",
        "piqa": "acc,none",
        "winogrande": "acc,none",
    }
    examples = {
        "arc_challenge": 1172,
        "arc_easy": 2376,
        "hellaswag": 10042,
        "lambada_openai": 5153,
        "piqa": 1838,
        "winogrande": 1267,
    }
    return {
        "complete": True,
        "tasks": list(EXPECTED_TASKS),
        "loader": "transformers",
        "dtype": "bfloat16",
        "batch_size": 8,
        "physical_gpu": "1",
        "task_metrics": {
            task: {
                "primary_metric": primary_metrics[task],
                "primary_score": scores[task],
                "num_examples": examples[task],
            }
            for task in EXPECTED_TASKS
        },
    }


def _manifest() -> dict:
    order = list(range(4096))
    labels = [index // 128 for index in range(4096)]
    sample_hashes = [f"{index + 1:064x}" for index in range(8)]
    return {
        "method_id": "context-risk-profile-grouping-v1",
        "model": "Qwen3-8B",
        "context_states": ["bf16_source", "w3_anchor"],
        "projection_count": 180,
        "profile_view_count": 360,
        "calibration_dataset": "wikitext-2-raw-v1:train",
        "calibration_segments": 8,
        "seqlen": 2048,
        "input_tokens": 8 * 2048,
        "hidden_size": 4096,
        "group_size": 128,
        "group_count": 32,
        "group_labels": labels,
        "group_labels_sha256": _compact_sha(labels),
        "changed_group_count_vs_scalar_order": 1,
        "scalar_group_partition_sha256": "a" * 64,
        "candidate_group_partition_sha256": "b" * 64,
        "order": order,
        "order_sha256": _compact_sha(order),
        "context_sample_sha256s": {
            "bf16_source": sample_hashes,
            "w3_anchor": sample_hashes,
        },
        "deterministic": True,
        "seed_ablation": False,
        "permutation_applied_to_all_residual_space_paths": True,
        "permutation_applied_to_embedding_and_lm_head": True,
        "embedding_head_remain_same_parameter": False,
        "physical_gpu": "1",
    }


def _inputs() -> dict:
    scalar_scores = {
        "arc_challenge": 0.54,
        "arc_easy": 0.79,
        "hellaswag": 0.71,
        "lambada_openai": 0.62,
        "piqa": 0.75,
        "winogrande": 0.68,
    }
    candidate_scores = dict(scalar_scores)
    candidate_scores["arc_challenge"] += 0.005
    candidate_scores["arc_easy"] += 0.005
    return {
        "full_quality_gate": {
            "passed": True,
            "metrics": {
                "candidate_effective_bpw": 5.107,
                "effective_bpw_gap": 0.0,
                "wikitext2_test": {"candidate_change_percent": -0.6},
                "c4_validation": {"candidate_change_percent": -0.2},
            },
        },
        "candidate_wiki": _ppl("wikitext-2-raw-v1:test", 146, 11.10),
        "candidate_c4": _ppl("allenai/c4:validation", 128, 16.7),
        "candidate_six": _six(candidate_scores),
        "scalar_wiki": _ppl("wikitext-2-raw-v1:test", 146, 11.10),
        "scalar_c4": _ppl("allenai/c4:validation", 128, 16.7),
        "scalar_six": _six(scalar_scores),
        "selection_manifest": _manifest(),
    }


def test_context_risk_gate_accepts_frozen_balanced_profile_candidate() -> None:
    result = evaluate_gate0d1(**_inputs())
    assert result["passed"]
    assert result["metrics"]["arc_c_e_mean_gain_vs_scalar_points"] == pytest.approx(0.5)


def test_context_risk_gate_accepts_candidate_on_an_alternate_single_gpu() -> None:
    inputs = _inputs()
    for key in ("candidate_wiki", "candidate_c4", "candidate_six"):
        inputs[key]["physical_gpu"] = "4"
    inputs["selection_manifest"]["physical_gpu"] = "4"

    result = evaluate_gate0d1(**inputs, expected_physical_gpu="4")

    assert result["passed"]
    assert result["checks"]["candidate_and_scalar_wikitext_protocols"]


def test_cuda_headroom_guard_fails_before_unsafe_inference() -> None:
    class FakeCuda:
        @staticmethod
        def mem_get_info(_device):
            return int(1.5 * 1024**3), 80 * 1024**3

    class FakeTorch:
        cuda = FakeCuda()

    with pytest.raises(RuntimeError, match="another GPU workload may have started"):
        _require_cuda_headroom(FakeTorch, "cuda:0", stage="unit test")


def test_context_risk_gate_rejects_insufficient_arc_improvement() -> None:
    inputs = _inputs()
    inputs["candidate_six"] = copy.deepcopy(inputs["scalar_six"])
    result = evaluate_gate0d1(**inputs)
    assert not result["checks"]["arc_c_e_mean_gain_vs_scalar"]
    assert not result["passed"]


def test_context_risk_gate_rejects_unpaired_calibration_or_evaluation_inputs() -> None:
    inputs = _inputs()
    inputs["candidate_c4"]["segment_results"][0]["input_sha256"] = "f" * 64
    result = evaluate_gate0d1(**inputs)
    assert not result["checks"]["candidate_and_scalar_c4_hashes_match"]
    assert not result["passed"]


def test_context_risk_gate_rejects_unbalanced_groups_even_when_metrics_pass() -> None:
    inputs = _inputs()
    inputs["selection_manifest"]["group_labels"][0] = 1
    result = evaluate_gate0d1(**inputs)
    assert not result["checks"]["balanced_128_channel_groups"]
    assert not result["passed"]


def test_context_risk_gate_rejects_a_failed_full_quality_gate() -> None:
    inputs = _inputs()
    inputs["full_quality_gate"]["passed"] = False
    result = evaluate_gate0d1(**inputs)
    assert not result["checks"]["full_quality_gate_passed"]
    assert not result["passed"]
