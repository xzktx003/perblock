from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_tfqc_tied_global_perm_full_quality_gate0b4_20260918_174407 import (  # noqa: E402
    EXPECTED_EXAMPLES,
    EXPECTED_PRIMARY_METRICS,
    EXPECTED_TASKS,
    evaluate_full_quality_pair,
)


def _ppl(dataset: str, value: float, *, segments: int, physical_gpu: str = "1") -> dict[str, object]:
    return {
        "dataset": dataset,
        "seqlen": 2048,
        "segments": segments,
        "tokens": segments * 2047,
        "perplexity": value,
        "dtype": "bfloat16",
        "loader": "transformers",
        "physical_gpu": physical_gpu,
        "segment_results": [
            {
                "segment": index,
                "tokens": 2047,
                "input_sha256": f"{index:064x}",
            }
            for index in range(segments)
        ],
    }


def _six(scores: dict[str, float] | None = None, *, physical_gpu: str = "1") -> dict[str, object]:
    values = scores or {task: 0.60 for task in EXPECTED_TASKS}
    task_metrics = {
        task: {
            "primary_metric": EXPECTED_PRIMARY_METRICS[task],
            "primary_score": values[task],
            "num_examples": EXPECTED_EXAMPLES[task],
        }
        for task in EXPECTED_TASKS
    }
    return {
        "tasks": list(EXPECTED_TASKS),
        "complete": True,
        "loader": "transformers",
        "dtype": "bfloat16",
        "batch_size": 8,
        "physical_gpu": physical_gpu,
        "task_metrics": task_metrics,
        "macro_average_accuracy": sum(values.values()) / len(values),
    }


def _audit(path: str, bits: float = 4.399382260258951) -> dict[str, object]:
    return {
        "assumptions": {"weight_bits": 3, "group_size": 128},
        "packed_checkpoint": {
            "path": str(Path(path).resolve()),
            "effective_average_bits": bits,
        },
    }


def _evaluate() -> dict[str, object]:
    baseline_model = "/tmp/full-quality-baseline"
    candidate_model = "/tmp/full-quality-candidate"
    return evaluate_full_quality_pair(
        baseline_wiki=_ppl("wikitext-2-raw-v1:test", 9.3, segments=120),
        candidate_wiki=_ppl("wikitext-2-raw-v1:test", 9.32, segments=120),
        baseline_c4=_ppl("allenai/c4:validation", 10.0, segments=128),
        candidate_c4=_ppl("allenai/c4:validation", 10.03, segments=128),
        baseline_six=_six(),
        candidate_six=_six(),
        baseline_audit=_audit(baseline_model),
        candidate_audit=_audit(candidate_model),
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )


def test_full_quality_gate_passes_for_aligned_matched_pair() -> None:
    result = _evaluate()

    assert result["passed"] is True
    assert result["checks"]["wikitext2_test_input_hashes_match"] is True
    assert result["checks"]["c4_validation_input_hashes_match"] is True
    assert result["checks"]["packed_effective_bpw_gap_within_limit"] is True


def test_full_quality_gate_allows_baseline_and_candidate_on_separate_single_gpus() -> None:
    baseline_model = "/tmp/full-quality-baseline"
    candidate_model = "/tmp/full-quality-candidate"
    result = evaluate_full_quality_pair(
        baseline_wiki=_ppl("wikitext-2-raw-v1:test", 9.3, segments=120),
        candidate_wiki=_ppl("wikitext-2-raw-v1:test", 9.32, segments=120, physical_gpu="4"),
        baseline_c4=_ppl("allenai/c4:validation", 10.0, segments=128),
        candidate_c4=_ppl("allenai/c4:validation", 10.03, segments=128, physical_gpu="4"),
        baseline_six=_six(),
        candidate_six=_six(physical_gpu="4"),
        baseline_audit=_audit(baseline_model),
        candidate_audit=_audit(candidate_model),
        baseline_model=baseline_model,
        candidate_model=candidate_model,
        candidate_physical_gpu="4",
    )

    assert result["passed"]
    assert result["checks"]["candidate_full_wikitext2_test_protocol"]
    assert result["checks"]["candidate_six_tasks_complete"]


def test_gate_fails_when_ppl_windows_are_not_identical() -> None:
    result = _evaluate()
    candidate = _ppl("wikitext-2-raw-v1:test", 9.32, segments=120)
    candidate["segment_results"][0]["input_sha256"] = "f" * 64  # type: ignore[index]
    baseline_model = "/tmp/full-quality-baseline"
    candidate_model = "/tmp/full-quality-candidate"
    failed = evaluate_full_quality_pair(
        baseline_wiki=_ppl("wikitext-2-raw-v1:test", 9.3, segments=120),
        candidate_wiki=candidate,
        baseline_c4=_ppl("allenai/c4:validation", 10.0, segments=128),
        candidate_c4=_ppl("allenai/c4:validation", 10.03, segments=128),
        baseline_six=_six(),
        candidate_six=_six(),
        baseline_audit=_audit(baseline_model),
        candidate_audit=_audit(candidate_model),
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )

    assert result["passed"] is True
    assert failed["passed"] is False
    assert failed["checks"]["wikitext2_test_input_hashes_match"] is False


def test_gate_fails_for_bitwidth_mismatch_or_excessive_accuracy_drop() -> None:
    baseline_model = "/tmp/full-quality-baseline"
    candidate_model = "/tmp/full-quality-candidate"
    candidate_scores = {task: 0.60 for task in EXPECTED_TASKS}
    candidate_scores["arc_challenge"] -= 0.025
    failed = evaluate_full_quality_pair(
        baseline_wiki=_ppl("wikitext-2-raw-v1:test", 9.3, segments=120),
        candidate_wiki=_ppl("wikitext-2-raw-v1:test", 9.32, segments=120),
        baseline_c4=_ppl("allenai/c4:validation", 10.0, segments=128),
        candidate_c4=_ppl("allenai/c4:validation", 10.03, segments=128),
        baseline_six=_six(),
        candidate_six=_six(candidate_scores),
        baseline_audit=_audit(baseline_model),
        candidate_audit=_audit(candidate_model, bits=4.50),
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )

    assert failed["passed"] is False
    assert failed["checks"]["packed_effective_bpw_gap_within_limit"] is False
    assert failed["checks"]["every_task_drop_within_limit"] is False


def test_gate_fails_when_six_task_result_is_incomplete_or_not_full_sampled() -> None:
    baseline_model = "/tmp/full-quality-baseline"
    candidate_model = "/tmp/full-quality-candidate"
    candidate_six = copy.deepcopy(_six())
    candidate_six["task_metrics"]["hellaswag"]["num_examples"] -= 1  # type: ignore[index]
    failed = evaluate_full_quality_pair(
        baseline_wiki=_ppl("wikitext-2-raw-v1:test", 9.3, segments=120),
        candidate_wiki=_ppl("wikitext-2-raw-v1:test", 9.32, segments=120),
        baseline_c4=_ppl("allenai/c4:validation", 10.0, segments=128),
        candidate_c4=_ppl("allenai/c4:validation", 10.03, segments=128),
        baseline_six=_six(),
        candidate_six=candidate_six,
        baseline_audit=_audit(baseline_model),
        candidate_audit=_audit(candidate_model),
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )

    assert failed["passed"] is False
    assert failed["checks"]["candidate_six_tasks_complete"] is False
    assert failed["checks"]["six_task_examples_and_metrics_match"] is False
