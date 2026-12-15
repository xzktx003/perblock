import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from research_propagation.evaluate_comprehensive_rauba_goal import evaluate


MODELS = [
    "Qwen3-4B-Instruct",
    "Qwen3-8B-Instruct",
    "Qwen3-14B-Instruct",
    "Meta-Llama-3.1-8B-Instruct",
]


def touch(root: Path, name: str) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("evidence\n")
    return name


def write_json(root: Path, name: str, payload: dict) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return name


def digest(root: Path, name: str) -> str:
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


def condition(root: Path, model: str, representative: bool) -> dict:
    evidence = touch(root, f"code/research_propagation/results/{model}/raw.json")
    pareto = write_json(
        root,
        f"code/research_propagation/results/{model}/pareto.json",
        {
            "scope": "offline post-generation continuous-score diagnostic; not frozen RAUBA 10+1",
            "points": [{"budget": 4}, {"budget": 8}],
        },
    )
    prediction = touch(root, f"code/research_propagation/results/{model}/prediction.json")
    row = {
        "model": model,
        "probe": {
            "method": "RAUBA reachable acquisition v5",
            "frozen_before_candidate_generation": True,
            "train_only": True,
            "uses_validation_or_test": False,
            "optimizer_updates_executed": 0,
            "persistent_quantizer_updates_executed": 0,
            "model_checkpoint_written": False,
            "selected_blocks": [0, 1, 2, 3],
        },
        "candidate_generation": {
            "generated_from_frozen_probe": True,
            "generated_blocks": [0, 1, 2, 3],
        },
        "selection": {
            "method": "CIRS validation risk gate",
            "validation_only": True,
            "frozen_before_quality_test": True,
            "accepted_blocks": [],
        },
        "quantization": {
            "format": "symmetric W3A16",
            "bits": 3,
            "group_size": 128,
            "weight_only": True,
            "same_model_bitwidth_audit": True,
            "bitwidth_tolerance": 1e-9,
            "effective_average_bits_by_method": {
                "rauba": 4.5,
                "full": 4.5,
                "riub": 4.5,
                "local_error": 4.5,
                "depth_prefix": 4.5,
            },
        },
        "perplexity": {
            "wikitext2": {"split": "test", "seqlen": 2048, "ppl": 8.0},
            "c4": {"split": "validation", "seqlen": 2048, "ppl": 11.0},
        },
        "lm_eval": {
            "arc_challenge": {"tool": "lm_eval", "metric": "acc_norm", "value": 0.3},
            "arc_easy": {"tool": "lm_eval", "metric": "acc_norm", "value": 0.5},
            "hellaswag": {"tool": "lm_eval", "metric": "acc_norm", "value": 0.7},
            "lambada_openai": {"tool": "lm_eval", "metric": "acc", "value": 0.6},
            "piqa": {"tool": "lm_eval", "metric": "acc", "value": 0.7},
            "winogrande": {"tool": "lm_eval", "metric": "acc", "value": 0.7},
        },
        "quality_acceptance": {
            "reference": "full_candidate",
            "relative_ppl_change_percent": 0.8,
            "macro_delta_pp": -0.4,
            "artifact": evidence,
        },
        "candidate_budgets": {
            "rauba": 12,
            "full": 36,
            "riub": 12,
            "local_error": 12,
            "depth_prefix": 12,
        },
        "provenance": {
            "single_gpu_serial": True,
            "gpu_count": 1,
            "multi_gpu_or_parallel_gpu_jobs": False,
            "stage_costs": {
                "probe": {"seconds": 1.0, "peak_memory_gb": 10.0},
                "candidate_generation": {"seconds": 2.0, "peak_memory_gb": 11.0},
                "selection": {"seconds": 3.0, "peak_memory_gb": 12.0},
                "evaluation": {"seconds": 4.0, "peak_memory_gb": 13.0},
            },
        },
        "baselines": {
            "GPTQ": {"artifact": evidence},
            "AutoRound": {"artifact": evidence},
        },
        "artifacts": [evidence],
    }
    raw_root = f"code/research_propagation/results/{model}/raw"
    raw_payloads = {
        "protocol": {
            "selection": {"split": "wikitext2:validation"},
            "quantization": {"bits": 3, "group_size": 128},
            "single_gpu_serial": True,
        },
        "probe": {
            "candidate_input": None,
            "validation_or_test_input": None,
            "dataset": "wikitext-2-raw-v1:train",
            "selected_blocks": [0, 1, 2, 3],
            "frozen_at_unix": 1,
            "audit": {
                "optimizer_updates_executed": 0,
                "persistent_optimizer_updates_executed": 0,
                "model_checkpoint_written": False,
            },
        },
        "selection": {"accepted_blocks": [], "frozen_at_unix": 3},
        "wikitext2": {"perplexity": 8.0, "seqlen": 2048},
        "c4": {"perplexity": 11.0, "seqlen": 2048},
        "six_tasks": {
            "macro_average_accuracy": (0.3 + 0.5 + 0.7 + 0.6 + 0.7 + 0.7) / 6,
            "task_metrics": {
                task: {"primary_score": value}
                for task, value in {
                    "arc_challenge": 0.3,
                    "arc_easy": 0.5,
                    "hellaswag": 0.7,
                    "lambada_openai": 0.6,
                    "piqa": 0.7,
                    "winogrande": 0.7,
                }.items()
            },
        },
        "bitwidth": {"algorithmic": {"effective_average_bits": 4.5}},
        "reference_wikitext2": {"perplexity": 8.0 / 1.008, "seqlen": 2048},
        "reference_six_tasks": {
            "macro_average_accuracy": (0.3 + 0.5 + 0.7 + 0.6 + 0.7 + 0.7) / 6 + 0.004
        },
    }
    raw_paths = {
        name: write_json(root, f"{raw_root}/{name}.json", payload)
        for name, payload in raw_payloads.items()
    }
    probe_hash = digest(root, raw_paths["probe"])
    raw_payloads["candidate_manifest"] = {
        "probe_sha256": probe_hash,
        "frozen_at_unix": 2,
        "lanes": {"qrca": [0, 1, 2, 3]},
    }
    raw_paths["candidate_manifest"] = write_json(
        root,
        f"{raw_root}/candidate_manifest.json",
        raw_payloads["candidate_manifest"],
    )
    row["raw_evidence"] = raw_paths
    row["raw_sha256"] = {name: digest(root, path) for name, path in raw_paths.items()}
    if representative:
        row["budget_pareto"] = {
            "scope": "offline post-generation continuous-score diagnostic; not frozen RAUBA 10+1",
            "points": [{"budget": 4}, {"budget": 8}],
            "artifact": pareto,
        }
        row["prediction_metrics"] = {
            "full_pool": True,
            "spearman": 0.5,
            "kendall": 0.4,
            "recall_at_k": 0.8,
            "regret": 0.1,
            "artifact": prediction,
        }
        row["raw_evidence"]["budget_pareto"] = pareto
        row["raw_sha256"]["budget_pareto"] = digest(root, pareto)
    return row


def manifest(root: Path) -> dict:
    sec = [
        touch(root, f"sec/{name}.tex")
        for name in ("abstract", "introduction", "related_work", "method", "experiment", "conclusion")
    ]
    return {
        "objective": "comprehensive-rauba-experiments",
        "conditions": [condition(root, model, i < 2) for i, model in enumerate(MODELS)],
        "optional_baselines": {
            "QuaRot": {"status": "reported_separately", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
            "AWQ": {"status": "unavailable", "protocol": "not_applicable", "directly_compared_despite_protocol_mismatch": False},
            "TesseraQ": {"status": "evaluated", "protocol": "same_protocol", "directly_compared_despite_protocol_mismatch": False},
            "SliderQuant": {"status": "failed", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
        },
        "artifacts": {
            "tests": touch(root, "code/research_propagation/results/regression_tests.json"),
            "report": touch(root, "report/comprehensive_rauba_v37_result_20260910-123000.md"),
            "paper_zh": touch(root, "papers/paper_zh_v37.md"),
            "main_tex": touch(root, "rauba_v37.tex"),
            "sec_latex": sec,
        },
        "regression_tests": {
            "passed": True,
            "artifact": touch(root, "code/research_propagation/results/test_audit.json"),
        },
        "negative_results": [touch(root, "code/research_propagation/results/negative/failed_local_error.json")],
    }


def test_complete_manifest_passes(tmp_path):
    result = evaluate(manifest(tmp_path), tmp_path)
    assert result["passed"]
    assert result["global_checks"]["four_required_models"]
    assert result["global_checks"]["two_pareto_prediction_models"]


def test_missing_required_model_fails(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][2]["model"] = "Qwen3-32B-Instruct"
    result = evaluate(payload, tmp_path)
    assert not result["passed"]
    assert "qwen3-14b" in "\n".join(result["failures"])


def test_probe_and_quality_protocols_fail_closed(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][0]["probe"]["uses_validation_or_test"] = True
    payload["conditions"][0]["perplexity"]["c4"]["split"] = "test"
    del payload["conditions"][0]["lm_eval"]["piqa"]
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "probe" in failures
    assert "C4 validation PPL" in failures
    assert "six lm_eval" in failures


def test_relaxed_quality_tolerance_is_explicit_and_fail_closed(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][0]["quality_acceptance"]["relative_ppl_change_percent"] = 1.01
    payload["conditions"][1]["quality_acceptance"]["macro_delta_pp"] = -0.51
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "relaxed quality tolerance" in failures


def test_budget_bitwidth_and_gpu_provenance_are_required(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][1]["candidate_budgets"]["local_error"] = 11
    payload["conditions"][1]["quantization"]["effective_average_bits_by_method"]["riub"] = 4.6
    payload["conditions"][1]["provenance"]["gpu_count"] = 2
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "candidate budgets" in failures
    assert "bitwidths" in failures
    assert "single-GPU" in failures


def test_negative_rank_correlation_is_a_valid_reported_result(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][0]["prediction_metrics"]["spearman"] = -0.25
    payload["conditions"][0]["prediction_metrics"]["kendall"] = -0.1
    result = evaluate(payload, tmp_path)
    assert result["passed"]


def test_raw_artifact_hash_tampering_is_rejected(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][0]["raw_sha256"]["probe"] = "0" * 64
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "hashed raw artifacts" in failures


def test_two_representative_pareto_prediction_models_are_required(tmp_path):
    payload = manifest(tmp_path)
    del payload["conditions"][1]["prediction_metrics"]["kendall"]
    result = evaluate(payload, tmp_path)
    assert not result["passed"]
    assert "at least two representative" in "\n".join(result["failures"])


def test_budget_curve_cannot_masquerade_as_frozen_rauba_rule(tmp_path):
    payload = manifest(tmp_path)
    row = payload["conditions"][0]
    artifact = tmp_path / row["budget_pareto"]["artifact"]
    curve = json.loads(artifact.read_text())
    curve["scope"] = "offline post-generation acquisition diagnostic"
    artifact.write_text(json.dumps(curve))
    row["budget_pareto"]["scope"] = curve["scope"]
    row["raw_sha256"]["budget_pareto"] = digest(tmp_path, row["budget_pareto"]["artifact"])
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "continuous-score diagnostic" in failures


def test_seed_ablation_and_protocol_conflation_fail(tmp_path):
    payload = manifest(tmp_path)
    payload["seed_ablation"] = {"seeds": [1, 2, 3]}
    payload["optional_baselines"]["AWQ"]["directly_compared_despite_protocol_mismatch"] = True
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "seed ablation" in failures
    assert "protocol-conflated" in failures


def test_artifact_presence_and_dated_report_are_checked(tmp_path):
    payload = manifest(tmp_path)
    payload["artifacts"]["report"] = touch(tmp_path, "report/comprehensive_rauba_v37_result.md")
    payload["negative_results"] = ["code/research_propagation/results/missing.json"]
    result = evaluate(payload, tmp_path)
    failures = "\n".join(result["failures"])
    assert not result["passed"]
    assert "date-time stamp" in failures
    assert "negative result" in failures


def test_cli_returns_nonzero_on_failure(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"] = []
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload))
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "research_propagation.evaluate_comprehensive_rauba_goal",
            "--manifest",
            str(manifest_path),
            "--root",
            str(tmp_path),
        ],
        text=True,
        capture_output=True,
        env={"PYTHONPATH": "code"},
        cwd=Path(__file__).resolve().parents[3],
    )
    assert completed.returncode == 1
    assert "passed" in completed.stdout


def test_input_manifest_is_not_mutated(tmp_path):
    payload = manifest(tmp_path)
    original = deepcopy(payload)
    evaluate(payload, tmp_path)
    assert payload == original


def test_malformed_condition_returns_structured_failure(tmp_path):
    payload = manifest(tmp_path)
    payload["conditions"][0]["perplexity"]["wikitext2"]["ppl"] = "not-a-number"
    result = evaluate(payload, tmp_path)
    assert not result["passed"]
    assert "malformed condition evidence" in "\n".join(result["failures"])
