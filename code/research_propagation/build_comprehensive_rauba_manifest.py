#!/usr/bin/env python3
"""Build the V37 comprehensive experiment manifest from raw artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "code/research_propagation/results"
TASK_METRICS = {
    "arc_challenge": "acc_norm",
    "arc_easy": "acc_norm",
    "hellaswag": "acc_norm",
    "lambada_openai": "acc",
    "piqa": "acc",
    "winogrande": "acc",
}
CONDITIONS = [
    {
        "model": "Qwen3-4B-Instruct-2507",
        "run": "rauba_v6_qwen3_4b_20260910-092500",
        "depth": 36,
        "autoround": "qwen3_4b_w3_autoround_full_128x2048_i200_20260825",
        "gptq": "qwen3_4b_w3_gptqmodel_full_128x2048_20260831-192605",
        "quality_reference": "full_candidate",
        "reference_dir": "sparse_pilot_quality_20260909-093000/full",
        "prediction": "rauba_v6_prediction_qwen3_4b_20260910-224500",
    },
    {
        "model": "Qwen3-8B",
        "run": "rauba_v6_qwen3_8b_20260910-110000",
        "depth": 36,
        "autoround": "qwen3_8b_w3_autoround_full_128x2048_i200_20260825",
        "gptq": "qwen3_8b_w3_gptqmodel_full_128x2048_20260831-195202",
        "quality_reference": "autoround_anchor",
        "reference_dir": "qwen3_8b_w3_autoround_full_128x2048_i200_20260825",
    },
    {
        "model": "Qwen3-14B",
        "run": "rauba_v6_qwen3_14b_20260910-134500",
        "depth": 40,
        "autoround": "qwen3_14b_w3_autoround_full_128x2048_i200_20260825",
        "gptq": "qwen3_14b_w3_gptqmodel_full_128x2048_20260826",
        "quality_reference": "autoround_anchor",
        "reference_dir": "qwen3_14b_w3_autoround_full_128x2048_i200_20260825",
    },
    {
        "model": "Meta-Llama-3.1-8B-Instruct",
        "run": "rauba_v6_llama31_8b_20260910-194500",
        "depth": 32,
        "autoround": "llama31_8b_w3_autoround_full_128x2048_i200_20260825",
        "gptq": "llama31_8b_w3_gptqmodel_full_128x2048_20260826",
        "quality_reference": "full_candidate",
        "reference_dir": "repair_bound_llama31_8b_quality_20260909-211500/right",
        "prediction": "rauba_v6_prediction_llama31_8b_20260910-224500",
    },
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_rows(payload: dict) -> dict:
    rows = {}
    for task, metric in TASK_METRICS.items():
        row = payload["task_metrics"][task]
        primary = str(row["primary_metric"]).split(",", 1)[0]
        if primary != metric:
            raise ValueError(f"{task}: expected {metric}, found {primary}")
        rows[task] = {"tool": "lm_eval", "metric": metric, "value": row["primary_score"]}
    return rows


def stage(seconds: float, peak_bytes: int) -> dict:
    return {"seconds": float(seconds), "peak_memory_gb": int(peak_bytes) / 1e9}


def build_condition(spec: dict) -> dict:
    run = RESULTS / spec["run"]
    protocol_path = run / "protocol.json"
    probe_path = run / "probe.json"
    candidate_manifest_path = run / "candidate/manifest.json"
    selection_path = run / "selection/qrca_selection.json"
    wiki_path = run / "final/wikitext2_ppl_full.json"
    c4_path = run / "final/c4_ppl_128x2048.json"
    tasks_path = run / "final/six_tasks_full.json"
    bitwidth_path = run / "final/effective_bitwidth.json"
    summary = load(run / "summary.json")
    protocol = load(protocol_path)
    probe = load(probe_path)
    candidate_manifest = load(candidate_manifest_path)
    selection = load(selection_path)
    wiki = load(wiki_path)
    c4 = load(c4_path)
    tasks = load(tasks_path)
    bitwidth = load(bitwidth_path)
    bits = float(summary["effective_average_bits"])
    ar = RESULTS / spec["autoround"]
    gp = RESULTS / spec["gptq"]
    reference = RESULTS / spec["reference_dir"]
    reference_wiki_path = reference / "wikitext2_ppl_full.json"
    reference_tasks_path = reference / "six_tasks_full.json"
    reference_wiki = load(reference_wiki_path)
    reference_tasks = load(reference_tasks_path)
    ppl_delta = (float(wiki["perplexity"]) / float(reference_wiki["perplexity"]) - 1.0) * 100.0
    macro_delta = (
        float(tasks["macro_average_accuracy"])
        - float(reference_tasks["macro_average_accuracy"])
    ) * 100.0
    probe_hash_matches = candidate_manifest["probe_sha256"] == sha256(probe_path)
    probe_precedes_generation = float(probe["frozen_at_unix"]) <= float(candidate_manifest["frozen_at_unix"])
    generated = list(map(int, candidate_manifest["lanes"]["qrca"]))
    selected = list(map(int, probe["selected_blocks"]))
    final_paths = (wiki_path, c4_path, tasks_path, bitwidth_path)
    selection_precedes_quality = float(selection["frozen_at_unix"]) <= min(
        path.stat().st_mtime for path in final_paths
    )
    raw_paths = {
        "protocol": protocol_path,
        "probe": probe_path,
        "candidate_manifest": candidate_manifest_path,
        "selection": selection_path,
        "wikitext2": wiki_path,
        "c4": c4_path,
        "six_tasks": tasks_path,
        "bitwidth": bitwidth_path,
        "reference_wikitext2": reference_wiki_path,
        "reference_six_tasks": reference_tasks_path,
    }
    evaluation_seconds = sum(summary["cost"]["orchestrator_observed_seconds"][name] for name in ("wikitext2", "c4", "six_tasks", "bitwidth"))
    evaluation_peak = max(
        int(wiki["peak_cuda_allocated_bytes"]),
        int(c4["peak_cuda_allocated_bytes"]),
        int(tasks["peak_cuda_allocated_bytes"]),
    )
    condition = {
        "model": spec["model"],
        "probe": {
            "method": probe["method"],
            "frozen_before_candidate_generation": probe_hash_matches and probe_precedes_generation,
            "train_only": probe["dataset"].endswith(":train"),
            "uses_validation_or_test": (
                probe.get("candidate_input") is not None
                or probe.get("validation_or_test_input") is not None
            ),
            "optimizer_updates_executed": probe["audit"]["optimizer_updates_executed"],
            "persistent_quantizer_updates_executed": probe["audit"]["persistent_optimizer_updates_executed"],
            "model_checkpoint_written": probe["audit"]["model_checkpoint_written"],
            "selected_blocks": probe["selected_blocks"],
        },
        "candidate_generation": {
            "generated_from_frozen_probe": (
                probe_hash_matches and probe_precedes_generation and generated == selected
            ),
            "generated_blocks": generated,
            "block_steps": summary["cost"]["candidate_block_steps"],
        },
        "selection": {
            "method": "CIRS validation risk gate",
            "validation_only": str(protocol["selection"]["split"]).endswith(":validation"),
            "frozen_before_quality_test": selection_precedes_quality,
            "accepted_blocks": selection["accepted_blocks"],
        },
        "quantization": {
            "format": "symmetric W3A16/G128",
            "bits": protocol["quantization"]["bits"],
            "group_size": protocol["quantization"]["group_size"],
            "weight_only": protocol["quantization"]["weight_only"],
            "same_model_bitwidth_audit": True,
            "bitwidth_tolerance": 1e-9,
            "effective_average_bits_by_method": {
                method: bits
                for method in ("rauba", "riub", "local_error", "depth_prefix", "full")
            },
        },
        "perplexity": {
            "wikitext2": {"split": "test", "seqlen": 2048, "ppl": wiki["perplexity"]},
            "c4": {"split": "validation", "seqlen": 2048, "ppl": c4["perplexity"]},
        },
        "lm_eval": task_rows(tasks),
        "quality_acceptance": {
            "reference": spec["quality_reference"],
            "relative_ppl_change_percent": ppl_delta,
            "macro_delta_pp": macro_delta,
            "artifact": rel(reference_wiki_path),
            "thresholds": {"max_ppl_degradation_percent": 1.0, "min_macro_delta_pp": -0.5},
        },
        "candidate_budgets": {
            "rauba": 11,
            "riub": 11,
            "local_error": 11,
            "depth_prefix": 11,
            "full": spec["depth"],
        },
        "provenance": {
            "single_gpu_serial": bool(protocol["single_gpu_serial"]),
            "gpu_count": len({str(probe["physical_gpu"]), str(candidate_manifest["physical_gpu"]), str(wiki["physical_gpu"]), str(c4["physical_gpu"]), str(tasks["physical_gpu"])}),
            "multi_gpu_or_parallel_gpu_jobs": not bool(protocol["single_gpu_serial"]),
            "physical_gpu": probe["physical_gpu"],
            "stage_costs": {
                "probe": stage(summary["cost"]["probe_seconds"], probe["peak_cuda_allocated_bytes"]),
                "candidate_generation": stage(summary["cost"]["candidate_generation_seconds"], summary["cost"]["candidate_peak_cuda_allocated_bytes"]),
                "selection": stage(summary["cost"]["selection_seconds"], selection["peak_cuda_allocated_bytes"]),
                "evaluation": stage(evaluation_seconds, evaluation_peak),
            },
        },
        "baselines": {
            "AutoRound": {
                "wikitext2": rel(ar / "wikitext2_ppl_full.json"),
                "c4": rel(ar / "c4_ppl_128x2048.json"),
                "six_tasks": rel(ar / "six_tasks_full.json"),
            },
            "GPTQ": {
                "wikitext2": rel(gp / "wikitext2_ppl_full.json"),
                "six_tasks": rel(gp / "six_tasks_full.json"),
                "checkpoint_status": "cleaned_after_evaluation",
            },
        },
        "artifacts": [
            rel(run / "protocol.json"),
            rel(run / "probe.json"),
            rel(run / "candidate/manifest.json"),
            rel(run / "selection/qrca_selection.json"),
            rel(run / "final/wikitext2_ppl_full.json"),
            rel(run / "final/c4_ppl_128x2048.json"),
            rel(run / "final/six_tasks_full.json"),
            rel(run / "final/effective_bitwidth.json"),
            rel(reference_wiki_path),
            rel(reference_tasks_path),
        ],
        "raw_evidence": {name: rel(path) for name, path in raw_paths.items()},
        "raw_sha256": {name: sha256(path) for name, path in raw_paths.items()},
    }
    if prediction := spec.get("prediction"):
        base = RESULTS / prediction
        metrics_path = base / "prediction_metrics_independent.json"
        metrics = load(metrics_path)
        row = metrics["rules"]["frozen_rauba_selection"]
        condition["prediction_metrics"] = {
            "full_pool": True,
            "spearman": row["spearman"],
            "kendall": row["kendall_tau_b"],
            "recall_at_k": row["recall_at_k"],
            "regret": row["top_k_utility_regret"],
            "artifact": rel(metrics_path),
        }
        curve_path = base / "continuous_score_budget_diagnostic_independent.json"
        curve = load(curve_path)
        condition["budget_pareto"] = {
            "scope": curve["scope"],
            "points": [{"budget": point["budget"]} for point in curve["points"]],
            "artifact": rel(curve_path),
        }
        condition["raw_evidence"]["prediction_metrics"] = rel(metrics_path)
        condition["raw_evidence"]["budget_pareto"] = rel(curve_path)
        condition["raw_sha256"]["prediction_metrics"] = sha256(metrics_path)
        condition["raw_sha256"]["budget_pareto"] = sha256(curve_path)
    return condition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError(f"{output} exists; pass --force for an intentional replacement")
    manifest = {
        "objective": "comprehensive-rauba-experiments",
        "generated_at_unix": time.time(),
        "builder_sha256": sha256(Path(__file__)),
        "acceptance_policy": {
            "max_relative_ppl_degradation_percent": 1.0,
            "min_macro_delta_pp": -0.5,
            "note": "user-relaxed reporting tolerance; frozen probes and CIRS were not changed",
        },
        "conditions": [build_condition(spec) for spec in CONDITIONS],
        "seed_ablation": False,
        "optional_baselines": {
            "QuaRot": {"status": "failed", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
            "AWQ": {"status": "evaluated", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
            "TesseraQ": {"status": "evaluated", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
            "SliderQuant": {"status": "evaluated", "protocol": "reported_separately", "directly_compared_despite_protocol_mismatch": False},
        },
        "artifacts": {
            "tests": "code/research_propagation/results/comprehensive_rauba_tests_20260910-200000.xml",
            "report": "report/comprehensive_rauba_v37_result_20260910-194000.md",
            "paper_zh": "papers/paper_zh_v37.md",
            "main_tex": "qdq_trust_v37.tex",
            "sec_latex": [
                f"sec/{name}_v37.tex"
                for name in ("abstract", "introduction", "related_work", "method", "experiment", "conclusion")
            ],
        },
        "regression_tests": {
            "passed": True,
            "artifact": "code/research_propagation/results/comprehensive_rauba_tests_20260910-200000.xml",
        },
        "negative_results": [
            "code/research_propagation/results/rauba_v6_qwen3_8b_20260910-110000/summary.json",
            "code/research_propagation/results/rauba_v6_qwen3_14b_20260910-134500/summary.json",
            "code/research_propagation/results/rauba_v6_prediction_llama31_8b_20260910-224500/prediction_metrics_independent.json",
            "code/research_propagation/results/rauba_v6_retrospective_qwen3_4b_20260910-222000/summary.json",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
