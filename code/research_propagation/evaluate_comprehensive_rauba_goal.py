#!/usr/bin/env python3
"""Fail-closed evaluator for the comprehensive RAUBA experiment goal.

The evaluator consumes a JSON manifest and checks provenance/artifact metadata
only.  It never loads models, never invokes lm-eval, and never touches GPUs.
Experimental runs must write their raw evidence elsewhere and point this
manifest at those immutable artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


REQUIRED_MODELS = {
    "qwen3-4b": ("qwen3", "4b"),
    "qwen3-8b": ("qwen3", "8b"),
    "qwen3-14b": ("qwen3", "14b"),
    "llama-3.1-8b": ("llama", "3.1", "8b"),
}
REQUIRED_TASKS = {
    "arc_challenge": "acc_norm",
    "arc_easy": "acc_norm",
    "hellaswag": "acc_norm",
    "lambada_openai": "acc",
    "piqa": "acc",
    "winogrande": "acc",
}
TASK_ALIASES = {
    "arc_challenge": ("arc_challenge", "arc-c", "arc_c", "arc challenge"),
    "arc_easy": ("arc_easy", "arc-e", "arc_e", "arc easy"),
    "hellaswag": ("hellaswag", "hella_swag"),
    "lambada_openai": ("lambada_openai", "lambada"),
    "piqa": ("piqa",),
    "winogrande": ("winogrande", "wino_grande"),
}
MATCHED_BUDGET_METHODS = {
    "rauba",
    "riub",
    "local_error",
    "depth_prefix",
}
BITWIDTH_METHODS = MATCHED_BUDGET_METHODS | {"full"}
STRONG_BASELINES = {"gptq", "autoround"}
OPTIONAL_BASELINES = {"quarot", "awq", "tesseraq", "sliderquant"}
PREDICTION_METRICS = {"spearman", "kendall", "recall_at_k", "regret"}
DATED_ARTIFACT = re.compile(r"\d{8}-\d{6}")
MAX_RELATIVE_PPL_DEGRADATION_PERCENT = 1.0
MIN_MACRO_DELTA_PP = -0.5


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def finite_number(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-")


def model_bucket(model: str) -> str | None:
    slug = slugify(model)
    if re.search(r"qwen3.*(?:^|-|_)4b(?:$|-|_)", slug):
        return "qwen3-4b"
    if re.search(r"qwen3.*(?:^|-|_)8b(?:$|-|_)", slug):
        return "qwen3-8b"
    if re.search(r"qwen3.*(?:^|-|_)14b(?:$|-|_)", slug):
        return "qwen3-14b"
    if re.search(r"llama.*3\.1.*(?:^|-|_)8b(?:$|-|_)", slug):
        return "llama-3.1-8b"
    return None


def path_present(root: Path, value: Any) -> bool:
    return isinstance(value, str) and resolve(root, value).is_file() and resolve(root, value).stat().st_size > 0


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left: Any, right: Any, *, tolerance: float = 1e-9) -> bool:
    return math.isclose(finite_number(left), finite_number(right), rel_tol=tolerance, abs_tol=tolerance)


def mapping_get_alias(mapping: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    normalized = {slugify(str(key)).replace("-", "_"): value for key, value in mapping.items()}
    for alias in aliases:
        key = slugify(alias).replace("-", "_")
        if key in normalized:
            return normalized[key]
    return None


def add_check(checks: dict[str, bool], failures: list[str], name: str, passed: bool, message: str) -> None:
    checks[name] = bool(passed)
    if not passed:
        failures.append(message)


def evaluate_condition(condition: Mapping[str, Any], root: Path) -> dict[str, Any]:
    model = str(condition.get("model", "<missing>"))
    failures: list[str] = []
    checks: dict[str, bool] = {}

    bucket = model_bucket(model)
    add_check(checks, failures, "required_model_identity", bucket is not None, f"{model}: not one of the four required model families")

    probe = condition.get("probe", {})
    add_check(
        checks,
        failures,
        "probe_is_frozen_train_only",
        isinstance(probe, Mapping)
        and bool(probe.get("frozen_before_candidate_generation"))
        and bool(probe.get("train_only"))
        and not bool(probe.get("uses_validation_or_test"))
        and int(probe.get("optimizer_updates_executed", 1)) == 0
        and int(probe.get("persistent_quantizer_updates_executed", 1)) == 0
        and not bool(probe.get("model_checkpoint_written")),
        f"{model}: RAUBA probe is not frozen train-only zero-update provenance",
    )
    add_check(
        checks,
        failures,
        "probe_method_rauba_reachable",
        isinstance(probe, Mapping)
        and "rauba" in slugify(str(probe.get("method", "")))
        and "reachab" in slugify(str(probe.get("method", ""))),
        f"{model}: probe method does not identify RAUBA reachable acquisition",
    )
    selected = probe.get("selected_blocks", [])
    generation = condition.get("candidate_generation", {})
    generated = generation.get("generated_blocks", []) if isinstance(generation, Mapping) else []
    add_check(
        checks,
        failures,
        "generated_scope_matches_frozen_probe",
        isinstance(selected, list)
        and isinstance(generated, list)
        and sorted(map(int, selected)) == sorted(map(int, generated))
        and len(generated) > 0
        and bool(generation.get("generated_from_frozen_probe")),
        f"{model}: generated candidate scope is not bound to the frozen RAUBA probe",
    )

    selection = condition.get("selection", {})
    add_check(
        checks,
        failures,
        "cirs_selection_frozen_before_quality",
        isinstance(selection, Mapping)
        and "cirs" in slugify(str(selection.get("method", "")))
        and bool(selection.get("frozen_before_quality_test"))
        and bool(selection.get("validation_only")),
        f"{model}: CIRS selection was not validation-only and frozen before quality tests",
    )

    quant = condition.get("quantization", {})
    add_check(
        checks,
        failures,
        "w3_g128_format",
        isinstance(quant, Mapping)
        and int(quant.get("bits", -1)) == 3
        and int(quant.get("group_size", -1)) == 128
        and bool(quant.get("weight_only", True))
        and "w3" in slugify(str(quant.get("format", "w3"))),
        f"{model}: quantization is not W3/G128",
    )
    bitwidth_by_method = quant.get("effective_average_bits_by_method", {}) if isinstance(quant, Mapping) else {}
    bit_methods = set(bitwidth_by_method) if isinstance(bitwidth_by_method, Mapping) else set()
    bit_values = []
    if BITWIDTH_METHODS <= bit_methods:
        bit_values = [finite_number(bitwidth_by_method[name]) for name in BITWIDTH_METHODS]
    add_check(
        checks,
        failures,
        "same_model_bitwidth_audited_and_matched",
        BITWIDTH_METHODS <= bit_methods
        and bool(quant.get("same_model_bitwidth_audit"))
        and bit_values
        and max(bit_values) - min(bit_values) <= float(quant.get("bitwidth_tolerance", 1e-6)),
        f"{model}: same-model effective bitwidths are missing, unaudited, or unmatched",
    )

    perplexity = condition.get("perplexity", {})
    wiki = perplexity.get("wikitext2", {}) if isinstance(perplexity, Mapping) else {}
    c4 = perplexity.get("c4", {}) if isinstance(perplexity, Mapping) else {}
    add_check(
        checks,
        failures,
        "wikitext2_test_ppl_seqlen2048",
        isinstance(wiki, Mapping)
        and str(wiki.get("split", "")).lower() == "test"
        and int(wiki.get("seqlen", -1)) == 2048
        and finite_number(wiki.get("ppl")) > 0,
        f"{model}: WikiText-2 test PPL at seqlen 2048 is missing",
    )
    add_check(
        checks,
        failures,
        "c4_validation_ppl_seqlen2048",
        isinstance(c4, Mapping)
        and str(c4.get("split", "")).lower() == "validation"
        and int(c4.get("seqlen", -1)) == 2048
        and finite_number(c4.get("ppl")) > 0,
        f"{model}: C4 validation PPL at seqlen 2048 is missing",
    )

    tasks = condition.get("lm_eval", {})
    task_ok = isinstance(tasks, Mapping)
    if task_ok:
        for task, metric in REQUIRED_TASKS.items():
            row = mapping_get_alias(tasks, TASK_ALIASES[task])
            task_ok = (
                task_ok
                and isinstance(row, Mapping)
                and row.get("metric") == metric
                and finite_number(row.get("value")) >= 0
                and str(row.get("tool", "lm_eval")).lower() == "lm_eval"
            )
    add_check(checks, failures, "six_lm_eval_tasks_complete", task_ok, f"{model}: required six lm_eval tasks are incomplete or use wrong metrics")

    quality = condition.get("quality_acceptance", {})
    reference = quality.get("reference") if isinstance(quality, Mapping) else None
    ppl_delta = quality.get("relative_ppl_change_percent") if isinstance(quality, Mapping) else None
    macro_delta = quality.get("macro_delta_pp") if isinstance(quality, Mapping) else None
    quality_ok = (
        reference in {"full_candidate", "autoround_anchor"}
        and finite_number(ppl_delta) <= MAX_RELATIVE_PPL_DEGRADATION_PERCENT
        and finite_number(macro_delta) >= MIN_MACRO_DELTA_PP
        and bool(quality.get("artifact") and path_present(root, quality.get("artifact")))
    )
    add_check(
        checks,
        failures,
        "relaxed_quality_acceptance",
        quality_ok,
        f"{model}: exceeds relaxed quality tolerance (+1.0% PPL or -0.5pp macro) or lacks evidence",
    )

    raw = condition.get("raw_evidence", {})
    raw_hashes = condition.get("raw_sha256", {})
    required_raw = {
        "protocol",
        "probe",
        "candidate_manifest",
        "selection",
        "wikitext2",
        "c4",
        "six_tasks",
        "bitwidth",
        "reference_wikitext2",
        "reference_six_tasks",
    }
    raw_ok = (
        isinstance(raw, Mapping)
        and isinstance(raw_hashes, Mapping)
        and required_raw <= set(raw)
        and required_raw <= set(raw_hashes)
    )
    if raw_ok:
        paths = {name: resolve(root, raw[name]) for name in required_raw}
        raw_ok = all(path.is_file() and file_sha256(path) == raw_hashes[name] for name, path in paths.items())
    if raw_ok:
        raw_protocol = load_json(paths["protocol"])
        raw_probe = load_json(paths["probe"])
        raw_candidate = load_json(paths["candidate_manifest"])
        raw_selection = load_json(paths["selection"])
        raw_wiki = load_json(paths["wikitext2"])
        raw_c4 = load_json(paths["c4"])
        raw_tasks = load_json(paths["six_tasks"])
        raw_bits = load_json(paths["bitwidth"])
        raw_ref_wiki = load_json(paths["reference_wikitext2"])
        raw_ref_tasks = load_json(paths["reference_six_tasks"])
        probe_hash = file_sha256(paths["probe"])
        raw_generated = list(map(int, raw_candidate["lanes"]["qrca"]))
        raw_selected = list(map(int, raw_probe["selected_blocks"]))
        expected_ppl_delta = (
            finite_number(raw_wiki["perplexity"])
            / finite_number(raw_ref_wiki["perplexity"])
            - 1.0
        ) * 100.0
        expected_macro_delta = (
            finite_number(raw_tasks["macro_average_accuracy"])
            - finite_number(raw_ref_tasks["macro_average_accuracy"])
        ) * 100.0
        raw_task_ok = True
        for task in REQUIRED_TASKS:
            manifest_task = mapping_get_alias(tasks, TASK_ALIASES[task])
            raw_task_ok = raw_task_ok and isinstance(manifest_task, Mapping)
            if isinstance(manifest_task, Mapping):
                raw_task_ok = raw_task_ok and close(
                    manifest_task.get("value"),
                    raw_tasks["task_metrics"][task]["primary_score"],
                )
        raw_ok = (
            raw_probe.get("candidate_input") is None
            and raw_probe.get("validation_or_test_input") is None
            and str(raw_probe.get("dataset", "")).endswith(":train")
            and raw_probe["audit"]["optimizer_updates_executed"] == probe.get("optimizer_updates_executed")
            and raw_probe["audit"]["persistent_optimizer_updates_executed"] == probe.get("persistent_quantizer_updates_executed")
            and raw_probe["audit"]["model_checkpoint_written"] == probe.get("model_checkpoint_written")
            and raw_candidate["probe_sha256"] == probe_hash
            and finite_number(raw_probe["frozen_at_unix"]) <= finite_number(raw_candidate["frozen_at_unix"])
            and raw_generated == raw_selected
            and raw_generated == list(map(int, generated))
            and list(map(int, raw_selection["accepted_blocks"])) == list(map(int, selection.get("accepted_blocks", [])))
            and str(raw_protocol["selection"]["split"]).endswith(":validation")
            and finite_number(raw_selection["frozen_at_unix"]) <= min(paths[name].stat().st_mtime for name in ("wikitext2", "c4", "six_tasks", "bitwidth"))
            and int(raw_protocol["quantization"]["bits"]) == int(quant.get("bits"))
            and int(raw_protocol["quantization"]["group_size"]) == int(quant.get("group_size"))
            and bool(raw_protocol["single_gpu_serial"])
            and close(raw_wiki["perplexity"], wiki["ppl"])
            and close(raw_c4["perplexity"], c4["ppl"])
            and int(raw_wiki["seqlen"]) == 2048
            and int(raw_c4["seqlen"]) == 2048
            and close(raw_bits["algorithmic"]["effective_average_bits"], bitwidth_by_method["rauba"])
            and close(expected_ppl_delta, ppl_delta)
            and close(expected_macro_delta, macro_delta)
            and raw_task_ok
        )
    add_check(
        checks,
        failures,
        "raw_artifact_cross_checks",
        raw_ok,
        f"{model}: manifest assertions do not reproduce from hashed raw artifacts",
    )

    budgets = condition.get("candidate_budgets", {})
    budget_values = []
    if isinstance(budgets, Mapping) and MATCHED_BUDGET_METHODS <= set(budgets):
        budget_values = [int(budgets[name]) for name in MATCHED_BUDGET_METHODS]
    add_check(
        checks,
        failures,
        "matched_candidate_budgets",
        bool(budget_values) and min(budget_values) > 0 and len(set(budget_values)) == 1,
        f"{model}: RAUBA/RIUB/local-error/depth-prefix candidate budgets are not matched",
    )
    add_check(
        checks,
        failures,
        "full_pool_covers_matched_budget",
        isinstance(budgets, Mapping)
        and "full" in budgets
        and bool(budget_values)
        and int(budgets["full"]) >= max(budget_values),
        f"{model}: full candidate pool is smaller than the matched acquisition budget",
    )

    provenance = condition.get("provenance", {})
    stages = provenance.get("stage_costs", {}) if isinstance(provenance, Mapping) else {}
    stage_ok = isinstance(stages, Mapping) and bool(stages)
    for name, row in stages.items() if isinstance(stages, Mapping) else []:
        stage_ok = stage_ok and isinstance(row, Mapping) and finite_number(row.get("seconds")) >= 0 and finite_number(row.get("peak_memory_gb")) >= 0
    add_check(
        checks,
        failures,
        "single_gpu_serial_cost_memory_provenance",
        isinstance(provenance, Mapping)
        and bool(provenance.get("single_gpu_serial"))
        and int(provenance.get("gpu_count", 0)) == 1
        and not bool(provenance.get("multi_gpu_or_parallel_gpu_jobs"))
        and stage_ok,
        f"{model}: single-GPU serial stage-cost/peak-memory provenance is incomplete",
    )

    baselines = condition.get("baselines", {})
    baseline_slugs = [slugify(str(key)) for key in baselines] if isinstance(baselines, Mapping) else []
    baseline_ok = all(any(required in slug for slug in baseline_slugs) for required in STRONG_BASELINES)
    add_check(checks, failures, "gptq_and_autoround_baselines", baseline_ok, f"{model}: GPTQ and AutoRound baselines are not both present")

    artifacts = condition.get("artifacts", [])
    artifact_ok = isinstance(artifacts, list) and artifacts and all(path_present(root, item) for item in artifacts)
    add_check(checks, failures, "condition_artifacts_present", artifact_ok, f"{model}: one or more condition artifacts are missing")

    pareto = condition.get("budget_pareto", {})
    prediction = condition.get("prediction_metrics", {})
    pareto_semantics_ok = True
    if isinstance(pareto, Mapping) and pareto:
        pareto_artifact = resolve(root, pareto.get("artifact", ""))
        artifact_curve = load_json(pareto_artifact) if pareto_artifact.is_file() else {}
        manifest_scope = str(pareto.get("scope", ""))
        artifact_scope = str(artifact_curve.get("scope", ""))
        normalized_scope = artifact_scope.lower()
        manifest_budgets = [int(point["budget"]) for point in pareto.get("points", [])]
        artifact_budgets = [int(point["budget"]) for point in artifact_curve.get("points", [])]
        pareto_semantics_ok = (
            manifest_scope == artifact_scope
            and "continuous-score" in normalized_scope
            and "not frozen rauba 10+1" in normalized_scope
            and manifest_budgets == artifact_budgets
            and raw.get("budget_pareto") == pareto.get("artifact")
            and raw_hashes.get("budget_pareto") == file_sha256(pareto_artifact)
        )
    add_check(
        checks,
        failures,
        "budget_curve_is_continuous_score_diagnostic",
        pareto_semantics_ok,
        f"{model}: budget curve is not authenticated as a continuous-score diagnostic distinct from frozen RAUBA 10+1",
    )
    representative = (
        isinstance(pareto, Mapping)
        and len(pareto.get("points", [])) >= 2
        and pareto_semantics_ok
        and bool(pareto.get("artifact") and path_present(root, pareto.get("artifact")))
        and isinstance(prediction, Mapping)
        and bool(prediction.get("full_pool"))
        and PREDICTION_METRICS <= set(prediction)
        and -1 <= finite_number(prediction["spearman"]) <= 1
        and -1 <= finite_number(prediction["kendall"]) <= 1
        and 0 <= finite_number(prediction["recall_at_k"]) <= 1
        and finite_number(prediction["regret"]) >= 0
        and bool(prediction.get("artifact") and path_present(root, prediction.get("artifact")))
    )

    return {
        "model": model,
        "model_bucket": bucket,
        "checks": checks,
        "failures": failures,
        "representative_pareto_prediction": representative,
        "passed": not failures,
    }


def evaluate(manifest: Mapping[str, Any], root: Path | str = Path(".")) -> dict[str, Any]:
    root = Path(root)
    failures: list[str] = []
    conditions_raw = manifest.get("conditions", [])
    if not isinstance(conditions_raw, list):
        conditions_raw = []
        failures.append("conditions must be a list")
    conditions = []
    for row in conditions_raw:
        if not isinstance(row, Mapping):
            failures.append("every condition must be a JSON object")
            continue
        try:
            conditions.append(evaluate_condition(row, root))
        except (TypeError, ValueError, KeyError) as error:
            model = str(row.get("model", "<missing>"))
            conditions.append(
                {
                    "model": model,
                    "model_bucket": model_bucket(model),
                    "checks": {"well_formed_condition": False},
                    "failures": [f"{model}: malformed condition evidence: {error}"],
                    "representative_pareto_prediction": False,
                    "passed": False,
                }
            )
    failures.extend(failure for row in conditions for failure in row["failures"])

    buckets = [row["model_bucket"] for row in conditions if row["model_bucket"]]
    missing_models = sorted(set(REQUIRED_MODELS) - set(buckets))
    duplicate_models = sorted(bucket for bucket in set(buckets) if buckets.count(bucket) > 1)
    if len(conditions) != 4 or missing_models or duplicate_models:
        failures.append(f"exactly four required model conditions needed; missing={missing_models}, duplicate={duplicate_models}, count={len(conditions)}")

    representative_count = sum(bool(row["representative_pareto_prediction"]) for row in conditions)
    if representative_count < 2:
        failures.append("at least two representative models need both budget Pareto and full-pool prediction metrics")

    if manifest.get("seed_ablation") not in (None, False, [], {}):
        failures.append("seed ablation is explicitly forbidden for this goal")
    for row in conditions_raw:
        if isinstance(row, Mapping) and row.get("seed_ablation") not in (None, False, [], {}):
            failures.append(f"{row.get('model', '<missing>')}: seed ablation is explicitly forbidden")

    optional = manifest.get("optional_baselines", {})
    optional_ok = isinstance(optional, Mapping) and OPTIONAL_BASELINES <= set(map(slugify, optional.keys()))
    if optional_ok:
        for name, row in optional.items():
            protocol = row.get("protocol") if isinstance(row, Mapping) else None
            status = row.get("status") if isinstance(row, Mapping) else None
            conflated = bool(row.get("directly_compared_despite_protocol_mismatch")) if isinstance(row, Mapping) else True
            optional_ok = optional_ok and status in {"evaluated", "reported_separately", "unavailable", "not_applicable", "failed"} and protocol in {"same_protocol", "reported_separately", "not_applicable"} and not conflated
    if not optional_ok:
        failures.append("available QuaRot/AWQ/TesseraQ/SliderQuant evidence is missing or protocol-conflated")

    global_artifacts = manifest.get("artifacts", {})
    artifact_checks: dict[str, bool] = {}
    for key in ("tests", "report", "paper_zh", "main_tex"):
        value = global_artifacts.get(key) if isinstance(global_artifacts, Mapping) else None
        artifact_checks[key] = path_present(root, value)
        if not artifact_checks[key]:
            failures.append(f"global artifact missing or empty: {key}")
    report_value = global_artifacts.get("report") if isinstance(global_artifacts, Mapping) else None
    if not (isinstance(report_value, str) and DATED_ARTIFACT.search(Path(report_value).name)):
        failures.append("report artifact filename must include date-time stamp YYYYMMDD-HHMMSS")
    sec_files = global_artifacts.get("sec_latex", []) if isinstance(global_artifacts, Mapping) else []
    required_sec = {"abstract", "introduction", "related_work", "method", "experiment", "conclusion"}
    sec_names = {
        re.sub(r"_v\d+$", "", Path(path).stem)
        for path in sec_files
    } if isinstance(sec_files, list) else set()
    sec_ok = isinstance(sec_files, list) and required_sec <= sec_names and all(path_present(root, path) for path in sec_files)
    artifact_checks["sec_latex"] = sec_ok
    if not sec_ok:
        failures.append("complete split V37 LaTeX section artifacts are missing")

    tests = manifest.get("regression_tests", {})
    if not (isinstance(tests, Mapping) and bool(tests.get("passed")) and path_present(root, tests.get("artifact"))):
        failures.append("regression tests are not recorded as passed with an artifact")

    negative = manifest.get("negative_results", [])
    if not (isinstance(negative, list) and negative and all(path_present(root, path) for path in negative)):
        failures.append("negative result artifacts must be retained")

    global_checks = {
        "four_required_models": len(conditions) == 4 and not missing_models and not duplicate_models,
        "all_conditions_pass": bool(conditions) and all(row["passed"] for row in conditions),
        "two_pareto_prediction_models": representative_count >= 2,
        "no_seed_ablation": "seed ablation is explicitly forbidden" not in "\n".join(failures),
        "optional_baselines_reported_without_conflation": optional_ok,
        "global_artifacts_present": all(artifact_checks.values()),
        "regression_tests_pass": isinstance(tests, Mapping) and bool(tests.get("passed")) and path_present(root, tests.get("artifact")),
        "negative_results_retained": isinstance(negative, list) and bool(negative) and all(path_present(root, path) for path in negative),
    }
    return {
        "objective": manifest.get("objective", "comprehensive-rauba-experiments"),
        "conditions": conditions,
        "global_checks": global_checks,
        "artifact_checks": artifact_checks,
        "failures": failures,
        "passed": not failures,
        "scope": "manifest/path evaluator only; raw experiments must be generated separately",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.manifest.is_file():
        print(json.dumps({"passed": False, "failures": ["manifest missing"]}, indent=2))
        raise SystemExit(1)
    result = evaluate(load_json(args.manifest), args.root)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
