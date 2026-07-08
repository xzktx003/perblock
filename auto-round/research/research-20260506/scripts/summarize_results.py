#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20260506 intrinsic-anchor self-generation experiments.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--local-eval", required=True)
    parser.add_argument("--external-eval", required=True)
    parser.add_argument("--report-file", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--validation-summary", default=None)
    parser.add_argument("--generation-meta", default=None)
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def maybe_read_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.exists():
        return None
    return read_json(resolved)


def mean(values: list[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return float(sum(filtered) / len(filtered))


def score_for_task(results: dict[str, Any], model_name: str, task_name: str) -> float | None:
    task_metrics = results.get(model_name, {}).get("task_metrics", {})
    if task_name not in task_metrics:
        return None
    score = task_metrics[task_name].get("primary_score")
    if score is None:
        return None
    return float(score)


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    separator = ["---"] * len(headers)
    body = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for row in rows:
        body.append("| " + " | ".join(row) + " |")
    return "\n".join(body)


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def collect_model_order(manifest: dict[str, Any]) -> list[str]:
    return ["fp"] + [item["name"] for item in manifest["datasets"]]


def collect_display_names(manifest: dict[str, Any]) -> dict[str, str]:
    names = {"fp": "FP"}
    for item in manifest["datasets"]:
        names[item["name"]] = item["display_name"]
    return names


def collect_kind_map(manifest: dict[str, Any]) -> dict[str, str]:
    kinds = {"fp": "fp"}
    for item in manifest["datasets"]:
        kinds[item["name"]] = item["kind"]
    return kinds


def scope_table(tasks: list[str], results: dict[str, Any], order: list[str], names: dict[str, str]) -> str:
    headers = ["Task"] + [names[name] for name in order]
    rows: list[list[str]] = []
    for task_name in tasks:
        row = [task_name]
        for model_name in order:
            row.append(fmt(score_for_task(results, model_name, task_name)))
        rows.append(row)
    mean_row = ["overall_mean"]
    for model_name in order:
        mean_row.append(fmt(mean([score_for_task(results, model_name, task) for task in tasks])))
        
    rows.append(mean_row)
    return build_markdown_table(headers, rows)


def calibration_table(manifest: dict[str, Any]) -> str:
    rows = []
    for item in manifest["datasets"]:
        rows.append([
            item["display_name"],
            item["kind"],
            item["dataset_path"],
            item["model_dir"],
        ])
    return build_markdown_table(["Model", "Kind", "Dataset", "Quantized Output"], rows)


def ranking_rows(
    manifest: dict[str, Any],
    local_payload: dict[str, Any],
    external_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    order = collect_model_order(manifest)
    names = collect_display_names(manifest)
    rows: list[dict[str, Any]] = []
    for model_name in order:
        local_mean = mean([score_for_task(local_payload["results"], model_name, task) for task in local_payload["tasks"]])
        external_mean = mean([score_for_task(external_payload["results"], model_name, task) for task in external_payload["tasks"]])
        has_full_external = model_name in external_payload.get("results", {})
        if has_full_external:
            combined_values = [
                score_for_task(local_payload["results"], model_name, task) for task in local_payload["tasks"]
            ] + [
                score_for_task(external_payload["results"], model_name, task) for task in external_payload["tasks"]
            ]
            combined_mean = mean(combined_values)
        else:
            combined_mean = None
        rows.append(
            {
                "name": model_name,
                "display_name": names[model_name],
                "local_mean": local_mean,
                "external_mean": external_mean,
                "combined_mean": combined_mean,
                "has_full_external": has_full_external,
            }
        )
    rows.sort(
        key=lambda row: (
            0 if row["combined_mean"] is not None else 1,
            -1.0 if row["combined_mean"] is None else -row["combined_mean"],
            row["display_name"],
        )
    )
    return rows


def ranking_table(rows: list[dict[str, Any]]) -> str:
    table_rows = []
    for row in rows:
        table_rows.append([
            row["display_name"],
            fmt(row["local_mean"]),
            fmt(row["external_mean"]),
            fmt(row["combined_mean"]),
        ])
    return build_markdown_table(["Model", "Local Mean", "External Mean", "Combined Mean"], table_rows)


def best_conventional_row(rows: list[dict[str, Any]], kind_map: dict[str, str]) -> dict[str, Any]:
    conventional = [row for row in rows if kind_map[row["name"]] == "conventional"]
    conventional.sort(
        key=lambda row: (
            0 if row["combined_mean"] is not None else 1,
            -1.0 if row["combined_mean"] is None else -row["combined_mean"],
            -1.0 if row["local_mean"] is None else -row["local_mean"],
            row["display_name"],
        )
    )
    return conventional[0]


def task_win_counts(
    target_name: str,
    baseline_names: list[str],
    local_payload: dict[str, Any],
    external_payload: dict[str, Any],
) -> dict[str, Any]:
    def win_count(tasks: list[str], results: dict[str, Any]) -> tuple[int, int]:
        wins = 0
        total = 0
        for task_name in tasks:
            target_score = score_for_task(results, target_name, task_name)
            baseline_scores = [score_for_task(results, baseline_name, task_name) for baseline_name in baseline_names]
            baseline_scores = [score for score in baseline_scores if score is not None]
            if target_score is None or not baseline_scores:
                continue
            total += 1
            if target_score >= max(baseline_scores):
                wins += 1
        return wins, total

    local_wins, local_total = win_count(local_payload["tasks"], local_payload["results"])
    external_baselines = [name for name in baseline_names if name in external_payload.get("results", {})]
    external_wins, external_total = win_count(external_payload["tasks"], {
        key: value for key, value in external_payload["results"].items() if key == target_name or key in external_baselines
    })
    return {
        "local_wins": local_wins,
        "local_total": local_total,
        "external_wins": external_wins,
        "external_total": external_total,
        "all_wins": local_wins + external_wins,
        "all_total": local_total + external_total,
        "external_baseline_count": len(external_baselines),
    }


def build_report(
    manifest: dict[str, Any],
    local_payload: dict[str, Any],
    external_payload: dict[str, Any],
    validation_summary: dict[str, Any] | None,
    generation_meta: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    order = collect_model_order(manifest)
    names = collect_display_names(manifest)
    kind_map = collect_kind_map(manifest)
    ranking = ranking_rows(manifest, local_payload, external_payload)
    best_conventional = best_conventional_row(ranking, kind_map)
    selfgen_row = next(row for row in ranking if row["name"] == "selfgen_intrinsic")
    baseline_names = [item["name"] for item in manifest["datasets"] if item["kind"] == "conventional"]
    win_summary = task_win_counts("selfgen_intrinsic", baseline_names, local_payload, external_payload)
    external_available_models = [name for name in order if name in external_payload.get("results", {})]
    full_external_coverage = len(external_available_models) == len(order)

    summary_payload = {
        "experiment_name": manifest["experiment_name"],
        "base_model": manifest["base_model"],
        "ranking": ranking,
        "best_conventional": best_conventional,
        "selfgen": selfgen_row,
        "selfgen_vs_best_conventional_combined_delta": None
        if selfgen_row["combined_mean"] is None or best_conventional["combined_mean"] is None
        else float(selfgen_row["combined_mean"] - best_conventional["combined_mean"]),
        "task_wins": win_summary,
        "external_available_models": external_available_models,
        "full_external_coverage": full_external_coverage,
        "validation_summary": validation_summary,
        "generation_meta": generation_meta,
    }

    lines: list[str] = []
    lines.append("# Research 20260506 Report")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Base model: {manifest['base_model']}")
    quant = manifest["quant_config"]
    lines.append(
        f"- Quantization: {quant['scheme']}, group_size={quant['group_size']}, seqlen={quant['seqlen']}, nsamples={quant['nsamples']}, iters={quant['iters']}, batch_size={quant['batch_size']}, concat={str(quant['concat']).lower()}"
    )
    generation = manifest["generation_config"]
    lines.append(
        f"- Generation: beam_width={generation['beam_width']}, final_select={generation['final_select']}, branch_topk={generation['branch_topk']}, chunk_size={generation['chunk_size']}, target_length={generation['target_length']}"
    )
    lines.append("- Guiding metric: intrinsic_anchor_score = intrinsic_weighted_topk_overlap x intrinsic_block_strength_cosine x under-length gate")
    lines.append("")
    lines.append("## Calibration Sets")
    lines.append("")
    lines.append(calibration_table(manifest))
    lines.append("")

    if validation_summary is not None:
        overall = validation_summary.get("overall_summary", {})
        trend = validation_summary.get("source_trend_summary", {})
        lines.append("## Metric Validation")
        lines.append("")
        lines.append(
            f"- Pearson(anchor vs reference): {fmt(overall.get('pearson_anchor_score_vs_reference'))}"
        )
        lines.append(
            f"- Spearman(anchor vs reference): {fmt(overall.get('spearman_anchor_score_vs_reference'))}"
        )
        for source_name, payload in trend.items():
            lines.append(
                f"- {source_name}: high>=mid={payload.get('high_ge_mid')}, mid>=low={payload.get('mid_ge_low')}, high>=low={payload.get('high_ge_low')}"
            )
        lines.append("")

    if generation_meta is not None:
        selected = generation_meta.get("selected_summary", {})
        lines.append("## Generation Summary")
        lines.append("")
        lines.append(f"- Mean intrinsic_anchor_score: {fmt(selected.get('mean_anchor_score'))}")
        lines.append(f"- Mean weighted top-k overlap: {fmt(selected.get('mean_topk_overlap'))}")
        lines.append(f"- Mean block-strength cosine: {fmt(selected.get('mean_block_strength_cosine'))}")
        lines.append(f"- Mean length utilization: {fmt(selected.get('mean_length_utilization'))}")
        lines.append("")

    lines.append(f"## Local {len(local_payload['tasks'])}-Task Results")
    lines.append("")
    lines.append(scope_table(local_payload["tasks"], local_payload["results"], order, names))
    lines.append("")
    lines.append(f"## External {len(external_payload['tasks'])}-Task Results")
    lines.append("")
    if not full_external_coverage:
        lines.append(
            f"- Note: external results are currently available for {len(external_available_models)}/{len(order)} models: {', '.join(external_available_models)}. Models without completed external evaluation are shown as '-'."
        )
        lines.append("")
    lines.append(scope_table(external_payload["tasks"], external_payload["results"], order, names))
    lines.append("")
    lines.append("## Combined Ranking")
    lines.append("")
    if not full_external_coverage:
        lines.append("- Note: combined mean is shown only for models with both local and external results; incomplete models are left as '-'.")
        lines.append("")
    lines.append(ranking_table(ranking))
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    delta = summary_payload["selfgen_vs_best_conventional_combined_delta"]
    if full_external_coverage:
        lines.append(
            f"- SelfGen-Intrinsic combined mean: {fmt(selfgen_row['combined_mean'])}; best conventional baseline: {best_conventional['display_name']} at {fmt(best_conventional['combined_mean'])}."
        )
        lines.append(
            f"- Combined delta of SelfGen-Intrinsic vs best conventional: {fmt(delta)}."
        )
    else:
        lines.append(
            f"- Local 9-task mean: SelfGen-Intrinsic = {fmt(selfgen_row['local_mean'])}; strongest conventional baseline = {best_conventional['display_name']} at {fmt(best_conventional['local_mean'])}."
        )
        lines.append(
            f"- External 8-task coverage is partial, so no full all-model combined ranking is claimed in this report."
        )
        if selfgen_row['combined_mean'] is not None:
            lines.append(
                f"- On the subset with completed external evaluation, SelfGen-Intrinsic 17-task combined mean = {fmt(selfgen_row['combined_mean'])}."
            )
    lines.append(
        f"- SelfGen-Intrinsic wins against the best score among comparable conventional baselines on {win_summary['all_wins']}/{win_summary['all_total']} tasks ({win_summary['local_wins']}/{win_summary['local_total']} local, {win_summary['external_wins']}/{win_summary['external_total']} external)."
    )

    return "\n".join(lines) + "\n", summary_payload


def main() -> None:
    args = parse_args()
    manifest = read_json(args.manifest)
    local_payload = read_json(args.local_eval)
    external_payload = read_json(args.external_eval)
    validation_summary = maybe_read_json(args.validation_summary)
    generation_meta = maybe_read_json(args.generation_meta)
    report_text, summary_payload = build_report(
        manifest=manifest,
        local_payload=local_payload,
        external_payload=external_payload,
        validation_summary=validation_summary,
        generation_meta=generation_meta,
    )
    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
