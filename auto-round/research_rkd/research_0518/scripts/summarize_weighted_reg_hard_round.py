#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the weighted + regularized hard-task AutoRound round.")
    parser.add_argument("--round-root", required=True, help="Path to research_rkd/research_0518/weighted_reg_hard.")
    parser.add_argument("--report-file", required=True, help="Output markdown report path.")
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    divider = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(divider) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def fmt_score(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def variant_order(name: str) -> tuple[int, str]:
    if name.endswith("_mse"):
        return (0, name)
    if name.endswith("_dist_overlap"):
        return (1, name)
    if "head_focus" in name:
        return (3, name)
    if "weighted_reg" in name:
        return (2, name)
    return (4, name)


def pretty_variant_name(name: str, bit: int) -> str:
    prefix = f"w{bit}_"
    suffix = name[len(prefix) :] if name.startswith(prefix) else name
    mapping = {
        "mse": f"W{bit} baseline (MSE)",
        "dist_overlap": f"W{bit} dist_overlap",
        "dist_overlap_weighted_reg": f"W{bit} weighted overlap + MSE anchor",
        "dist_overlap_weighted_reg_head_focus": f"W{bit} weighted overlap + MSE anchor + head focus",
        "weighted_reg": f"W{bit} weighted overlap + MSE anchor",
    }
    return mapping.get(suffix, f"W{bit} {suffix}")


def merge_additional_eval(primary_eval: dict[str, Any], additional_eval: dict[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(primary_eval))
    for model_spec in additional_eval.get("models", []):
        if model_spec.get("name") == "fp":
            continue
        if all(existing.get("name") != model_spec.get("name") for existing in merged.get("models", [])):
            merged.setdefault("models", []).append(model_spec)
    for model_name, model_payload in additional_eval.get("results", {}).items():
        if model_name == "fp":
            continue
        merged.setdefault("results", {})[model_name] = model_payload
    return merged


def discover_runs(round_root: Path) -> list[dict[str, Any]]:
    results_root = round_root / "results"
    runs: list[dict[str, Any]] = []
    for bit_dir in sorted(results_root.glob("bit*"), key=lambda path: path.name):
        eval_file = bit_dir / "eval.json"
        overlap_file = bit_dir / "overlap_summary.json"
        if not eval_file.exists() or not overlap_file.exists():
            continue
        eval_payload = load_json(eval_file)
        additional_eval_file = bit_dir / "eval_head_focus_ablation.json"
        if additional_eval_file.exists():
            eval_payload = merge_additional_eval(eval_payload, load_json(additional_eval_file))
        runs.append(
            {
                "bit": int(bit_dir.name.replace("bit", "")),
                "bit_dir": bit_dir,
                "eval": eval_payload,
                "overlap": load_json(overlap_file),
            }
        )
    return runs


def read_variant_metadata(model_path: str | Path | None) -> dict[str, Any]:
    if not model_path:
        return {}
    metadata_path = Path(model_path) / "research_objective_config.json"
    if metadata_path.exists():
        return load_json(metadata_path)
    return {}


def summarize_variant_metadata(variant_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for row in variant_rows:
        metadata = row.get("metadata", {})
        objective = metadata.get("objective", "unknown")
        temp = metadata.get("output_distribution_temperature")
        topk = metadata.get("output_distribution_topk")
        num_positions = metadata.get("output_distribution_num_positions")
        mse_reg = metadata.get("output_distribution_mse_regularization")
        head_focus_reg = metadata.get("output_distribution_head_focus_regularization")
        head_focus_topk = metadata.get("output_distribution_head_focus_topk")
        head_focus_temp = metadata.get("output_distribution_head_focus_temperature")
        weight_file = metadata.get("output_distribution_block_weights_file")

        details = [f"objective={objective}"]
        if temp is not None:
            details.append(f"temp={temp}")
        if topk is not None:
            details.append(f"topk={topk}")
        if num_positions is not None:
            details.append(f"num_positions={num_positions}")
        if mse_reg is not None and float(mse_reg) > 0:
            details.append(f"mse_reg={mse_reg}")
        if head_focus_reg is not None and float(head_focus_reg) > 0:
            details.append(f"head_focus_reg={head_focus_reg}")
            if head_focus_topk is not None:
                details.append(f"head_focus_topk={head_focus_topk}")
            if head_focus_temp is not None:
                details.append(f"head_focus_temp={head_focus_temp}")
        if weight_file:
            details.append(f"weights={Path(weight_file).name}")
        lines.append(f"- {row['label']}: " + ", ".join(details))
    return lines


def mean_accuracy(task_metrics: dict[str, Any], task_names: list[str]) -> float:
    return float(sum(float(task_metrics[task_name]["primary_score"]) for task_name in task_names) / len(task_names))


def overall_rows(run: dict[str, Any]) -> list[list[str]]:
    bit = run["bit"]
    eval_payload = run["eval"]
    overlap_payload = run["overlap"]
    task_names = eval_payload["tasks"]
    fp_metrics = eval_payload["results"]["fp"]["task_metrics"]
    fp_mean = mean_accuracy(fp_metrics, task_names)

    compare_names = [name for name in eval_payload["results"].keys() if name != "fp"]
    compare_names.sort(key=variant_order)
    rows: list[list[str]] = []
    for name in compare_names:
        task_metrics = eval_payload["results"][name]["task_metrics"]
        variant_mean = mean_accuracy(task_metrics, task_names)
        overlap_metrics = overlap_payload["aggregate"].get(name, {})
        rows.append(
            [
                pretty_variant_name(name, bit),
                fmt_score(variant_mean),
                fmt_score(variant_mean - fp_mean),
                fmt_score(overlap_metrics.get("overlap_mean")),
                fmt_score(overlap_metrics.get("head_overlap_mean")),
                fmt_score(overlap_metrics.get("display_head_overlap_mean")),
                fmt_score(overlap_metrics.get("tail_overlap_mean")),
                fmt_pct(overlap_metrics.get("top1_match_rate")),
            ]
        )
    return rows


def per_task_rows(run: dict[str, Any]) -> list[list[str]]:
    bit = run["bit"]
    eval_payload = run["eval"]
    task_names = eval_payload["tasks"]
    compare_names = [name for name in eval_payload["results"].keys() if name != "fp"]
    compare_names.sort(key=variant_order)

    preferred_variant = None
    for name in compare_names:
        if "weighted_reg" in name:
            preferred_variant = name
            break

    rows: list[list[str]] = []
    for task_name in task_names:
        fp_score = float(eval_payload["results"]["fp"]["task_metrics"][task_name]["primary_score"])
        row = [task_name, fmt_score(fp_score)]
        for name in compare_names:
            score = float(eval_payload["results"][name]["task_metrics"][task_name]["primary_score"])
            row.append(fmt_score(score))
            row.append(fmt_score(score - fp_score))
        if preferred_variant is not None:
            mse_name = next((name for name in compare_names if name.endswith("_mse")), None)
            if mse_name is not None:
                preferred_score = float(eval_payload["results"][preferred_variant]["task_metrics"][task_name]["primary_score"])
                mse_score = float(eval_payload["results"][mse_name]["task_metrics"][task_name]["primary_score"])
                row.append(fmt_score(preferred_score - mse_score))
        rows.append(row)
    return rows


def per_task_headers(run: dict[str, Any]) -> list[str]:
    compare_names = [name for name in run["eval"]["results"].keys() if name != "fp"]
    compare_names.sort(key=variant_order)
    headers = ["Task", "FP"]
    for name in compare_names:
        headers.append(pretty_variant_name(name, run["bit"]))
        headers.append(f"{pretty_variant_name(name, run['bit'])} gap vs FP")
    if any("weighted_reg" in name for name in compare_names) and any(name.endswith("_mse") for name in compare_names):
        headers.append("Weighted+reg - baseline")
    return headers


def figure_section(run: dict[str, Any], round_root: Path) -> list[str]:
    bit = run["bit"]
    overlap_payload = run["overlap"]
    lines = [f"### W{bit} Figures", ""]
    metric_topk = overlap_payload.get("topk")
    plot_topk = overlap_payload.get("plot_topk", metric_topk)
    display_head_topk = overlap_payload.get("display_head_topk", 0)
    display_temperature = overlap_payload.get("display_temperature", 1.0)
    lines.append(
        "These figures use a two-panel view: the top panel shows the first "
        f"{plot_topk} FP-ranked tokens directly, while the bottom panel re-normalizes the first {display_head_topk} FP ranks "
        f"with a display-only temperature of {display_temperature} to magnify head overlap."
    )
    lines.append(
        f"All reported overlap metrics in the tables still use the training-time metric window K={metric_topk}; the head-focused panel is visualization only."
    )
    lines.append("")
    average_figure = Path(overlap_payload["average_figure"]).resolve().relative_to(round_root)
    lines.append(f"![W{bit} average overlap curves]({average_figure.as_posix()})")
    lines.append("")
    for prompt in overlap_payload["prompts"]:
        figure_path = Path(prompt["figure"]).resolve().relative_to(round_root)
        lines.append(f"#### {prompt['name']}")
        lines.append("")
        lines.append(prompt["prompt"])
        lines.append("")
        lines.append(f"![{prompt['name']}]({figure_path.as_posix()})")
        lines.append("")
    return lines


def build_report(round_root: Path, runs: list[dict[str, Any]]) -> str:
    if not runs:
        raise RuntimeError("No completed runs with eval and overlap summaries were found.")

    round_config = load_json(round_root / "EXPERIMENT_CONFIG.json")
    base_model_path = round_config.get("base_model", "/data01/datasets/Qwen3-8B")
    first_run = runs[0]
    task_list = first_run["eval"]["tasks"]

    variant_map: dict[str, dict[str, Any]] = {}
    for run in runs:
        bit = run["bit"]
        models_by_name = {model_spec["name"]: model_spec["path"] for model_spec in run["eval"].get("models", [])}
        compare_names = [name for name in run["eval"]["results"].keys() if name != "fp"]
        for name in compare_names:
            if name in variant_map:
                continue
            variant_map[name] = {
                "name": name,
                "label": pretty_variant_name(name, bit),
                "metadata": read_variant_metadata(models_by_name.get(name)),
            }
    variant_rows = [variant_map[name] for name in sorted(variant_map.keys(), key=variant_order)]
    has_head_focus_ablation = any(
        float(row.get("metadata", {}).get("output_distribution_head_focus_regularization", 0.0)) > 0
        for row in variant_rows
    )
    theory_demo_figure = round_root / "figures" / "head_focus_theory_demo.png"

    lines: list[str] = [
        "# AutoRound Weighted Overlap + MSE Anchor Round",
        "",
        "## Research Goal",
        "",
        "This round keeps the output-distribution overlap objective but adds two stabilizers:",
        "1. per-block sensitivity weights derived from the previous blockwise overlap diagnostics,",
        "2. a small hidden-state MSE anchor that regularizes the block output geometry during tuning.",
        "",
        "The evaluation suite is also upgraded to harder full-set tasks centered on graduate reasoning, broad knowledge, and multi-step problem solving.",
        "",
        "## Theory",
        "",
        "For each tuned block $b$, the weighted loss is:",
        "",
        "$$",
        r"L_b = \alpha_b \cdot (1 - O_K(p_b, q_b)) + \lambda \cdot \operatorname{MSE}(h_b^{fp}, h_b^q)",
        "$$",
        "",
        "where $\alpha_b$ is the per-block sensitivity weight from the previous diagnostic pass, $O_K$ is the top-k overlap-area objective, and $\lambda$ is a small anchor coefficient.",
        "",
        "The overlap term itself can be written as a head-tail decomposition over FP-ranked logits:",
        "",
        "$$",
        r"O_K(p_b, q_b) = \sum_{i=1}^{K} \min\left(p_{b,(i)}, q_{b,(i)}\right) + \min\left(\tau_b^{fp}, \tau_b^{q}\right),",
        "$$",
        "",
        r"where $p_{b,(i)}$ and $q_{b,(i)}$ are the probabilities of the $i$-th FP-ranked token, and $\tau_b^{fp}, \tau_b^{q}$ are the residual tail masses outside the top-$K$ window.",
        "",
        "The role of $\alpha_b$ is to stop easy blocks from dominating the optimization budget. The role of the MSE anchor is different: it is not the main objective, but a stabilizer that prevents overlap-only optimization from overfitting the head ranking while distorting the hidden-state manifold.",
        "",
        "This choice is motivated by the previous diagnosis: most of the overlap gap came from head overlap and top-1 disagreement, while the tail gap stayed close to zero. In other words, the overlap objective was already spending capacity on the right part of the distribution, but it still needed a geometry-preserving anchor to make the gains survive across blocks.",
        "",
        "That diagnosis also explains why a head-focused visualization is necessary. When the plot shows a long rank axis, the tail occupies most of the horizontal extent even though its probability mass is tiny. This visually hides whether the quantized model is repairing the high-probability region that actually drives next-token errors.",
        "",
        "To make that regime legible, the report now adds a display-only head transform over the first $H$ FP-ranked tokens:",
        "",
        "$$",
        r"\tilde{p}_{(i)}^{(H,\tau_{vis})} = \frac{\mathbf{1}[i \le H] \, p_{(i)}^{1/\tau_{vis}}}{\sum_{j=1}^{H} p_{(j)}^{1/\tau_{vis}}}, \qquad \tilde{q}_{(i)}^{(H,\tau_{vis})} = \frac{\mathbf{1}[i \le H] \, q_{(i)}^{1/\tau_{vis}}}{\sum_{j=1}^{H} q_{(j)}^{1/\tau_{vis}}}.",
        "$$",
        "",
        "Here $H=100$ and $\tau_{vis}<1$ sharpen the visible head without changing the optimization target or the scalar metrics. The lower panel therefore answers a narrower question: if we deliberately magnify the first hundred high-probability tokens, does the overlap improvement become more obvious there?",
        "",
        "This display change is necessary because it tests the exact hypothesis behind the second round: if quantization error is mainly reduced by repairing high-score overlap, then the weighted+regularized variant should increase the shaded head area more clearly than it increases tail overlap. If that visual gain does not materialize, then adding head emphasis to the training loss is unlikely to help much either.",
        "",
    ]
    if has_head_focus_ablation:
        lines.extend(
            [
                "A W4-only ablation then tests whether this head emphasis should move from visualization into the training loss itself:",
                "",
                "$$",
                r"L_b^{\text{head}} = L_b + \gamma \cdot \left(1 - \widetilde{O}_H(\widetilde{p}_b, \widetilde{q}_b)\right),",
                "$$",
                "",
                "$$",
                r"\widetilde{p}_{b,(i)} = \frac{\mathbf{1}[i \le H] \, p_{b,(i)}^{1/\tau_h}}{\sum_{j=1}^{H} p_{b,(j)}^{1/\tau_h}}, \qquad \widetilde{q}_{b,(i)} = \frac{\mathbf{1}[i \le H] \, q_{b,(i)}^{1/\tau_h}}{\sum_{j=1}^{H} q_{b,(j)}^{1/\tau_h}}.",
                "$$",
                "",
                "Here $\gamma$ is a small auxiliary weight, $H$ is the number of emphasized FP head tokens, and $\tau_h < 1$ sharpens the head before overlap is measured. This is intentionally a W4-only ablation because W4 is the least noisy low-bit regime and therefore the safest place to test whether stronger head pressure helps or destabilizes tuning.",
                "",
            ]
        )
    lines.extend(
        [
            "## Experiment Setup",
            "",
            "- Environment: calib_bench",
            f"- Base model: {base_model_path}",
            f"- Hard full-set tasks: {', '.join(task_list)}",
            f"- Variants compared: {', '.join(row['label'] for row in variant_rows)}",
            "- Weighting rule: previous blockwise overlap deficit, mean-normalized and clamped to [0.5, 2.0]",
            f"- Metric top-k window: K={first_run['overlap'].get('topk')}",
            f"- Visualization full-view window: K_vis={first_run['overlap'].get('plot_topk', first_run['overlap'].get('topk'))}",
            f"- Visualization head window: H={first_run['overlap'].get('display_head_topk', 0)}",
            f"- Visualization temperature: tau_vis={first_run['overlap'].get('display_temperature', 1.0)} (display only)",
            "",
            "### Variant Settings",
            "",
        ]
    )
    lines.extend(summarize_variant_metadata(variant_rows))
    lines.append("")
    if theory_demo_figure.exists():
        theory_demo_rel = theory_demo_figure.resolve().relative_to(round_root)
        lines.append("### Head-Focus Visualization Demo")
        lines.append("")
        lines.append(
            "The schematic below is not a task result. It isolates the visualization effect: the raw long-tail view can hide head improvements that become obvious once the first hundred FP-ranked tokens are re-normalized with the display-only temperature."
        )
        lines.append("")
        lines.append(f"![Head-focus theory demo]({theory_demo_rel.as_posix()})")
        lines.append("")
    lines.append("## Overall Comparison")
    lines.append("")

    overall_table_rows: list[list[str]] = []
    for run in runs:
        overall_table_rows.extend(overall_rows(run))
    lines.append(
        build_markdown_table(
            [
                "Variant",
                "Mean accuracy",
                "Mean gap vs FP",
                "Mean overlap",
                "Head overlap",
                "Head-focus overlap",
                "Tail overlap",
                "Top-1 match",
            ],
            overall_table_rows,
        )
    )
    lines.append("")
    lines.append("## Per-Task Results")
    lines.append("")

    for run in runs:
        bit = run["bit"]
        lines.append(f"### W{bit} Hard-Task Table")
        lines.append("")
        lines.append(build_markdown_table(per_task_headers(run), per_task_rows(run)))
        lines.append("")
        lines.extend(figure_section(run, round_root))

    lines.extend(
        [
            "## Interpretation",
            "",
            "1. If the weighted+regularized variant improves over plain dist_overlap, that means block sensitivity and geometry stabilization were both missing pieces in the first round.",
            "2. If the new variant also narrows the gap to baseline MSE on hard tasks, that is stronger evidence than the previous easy-suite result because the new tasks stress long reasoning and knowledge retention more aggressively.",
            "3. The W4 head-focus ablation is only worth keeping if it improves both task accuracy and head-focus overlap without eroding stability. If it merely changes the figure while harming task metrics, then head emphasis should stay in the display layer rather than the objective.",
            "",
            "## Reproducibility",
            "",
            "Reproduce this round by quantizing a weighted+regularized overlap variant per bit, then evaluating FP + baseline MSE + plain dist_overlap + weighted+regularized overlap on the same hard task list. For W4, an additional head-focused ablation can be evaluated separately and merged into the final report.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    round_root = Path(args.round_root).resolve()
    report_file = Path(args.report_file)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(round_root)
    report = build_report(round_root, runs)
    report_file.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
