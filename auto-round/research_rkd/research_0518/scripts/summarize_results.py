#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the distribution-overlap AutoRound experiments.")
    parser.add_argument("--research-root", required=True, help="Path to research_rkd/research_0518.")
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


def discover_runs(research_root: Path) -> list[dict[str, Any]]:
    results_root = research_root / "results"
    runs: list[dict[str, Any]] = []
    for manifest_file in sorted(results_root.glob("bit*/run_manifest.json"), key=lambda path: path.parent.name):
        manifest = load_json(manifest_file)
        eval_file = Path(manifest["eval_file"])
        overlap_file = Path(manifest["overlap_file"])
        if not eval_file.exists() or not overlap_file.exists():
            continue
        runs.append(
            {
                "manifest": manifest,
                "eval": load_json(eval_file),
                "overlap": load_json(overlap_file),
            }
        )
    return runs


def mean_accuracy(task_metrics: dict[str, Any], task_names: list[str]) -> float:
    values = [float(task_metrics[task_name]["primary_score"]) for task_name in task_names]
    return float(sum(values) / len(values))


def task_result_rows(run: dict[str, Any]) -> list[list[str]]:
    bit = run["manifest"]["bit"]
    eval_payload = run["eval"]
    fp_name = "fp"
    mse_name = f"w{bit}_mse"
    overlap_name = f"w{bit}_dist_overlap"
    rows: list[list[str]] = []
    for task_name in eval_payload["tasks"]:
        fp_score = float(eval_payload["results"][fp_name]["task_metrics"][task_name]["primary_score"])
        mse_score = float(eval_payload["results"][mse_name]["task_metrics"][task_name]["primary_score"])
        overlap_score = float(eval_payload["results"][overlap_name]["task_metrics"][task_name]["primary_score"])
        rows.append(
            [
                task_name,
                fmt_score(fp_score),
                fmt_score(mse_score),
                fmt_score(overlap_score),
                fmt_score(mse_score - fp_score),
                fmt_score(overlap_score - fp_score),
                fmt_score(overlap_score - mse_score),
            ]
        )
    return rows


def summary_rows(run: dict[str, Any]) -> list[list[str]]:
    bit = run["manifest"]["bit"]
    eval_payload = run["eval"]
    overlap_payload = run["overlap"]
    fp_name = "fp"
    mse_name = f"w{bit}_mse"
    overlap_name = f"w{bit}_dist_overlap"
    task_names = eval_payload["tasks"]

    fp_mean = mean_accuracy(eval_payload["results"][fp_name]["task_metrics"], task_names)
    mse_mean = mean_accuracy(eval_payload["results"][mse_name]["task_metrics"], task_names)
    overlap_mean = mean_accuracy(eval_payload["results"][overlap_name]["task_metrics"], task_names)
    mse_overlap = overlap_payload["aggregate"][mse_name]
    dist_overlap = overlap_payload["aggregate"][overlap_name]

    return [
        [
            f"W{bit} baseline (MSE)",
            fmt_score(mse_mean),
            fmt_score(mse_mean - fp_mean),
            fmt_score(mse_overlap["overlap_mean"]),
            fmt_score(mse_overlap["head_overlap_mean"]),
            fmt_score(mse_overlap["tail_overlap_mean"]),
            fmt_pct(mse_overlap["top1_match_rate"]),
        ],
        [
            f"W{bit} dist_overlap",
            fmt_score(overlap_mean),
            fmt_score(overlap_mean - fp_mean),
            fmt_score(dist_overlap["overlap_mean"]),
            fmt_score(dist_overlap["head_overlap_mean"]),
            fmt_score(dist_overlap["tail_overlap_mean"]),
            fmt_pct(dist_overlap["top1_match_rate"]),
        ],
        [
            f"W{bit} dist_overlap - baseline",
            fmt_score(overlap_mean - mse_mean),
            "-",
            fmt_score(dist_overlap["overlap_mean"] - mse_overlap["overlap_mean"]),
            fmt_score(dist_overlap["head_overlap_mean"] - mse_overlap["head_overlap_mean"]),
            fmt_score(dist_overlap["tail_overlap_mean"] - mse_overlap["tail_overlap_mean"]),
            fmt_pct(dist_overlap["top1_match_rate"] - mse_overlap["top1_match_rate"]),
        ],
    ]


def figure_section(run: dict[str, Any], research_root: Path) -> list[str]:
    bit = run["manifest"]["bit"]
    overlap_payload = run["overlap"]
    lines = [f"### W{bit} Figures", ""]
    average_figure = Path(overlap_payload["average_figure"]).resolve().relative_to(research_root)
    lines.append(f"![W{bit} average overlap curves]({average_figure.as_posix()})")
    lines.append("")
    for prompt in overlap_payload["prompts"]:
        figure_path = Path(prompt["figure"]).resolve().relative_to(research_root)
        lines.append(f"#### {prompt['name']}")
        lines.append("")
        lines.append(f"{prompt['prompt']}")
        lines.append("")
        lines.append(f"![{prompt['name']}]({figure_path.as_posix()})")
        lines.append("")
    return lines


def build_report(research_root: Path, runs: list[dict[str, Any]]) -> str:
    if not runs:
        raise RuntimeError("No completed runs with eval and overlap summaries were found.")

    first_manifest = runs[0]["manifest"]
    task_list = first_manifest.get("full_eval_tasks") or runs[0]["eval"].get("tasks", [])
    lines: list[str] = [
        "# AutoRound Output-Distribution Overlap Research",
        "",
        "## Research Goal",
        "",
        "This study changes AutoRound's block-level tuning objective from hidden-state MSE to output-distribution overlap.",
        "This report focuses only on objective-function changes inside AutoRound and their effect on full-set downstream evaluation.",
        "",
        "## Theory",
        "",
        "### Why hidden-state MSE is limited",
        "",
        "1. MSE averages all channels and token positions into one Euclidean error, so a few high-variance channels can dominate the objective while token ranking errors remain hidden.",
        "2. MSE is not aligned with the final language-model decision boundary. Two hidden states can have similar L2 distance but very different post-LM-head token ordering.",
        "3. MSE is insensitive to where the probability mass sits. Shifting mass among top-ranked tokens and shifting mass in the tail can yield similar hidden-state loss but very different decoding behavior.",
        "4. MSE treats every dimension symmetrically, but generation quality is often driven by a small subset of logits and token ranks near the head of the distribution.",
        "",
        "### Proposed objective",
        "",
        "For each block output hidden state h, project it with the model's final RMSNorm/LayerNorm and LM head, then compare the next-token probability distributions instead of hidden-state MSE.",
        "",
        "Given floating-point probabilities p and quantized probabilities q after temperature scaling with tau, sort p from large to small and keep the first K ranks explicitly:",
        "",
        "$$",
        "p^{(tau)} = softmax(z_{fp} / tau), \\quad q^{(tau)} = softmax(z_q / tau)",
        "$$",
        "",
        "$$",
        "O_K(p, q) = \\sum_{i=1}^{K} min(p_{(i)}, q_{(i)}) + min(p_{tail}, q_{tail})",
        "$$",
        "",
        "where p_(i) is the i-th FP rank after sorting, q_(i) uses the same FP index, and the tail bucket collects the remaining mass beyond K. The optimization loss is:",
        "",
        "$$",
        "L_{overlap} = 1 - O_K(p, q)",
        "$$",
        "",
        "A smaller temperature raises the weight of the distribution head and suppresses the long tail, so the effective overlap area focuses more on the logits that drive actual decoding decisions.",
        "",
        "### How to read the overlap curves",
        "",
        "In each figure, the blue curve is the floating-point next-token distribution after sorting by FP rank, and the orange curve is the quantized model evaluated on the same FP token order.",
        "The shaded region is the overlap area, namely the integral of the pointwise minimum between the two curves on the explicit top-k ranks, plus one aggregated tail bucket beyond top-k.",
        "A larger overlap means the quantized model preserves both the head ranking neighborhood and the probability mass allocation of the floating-point model more faithfully.",
        "When the first few ranks separate sharply, the quantized model is shifting probability mass away from the tokens that dominate actual decoding, even if a hidden-state MSE objective still appears acceptable.",
        "",
        "## Experiment Setup",
        "",
        f"- Environment: calib_bench",
        f"- Device mapping: each job exposes one worker GPU as {first_manifest['device']}; evaluation and plotting can be parallelized across multiple GPUs",
        f"- Base model: {first_manifest['model']}",
        f"- Shared AutoRound settings: seqlen={first_manifest['seqlen']}, nsamples={first_manifest['nsamples']}, iters={first_manifest['iters']}, batch_size={first_manifest['batch_size']}, group_size={first_manifest['group_size']}",
        f"- Shared overlap settings: temperature={first_manifest['temperature']}, topk={first_manifest['topk']}, num_positions={first_manifest['num_positions']}",
        f"- Full evaluation tasks: {', '.join(task_list)}",
        "",
        "## Overall Comparison",
        "",
    ]

    overall_rows: list[list[str]] = []
    for run in runs:
        overall_rows.extend(summary_rows(run))
    lines.append(
        build_markdown_table(
            [
                "Variant",
                "Mean accuracy",
                "Mean gap vs FP",
                "Mean overlap",
                "Head overlap",
                "Tail overlap",
                "Top-1 match",
            ],
            overall_rows,
        )
    )
    lines.append("")
    lines.append("## Per-Task Results")
    lines.append("")

    for run in runs:
        bit = run["manifest"]["bit"]
        lines.append(f"### W{bit} Accuracy Table")
        lines.append("")
        lines.append(
            build_markdown_table(
                [
                    "Task",
                    "FP",
                    "Baseline MSE",
                    "Dist overlap",
                    "Baseline gap vs FP",
                    "Dist gap vs FP",
                    "Dist - baseline",
                ],
                task_result_rows(run),
            )
        )
        lines.append("")
        lines.extend(figure_section(run, research_root))

    lines.extend(
        [
            "## Interpretation",
            "",
            "1. If the new objective improves overlap but not accuracy, that means matching the output head locally is necessary but still not sufficient; blockwise approximation error can remain layer-coupled across the stack.",
            "2. If overlap and accuracy both improve, the result supports the hypothesis that per-block hidden-state MSE underestimates rank-sensitive decoding damage.",
            "3. If lower-bit runs are present, compare whether the overlap objective shows a larger advantage as quantization becomes more aggressive. That would indicate the new loss matters most when head distortion is severe.",
            "",
            "## Reproducibility",
            "",
            "Run the full pipeline from calib_bench by exposing one worker GPU as cuda:0:",
            "",
            "```bash",
            "CUDA_VISIBLE_DEVICES=6 python research_rkd/research_0518/scripts/run_pipeline.py \\",
            f"  --model {first_manifest['model']} \\",
            "  --bits 4 3 2 \\",
            "  --trust-remote-code",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    research_root = Path(args.research_root).resolve()
    report_file = Path(args.report_file)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(research_root)
    report = build_report(research_root, runs)
    report_file.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()