#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


DISPLAY_NAMES = {
    "fp": "FP",
    "wikitext2": "WikiText2",
    "gsm8k_high": "GSM8K-High",
    "gsm8k_mid": "GSM8K-Mid",
    "gsm8k_low": "GSM8K-Low",
    "webfine_edu_high": "WebFine-Edu-High",
    "webfine_edu_mid": "WebFine-Edu-Mid",
    "webfine_edu_low": "WebFine-Edu-Low",
}

MODEL_ORDER = [
    "fp",
    "wikitext2",
    "gsm8k_high",
    "gsm8k_mid",
    "gsm8k_low",
    "webfine_edu_high",
    "webfine_edu_mid",
    "webfine_edu_low",
]
SOURCE_BUCKETS = {
    "gsm8k": ["gsm8k_high", "gsm8k_mid", "gsm8k_low"],
    "webfine_edu": ["webfine_edu_high", "webfine_edu_mid", "webfine_edu_low"],
}
STOPWORDS = {
    "about", "after", "again", "against", "because", "before", "being", "between", "could", "every",
    "first", "found", "from", "have", "into", "later", "other", "people", "should", "their", "there",
    "these", "those", "through", "under", "until", "where", "which", "while", "would", "your", "with",
    "that", "this", "they", "them", "than", "were", "when", "what", "then", "some", "such", "many",
    "more", "most", "only", "over", "also", "upon", "like", "just", "each", "does", "been", "has",
    "had", "will", "shall", "here", "whose", "using", "used", "make", "made", "very", "much", "well",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20260424 block-gradient calibration experiments.")
    parser.add_argument("--manifest", required=True, help="Path to calibration_manifest.json.")
    parser.add_argument("--local-eval", action="append", default=[], help="One or more local evaluation json outputs.")
    parser.add_argument("--external-eval", action="append", default=[], help="One or more external evaluation json outputs.")
    parser.add_argument("--out-dir", required=True, help="Output directory for analysis payloads.")
    parser.add_argument("--report-file", required=True, help="Markdown report path.")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def merge_local_eval(paths: list[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {"tasks": [], "results": {}, "suite_name": None, "suite_dir": None}
    for path in paths:
        payload = read_json(path)
        if merged["suite_name"] is None:
            merged["suite_name"] = payload.get("suite_name")
            merged["suite_dir"] = payload.get("suite_dir")
        for task in payload.get("tasks", []):
            if task not in merged["tasks"]:
                merged["tasks"].append(task)
        for model_name, model_payload in payload.get("results", {}).items():
            merged_model = merged["results"].setdefault(model_name, {"task_metrics": {}})
            merged_model["task_metrics"].update(model_payload.get("task_metrics", {}))
            merged_model["loader"] = model_payload.get("loader")
            merged_model["model_path"] = model_payload.get("model_path")
    return merged


def merge_external_eval(paths: list[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {"tasks": [], "results": {}, "fp_model": None}
    for path in paths:
        payload = read_json(path)
        if merged["fp_model"] is None:
            merged["fp_model"] = payload.get("fp_model")
        for task in payload.get("tasks", []):
            if task not in merged["tasks"]:
                merged["tasks"].append(task)
        for model_name, model_payload in payload.get("results", {}).items():
            merged_model = merged["results"].setdefault(model_name, {"task_metrics": {}})
            merged_model["task_metrics"].update(model_payload.get("task_metrics", {}))
    return merged


def format_score(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    separator = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def task_score(results: dict[str, Any], model_name: str, task_name: str) -> float | None:
    score = results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score")
    if score is None:
        return None
    return float(score)


def evaluation_table(task_order: list[str], results: dict[str, Any]) -> str:
    quant_models = [name for name in MODEL_ORDER if name != "fp"]
    headers = ["Task"] + [DISPLAY_NAMES[name] for name in MODEL_ORDER] + ["Best Quant"]
    rows: list[list[str]] = []
    for task_name in task_order:
        row = [task_name]
        best_model = None
        best_score = -1.0
        for model_name in MODEL_ORDER:
            score = task_score(results, model_name, task_name)
            row.append(format_score(score))
        for model_name in quant_models:
            score = task_score(results, model_name, task_name)
            if score is not None and score > best_score:
                best_model = model_name
                best_score = score
        row.append(f"{DISPLAY_NAMES[best_model]} ({best_score:.4f})" if best_model else "-")
        rows.append(row)

    mean_row = ["overall_mean"]
    best_model = None
    best_score = -1.0
    for model_name in MODEL_ORDER:
        values = [task_score(results, model_name, task_name) for task_name in task_order]
        values = [value for value in values if value is not None]
        mean_value = sum(values) / len(values) if values else None
        mean_row.append(format_score(mean_value))
        if model_name != "fp" and mean_value is not None and mean_value > best_score:
            best_model = model_name
            best_score = mean_value
    mean_row.append(f"{DISPLAY_NAMES[best_model]} ({best_score:.4f})" if best_model else "-")
    rows.append(mean_row)
    return build_markdown_table(headers, rows)


def collect_all_task_scores(local_data: dict[str, Any], external_data: dict[str, Any], model_name: str) -> dict[str, float]:
    payload: dict[str, float] = {}
    for task_name in local_data["tasks"]:
        score = task_score(local_data["results"], model_name, task_name)
        if score is not None:
            payload[f"local::{task_name}"] = score
    for task_name in external_data["tasks"]:
        score = task_score(external_data["results"], model_name, task_name)
        if score is not None:
            payload[f"external::{task_name}"] = score
    return payload


def mean_abs_gap(reference_scores: dict[str, float], target_scores: dict[str, float]) -> float | None:
    shared_tasks = sorted(set(reference_scores) & set(target_scores))
    if not shared_tasks:
        return None
    gaps = [abs(target_scores[name] - reference_scores[name]) for name in shared_tasks]
    return float(sum(gaps) / len(gaps))


def combined_rows(local_data: dict[str, Any], external_data: dict[str, Any]) -> list[dict[str, Any]]:
    wiki_scores = collect_all_task_scores(local_data, external_data, "wikitext2")
    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        scores = collect_all_task_scores(local_data, external_data, model_name)
        combined_mean_value = float(sum(scores.values()) / len(scores)) if scores else None
        delta_vs_wiki = None
        if combined_mean_value is not None and wiki_scores:
            wiki_mean = float(sum(wiki_scores.values()) / len(wiki_scores))
            delta_vs_wiki = combined_mean_value - wiki_mean
        rows.append(
            {
                "model": model_name,
                "display_name": DISPLAY_NAMES[model_name],
                "num_tasks": len(scores),
                "combined_mean": combined_mean_value,
                "delta_vs_wikitext2": delta_vs_wiki,
                "mean_abs_gap_to_wikitext2": mean_abs_gap(wiki_scores, scores) if model_name != "wikitext2" else 0.0,
            }
        )
    return rows


def combined_table(rows: list[dict[str, Any]]) -> str:
    headers = ["Model", "Tasks", "Combined Mean", "Delta vs WikiText2", "Mean Abs Gap vs WikiText2"]
    table_rows = [
        [
            row["display_name"],
            str(row["num_tasks"]),
            format_score(row["combined_mean"]),
            format_score(row["delta_vs_wikitext2"]),
            format_score(row["mean_abs_gap_to_wikitext2"]),
        ]
        for row in rows
    ]
    return build_markdown_table(headers, table_rows)


def token_counter(rows: list[dict[str, Any]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        for token in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", row["text"].lower()):
            if len(token) >= 4 and token not in STOPWORDS:
                counter[token] += 1
    return counter


def js_divergence(left: Counter[str], right: Counter[str]) -> float:
    vocab = set(left) | set(right)
    if not vocab:
        return 0.0
    left_total = sum(left.values()) or 1
    right_total = sum(right.values()) or 1
    eps = 1e-12
    divergence = 0.0
    for token in vocab:
        left_prob = left.get(token, 0) / left_total
        right_prob = right.get(token, 0) / right_total
        midpoint = 0.5 * (left_prob + right_prob)
        if left_prob > 0:
            divergence += 0.5 * left_prob * math.log((left_prob + eps) / (midpoint + eps), 2)
        if right_prob > 0:
            divergence += 0.5 * right_prob * math.log((right_prob + eps) / (midpoint + eps), 2)
    return float(divergence)


def top_distinctive_tokens(base: Counter[str], target: Counter[str], topn: int = 8) -> list[str]:
    base_total = sum(base.values()) or 1
    target_total = sum(target.values()) or 1
    alpha = 0.5
    base_vocab = max(len(base), 1)
    target_vocab = max(len(target), 1)
    scored: list[tuple[float, str]] = []
    for token, count in target.items():
        if count < 2:
            continue
        score = math.log((count + alpha) / (target_total + alpha * target_vocab)) - math.log(
            (base.get(token, 0) + alpha) / (base_total + alpha * base_vocab)
        )
        scored.append((score, token))
    scored.sort(reverse=True)
    return [token for _, token in scored[:topn]]


def relation_analysis(manifest: dict[str, Any]) -> dict[str, Any]:
    loaded_rows = {name: read_jsonl(Path(info["path"])) for name, info in manifest["datasets"].items()}
    wiki_counter = token_counter(loaded_rows["wikitext2"])
    payload: dict[str, Any] = {}
    for name, rows in loaded_rows.items():
        counter = token_counter(rows)
        payload[name] = {
            "js_divergence_to_wikitext2": 0.0 if name == "wikitext2" else js_divergence(counter, wiki_counter),
            "top_distinctive_tokens_vs_wikitext2": [] if name == "wikitext2" else top_distinctive_tokens(wiki_counter, counter),
        }
    return payload


def subset_table(manifest: dict[str, Any], relation: dict[str, Any]) -> str:
    ordered_datasets = [
        "wikitext2",
        "gsm8k_high",
        "gsm8k_mid",
        "gsm8k_low",
        "webfine_edu_high",
        "webfine_edu_mid",
        "webfine_edu_low",
    ]
    headers = ["Subset", "Source", "Samples", "Mean Cosine", "Mean Words", "Mean Digits", "JSD to WikiText2"]
    rows: list[list[str]] = []
    for name in ordered_datasets:
        info = manifest["datasets"][name]
        rows.append(
            [
                DISPLAY_NAMES[name],
                info.get("source_name", name),
                str(int(info["num_samples"])),
                format_score(info.get("weighted_mean_cosine_mean")),
                format_score(info.get("mean_word_count")),
                format_score(info.get("mean_digit_count")),
                format_score(relation[name]["js_divergence_to_wikitext2"]),
            ]
        )
    return build_markdown_table(headers, rows)


def source_alignment_table(rows: list[dict[str, Any]], source_name: str) -> str:
    headers = ["Subset", "Combined Mean", "Delta vs WikiText2", "Mean Abs Gap vs WikiText2"]
    model_names = SOURCE_BUCKETS[source_name]
    table_rows = []
    for model_name in model_names:
        row = next(item for item in rows if item["model"] == model_name)
        table_rows.append(
            [
                row["display_name"],
                format_score(row["combined_mean"]),
                format_score(row["delta_vs_wikitext2"]),
                format_score(row["mean_abs_gap_to_wikitext2"]),
            ]
        )
    return build_markdown_table(headers, table_rows)


def build_similarity_narrative(
    manifest: dict[str, Any],
    combined: list[dict[str, Any]],
    relation: dict[str, Any],
    source_name: str,
) -> list[str]:
    run_info = manifest["candidate_runs"][source_name]
    bucket_summaries = run_info["bucket_summaries"]
    source_rows = [row for row in combined if row["model"] in SOURCE_BUCKETS[source_name]]
    best_gap_row = min(source_rows, key=lambda row: row["mean_abs_gap_to_wikitext2"] if row["mean_abs_gap_to_wikitext2"] is not None else 1e9)
    best_mean_row = max(source_rows, key=lambda row: row["combined_mean"] if row["combined_mean"] is not None else -1e9)

    subset_names = SOURCE_BUCKETS[source_name]
    js_values = {name: relation[name]["js_divergence_to_wikitext2"] for name in subset_names}
    lowest_js_subset = min(js_values, key=js_values.get)

    lines = [
        f"- {source_name} 候选池一共打分 {run_info['num_candidates']} 条样本。按 blockwise weighted cosine 分桶后，high / mid / low 的均值分别是 {bucket_summaries['high']['score_mean']:.4f} / {bucket_summaries['mid']['score_mean']:.4f} / {bucket_summaries['low']['score_mean']:.4f}。",
        f"- 从量化结果看，和 WikiText2 最接近的是 {best_gap_row['display_name']}，它的 Mean Abs Gap vs WikiText2 为 {best_gap_row['mean_abs_gap_to_wikitext2']:.4f}。如果这个桶同时就是 high，说明 blockwise 梯度相似度对该源域具备直接筛选价值。",
        f"- 单看综合均值，这个源域里最好的量化子集是 {best_mean_row['display_name']}，Combined Mean 为 {best_mean_row['combined_mean']:.4f}。这和“最像 WikiText2”不一定是同一个目标，报告里两者都保留。",
        f"- 文本统计上，和 WikiText2 词分布最接近的是 {DISPLAY_NAMES[lowest_js_subset]}，JSD 只有 {js_values[lowest_js_subset]:.4f}。这能帮助区分“文本表面更像”与“block 梯度更像”是否一致。",
        f"- representative high 样本预览：{bucket_summaries['high']['representative']['text_preview']}",
        f"- representative low 样本预览：{bucket_summaries['low']['representative']['text_preview']}",
    ]
    distinctive = relation[subset_names[0]]["top_distinctive_tokens_vs_wikitext2"]
    if distinctive:
        lines.append(f"- {DISPLAY_NAMES[subset_names[0]]} 相对 WikiText2 更突出的词包括：{', '.join(distinctive[:6])}。")
    return lines


def build_report(
    manifest: dict[str, Any],
    local_data: dict[str, Any],
    external_data: dict[str, Any],
    combined: list[dict[str, Any]],
    relation: dict[str, Any],
) -> str:
    lines = [
        "# Qwen3-8B per-block 梯度相似度校准实验报告",
        "",
        "## 1. 实验目标",
        "- 用 WikiText2 作为参考集，在 Qwen3-8B 上统计每个 decoder block 的 7 个 linear weight 梯度。",
        "- 每个 linear 先沿非 hidden 维做 mean(abs(grad))，得到一个 hidden-size 向量，再把 q/k/v/o/gate/up/down 七段直接 concat，形成 block 级梯度向量。",
        "- 分别在 GSM8K 和 WebFine-Edu 候选池里逐条打分，按照和 WikiText2 的 weighted mean block cosine 排序，独立切出 high / mid / low 三个 128 样本校准集。",
        "- 对 7 个校准集统一做 AutoRound W4A16 量化，并在更完整的本地 + 外部测试集上比较它们和 WikiText2 的一致性。",
        "",
        "## 2. 实验设置",
        f"- 模型：{manifest['model']}",
        f"- 参考集：{manifest['selection_strategy']['reference_source']}，参考样本数 {manifest['selection_strategy']['reference_max_samples']}",
        f"- block 向量定义：7 个 linear 按 {', '.join(manifest['selection_strategy']['block_vector_definition']['linear_order'])} 排列，每段长度 {manifest['selection_strategy']['block_vector_definition']['segment_length']}，最终每个 block 向量维度 {manifest['reference_anchor']['block_vector_size']}",
        "- 量化：AutoRound W4A16, seqlen=512, nsamples=128, iters=200, batch_size=8, concat=true",
        "- 设备：梯度筛样、量化与本地评测沿用此前在当前服务器 GPU 4 上串行生成的结果；本次续跑将剩余外部评测收尾切到 GPU 7 完成，最终汇总基于这些已有产物生成，除 GPU 4 / GPU 7 外未触碰其他卡。",
        "- 本地测试集：arc_challenge, boolq, gpqa_diamond_0_shot, gsm8k, hellaswag, mathqa, medmcqa, mmlu, piqa",
        "- 外部测试集：arc_easy, pubmedqa, medqa, ceval_computer_network, ceval_college_physics, cmmlu_astronomy, cmmlu_machine_learning, humaneval",
        "",
        "## 3. 校准集概览",
        subset_table(manifest, relation),
        "",
        "## 4. 本地扩展测试集逐任务结果",
        evaluation_table(local_data["tasks"], local_data["results"]),
        "",
        "## 5. 外部测试集逐任务结果",
        evaluation_table(external_data["tasks"], external_data["results"]),
        "",
        "## 6. 全部任务综合结果",
        combined_table(combined),
        "",
        "## 7. GSM8K 梯度相似度分析",
        "![GSM8K weighted cosine 直方图](figures/gsm8k_weighted_cosine_histogram.png)",
        "",
        "![GSM8K bucket x block cosine 热力图](figures/gsm8k_bucket_block_cosine_heatmap.png)",
        "",
        "![GSM8K block x 7-linear 强度示例](figures/gsm8k_block_linear_strength_examples.png)",
        "",
        source_alignment_table(combined, "gsm8k"),
        "",
        *build_similarity_narrative(manifest, combined, relation, "gsm8k"),
        "",
        "## 8. WebFine-Edu 梯度相似度分析",
        "![WebFine-Edu weighted cosine 直方图](figures/webfine_edu_weighted_cosine_histogram.png)",
        "",
        "![WebFine-Edu bucket x block cosine 热力图](figures/webfine_edu_bucket_block_cosine_heatmap.png)",
        "",
        "![WebFine-Edu block x 7-linear 强度示例](figures/webfine_edu_block_linear_strength_examples.png)",
        "",
        source_alignment_table(combined, "webfine_edu"),
        "",
        *build_similarity_narrative(manifest, combined, relation, "webfine_edu"),
        "",
        "## 9. 结论",
    ]

    gsm8k_best = min(
        [row for row in combined if row["model"] in SOURCE_BUCKETS["gsm8k"]],
        key=lambda row: row["mean_abs_gap_to_wikitext2"] if row["mean_abs_gap_to_wikitext2"] is not None else 1e9,
    )
    webfine_best = min(
        [row for row in combined if row["model"] in SOURCE_BUCKETS["webfine_edu"]],
        key=lambda row: row["mean_abs_gap_to_wikitext2"] if row["mean_abs_gap_to_wikitext2"] is not None else 1e9,
    )

    lines.extend(
        [
            f"- 对 GSM8K 来说，最接近 WikiText2 量化表现的是 {gsm8k_best['display_name']}，它的 Mean Abs Gap vs WikiText2 为 {gsm8k_best['mean_abs_gap_to_wikitext2']:.4f}。这直接回答了 per-block 梯度相似度在 GSM8K 内部是否能作为筛样标准。",
            f"- 对 WebFine-Edu 来说，最接近 WikiText2 量化表现的是 {webfine_best['display_name']}，它的 Mean Abs Gap vs WikiText2 为 {webfine_best['mean_abs_gap_to_wikitext2']:.4f}。如果 high 不是最接近的一桶，就说明这个源域里“文本更像”与“block 梯度更像”并没有完全等价。",
            "- 两个源域都保留了相同的排序规则和相同的 block 向量定义，因此结论可以直接横向比较；high / mid / low 的差别不再来自规则切换，而只来自候选池本身。",
            "- 报告里的 block x 7-linear 热力图专门用于解释为什么某些样本虽然文本上接近，但 block 梯度分布仍和 WikiText2 偏离，或者反过来。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    manifest = read_json(Path(args.manifest))
    local_data = merge_local_eval([Path(path) for path in args.local_eval])
    external_data = merge_external_eval([Path(path) for path in args.external_eval])
    relation = relation_analysis(manifest)
    combined = combined_rows(local_data, external_data)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_payload = {
        "manifest": manifest,
        "local": local_data,
        "external": external_data,
        "relation": relation,
        "combined": combined,
    }
    (out_dir / "combined_analysis.json").write_text(
        json.dumps(analysis_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_text = build_report(manifest, local_data, external_data, combined, relation)
    report_path = Path(args.report_file)
    ensure_parent(report_path)
    report_path.write_text(report_text, encoding="utf-8")
    print(json.dumps({"report": str(report_path), "analysis": str(out_dir / 'combined_analysis.json')}, ensure_ascii=False))


if __name__ == "__main__":
    main()