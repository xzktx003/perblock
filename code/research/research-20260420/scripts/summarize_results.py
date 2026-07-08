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


STOPWORDS = {
    "about", "after", "again", "against", "because", "before", "being", "between", "could", "every",
    "first", "found", "from", "have", "into", "later", "other", "people", "should", "their", "there",
    "these", "those", "through", "under", "until", "where", "which", "while", "would", "your", "with",
    "that", "this", "they", "them", "than", "were", "when", "what", "then", "some", "such", "many",
    "more", "most", "only", "over", "also", "upon", "like", "just", "each", "does", "been", "has",
    "had", "will", "shall", "here", "whose", "using", "used", "make", "made", "very", "much", "well",
}

DISPLAY_NAMES = {
    "fp": "FP",
    "wikitext2": "WikiText2",
    "gsm8k_low": "GSM8K-Low",
    "gsm8k_mid": "GSM8K-Mid",
    "gsm8k_high": "GSM8K-High",
}

QUANT_MODELS = ["wikitext2", "gsm8k_low", "gsm8k_mid", "gsm8k_high"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge local/external evaluation outputs and generate a markdown report.")
    parser.add_argument("--manifest", required=True, help="Path to calibration_manifest.json.")
    parser.add_argument("--local-eval", action="append", default=[], help="One or more local benchmark suite json outputs.")
    parser.add_argument("--external-eval", action="append", default=[], help="One or more external task json outputs.")
    parser.add_argument("--out-dir", required=True, help="Directory for analysis side products.")
    parser.add_argument("--report-file", required=True, help="Path to the final markdown report.")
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
            merged["results"][model_name] = model_payload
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
    for model_payload in merged["results"].values():
        scores = [
            float(model_payload["task_metrics"][task]["primary_score"])
            for task in merged["tasks"]
            if task in model_payload["task_metrics"]
        ]
        model_payload["mean_primary_score"] = float(sum(scores) / len(scores)) if scores else None
    return merged


def tokenize_alpha(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def content_counter(rows: list[dict[str, Any]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        for token in tokenize_alpha(row["text"]):
            if len(token) >= 4 and token not in STOPWORDS:
                counter[token] += 1
    return counter


def text_feature_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    word_counts: list[int] = []
    sentence_counts: list[int] = []
    eq_counts: list[int] = []
    digit_counts: list[int] = []
    capitalized_counts: list[int] = []
    for row in rows:
        text = row["text"]
        word_counts.append(len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?", text)))
        sentence_counts.append(len(re.findall(r"[.!?]+", text)) or 1)
        eq_counts.append(text.count("<<"))
        digit_counts.append(len(re.findall(r"\d", text)))
        capitalized_counts.append(len(re.findall(r"\b[A-Z][a-z]{2,}\b", text)))
    return {
        "mean_words": statistics.fmean(word_counts),
        "mean_sentences": statistics.fmean(sentence_counts),
        "mean_equation_markers": statistics.fmean(eq_counts),
        "mean_digit_count": statistics.fmean(digit_counts),
        "mean_capitalized_words": statistics.fmean(capitalized_counts),
        "content_counter": content_counter(rows),
    }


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
        mean_prob = 0.5 * (left_prob + right_prob)
        if left_prob > 0:
            divergence += 0.5 * left_prob * math.log((left_prob + eps) / (mean_prob + eps), 2)
        if right_prob > 0:
            divergence += 0.5 * right_prob * math.log((right_prob + eps) / (mean_prob + eps), 2)
    return float(divergence)


def top_shared_tokens(left: Counter[str], right: Counter[str], topn: int = 8) -> list[str]:
    left_total = sum(left.values()) or 1
    right_total = sum(right.values()) or 1
    shared: list[tuple[float, str]] = []
    for token in set(left) & set(right):
        score = min(left[token] / left_total, right[token] / right_total)
        shared.append((score, token))
    shared.sort(reverse=True)
    return [token for _, token in shared[:topn]]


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
        score = math.log((count + alpha) / (target_total + alpha * target_vocab)) - math.log((base.get(token, 0) + alpha) / (base_total + alpha * base_vocab))
        scored.append((score, token))
    scored.sort(reverse=True)
    return [token for _, token in scored[:topn]]


def build_relation_analysis(manifest: dict[str, Any]) -> dict[str, Any]:
    loaded_rows = {name: read_jsonl(Path(info["path"])) for name, info in manifest["datasets"].items()}
    datasets: dict[str, Any] = {}
    wiki_features = text_feature_summary(loaded_rows["wikitext2"])
    wiki_counter = wiki_features.pop("content_counter")
    for name, rows in loaded_rows.items():
        features = text_feature_summary(rows)
        counter = features.pop("content_counter")
        payload = {
            **features,
            "examples": manifest["datasets"][name].get("examples", []),
        }
        if name == "wikitext2":
            payload.update(
                {
                    "js_divergence_to_wikitext2": 0.0,
                    "top_shared_tokens_with_wikitext2": top_shared_tokens(wiki_counter, wiki_counter),
                    "top_distinctive_tokens_vs_wikitext2": [],
                }
            )
        else:
            payload.update(
                {
                    "js_divergence_to_wikitext2": js_divergence(counter, wiki_counter),
                    "top_shared_tokens_with_wikitext2": top_shared_tokens(counter, wiki_counter),
                    "top_distinctive_tokens_vs_wikitext2": top_distinctive_tokens(wiki_counter, counter),
                }
            )
            if name.startswith("gsm8k_"):
                payload["mean_correlation_score"] = manifest["datasets"][name].get("network_spearman_weighted_mean")
        datasets[name] = payload
    return datasets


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


def evaluation_table(task_order: list[str], results: dict[str, Any]) -> str:
    model_order = ["fp"] + QUANT_MODELS
    headers = ["Task"] + [DISPLAY_NAMES[name] for name in model_order] + ["Best Quant"]
    rows: list[list[str]] = []
    for task_name in task_order:
        row = [task_name]
        best_model = None
        best_score = -1.0
        for model_name in model_order:
            score = results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score")
            row.append(format_score(score))
        for model_name in QUANT_MODELS:
            score = results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score")
            if score is not None and float(score) > best_score:
                best_model = model_name
                best_score = float(score)
        row.append(f"{DISPLAY_NAMES[best_model]} ({best_score:.4f})" if best_model else "-")
        rows.append(row)

    mean_row = ["overall_mean"]
    for model_name in model_order:
        scores = [
            float(results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score"))
            for task_name in task_order
            if results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score") is not None
        ]
        mean_row.append(format_score(sum(scores) / len(scores) if scores else None))

    best_quant_model = None
    best_quant_score = -1.0
    for model_name in QUANT_MODELS:
        scores = [
            float(results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score"))
            for task_name in task_order
            if results.get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score") is not None
        ]
        if scores:
            mean_value = sum(scores) / len(scores)
            if mean_value > best_quant_score:
                best_quant_model = model_name
                best_quant_score = mean_value
    mean_row.append(f"{DISPLAY_NAMES[best_quant_model]} ({best_quant_score:.4f})" if best_quant_model else "-")
    rows.append(mean_row)
    return build_markdown_table(headers, rows)


def combined_mean(local_data: dict[str, Any], external_data: dict[str, Any]) -> list[dict[str, Any]]:
    combined_rows: list[dict[str, Any]] = []
    for model_name in ["fp"] + QUANT_MODELS:
        scores: list[float] = []
        for task_name in local_data["tasks"]:
            score = local_data["results"].get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score")
            if score is not None:
                scores.append(float(score))
        for task_name in external_data["tasks"]:
            score = external_data["results"].get(model_name, {}).get("task_metrics", {}).get(task_name, {}).get("primary_score")
            if score is not None:
                scores.append(float(score))
        combined_rows.append(
            {
                "model": model_name,
                "display_name": DISPLAY_NAMES[model_name],
                "num_tasks": len(scores),
                "combined_mean": float(sum(scores) / len(scores)) if scores else None,
            }
        )
    return combined_rows


def combined_summary_table(rows: list[dict[str, Any]]) -> str:
    headers = ["Model", "Tasks", "Combined Mean", "Delta vs WikiText2"]
    wiki_value = next((row["combined_mean"] for row in rows if row["model"] == "wikitext2"), None)
    table_rows = []
    for row in rows:
        delta = None if wiki_value is None or row["combined_mean"] is None else row["combined_mean"] - wiki_value
        table_rows.append([
            row["display_name"],
            str(row["num_tasks"]),
            format_score(row["combined_mean"]),
            format_score(delta),
        ])
    return build_markdown_table(headers, table_rows)


def relation_table(relation: dict[str, Any]) -> str:
    headers = ["Subset", "Mean Words", "Mean Sentences", "Eq Markers", "Capitalized Words", "JSD to WikiText2"]
    rows = []
    for name in ["wikitext2", "gsm8k_high", "gsm8k_mid", "gsm8k_low"]:
        payload = relation[name]
        rows.append([
            DISPLAY_NAMES[name],
            format_score(payload["mean_words"]),
            format_score(payload["mean_sentences"]),
            format_score(payload["mean_equation_markers"]),
            format_score(payload["mean_capitalized_words"]),
            format_score(payload["js_divergence_to_wikitext2"]),
        ])
    return build_markdown_table(headers, rows)


def build_relation_narrative(relation: dict[str, Any]) -> list[str]:
    high = relation["gsm8k_high"]
    mid = relation["gsm8k_mid"]
    low = relation["gsm8k_low"]
    return [
        f"- 三个 GSM8K 子集的 domain 实际相同，差别主要来自同域内部的表达风格，而不是题材来源切换。高相关样本的平均相关分数为 {high['mean_correlation_score']:.4f}，中相关为 {mid['mean_correlation_score']:.4f}，低相关为 {low['mean_correlation_score']:.4f}。",
        f"- 结构上，高相关样本明显更长：平均 {high['mean_words']:.1f} 词、{high['mean_sentences']:.1f} 句；低相关样本只有 {low['mean_words']:.1f} 词、{low['mean_sentences']:.1f} 句。这说明高相关样本通常带有更完整的叙事背景，而低相关样本更接近短模板算术题。",
        f"- 与 WikiText2 的词汇分布距离上，高相关子集的 JSD 为 {high['js_divergence_to_wikitext2']:.4f}，低于中相关的 {mid['js_divergence_to_wikitext2']:.4f} 和低相关的 {low['js_divergence_to_wikitext2']:.4f}。这支持“高相关样本更接近通用叙事/说明文本骨架”的判断。",
        f"- 高相关样本并不是“更少做数学”。它们平均包含 {high['mean_equation_markers']:.2f} 个公式展开，高于低相关样本的 {low['mean_equation_markers']:.2f}。真正的差别在于，高相关样本把运算放在更长的背景描述里，因此同时具备更强的逻辑链条和自然语言上下文。",
        f"- 从类似实体名的首字母大写词数量看，高相关样本平均为 {high['mean_capitalized_words']:.2f}，高于低相关样本的 {low['mean_capitalized_words']:.2f}。这与 WikiText2 中常见的人名、地名、机构名风格更接近，说明高相关样本更像“叙事包裹下的多步数学题”。",
    ]


def examples_markdown(relation: dict[str, Any], subset_name: str) -> str:
    lines = [f"### {DISPLAY_NAMES[subset_name]} 示例"]
    for example in relation[subset_name]["examples"]:
        score = example.get("network_spearman_weighted")
        score_part = f"，score={score:.4f}" if score is not None else ""
        lines.append(f"- raw_index={example['raw_index']}{score_part}：{example['preview']}")
    return "\n".join(lines)


def build_report(manifest: dict[str, Any], local_data: dict[str, Any], external_data: dict[str, Any], relation: dict[str, Any]) -> str:
    calibration_rows = []
    for name in ["wikitext2", "gsm8k_high", "gsm8k_mid", "gsm8k_low"]:
        info = manifest["datasets"][name]
        calibration_rows.append([
            DISPLAY_NAMES[name],
            str(info["num_samples"]),
            format_score(info.get("network_spearman_weighted_mean")),
            f"{format_score(info.get('network_spearman_weighted_min'))} - {format_score(info.get('network_spearman_weighted_max'))}" if name != "wikitext2" else "-",
            format_score(info["mean_word_count"]),
            format_score(info["mean_equation_markers"]),
        ])

    lines = [
        "# GSM8K 相关性分桶量化评估报告",
        "",
        "## 1. 实验目标",
        "- 基于 20260416 的 WikiText2 通道锚点排序结果，从 GSM8K 中抽取与 WikiText2 相关性低、中、高的三组 128 样本校准集。",
        "- 使用同一个 Qwen3-8B 基座模型，在 calib_bench 环境中做 AutoRound W4A16 量化，并与原始 WikiText2 校准集对照。",
        "- 在本地 benchmark suite v2 与外部扩展任务上记录每一个测试集的结果，而不是只看最终均值。",
        "",
        "## 2. 实验设置",
        "- 模型：/data01/home/chenzx/model/Qwen3-8B",
        "- 量化：AutoRound W4A16, seqlen=512, nsamples=128, iters=200, batch_size=8, concat=true",
        "- 环境：calib_bench",
        "- GPU：量化与本地评测复用已完成产物；外部评测补跑仅使用 1、2 号卡",
        "- 本地任务：arc_challenge, gpqa_diamond_0_shot, mathqa, mmlu, piqa, hellaswag, medmcqa",
        "- 外部任务：arc_easy, pubmedqa, medqa, ceval_computer_network, ceval_college_physics, cmmlu_astronomy, cmmlu_machine_learning, humaneval",
        "",
        "## 3. 校准集统计",
        build_markdown_table(["Subset", "Samples", "Corr Mean", "Corr Range", "Mean Words", "Mean Eq Markers"], calibration_rows),
        "",
        "## 4. 本地 Benchmark Suite 逐任务结果",
        evaluation_table(local_data["tasks"], local_data["results"]),
        "",
        "## 5. 外部扩展任务逐任务结果",
        evaluation_table(external_data["tasks"], external_data["results"]),
        "",
        "## 6. 全部任务综合均值",
        combined_summary_table(combined_mean(local_data, external_data)),
        "",
        "## 7. 与 WikiText2 的关系分析",
        relation_table(relation),
        "",
        *build_relation_narrative(relation),
        "",
        "## 8. 代表样例",
        examples_markdown(relation, "gsm8k_high"),
        "",
        examples_markdown(relation, "gsm8k_mid"),
        "",
        examples_markdown(relation, "gsm8k_low"),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    manifest = read_json(Path(args.manifest))
    local_data = merge_local_eval([Path(path) for path in args.local_eval])
    external_data = merge_external_eval([Path(path) for path in args.external_eval])
    relation = build_relation_analysis(manifest)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_payload = {
        "manifest": manifest,
        "local": local_data,
        "external": external_data,
        "relation": relation,
        "combined_mean": combined_mean(local_data, external_data),
    }
    (out_dir / "combined_analysis.json").write_text(json.dumps(analysis_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    report_text = build_report(manifest, local_data, external_data, relation)
    report_path = Path(args.report_file)
    ensure_parent(report_path)
    report_path.write_text(report_text, encoding="utf-8")
    print(json.dumps({"report": str(report_path), "analysis": str(out_dir / "combined_analysis.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()