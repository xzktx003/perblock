#!/usr/bin/env python3
"""Build downstream evaluation table and final report (research_0612).

Collects results from:
- FP baseline (0609)
- W4-MSE pile/arabic/gsm8k (0609)
- LOQ pile/arabic/gsm8k (0609)
- LALW/ALS/LALW+ALS variants (0612)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BIT4 = RESULTS / "qwen3_8b" / "bit4"
REF_0609 = ROOT.parent / "research_0609" / "results" / "qwen3_8b"
# W4-MSE on GSM8K/Arabic calib: reuse 0528 exp1_biased_calib 7-task scores (same calib, iters=200).
BIASED_CALIB_EVAL = (
    ROOT.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)
CALIB_MSE_KEYS = {
    "arabic": "w4_arabic_mse",
    "gsm8k": "w4_gsm8k_math_mse",
}

TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]


def load_calib_mse_scores(calib: str) -> dict[str, float]:
    """Load complete W4-MSE scores from 0528 biased-calib eval."""
    if not BIASED_CALIB_EVAL.exists():
        return {}
    data = json.loads(BIASED_CALIB_EVAL.read_text())
    key = CALIB_MSE_KEYS[calib]
    tm = data.get("results", {}).get(key, {}).get("task_metrics", {})
    return {t: info["primary_score"] for t, info in tm.items() if t in TASKS}


def load_eval(path: Path, model_key: str | None = None) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    results = data.get("results", {})
    if model_key and model_key in results:
        metrics = results[model_key].get("task_metrics", {})
        return {t: info["primary_score"] for t, info in metrics.items()}
    for key, val in results.items():
        if key == "fp":
            continue
        if "task_metrics" in val:
            return {t: info["primary_score"] for t, info in val["task_metrics"].items()}
    return {}


def collect_all():
    all_results = {}

    # FP baseline
    fp_path = REF_0609 / "fp_eval.json"
    if fp_path.exists():
        d = json.loads(fp_path.read_text())
        fp_metrics = d["results"]["fp"]["task_metrics"]
        all_results["FP"] = {t: fp_metrics[t]["primary_score"] for t in fp_metrics if t in TASKS}

    # 0609 references
    refs_0609 = {
        "W4-MSE (pile)": "eval.partial.w4_mse.json",
        "LOQ (pile)": "eval.partial.w4_loq_loq_huber_last_band.json",
        "W4-MSE (arabic)": "eval.partial.w4_mse_arabic.json",
        "LOQ (arabic)": "eval.partial.w4_loq_arabic_loq_huber_last_band.json",
        "W4-MSE (gsm8k)": "eval.partial.w4_mse_gsm8k_math.json",
        "LOQ (gsm8k)": "eval.partial.w4_loq_gsm8k_math_loq_huber_last_band.json",
    }
    for name, fname in refs_0609.items():
        if name == "W4-MSE (arabic)":
            scores = load_calib_mse_scores("arabic")
        elif name == "W4-MSE (gsm8k)":
            scores = load_calib_mse_scores("gsm8k")
        else:
            path = REF_0609 / "bit4" / fname
            scores = load_eval(path)
        if scores:
            all_results[name] = scores

    # 0612 results
    names_0612 = [
        "lalw_pile", "als_pile", "lalw_als_pile",
        "lalw_arabic", "als_arabic", "lalw_als_arabic",
        "lalw_gsm8k", "lalw_als_gsm8k",
    ]
    display_names = {
        "lalw_pile": "LALW (pile)",
        "als_pile": "ALS (pile)",
        "lalw_als_pile": "LALW+ALS (pile)",
        "lalw_arabic": "LALW (arabic)",
        "als_arabic": "ALS (arabic)",
        "lalw_als_arabic": "LALW+ALS (arabic)",
        "lalw_gsm8k": "LALW (gsm8k)",
        "lalw_als_gsm8k": "LALW+ALS (gsm8k)",
    }
    for name in names_0612:
        # Try full eval first, then priority eval
        path = BIT4 / f"eval.{name}.json"
        scores = load_eval(path)
        if not scores:
            path = BIT4 / f"eval.{name}.priority.json"
            scores = load_eval(path)
        if scores:
            all_results[display_names[name]] = scores

    return all_results


def fmt(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "—"


def gap_str(fp: float | None, v: float | None) -> str:
    if fp is None or v is None:
        return "—"
    g = (fp - v) * 100
    return f"{g:+.2f}%"


def build_table(results: dict, methods: list[str], tasks: list[str], fp_key="FP") -> str:
    fp_scores = results.get(fp_key, {})
    header = "| 方法 | " + " | ".join(tasks) + " | 均值 | Gap vs FP |\n"
    sep = "|------|" + "|------" * len(tasks) + "|------|------|\n"
    rows = []
    for m in methods:
        if m not in results:
            continue
        scores = results[m]
        vals = [fmt(scores.get(t)) for t in tasks]
        valid = [scores[t] for t in tasks if t in scores]
        mean = f"{sum(valid)/len(valid):.4f}" if valid else "—"
        fp_valid = [fp_scores.get(t) for t in tasks if t in scores and t in fp_scores]
        m_valid = [scores[t] for t in tasks if t in scores and t in fp_scores]
        if fp_valid and m_valid:
            avg_gap = (sum(fp_valid) - sum(m_valid)) / len(fp_valid) * 100
            gap = f"{avg_gap:+.2f}%"
        else:
            gap = "—"
        rows.append(f"| {m} | " + " | ".join(vals) + f" | {mean} | {gap} |")
    return header + sep + "\n".join(rows) + "\n"


def main():
    results = collect_all()
    lines = ["# Research 0612: 自适应加权量化实验结果\n"]
    lines.append(f"*自动生成，含{sum(1 for k in results if k != 'FP')}个模型评测结果。*\n")

    # Section 1: Pile-10k calibration
    pile_methods = ["FP", "W4-MSE (pile)", "LOQ (pile)", "LALW (pile)", "ALS (pile)", "LALW+ALS (pile)"]
    pile_available = [m for m in pile_methods if m in results]
    if len(pile_available) > 1:
        lines.append("\n## Pile-10k 校准（域内）\n")
        lines.append(build_table(results, pile_available, TASKS))

    # Section 2: Arabic calibration
    arabic_methods = ["FP", "W4-MSE (arabic)", "LOQ (arabic)", "LALW (arabic)", "ALS (arabic)", "LALW+ALS (arabic)"]
    arabic_available = [m for m in arabic_methods if m in results]
    if len(arabic_available) > 1:
        lines.append("\n## Arabic 校准（跨语言偏移）\n")
        lines.append(build_table(results, arabic_available, TASKS))

    # Section 3: GSM8K calibration
    gsm8k_methods = ["FP", "W4-MSE (gsm8k)", "LOQ (gsm8k)", "LALW (gsm8k)", "LALW+ALS (gsm8k)"]
    gsm8k_available = [m for m in gsm8k_methods if m in results]
    if len(gsm8k_available) > 1:
        lines.append("\n## GSM8K 校准（跨域偏移）\n")
        lines.append(build_table(results, gsm8k_available, TASKS))

    # Section 4: Degradation analysis (focus tasks)
    focus_tasks = ["agieval", "bbh", "arc_challenge"]
    lines.append("\n## 退化重点任务分析\n")
    lines.append("*这些任务在Arabic校准下W4-MSE退化最严重（>2%）*\n")
    fp_s = results.get("FP", {})
    mse_ar = results.get("W4-MSE (arabic)", {})
    loq_ar = results.get("LOQ (arabic)", {})
    lalw_ar = results.get("LALW (arabic)", {})
    lines.append("| Task | FP | W4-MSE(ar) | LOQ(ar) | LALW(ar) | gap(MSE) | gap(LALW) |\n")
    lines.append("|------|-----|------------|---------|----------|----------|-----------|\n")
    for t in focus_tasks:
        fp_v = fp_s.get(t)
        mse_v = mse_ar.get(t)
        loq_v = loq_ar.get(t)
        lalw_v = lalw_ar.get(t)
        lines.append(
            f"| {t} | {fmt(fp_v)} | {fmt(mse_v)} | {fmt(loq_v)} | {fmt(lalw_v)} | "
            f"{gap_str(fp_v, mse_v)} | {gap_str(fp_v, lalw_v)} |\n"
        )

    out = "\n".join(lines)
    out_path = RESULTS / "downstream_table.md"
    out_path.write_text(out)
    print(f"Saved to {out_path}")
    print(out)


if __name__ == "__main__":
    main()
