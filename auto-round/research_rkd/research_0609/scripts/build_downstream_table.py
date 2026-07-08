#!/usr/bin/env python3
"""Build downstream markdown tables for Qwen3-8B and Qwen3.5-9B."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    "agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa",
]
CALIB_GROUPS = [("gsm8k_math", "GSM8K 校准"), ("arabic", "Arabic 校准")]
# W4-MSE on GSM8K/Arabic calib: reuse exp1_biased_calib (0528) seven-task scores.
BIASED_CALIB_EVAL = (
    ROOT.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)
CALIB_MSE_RESULT_KEYS = {
    "gsm8k_math": "w4_gsm8k_math_mse",
    "arabic": "w4_arabic_mse",
}
CALIB_RETRAIN_VARIANTS = [
    ("mse", "w4_mse"),
    ("abl_tail_a2_mse_last_band_fkl", "w4_loq"),
    ("abl_mid_h3_huber", "w4_loq"),
    ("loq_huber_last_band", "w4_loq"),
]
CALIB_RETRAIN_LABELS = {
    "mse": "② W4-MSE",
    "abl_tail_a2_mse_last_band_fkl": "③ 仅末层 RKL",
    "abl_mid_h3_huber": "④ 仅中间 Huber",
    "loq_huber_last_band": "⑤ LOQ Huber+末层RKL",
}

RKL_EVAL_REF = (
    ROOT.parent.parent / "research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json"
)

MODEL_META = {
    "qwen3_8b": {
        "title": "Qwen3-8B",
        "fp_src": "research/research_0528/exp2_rkl_loss/results/qwen3_8b/fp_eval.json",
        "pile_mse_src": "research/research_0528/exp2_rkl_loss/results/qwen3_8b/bit4/eval.json",
        "include_full_rkl": True,
    },
    "qwen35_9b": {
        "title": "Qwen3.5-9B",
        "fp_src": "research/research_0528/exp2_rkl_loss/results/qwen35_9b/fp_eval.json",
        "pile_mse_src": None,
        "include_full_rkl": False,
    },
}


def load_json(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def fp_scores(model: str) -> dict[str, float]:
    src = ROOT.parent.parent / MODEL_META[model]["fp_src"]
    data = load_json(src)
    if not data:
        return {}
    tm = data.get("results", {}).get("fp", {}).get("task_metrics", {})
    return {t: tm[t]["primary_score"] for t in TASKS if t in tm}


def load_partial(eval_dir: Path, name: str) -> dict | None:
    for suffix, ref_key in CALIB_MSE_RESULT_KEYS.items():
        if name == f"eval.partial.w4_mse_{suffix}.json":
            ref = load_calib_mse_ref(suffix, ref_key)
            if ref is not None:
                return ref
    path = eval_dir / name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    early = name.replace("eval.partial.", "eval.partial.early.")
    if (eval_dir / early).exists():
        return json.loads((eval_dir / early).read_text(encoding="utf-8"))
    if name == "eval.partial.w4_rkl_ref.json" and RKL_EVAL_REF.exists():
        return json.loads(RKL_EVAL_REF.read_text(encoding="utf-8"))
    return None


def load_calib_mse_ref(suffix: str, ref_key: str) -> dict | None:
    data = load_json(BIASED_CALIB_EVAL)
    if not data or ref_key not in data.get("results", {}):
        return None
    return {
        "tasks": TASKS,
        "results": {f"w4_mse_{suffix}": data["results"][ref_key]},
    }


def task_score(results: dict, key: str, task: str) -> float | None:
    model = results.get(key)
    if not model:
        return None
    tm = model.get("task_metrics", {})
    if task not in tm:
        return None
    return tm[task].get("primary_score")


def fmt(v: float | None, done: bool) -> str:
    if v is None:
        return "—" if done else "**未完成**"
    return f"{v:.4f}"


def mean_score(results: dict, key: str, tasks: list[str]) -> str:
    scores = [task_score(results, key, t) for t in tasks]
    n = sum(s is not None for s in scores)
    if n == 0:
        return "**未完成**"
    if n < len(tasks):
        m = sum(s for s in scores if s is not None) / n
        return f"{m:.4f} ({n}/{len(tasks)})"
    return f"{sum(scores) / len(tasks):.4f}"  # type: ignore[arg-type]


def build_rows(methods: list[tuple[str, str, str]], eval_dir: Path) -> list[str]:
    caches = {stem: load_partial(eval_dir, stem) for _, _, stem in methods}
    header = "| 方法 | " + " | ".join(TASKS) + " | 均值 |"
    sep = "|------|" + "|".join(["------"] * len(TASKS)) + "|------|"
    lines = [header, sep]
    for label, key, stem in methods:
        data = caches.get(stem)
        if data is None:
            row = [label] + ["**未完成**"] * len(TASKS) + ["**未完成**"]
            lines.append("| " + " | ".join(row) + " |")
            continue
        results = data["results"]
        task_list = data.get("tasks", TASKS)
        cells = []
        for task in TASKS:
            if task not in task_list and task_score(results, key, task) is None:
                cells.append("**未完成**")
            else:
                cells.append(fmt(task_score(results, key, task), task in task_list))
        lines.append("| " + " | ".join([label, *cells, mean_score(results, key, TASKS)]) + " |")
    return lines


def fp_row(model: str) -> str:
    scores = fp_scores(model)
    if not scores:
        return "| ① FP | " + " | ".join(["**未完成**"] * len(TASKS)) + " | **未完成** |"
    cells = [f"{scores.get(t, 0):.4f}" if t in scores else "—" for t in TASKS]
    mean_v = sum(scores[t] for t in TASKS if t in scores) / len([t for t in TASKS if t in scores])
    return "| ① FP | " + " | ".join(cells) + f" | {mean_v:.4f} |"


def pile_methods(model: str, eval_dir: Path) -> list[tuple[str, str, str]]:
    methods: list[tuple[str, str, str]] = []
    mse_src = MODEL_META[model].get("pile_mse_src")
    if mse_src:
        methods.append(("② W4-MSE", "w4_mse", "eval.partial.w4_mse.json"))
    else:
        methods.append(("② W4-MSE", "w4_mse", "eval.partial.w4_mse.json"))
    if MODEL_META[model]["include_full_rkl"]:
        methods.append(("全网 Band-RKL", "w4_rkl", "eval.partial.w4_rkl_ref.json"))
    methods.extend([
        ("③ 仅末层 RKL", "w4_loq_abl_tail_a2_mse_last_band_fkl", "eval.partial.w4_loq_abl_tail_a2_mse_last_band_fkl.json"),
        ("④ 仅中间 Huber", "w4_loq_abl_mid_h3_huber", "eval.partial.w4_loq_abl_mid_h3_huber.json"),
        ("⑤ LOQ Huber+末层RKL", "w4_loq_loq_huber_last_band", "eval.partial.w4_loq_loq_huber_last_band.json"),
    ])
    return methods


def calib_methods(suffix: str, title: str) -> list[tuple[str, str, str]]:
    methods: list[tuple[str, str, str]] = []
    for variant, prefix in CALIB_RETRAIN_VARIANTS:
        base = CALIB_RETRAIN_LABELS[variant]
        if prefix == "w4_mse":
            key = f"w4_mse_{suffix}"
            label = f"{base}（{title}重训）"
        else:
            key = f"w4_loq_{suffix}_{variant}"
            label = f"{base}（{title}）"
        methods.append((label, key, f"eval.partial.{key}.json"))
    return methods


def build_model_section(model: str) -> str:
    eval_dir = ROOT / "results" / model / "bit4"
    title = MODEL_META[model]["title"]
    sections = [f"## {title}\n", "### 默认校准集 pile-10k\n"]
    pile = build_rows(pile_methods(model, eval_dir), eval_dir)
    pile.insert(2, fp_row(model))
    sections.append("\n".join(pile))
    for suffix, cal_title in CALIB_GROUPS:
        sections.append(f"\n### {cal_title}（换校准集重训 ②③④⑤）\n")
        sections.append("\n".join(build_rows(calib_methods(suffix, cal_title), eval_dir)))
    return "\n".join(sections) + "\n"


def build_table() -> str:
    return build_model_section("qwen3_8b") + "\n---\n\n" + build_model_section("qwen35_9b")


def main() -> None:
    table = build_table()
    out = ROOT / "results" / "downstream_table.md"
    out.write_text(table, encoding="utf-8")
    print(table)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
