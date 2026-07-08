#!/usr/bin/env python
"""Collect ablation eval results into report.md tables."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "qwen3.5_9b" / "bit4"
TMP_DIR = RES / "tmp_eval"
REPORT = ROOT / "report.md"

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
HARD_TASKS = ["ifeval", "humaneval_plus"]

EVAL_FILES = {
    "eval.ablation_g1.json": RES / "eval.ablation_g1.json",
    "eval.ablation_g2.json": RES / "eval.ablation_g2.json",
    "eval.ablation_hard_g3.json": RES / "eval.ablation_hard_g3.json",
    "eval.ablation_hard_g1.json": RES / "eval.ablation_hard_g1.json",
}

MAIN_BY_TMP_SUFFIX = {
    "eval.ablation_g1": RES / "eval.ablation_g1.json",
    "eval.ablation_g2": RES / "eval.ablation_g2.json",
    "eval.ablation_hard_g3": RES / "eval.ablation_hard_g3.json",
    "eval.ablation_hard_g1": RES / "eval.ablation_hard_g1.json",
}

VARIANT_ROWS = [
    ("FP", "fp"),
    ("W4-MSE", "mse_pile"),
    ("base", "lalw_als_pile"),
    ("lr_low", "lalw_als_lr_low"),
    ("lr_high", "lalw_als_lr_high"),
    ("eta_min_001", "lalw_als_eta001"),
    ("eta_min_010", "lalw_als_eta010"),
    ("kappa_033", "lalw_als_kappa033"),
    ("kappa_067", "lalw_als_kappa067"),
    ("temp_050", "lalw_als_temp050"),
    ("temp_080", "lalw_als_temp080"),
    ("lambda_001", "lalw_als_lamb001"),
    ("lambda_050", "lalw_als_lamb050"),
]

RELEVANT_MODELS = {model for _, model in VARIANT_ROWS}


def load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def merge_model_into_main(main: dict, model_name: str, body: dict) -> None:
    if model_name not in body.get("results", {}):
        return
    main.setdefault("tasks", body.get("tasks", main.get("tasks", [])))
    main.setdefault("results", {})
    src = body["results"][model_name]
    if model_name not in main["results"]:
        main["results"][model_name] = src
        return
    merged = dict(main["results"][model_name].get("task_metrics", {}))
    merged.update(src.get("task_metrics", {}))
    main["results"][model_name] = {**main["results"][model_name], **src, "task_metrics": merged}


def sync_tmp_results() -> int:
    if not TMP_DIR.is_dir():
        return 0
    synced = 0
    for tmp in sorted(TMP_DIR.glob("*.json")):
        for suffix, main_path in MAIN_BY_TMP_SUFFIX.items():
            token = f".{suffix}.json"
            if not tmp.name.endswith(token):
                continue
            model_name = tmp.name[: -len(token)]
            if model_name not in RELEVANT_MODELS:
                break
            tmp_data = load_json(tmp)
            if model_name not in tmp_data.get("results", {}):
                break
            main = load_json(main_path)
            if not main and tmp_data:
                main = {
                    "tasks": tmp_data.get("tasks", []),
                    "models": tmp_data.get("models", []),
                    "eval_protocol": tmp_data.get("eval_protocol", {}),
                    "results": {},
                }
            merge_model_into_main(main, model_name, tmp_data)
            save_json(main_path, main)
            synced += 1
            break
    return synced


def collect_all() -> dict:
    out: dict = {}
    for path in EVAL_FILES.values():
        data = load_json(path)
        for name, body in data.get("results", {}).items():
            if name not in RELEVANT_MODELS:
                continue
            if name not in out:
                out[name] = body
                continue
            merged_metrics = dict(out[name].get("task_metrics", {}))
            merged_metrics.update(body.get("task_metrics", {}))
            out[name] = {**out[name], **body, "task_metrics": merged_metrics}
    return out


def task_progress(model: dict, tasks: list[str]) -> tuple[int, list[str]]:
    tm = model.get("task_metrics", {})
    pending = [t for t in tasks if t not in tm]
    return len(tasks) - len(pending), pending


def get_score(model: dict, task: str) -> str:
    tm = model.get("task_metrics", {})
    if task not in tm:
        return "—"
    score = tm[task].get("primary_score")
    if score is None:
        return "—"
    return f"{score:.4f}"


def get_mean(model: dict, tasks: list[str]) -> str:
    tm = model.get("task_metrics", {})
    scores = [tm[t]["primary_score"] for t in tasks if t in tm and tm[t].get("primary_score") is not None]
    if len(scores) != len(tasks):
        return "—"
    return f"{sum(scores) / len(scores):.4f}"


def get_gap(model: dict, fp: dict, tasks: list[str]) -> str:
    tm, fpm = model.get("task_metrics", {}), fp.get("task_metrics", {})
    if not all(t in tm and t in fpm for t in tasks):
        return "—"
    avg = sum(tm[t]["primary_score"] - fpm[t]["primary_score"] for t in tasks) / len(tasks)
    return f"{avg:+.4f}"


def build_std_table(results: dict) -> str:
    header = (
        "| 变体 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |\n"
        "|------|---------|------|-------|-----|------------|-------|--------|------|-----------|"
    )
    fp = results.get("fp", {})
    rows = []
    for label, name in VARIANT_ROWS:
        m = results.get(name, {})
        cells = [get_score(m, t) for t in STANDARD_TASKS]
        mean = get_mean(m, STANDARD_TASKS)
        gap = "—" if name == "fp" else get_gap(m, fp, STANDARD_TASKS)
        rows.append(f"| {label} | " + " | ".join(cells) + f" | {mean} | {gap} |")
    return header + "\n" + "\n".join(rows)


def build_hard_table(results: dict) -> str:
    header = (
        "| 变体 | ifeval | humaneval_plus |\n"
        "|------|--------|----------------|"
    )
    rows = []
    for label, name in VARIANT_ROWS:
        m = results.get(name, {})
        rows.append(f"| {label} | {get_score(m, 'ifeval')} | {get_score(m, 'humaneval_plus')} |")
    return header + "\n" + "\n".join(rows)


def status_icon(done: int, total: int) -> str:
    if done >= total:
        return "✅"
    if done > 0:
        return f"🔄 {done}/{total}"
    return "⏳"


def build_status_section(results: dict) -> str:
    std_done = sum(
        1 for _, model in VARIANT_ROWS
        if task_progress(results.get(model, {}), STANDARD_TASKS)[0] >= len(STANDARD_TASKS)
    )
    hard_done = sum(
        1 for _, model in VARIANT_ROWS
        if task_progress(results.get(model, {}), HARD_TASKS)[0] >= len(HARD_TASKS)
    )
    eval_running = "🔄 进行中" if std_done < len(VARIANT_ROWS) or hard_done < len(VARIANT_ROWS) else "✅ 完成"

    rows = []
    for label, model in VARIANT_ROWS:
        m = results.get(model, {})
        std_n, _ = task_progress(m, STANDARD_TASKS)
        hard_n, _ = task_progress(m, HARD_TASKS)
        quant = "—" if label == "FP" else "✅"
        rows.append(
            f"| {label} | {model} | {quant} | {status_icon(std_n, len(STANDARD_TASKS))} | "
            f"{status_icon(hard_n, len(HARD_TASKS))} |"
        )

    return f"""| 阶段 | 状态 |
|------|------|
| 量化（12 变体） | ✅ 12/12 |
| 标准 7 任务评测 | {eval_running}（{std_done}/{len(VARIANT_ROWS)} 完成） |
| 困难 2 任务评测 | {eval_running}（{hard_done}/{len(VARIANT_ROWS)} 完成） |
| 报告填充 | 随 `collect_results.py` 刷新 |

### 6.1 各变体实验状态

| 变体 | 模型名 | 量化 | 标准评测 | 困难评测 |
|------|--------|------|----------|----------|
""" + "\n".join(rows) + f"\n\n*更新时间：{date.today()}*"


def replace_section(text: str, header: str, new_body: str) -> str:
    pat = re.compile(rf"({re.escape(header)}\n\n)(.*?)(?=\n### |\n---|\n## |\Z)", re.DOTALL)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + new_body, text)
    return text


def main() -> None:
    synced = sync_tmp_results()
    results = collect_all()
    if not REPORT.is_file():
        raise SystemExit(f"Missing report template: {REPORT}")

    text = REPORT.read_text()
    text = replace_section(text, "### 3.1 标准 7 任务（pile-10k 校准）", build_std_table(results))
    text = replace_section(text, "### 4.1 困难 2 任务", build_hard_table(results))
    text = replace_section(text, "## 6. 实验进度", build_status_section(results))
    REPORT.write_text(text)

    print(f"Synced {synced} tmp checkpoint(s)")
    print("Standard tasks done / 7:")
    for label, model in VARIANT_ROWS:
        n, pending = task_progress(results.get(model, {}), STANDARD_TASKS)
        print(f"  {label:12s} ({model}): {n}/7 {pending if pending else ''}")
    print("Hard tasks done / 2:")
    for label, model in VARIANT_ROWS:
        n, pending = task_progress(results.get(model, {}), HARD_TASKS)
        print(f"  {label:12s} ({model}): {n}/2 {pending if pending else ''}")
    print(f"\nReport refreshed: {REPORT}")


if __name__ == "__main__":
    main()
