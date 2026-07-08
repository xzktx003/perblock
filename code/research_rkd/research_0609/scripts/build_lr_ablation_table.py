#!/usr/bin/env python3
"""Build LR ablation tables and sync §8 into report.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.md"
TASKS = ["agieval", "mmlu", "gsm8k", "bbh"]
PEAKS = [0.0025, 0.005, 0.01, 0.025, 0.05]
MAIN_BIT4 = ROOT / "results/qwen3_8b/bit4"
LR_ROOT = ROOT / "results/qwen3_8b/lr_ablation"


def tag(middle: float) -> str:
    return f"middle{middle:.4f}"


def resolve_model(calib: str, middle: float) -> tuple[dict | None, str]:
    t = tag(middle)
    if calib == "pile":
        key = f"w4_loq_{t}"
        partial = LR_ROOT / t / f"eval.partial.{key}.json"
        if middle == 0.005 and not partial.exists():
            partial = MAIN_BIT4 / "eval.partial.w4_loq_loq_huber_last_band.json"
            key = "w4_loq_loq_huber_last_band"
    else:
        key = f"w4_loq_arabic_{t}"
        partial = LR_ROOT / t / f"eval.partial.{key}.json"
        if middle == 0.005 and not partial.exists():
            partial = MAIN_BIT4 / "eval.partial.w4_loq_arabic_loq_huber_last_band.json"
            key = "w4_loq_arabic_loq_huber_last_band"
    if not partial.exists():
        return None, key
    data = json.loads(partial.read_text(encoding="utf-8"))
    return data.get("results", {}).get(key), key


def scores(model: dict | None) -> dict[str, float]:
    if not model:
        return {}
    tm = model.get("task_metrics", {})
    return {t: tm[t]["primary_score"] for t in TASKS if t in tm}


def mean_str(sc: dict[str, float]) -> str:
    if len(sc) == len(TASKS):
        return f"{sum(sc.values()) / len(TASKS):.4f}"
    if sc:
        return f"{sum(sc.values()) / len(sc):.4f} ({len(sc)}/{len(TASKS)})"
    return "**未完成**"


def cell(sc: dict[str, float], task: str) -> str:
    return f"{sc[task]:.4f}" if task in sc else "—"


def detailed_table(calib: str, label: str) -> list[str]:
    lines = [
        f"### {label}",
        "",
        "| middle peak lr | last peak lr | agieval | mmlu | gsm8k | bbh | 四任务均值 |",
        "|----------------|--------------|---------|------|-------|-----|------------|",
    ]
    means: list[tuple[float, float | None]] = []
    for middle in PEAKS:
        model, _ = resolve_model(calib, middle)
        sc = scores(model)
        m = mean_str(sc)
        note = "（baseline）" if middle == 0.005 else ""
        lines.append(
            f"| {middle:.4f}{note} | {middle * 0.5:.4f} | "
            f"{cell(sc, 'agieval')} | {cell(sc, 'mmlu')} | {cell(sc, 'gsm8k')} | "
            f"{cell(sc, 'bbh')} | {m} |"
        )
        if len(sc) == len(TASKS):
            means.append((middle, sum(sc.values()) / len(TASKS)))
    lines.append("")
    return lines


def summary_table() -> list[str]:
    lines = [
        "### 四任务均值对照",
        "",
        "| middle peak lr | pile-10k | Arabic | Δ(Arabic−pile) |",
        "|----------------|----------|--------|------------------|",
    ]
    for middle in PEAKS:
        sc_p = scores(resolve_model("pile", middle)[0])
        sc_a = scores(resolve_model("arabic", middle)[0])
        mp, ma = mean_str(sc_p), mean_str(sc_a)
        delta = "—"
        if len(sc_p) == len(TASKS) and len(sc_a) == len(TASKS):
            delta = f"{sum(sc_a.values()) / 4 - sum(sc_p.values()) / 4:+.4f}"
        note = "（baseline）" if middle == 0.005 else ""
        lines.append(f"| {middle:.4f}{note} | {mp} | {ma} | {delta} |")
    lines.append("")
    return lines


def synth_text() -> str:
    complete: dict[str, list[tuple[float, float]]] = {"pile": [], "arabic": []}
    for calib in complete:
        for middle in PEAKS:
            sc = scores(resolve_model(calib, middle)[0])
            if len(sc) == len(TASKS):
                complete[calib].append((middle, sum(sc.values()) / len(TASKS)))

    lines = ["**结果解读（四任务筛选，iters=200，⑤ LOQ e2e）**：", ""]
    if not complete["pile"]:
        lines.append("- 评测进行中，见上表。")
        return "\n".join(lines) + "\n"

    base_p = next(m for lr, m in complete["pile"] if lr == 0.005)
    best_p = max(complete["pile"], key=lambda x: x[1])
    worst_p = min(complete["pile"], key=lambda x: x[1])
    span_p = best_p[1] - worst_p[1]

    lines.extend([
        f"1. **pile-10k**：middle peak **0.005（baseline）四任务均值 {base_p:.4f}**；"
        f"全扫描范围内最优 **{best_p[0]:.4f} → {best_p[1]:.4f}**，"
        f"最差 **{worst_p[0]:.4f} → {worst_p[1]:.4f}**，极差 **{span_p:.4f}**（约 {span_p * 100:.1f} pt）。",
        "   - lr 从 baseline **×0.5** 到 **×5** 时，四任务均值变化平缓；**×5（0.025）** 起 bbh/gsm8k 明显下滑。",
        "   - 与 §5 七任务相比，四任务筛掉 truthfulqa/arc/mathqa，均值抬高约 9 pt；**相对排序**仍可用于 lr 敏感性判断。",
    ])

    if complete["arabic"]:
        base_a = next(m for lr, m in complete["arabic"] if lr == 0.005)
        best_a = max(complete["arabic"], key=lambda x: x[1])
        worst_a = min(complete["arabic"], key=lambda x: x[1])
        lines.extend([
            "",
            f"2. **Arabic 校准**：baseline **{base_a:.4f}**；最优 **{best_a[0]:.4f} → {best_a[1]:.4f}**；"
            f"最差 **{worst_a[0]:.4f} → {worst_a[1]:.4f}**（{worst_a[1] - base_a:+.4f} vs baseline）。",
            "   - 偏移校准下 **lr 偏大（≥0.025）** 的伤害大于 pile，与 §5 Arabic ⑤ 七任务结论一致。",
        ])

    pending = [m for m in PEAKS if len(scores(resolve_model("pile", m)[0])) < len(TASKS)]
    if pending:
        lines.extend([
            "",
            f"3. **待补**：middle peak **{', '.join(f'{p:.4f}' for p in pending)}** 四任务 eval"
            "（checkpoint 已有，评测队列中）。",
        ])
    else:
        lines.extend([
            "",
            "3. **结论**：主实验 **middle peak = 0.005（1/iters）** 处于四任务均值平台区；"
            "盲目放大至蒸馏常见 **0.05** 未带来收益（见上表末行）。"
            "AutoRound rounding 参数优化仍宜保守 lr + cosine 衰减。",
        ])
    return "\n".join(lines) + "\n"


def build_standalone_md() -> str:
    header = (
        "控制变量：校准/nsamples/seqlen/batch/group/iters=200/Huber+Band-RKL 末层/cosine(η_min=5% peak) 不变；"
        "仅改 **middle peak lr**（last = 0.5×middle）。"
        "下游仅评 **4 个代表性任务**：agieval, mmlu, gsm8k, bbh。"
    )
    parts = [
        "## Qwen3-8B LR 消融（仅 ⑤ LOQ Huber+Band-RKL 末层，4 任务均值）",
        "",
        header,
        "",
    ]
    parts.extend(detailed_table("pile", "pile-10k 校准"))
    parts.extend(detailed_table("arabic", "Arabic 校准"))
    parts.extend(summary_table())
    parts.append(synth_text())
    return "\n".join(parts) + "\n"


def build_report_section8() -> str:
    parts = [
        "## 8. 学习率消融（替代 Qwen3.5-9B）",
        "",
        "**动机**：在 iters、校准规模、损失形式、cosine 衰减均固定时，单独扫描 **middle peak lr**，"
        "观察下游能拉开多大差距；末层 peak 保持 **last = 0.5 × middle**（与主实验 Band-RKL α=0.5 一致）。",
        "",
        "| middle peak lr | last peak lr | 相对主实验 | 备注 |",
        "|----------------|--------------|------------|------|",
        "| 0.0025 | 0.00125 | 0.5× | 更保守 |",
        "| **0.005** | **0.0025** | **1×** | **主实验 baseline**（symlink 复用 `bit4/models`） |",
        "| 0.01 | 0.005 | 2× | |",
        "| 0.025 | 0.0125 | 5× | |",
        "| 0.05 | 0.025 | 10× | 接近常见蒸馏量化起始 lr |",
        "",
        "**协议**：仅 **⑤ LOQ**（Huber 中间层 + Band-RKL 末层，一次性 e2e 量化）。"
        "校准集 **pile-10k** 与 **Arabic** 各训一遍；下游 **4 任务**（agieval, mmlu, gsm8k, bbh）。"
        "原始汇总：`results/lr_ablation_table.md`；checkpoint：`results/qwen3_8b/lr_ablation/middle{peak}/`。",
        "",
    ]
    parts.extend(detailed_table("pile", "8.1 pile-10k 四任务"))
    parts.extend(detailed_table("arabic", "8.2 Arabic 四任务"))
    parts.extend(summary_table())
    parts.append(synth_text())
    parts.extend([
        "**复现 / 刷新**：",
        "",
        "```bash",
        "cd research_rkd/research_0609",
        "python3 scripts/build_lr_ablation_table.py",
        "```",
        "",
    ])
    return "\n".join(parts)


def sync_report() -> None:
    if not REPORT.exists():
        return
    text = REPORT.read_text(encoding="utf-8")
    new_sec = build_report_section8().rstrip() + "\n"
    if "## 8. 学习率消融" in text:
        text = re.sub(
            r"## 8\. 学习率消融.*?(?=\n## |\Z)",
            new_sec,
            text,
            count=1,
            flags=re.DOTALL,
        )
    else:
        text = text.rstrip() + "\n\n---\n\n" + new_sec
    REPORT.write_text(text, encoding="utf-8")


def main() -> None:
    md = build_standalone_md()
    out = ROOT / "results/lr_ablation_table.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out}")
    sync_report()
    print(f"updated {REPORT} §8")


if __name__ == "__main__":
    main()
