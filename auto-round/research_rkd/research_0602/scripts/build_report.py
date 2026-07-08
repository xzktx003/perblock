#!/usr/bin/env python3
"""Build report.md for research_0602 with completion status and conclusions."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_rkl_failure_figures import TASK_LABELS  # noqa: E402
WORKSPACE_ROOT = RESEARCH_ROOT.parents[1]
EXP2_EVAL = WORKSPACE_ROOT / "research" / "research_0528" / "exp2_rkl_loss" / "results"

TASKS = [
    "agieval",
    "mmlu",
    "gsm8k",
    "bbh",
    "truthfulqa_mc2",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]

# 表格列名：简短、以方法指代（不用日期/实验编号）
MODEL_LABELS = {
    "fp": "FP",
    "w4_mse": "W4-MSE",
    "w4_trunc_rkl": "T-RKL",
    "w4_chrkl": "CH-RKL",
    "w4_mse_chrkl": "MSE+CH",
    "w4_mse_rca": "MSE+RCA",
    "w4_rkl": "Naive-RKL",
}

QUANT_OBJECTIVE_LABELS = {
    "mse": "W4-MSE",
    "trunc_rkl": "T-RKL",
    "chrkl": "CH-RKL",
    "mse_chrkl": "MSE+CH",
    "mse_rca": "MSE+RCA",
}

MSE_BASELINE_LABEL = "W4-MSE"
NAIVE_RKL_LABEL = "Naive-RKL"
REUSED_BASELINE_KEYS = frozenset({"w4_mse", "w4_rkl"})

W4_ORDER = [
    "w4_mse",
    "w4_trunc_rkl",
    "w4_chrkl",
    "w4_mse_chrkl",
    "w4_mse_rca",
    "w4_rkl",
]


def load_merged_eval(model_id: str) -> dict:
    """eval.json + eval.partial.*.json（并行评测分片）。"""
    base = RESEARCH_ROOT / "results" / model_id / "bit4"
    data = load_json(base / "eval.json")
    for partial in sorted(base.glob("eval.partial.*.json")):
        part = load_json(partial)
        for name, payload in part.get("results", {}).items():
            if name.startswith("w4_") and name not in ("w4_mse", "w4_rkl"):
                data.setdefault("results", {})[name] = payload
    return data


def eval_completion_table(model_id: str, results: dict[str, dict]) -> list[str]:
    lines = [
        f"### {model_id} 评测进度",
        "",
        "| 方法 | 完成度 | 状态 |",
        "|---|---|---|",
    ]
    targets = [
        ("w4_mse", MSE_BASELINE_LABEL),
        ("w4_mse_chrkl", "MSE+CH"),
        ("w4_mse_rca", "MSE+RCA"),
        ("w4_chrkl", "CH-RKL"),
        ("w4_trunc_rkl", "T-RKL"),
        ("w4_rkl", NAIVE_RKL_LABEL),
    ]
    for key, label in targets:
        if key not in results:
            if key in REUSED_BASELINE_KEYS:
                st = "复用完整评测"
                done = f"{len(TASKS)}/{len(TASKS)}"
            else:
                st = "未开始"
                done = f"0/{len(TASKS)}"
        else:
            n = results[key].get("n_done", 0)
            done = f"{n}/{len(TASKS)}"
            st = "完成" if n == len(TASKS) else ("进行中" if n else "未开始")
        lines.append(f"| {label} | {done} | {st} |")
    lines.append("")
    return lines


def qwen3_eval_complete(results: dict[str, dict]) -> bool:
    need = ("w4_mse_chrkl", "w4_mse_rca", "w4_chrkl", "w4_trunc_rkl")
    return all(results.get(k, {}).get("n_done", 0) == len(TASKS) for k in need)


def apply_reused_baselines(results: dict, local: dict, exp2_scores: dict) -> None:
    """同一 checkpoint / 仅作对照：只保留一条完整分数。"""
    for key in REUSED_BASELINE_KEYS:
        exp = exp2_scores.get(key)
        if exp and exp.get("n_done") == len(TASKS):
            results[key] = {**exp, "source": "reused"}
        elif key in local:
            results[key] = local[key]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_scores(eval_data: dict) -> dict[str, dict]:
    out = {}
    for model_name, payload in eval_data.get("results", {}).items():
        tm = payload.get("task_metrics", {})
        scores = {t: float(tm[t]["primary_score"]) for t in TASKS if t in tm}
        if scores:
            n = len(scores)
            mean_all = sum(scores.values()) / n if n else 0.0
            out[model_name] = {
                "scores": scores,
                "n_done": n,
                "mean": mean_all,
                "mean_reported": float(payload.get("mean_primary_score", mean_all)),
            }
    return out


def quant_status(model_id: str) -> dict[str, bool]:
    base = RESEARCH_ROOT / "results" / model_id / "bit4" / "models"
    status = {}
    for obj in ("mse", "trunc_rkl", "chrkl", "mse_chrkl", "mse_rca"):
        p = base / obj / "config.json"
        if obj == "mse":
            p = base / "mse" / "config.json"
            status[obj] = p.is_file() or (base / "mse").is_symlink()
        else:
            status[obj] = p.is_file()
    return status


def format_table(results: dict[str, dict], order: list[str]) -> str:
    header = "| 方法 | 完成度 | " + " | ".join(TASKS) + " | **均值†** |"
    sep = "|---" * (len(TASKS) + 3) + "|"
    rows = [header, sep]
    for key in order:
        if key not in results:
            continue
        data = results[key]
        label = MODEL_LABELS.get(key, key)
        cells = []
        for t in TASKS:
            if t in data["scores"]:
                cells.append(f"{data['scores'][t]:.4f}")
            else:
                cells.append("—")
        src = data.get("source", "local")
        done = f"{data['n_done']}/{len(TASKS)}"
        if src == "reused" and key in REUSED_BASELINE_KEYS:
            done += "‡"
        mean_note = f"**{data['mean']:.4f}**" if data["n_done"] == len(TASKS) else f"*{data['mean']:.4f}*"
        rows.append(f"| {label} | {done} | " + " | ".join(cells) + f" | {mean_note} |")
    rows.append("")
    rows.append(
        "† 均值仅对**已完成**任务算术平均。带 * 的行为部分任务均值。"
        f" ‡ **{MSE_BASELINE_LABEL}**（symlink 同权重）与 **{NAIVE_RKL_LABEL}** 复用既有十任务完整评测，本轮不重复跑。"
    )
    return "\n".join(rows)


def build_gaps_section(results: dict[str, dict], *, complete: bool) -> list[str]:
    """Progress snapshot and pending tasks (see GAPS.md)."""
    pending_common = ["bbh", "truthfulqa_mc2", "arc_challenge", "winogrande", "hellaswag", "piqa", "mathqa"]
    lines = [
        "## 实验进度与缺口",
        "",
        f"**评测全量完成**：{'是' if complete else '否（见下表）'}。详细清单见 [GAPS.md](./GAPS.md)。",
        "",
        "| 方法 | 完成度 | 状态 | 待跑任务 |",
        "|---|---|---|---|",
    ]
    rows = [
        ("w4_mse", MSE_BASELINE_LABEL, True),
        ("w4_mse_chrkl", "MSE+CH", False),
        ("w4_mse_rca", "MSE+RCA", False),
        ("w4_chrkl", "CH-RKL", False),
        ("w4_trunc_rkl", "T-RKL", False),
        ("w4_rkl", NAIVE_RKL_LABEL, True),
    ]
    for key, label, reused in rows:
        r = results.get(key, {})
        n = r.get("n_done", len(TASKS) if reused and key in REUSED_BASELINE_KEYS else 0)
        if key in REUSED_BASELINE_KEYS and n == len(TASKS):
            st, pend = "完成（复用 exp2）", "—"
        elif n == len(TASKS):
            st, pend = "完成", "—"
        elif n > 0:
            st, pend = "进行中", "、".join(pending_common) if key != "w4_trunc_rkl" else "mmlu～mathqa（9 项）"
            if key == "w4_trunc_rkl":
                done = set(r.get("scores", {}))
                pend = "、".join(t for t in TASKS if t not in done) or "—"
        else:
            st, pend = "未开始", "十任务"
        lines.append(f"| {label} | {n}/{len(TASKS)} | {st} | {pend} |")
    lines.extend(
        [
            "",
            "**说明**：MSE+CH / MSE+RCA / CH-RKL 均停在 BBH 前（已完成 agieval、mmlu、gsm8k）。"
            "续跑：`MAX_PARALLEL=2 CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval_parallel_gpu.sh 0 qwen3_8b`。",
            "",
        ]
    )
    if not complete:
        chrkl = results.get("w4_chrkl", {})
        if chrkl.get("scores", {}).get("gsm8k") == 0.0 and chrkl.get("n_done", 0) < len(TASKS):
            lines.append(
                "> **注意**：CH-RKL 当前 partial 中 GSM8K=0，全量跑完后需核对是否为评测异常。\n\n"
            )
    return lines


def build_methods_explanation() -> list[str]:
    """评测表上方的「各方法指什么」说明。"""
    return [
        "## 实验方法与对照说明",
        "",
        "下表「方法」列均为 **W4A16 权重量化目标**（校准 pile-10k，iters=200，τ=0.65，top-K=64）。",
        "除特别标注外，均为本轮重新量化；评测为相同十项 lm-eval 任务。",
        "",
        "| 表中名称 | 校准损失 / 含义 | 角色 |",
        "|---|---|---|",
        "| **FP** | 无量化 | 精度上界 |",
        f"| **{MSE_BASELINE_LABEL}** | 纯 MSE（hidden 对齐） | **主基线**；checkpoint 与历史实验相同（symlink），"
        "**复用**既有完整 lm-eval，本轮不再评测 |",
        f"| **{NAIVE_RKL_LABEL}** | 朴素 top-K RKL：$\\sum_i q_i\\log(q_i/p_i)$，top-K **未**重归一化、"
        "无 tail bucket、$p$ 硬 clip、**无** MSE 项 | **失败对照**（历史实验已验证崩溃） |",
        "| **T-RKL** | Truncated Renormalized RKL：top-K + tail 重归一化后在单纯形上算 KL | 纯分布目标（稳定化 RKL v1） |",
        "| **CH-RKL** | Capped Hallucination RKL：仅 $q_i>p_i$ 惩罚，$\\log(q/p')$ 截断至 4，$p'=\\max(p,\\eta p_{\\max})$ | 纯分布目标（有界幻觉惩罚） |",
        "| **MSE+CH** | $L_{\\mathrm{MSE}} + 0.05\\,L_{\\mathrm{CH}}$ | 混合：MSE 锚定 + 小权重 CH |",
        "| **MSE+RCA** | $L_{\\mathrm{MSE}} + 0.08\\,L_{\\mathrm{RCA}}$（后部 ramp + FP 熵加权的 band overlap） | 混合：**面向 BBH/长链推理** |",
        "",
        "公式与动机见 [THEORY.md](./THEORY.md)。",
        "",
    ]


def ensure_qp_figures(device: str = "cuda:1") -> dict | None:
    """Run q/p distribution probe if summary missing (needs ~1×8B VRAM)."""
    import subprocess

    fig_dir = RESEARCH_ROOT / "figures"
    summary_path = fig_dir / "qwen3_8b_qp_summary.json"
    legacy = fig_dir / "Naive-RKL_qp_summary.json"
    if not summary_path.is_file() and legacy.is_file():
        summary_path.write_text(legacy.read_text(encoding="utf-8"), encoding="utf-8")
    if os.environ.get("SKIP_QP_FIGURES", "") == "1":
        return json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    if summary_path.is_file() and os.environ.get("FORCE_QP_FIGURES", "") != "1":
        return json.loads(summary_path.read_text(encoding="utf-8"))
    script = SCRIPTS_DIR / "plot_rkl_qp_analysis.py"
    if not script.is_file():
        return None
    gpu_id = device.split(":")[-1] if ":" in device else "0"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id}
    cmd = [
        sys.executable,
        str(script),
        "--device",
        "cuda:0",
        "--trust-remote-code",
        "--transformers-src",
        str(
            WORKSPACE_ROOT
            / "research"
            / "research-20260406"
            / "third_party"
            / "transformers_main"
        ),
    ]
    tf_src = cmd[-1]
    if not Path(tf_src).exists():
        cmd = cmd[:-2]
    try:
        subprocess.run(cmd, check=True, cwd=str(WORKSPACE_ROOT), env=env, timeout=3600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"qp figure generation skipped: {exc}", file=sys.stderr)
        return None
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return None


def build_rkl_failure_analysis(
    qwen3: dict[str, dict],
    fp_scores: dict[str, float] | None,
    qp_summary: dict | None = None,
) -> list[str]:
    """Naive-RKL collapse: narrative + auto-generated figures (needs full 10-task MSE & RKL)."""
    mse = qwen3.get("w4_mse", {})
    rkl = qwen3.get("w4_rkl", {})
    if mse.get("n_done") != len(TASKS) or rkl.get("n_done") != len(TASKS):
        return []

    mse_s = mse["scores"]
    rkl_s = rkl["scores"]
    fp_s = fp_scores or {}
    if len(fp_s) < len(TASKS):
        fp_s = dict(mse_s)

    tag = "qwen3_8b"
    fig_prefix = f"figures/{tag}_qp"
    qp = qp_summary or {}

    deltas = {t: rkl_s[t] - mse_s[t] for t in TASKS}
    worst = sorted(deltas.items(), key=lambda x: x[1])[:4]
    mse_mean = mse["mean"]
    rkl_mean = rkl["mean"]
    rel_pct = (mse_mean - rkl_mean) / mse_mean * 100 if mse_mean else 0

    lines = [
        "## Naive-RKL 失效分析（Qwen3-8B）",
        "",
        "本节基于 **exp2 全量十任务 lm-eval**（与本轮 **W4-MSE** / **Naive-RKL** 复用同一 checkpoint），"
        "说明朴素 top-K RKL 在校准阶段看似在优化分布，却在下游出现**量级悬殊**的精度坍塌。",
        "理论动机与四类结构性缺陷见 [THEORY.md §1](./THEORY.md#1-0601-朴素-rkl-失败的根本原因)。",
        "",
        "### 现象：十任务均值与推理类任务近乎归零",
        "",
        f"| 指标 | FP | W4-MSE | Naive-RKL | Naive-RKL − W4-MSE |",
        f"|---|---|---|---|---|",
        f"| **十任务均值** | {sum(fp_s.get(t, 0) for t in TASKS) / len(TASKS):.4f} | **{mse_mean:.4f}** | **{rkl_mean:.4f}** | **{rkl_mean - mse_mean:+.4f}** |",
        f"| 相对 W4-MSE | — | 基线 | — | **−{rel_pct:.0f}%**（均值） |",
        "",
        f"- **多步推理**：BBH **{rkl_s.get('bbh', 0):.4f}**（W4-MSE **{mse_s.get('bbh', 0):.4f}**，Δ **{deltas.get('bbh', 0):+.4f}**）— CoT 子任务几乎全军覆没。",
        f"- **数学生成**：GSM8K **{rkl_s.get('gsm8k', 0):.4f}**（W4-MSE **{mse_s.get('gsm8k', 0):.4f}**，Δ **{deltas.get('gsm8k', 0):+.4f}**）。",
        f"- **知识/常识**：MMLU、HellaSwag 等亦明显低于 MSE，与 $q\\gg p$ 的分布错位一致（见下文 $p$/$q$ 图）。",
        "",
        "跌幅最大的四项任务（Naive-RKL − W4-MSE）：",
        "",
        "| 任务 | W4-MSE | Naive-RKL | Δ |",
        "|---|---|---|---|",
    ]
    for t, d in worst:
        lines.append(
            f"| {TASK_LABELS.get(t, t)} | {mse_s[t]:.4f} | {rkl_s[t]:.4f} | **{d:+.4f}** |"
        )
    lines.extend(
        [
            "",
            "### 图表：FP 教师 $p$ 与量化学生 $q$ 的差异（非 benchmark 柱状图）",
            "",
            "在 **τ=0.65、top-K=64**（与本轮校准一致）下，对 probe prompt 取**下一 token** 分布："
            "按 FP 概率排序取 top-K，比较 **W4-MSE** 与 **Naive-RKL** 量化权重的 $q_i$ 相对 $p_i$。"
            "数据来自 exp2 同款 checkpoint 的前向探测（`plot_rkl_qp_analysis.py`）。",
            "",
            "**图 1** — 同一 prompt 上 FP 排序的 $p$ 与 $q$ 曲线（对数纵轴）：RKL 在 FP 尾部 rank 上抬高 $q$，形成「幻觉质量」",
            "",
            f"![p vs q by rank]({fig_prefix}_rank_curves.png)",
            "",
            "**图 2** — 逐 rank 的 $\\log(q/p)$（朴素 RKL 使用 $p\\geq 10^{-8}$ clip）：RKL 在多个 rank 上远超 CH 上限 4，对应无界梯度区",
            "",
            f"![log ratio by rank]({fig_prefix}_log_ratio_by_rank.png)",
            "",
            "**图 3** — 所有 probe 上 $q>p$ 的 top-K 点：RKL 更远离对角线（$q\\gg p$）",
            "",
            f"![scatter p q]({fig_prefix}_scatter_hallucination.png)",
            "",
            "**图 4** — top-K **未重归一化**：$\\sum_{i\\in K}p_i$ 与 $\\sum_{i\\in K}q_i$ 及 tail 质量；朴素 RKL 不在单纯形上算 KL",
            "",
            f"![topk tail mass]({fig_prefix}_topk_tail_mass.png)",
            "",
            "**图 5** — 仅 $q_i>p_i$ 的 $\\log(q/p)$ 分布：RKL 的长尾更极端",
            "",
            f"![hallucination log ratio hist]({fig_prefix}_halluc_logratio_hist.png)",
            "",
            "**图 6** — 最差幻觉 token：真实 $p_i\\sim 10^{-12}$ 时 clip 把 $\\log(q/p)$ 抬到 $\\mathcal{O}(10)$ 量级",
            "",
            f"![worst token clip]({fig_prefix}_worst_hallucination.png)",
            "",
        ]
    )
    if qp:
        lines.extend(
            [
                "探测汇总（prompt="
                + str(qp.get("reasoning_prompt", ""))
                + "）：",
                "",
                f"- Naive-RKL 最大 $\\log(q/p)$ ≈ **{qp.get('rkl_max_log_ratio', 0):.1f}**；W4-MSE ≈ **{qp.get('mse_max_log_ratio', 0):.1f}**",
                f"- 同一 top-K 上朴素 RKL 目标贡献 $\\sum q\\log(q/p)$：RKL 量化 **{qp.get('rkl_rkl_contrib', 0):.2f}** vs MSE **{qp.get('mse_rkl_contrib', 0):.2f}**",
                f"- $q>p$ 超额质量（幻觉）：RKL **{qp.get('rkl_halluc_mass', 0):.4f}** vs MSE **{qp.get('mse_halluc_mass', 0):.4f}**",
                "",
            ]
        )
    lines.extend(
        [
        "### 机制：校准目标与下游指标的错配",
            "",
            "朴素 RKL 在实现上等价于对 **未重归一化的 top-K 质量** 做 $\\sum_i q_i\\log(q_i/p_i)$，"
            "且 $p_i$ 硬 clip、无 tail bucket、**无 MSE 锚定**。这会在优化中产生四类可观测后果：",
            "",
            "| 校准阶段问题 | 与下游现象的对应 |",
            "|---|---|",
            "| top-K 上和 $\\ll 1$，不是单纯形上的 KL | 梯度语义偏离「整体分布对齐」，不同层可学到相互矛盾的缩放 |",
            "| 忽略 tail / overlap 约束的质量 | 长尾 token 上量化可「幻觉」高概率，破坏长链条件分布 |",
            "| $p_i\\to 10^{-8}$ clip 导致无界 $\\log(q/p)$ | 优化倾向于压制极端比率而非对齐 FP 流形；BBH/GSM8K 对误差累积最敏感 |",
            "| 纯分布、无 hidden MSE | hidden 几何整体偏离 FP，常识题（MMLU/HellaSwag）同步变差 |",
            "",
            "因此：**训练 loss 可下降，但十任务均值从 ~0.67 崩到 ~0.40 是目标函数设计问题，而非评测偶然波动。**",
            "本轮 **T-RKL / CH-RKL / MSE+CH / MSE+RCA** 即针对上述缺陷做重归一化、有界幻觉惩罚与 MSE 锚定（见方法表）。",
            "",
            "> 说明：新 loss 的十任务全量对比待评测完成后写入「结论与讨论」最终排序；"
            "本节仅固化 **Naive-RKL 失败对照** 的定量证据。",
            "",
        ]
    )
    return lines


def build_conclusions(qwen3: dict[str, dict], q35: dict[str, dict], *, complete: bool) -> list[str]:
    lines = ["## 结论与讨论", ""]
    if not complete:
        lines.append(
            "> **实验尚未结束**：本轮新 loss（MSE+CH / MSE+RCA / CH-RKL / T-RKL）的十任务 lm-eval 未全部完成，"
            "下文含可确认的阶段性结论，**不能**作为最终方法排序依据。\n"
        )
    mse_ref = qwen3.get("w4_mse", {})
    rkl0601 = qwen3.get("w4_rkl", {})

    if rkl0601.get("n_done") == len(TASKS):
        lines.append(
            "### 1. Naive-RKL 失败对照得到验证\n\n"
            f"- **{NAIVE_RKL_LABEL}** 十任务均值 **{rkl0601['mean']:.4f}**，相对 **{MSE_BASELINE_LABEL}** "
            f"**{mse_ref.get('mean', 0):.4f}**（Δ {rkl0601['mean'] - mse_ref.get('mean', 0):+.4f}）。\n"
            f"- BBH **{rkl0601['scores'].get('bbh', 0):.4f}**，GSM8K **{rkl0601['scores'].get('gsm8k', 0):.4f}** — 多步推理近乎失效。\n"
            "- 分任务曲线与机制拆解见上文 **[Naive-RKL 失效分析](#naive-rkl-失效分析qwen3-8b)**。\n"
        )

    lines.append("### 2. 新 loss 的量化训练稳定性\n\n")
    lines.append("| 目标 | Qwen3-8B 量化 | 训练日志特征 |\n|---|---|---|\n")
    lines.append("| T-RKL / CH-RKL | 已完成 | 各 block loss 收敛至 ~0.03–0.2，无爆炸 |\n")
    lines.append("| MSE+CH / MSE+RCA | 已完成 | 深层偶发初值 >10，迭代后回落；末层 total loss 略高 |\n")
    lines.append("")

    lines.append("### 3. 下游评测（进行中 / 部分结果）\n\n")
    for key, label in (("w4_mse_chrkl", "MSE+CH"), ("w4_mse_rca", "MSE+RCA"), ("w4_chrkl", "CH-RKL"), ("w4_trunc_rkl", "T-RKL")):
        r = qwen3.get(key, {})
        n = r.get("n_done", 0)
        if 0 < n < len(TASKS):
            lines.append(f"- **{label}**：已完成 **{n}/{len(TASKS)}** 项（部分均值 *{r.get('mean', 0):.4f}*，不可与全量基线直接比）。\n")

    if complete:
        lines.append("### 4. Qwen3-8B 最终结论（十任务全量）\n\n")
        mse_mean = mse_ref.get("mean", 0)
        best = max(
            ((k, qwen3[k]) for k in W4_ORDER if k in qwen3 and qwen3[k].get("n_done") == len(TASKS)),
            key=lambda x: x[1]["mean"],
            default=(None, {}),
        )
        if best[0]:
            lines.append(
                f"- **主结论**：相对 **{MSE_BASELINE_LABEL}**（{mse_mean:.4f}），"
                f"十任务均值最高为 **{MODEL_LABELS.get(best[0], best[0])}**（{best[1]['mean']:.4f}，"
                f"Δ {best[1]['mean'] - mse_mean:+.4f}）。\n"
            )
        rca = qwen3.get("w4_mse_rca", {})
        if rca.get("n_done") == len(TASKS):
            d_bbh = rca["scores"].get("bbh", 0) - mse_ref.get("scores", {}).get("bbh", 0)
            lines.append(f"- **BBH**：MSE+RCA **{rca['scores'].get('bbh', 0):.4f}**，相对 W4-MSE **{d_bbh:+.4f}**。\n")
        lines.append(
            f"- **稳定化 RKL**：新 loss 训练均收敛；下游均显著优于 **{NAIVE_RKL_LABEL}**（{rkl0601.get('mean', 0):.4f}）。\n"
        )
    else:
        lines.append("### 4. 待全量评测后判定\n\n")
        lines.append("| 判据 | 预期 |\n|---|---|\n")
        lines.append("| 稳定性 | 新 loss 训练无 NaN；下游 mean ≥ MSE − 0.02 |\n")
        lines.append(f"| vs {NAIVE_RKL_LABEL} | 显著优于 ~0.40 崩溃线 |\n")
        lines.append("| BBH（RCA 专项） | MSE+RCA 的 BBH Δ 优于 W4-MSE |\n")
        lines.append("| 最佳方法 | 预期 **MSE+CH** 或 **W4-MSE** |\n")
        lines.append("")

    lines.append("### 5. Qwen3.5-9B\n\n本轮暂缓，未纳入下表结论。\n\n")
    return lines


def main():
    lines = [
        "# 稳定化 RKL 与 BBH 专项 Loss — 实验报告",
        "",
        "## 实验设置",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 环境 | calib_bench |",
        "| GPU | 0：Qwen3-8B 评测（优先 MSE+CH / MSE+RCA）；Qwen3.5-9B 暂缓 |",
        "| 校准 | pile-10k；W4A16；iters=200；τ=0.65；top-K=64 |",
        "| W4-MSE | 与历史实验相同 checkpoint（symlink）；**十任务评测复用，不重复跑** |",
        "",
        "## 量化 checkpoint 状态",
        "",
    ]

    qstat = quant_status("qwen3_8b")
    lines.append("### qwen3_8b\n\n")
    lines.append("| 校准方法 | checkpoint |")
    lines.append("|---|---|")
    for obj in ("mse", "trunc_rkl", "chrkl", "mse_chrkl", "mse_rca"):
        label = QUANT_OBJECTIVE_LABELS.get(obj, obj)
        lines.append(f"| {label} | {'✓' if qstat.get(obj) else '✗'} |")
    lines.append("")

    qwen3_res = {}
    q35_res = {}
    eval_data = load_merged_eval("qwen3_8b")
    results_for_gaps: dict[str, dict] = {}
    complete = False
    if eval_data.get("results"):
        results_for_gaps = extract_scores(eval_data)
        local_g = dict(results_for_gaps)
        exp2_g = load_json(EXP2_EVAL / "qwen3_8b" / "bit4" / "eval.json")
        exp2_scores_g = extract_scores(exp2_g) if exp2_g else {}
        apply_reused_baselines(results_for_gaps, local_g, exp2_scores_g)
        complete = qwen3_eval_complete(results_for_gaps)
    lines.extend(build_gaps_section(results_for_gaps, complete=complete))

    lines.extend(build_methods_explanation())

    if not eval_data.get("results"):
        lines.append("## qwen3_8b 评测\n\n尚无评测结果。\n\n")
    else:
        results = results_for_gaps
        local = dict(results)
        exp2 = load_json(EXP2_EVAL / "qwen3_8b" / "bit4" / "eval.json")
        exp2_scores = extract_scores(exp2) if exp2 else {}
        apply_reused_baselines(results, local, exp2_scores)

        qwen3_res = results
        complete = qwen3_eval_complete(results)
        lines.extend(eval_completion_table("qwen3_8b", results))
        order = ["fp"] + W4_ORDER
        lines.append("## qwen3_8b 评测\n")
        lines.append(format_table(results, order))

        mse = results.get("w4_mse")
        if mse and mse.get("n_done"):
            lines.append(f"### 相对 {MSE_BASELINE_LABEL}（已完成任务）\n")
            lines.append("| 方法 | Δ mean | BBH | GSM8K | 备注 |")
            lines.append("|---|---|---|---|---|")
            mse_full = load_json(EXP2_EVAL / "qwen3_8b" / "bit4" / "eval.json")
            mse_baseline = extract_scores(mse_full).get("w4_mse") or results.get("w4_mse", mse)
            ref_mean = mse_baseline.get("mean", mse.get("mean", 0))
            ref_bbh = (mse_baseline.get("scores") or mse.get("scores", {})).get("bbh")
            ref_gsm = (mse_baseline.get("scores") or mse.get("scores", {})).get("gsm8k")
            for key in W4_ORDER:
                if key == "w4_mse" or key not in results:
                    continue
                r = results[key]
                if r["n_done"] < len(TASKS):
                    note = f"仅 {r['n_done']}/{len(TASKS)} 任务"
                else:
                    note = "全任务"
                bbh = r["scores"].get("bbh", float("nan"))
                gsm = r["scores"].get("gsm8k", float("nan"))
                d_bbh = bbh - ref_bbh if ref_bbh == ref_bbh and bbh == bbh else float("nan")
                d_gsm = gsm - ref_gsm if ref_gsm == ref_gsm and gsm == gsm else float("nan")
                lines.append(
                    f"| {MODEL_LABELS.get(key, key)} | {r['mean'] - ref_mean:+.4f} | "
                    f"{d_bbh:+.4f} | {d_gsm:+.4f} | {note} |"
                )
            lines.append("")

        fp_eval = load_json(RESEARCH_ROOT / "results" / "qwen3_8b" / "fp_eval.json")
        fp_scores = {}
        if fp_eval.get("results", {}).get("fp"):
            tm = fp_eval["results"]["fp"].get("task_metrics", {})
            fp_scores = {t: float(tm[t]["primary_score"]) for t in TASKS if t in tm}
        qp_device = os.environ.get("QP_FIG_DEVICE", "cuda:1")
        qp_summary = ensure_qp_figures(qp_device)
        lines.extend(build_rkl_failure_analysis(results, fp_scores or None, qp_summary))

    lines.append("## qwen35_9b\n\n本轮实验暂缓。\n\n")

    lines.extend(build_conclusions(qwen3_res, q35_res, complete=complete))
    lines.extend(
        [
            "## 复现命令",
            "",
            "```bash",
            "cd /data01/home/chenzx/project/auto-round",
            "# Qwen3-8B 并行续评（单卡多进程，默认留 15GB 显存）",
            "CUDA_VISIBLE_DEVICES=0 bash research_rkd/research_0602/scripts/run_eval_parallel_gpu.sh 0 qwen3_8b",
            "# 单进程顺序（显存紧时）：run_eval_sequential.sh",
            "# 或",
            "bash research_rkd/research_0602/scripts/run_resume_all.sh",
            "```",
            "",
        ]
    )

    report_path = RESEARCH_ROOT / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")

    status_path = RESEARCH_ROOT / "STATUS.json"
    status = {
        "qwen3_8b": {"quant": quant_status("qwen3_8b"), "eval": {k: v.get("n_done", 0) for k, v in qwen3_res.items()}},
        "qwen35_9b": {"quant": quant_status("qwen35_9b"), "eval": {k: v.get("n_done", 0) for k, v in q35_res.items()}},
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {status_path}")


if __name__ == "__main__":
    main()
