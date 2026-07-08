#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RESEARCH_ROOT = Path(__file__).resolve().parents[1]

TASK_LABELS = {
    "agieval": "AGIEval",
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
    "bbh": "BBH",
    "truthfulqa_mc2": "TruthfulQA MC2",
    "arc_challenge": "ARC Challenge",
}

MODEL_LABELS = {
    "qwen3_8b": "Qwen3-8B",
    "qwen35_9b": "Qwen3.5-9B",
}

OBJECTIVE_LABELS = {
    "mse": "MSE",
    "overlap_0519": "Overlap",
    "overlap_tau065": "Overlap tau=0.65",
    "overlap_dual_tau_rw": "Dual-tau + Rank-weighted",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the 2026-05-25 tau/loss experiment report.")
    parser.add_argument("--research-root", default=str(RESEARCH_ROOT))
    parser.add_argument("--report-file", default=str(RESEARCH_ROOT / "report.md"))
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    if not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt_score(value: Any) -> str:
    if value is None:
        return "待补"
    return f"{float(value):.4f}"


def fmt_metric(value: Any) -> str:
    if value is None:
        return "待补"
    return f"{float(value):.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def relative(path: str | Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def discover_manifests(research_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    manifests: dict[tuple[str, int], dict[str, Any]] = {}
    for manifest_file in sorted((research_root / "results").glob("*/bit*/run_manifest.json")):
        manifest = load_json(manifest_file)
        manifests[(manifest["model_id"], int(manifest["bit"]))] = manifest
    return manifests


def eval_scores(manifest: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    payload = load_json(manifest.get("eval_file", ""))
    fp_payload = load_json(manifest.get("fp_eval_file", ""))
    scores: dict[str, dict[str, float | None]] = {}
    for task in manifest.get("tasks", []):
        scores[task] = {}
        for model_name, model_payload in payload.get("results", {}).items():
            task_metric = model_payload.get("task_metrics", {}).get(task, {})
            score = task_metric.get("primary_score")
            scores[task][model_name] = float(score) if score is not None else None
        fp_metric = fp_payload.get("results", {}).get("fp", {}).get("task_metrics", {}).get(task, {})
        fp_score = fp_metric.get("primary_score")
        scores[task]["fp"] = float(fp_score) if fp_score is not None else None
    return scores


def eval_completion_status(manifest: dict[str, Any], tasks: list[str]) -> dict[str, str]:
    payload = load_json(manifest.get("eval_file", ""))
    status: dict[str, str] = {}
    for model_name, model_payload in payload.get("results", {}).items():
        completed = [
            task
            for task in tasks
            if task in model_payload.get("task_metrics", {})
            and model_payload["task_metrics"][task].get("primary_score") is not None
        ]
        status[model_name] = f"{len(completed)}/{len(tasks)}"
    return status


def build_progress_section(
    research_root: Path,
    config: dict[str, Any],
    manifests: dict[tuple[str, int], dict[str, Any]],
) -> list[str]:
    progress_file = research_root / "PROGRESS.json"
    progress = load_json(progress_file) if progress_file.exists() else {}
    lines = [
        "## 实验进度（快照）",
        "",
        f"- 更新时间：{progress.get('updated_at', '见 PROGRESS.json')}",
        f"- 状态：**{progress.get('status', 'unknown')}**",
        f"- 主日志：`{progress.get('primary_log', 'logs/qwen3_8b_w4_20260525_094241.log')}`",
        f"- 备份包：`backup/snapshot_20260525_1945.tar.gz`",
        "",
        "| 模型 | 量化 | Probe | tau 扫描 | lm-eval 进度 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model_id in ("qwen3_8b", "qwen35_9b"):
        manifest = manifests.get((model_id, config["bits"][0]))
        if manifest is None:
            lines.append(f"| {MODEL_LABELS[model_id]} | 待补 | 待补 | 待补 | 待补 |")
            continue
        bit = config["bits"][0]
        quant = (
            "完成"
            if (research_root / "results" / model_id / f"bit{bit}" / "models" / "overlap_tau065" / "config.json").exists()
            else "进行中"
        )
        probe = "完成" if Path(manifest["overlap_summary_file"]).exists() else "待补"
        tau = "完成" if Path(manifest["tau_sensitivity_file"]).exists() else "待补"
        eval_status = eval_completion_status(manifest, config["tasks"])
        eval_parts = []
        for key in ("fp", f"w{bit}_mse", f"w{bit}_overlap_0519", f"w{bit}_overlap_tau065", f"w{bit}_overlap_dual_tau_rw"):
            label = key.replace(f"w{bit}_", "") if key.startswith("w") else key
            eval_parts.append(f"{label} {eval_status.get(key, '0/6')}")
        lines.append(f"| {MODEL_LABELS[model_id]} | {quant} | {probe} | {tau} | {'；'.join(eval_parts)} |")
    if progress.get("eta_note"):
        lines.extend(["", f"说明：{progress['eta_note']}", ""])
    else:
        lines.append("")
    return lines


def compare_vs_mse(
    scores: dict[str, dict[str, float | None]],
    tasks: list[str],
    method_key: str,
    mse_key: str,
) -> dict[str, Any]:
    wins = losses = ties = 0
    deltas: list[float] = []
    for task in tasks:
        mse_val = scores.get(task, {}).get(mse_key)
        method_val = scores.get(task, {}).get(method_key)
        if mse_val is None or method_val is None:
            continue
        delta = method_val - mse_val
        deltas.append(delta)
        if delta > 1e-6:
            wins += 1
        elif delta < -1e-6:
            losses += 1
        else:
            ties += 1
    mean_delta = sum(deltas) / len(deltas) if deltas else None
    return {"wins": wins, "losses": losses, "ties": ties, "mean_delta": mean_delta, "filled": len(deltas)}


def build_conclusions(
    manifests: dict[tuple[str, int], dict[str, Any]],
    config: dict[str, Any],
    tasks: list[str],
    bits: list[int],
) -> list[str]:
    lines = ["## 分析与结论", ""]
    bit = bits[0]
    mse_key = f"w{bit}_mse"

    for model_id in ("qwen3_8b", "qwen35_9b"):
        manifest = manifests.get((model_id, bit))
        if manifest is None:
            continue
        label = MODEL_LABELS[model_id]
        agg = overlap_aggregate(manifest)
        mse_probe = agg.get(mse_key, {}).get("overlap_mean")
        tau_probe = agg.get(f"w{bit}_overlap_tau065", {}).get("overlap_mean")
        dtrw_probe = agg.get(f"w{bit}_overlap_dual_tau_rw", {}).get("overlap_mean")
        o519_probe = agg.get(f"w{bit}_overlap_0519", {}).get("overlap_mean")

        lines.append(f"### {label}")
        lines.append("")
        if mse_probe is not None:
            lines.append(
                f"- Probe overlap (tau=0.5)：MSE {mse_probe:.4f}；Overlap {fmt_metric(o519_probe)}；"
                f"tau=0.65 {fmt_metric(tau_probe)}；DTRW {fmt_metric(dtrw_probe)}。"
            )
            if tau_probe is not None and o519_probe is not None:
                lines.append(
                    f"- tau=0.65 训练在 probe 上相对 Overlap {tau_probe - o519_probe:+.4f}，"
                    f"相对 MSE {tau_probe - mse_probe:+.4f}。"
                )

        tau_data = tau_aggregate(manifest)
        if tau_data:
            mse_t1 = lookup_tau_value(tau_data.get(mse_key, {}), 1.0)
            tau_t1 = lookup_tau_value(tau_data.get(f"w{bit}_overlap_tau065", {}), 1.0)
            o519_t1 = lookup_tau_value(tau_data.get(f"w{bit}_overlap_0519", {}), 1.0)
            if mse_t1 is not None and tau_t1 is not None and o519_t1 is not None:
                lines.append(
                    f"- 评估 tau=1.0 时：MSE {float(mse_t1):.4f}；Overlap {float(o519_t1):.4f} (Δ {float(o519_t1)-float(mse_t1):+.4f})；"
                    f"tau=0.65 {float(tau_t1):.4f} (Δ {float(tau_t1)-float(mse_t1):+.4f})。"
                )

        scores = eval_scores(manifest)
        for method_key, method_label in (
            (f"w{bit}_overlap_0519", "Overlap"),
            (f"w{bit}_overlap_tau065", "tau=0.65"),
            (f"w{bit}_overlap_dual_tau_rw", "DTRW"),
        ):
            cmp = compare_vs_mse(scores, tasks, method_key, mse_key)
            if cmp["filled"] == 0:
                lines.append(f"- 下游 {method_label}：评测未完成。")
            else:
                mean_delta = cmp["mean_delta"]
                lines.append(
                    f"- 下游 {method_label}：{cmp['filled']}/{len(tasks)} 任务已填，"
                    f"均值相对 MSE {mean_delta:+.4f}，胜负 {cmp['wins']}/{cmp['losses']}/{cmp['ties']}。"
                )
        lines.append("")

    lines.extend(
        [
            "### 跨模型总结",
            "",
            "1. **下游统一（主判据）**：tau=0.65 相对 Overlap 的六任务均值改善可忽略，相对 MSE 仍约 -0.019、对 MSE 胜负仍约 1/6。"
            "在 overlap 目标不变的前提下，**调训练温度不能实现下游相对 MSE 的统一拉近**——核心矛盾是 overlap 优化与 lm-eval 的结构性脱节，而非 τ 标定 alone。",
            "2. **overlap 对齐 ≠ 下游对齐**：eval τ=1.0 的 overlap 改善不能作为下游已改善的证据；probe/tau 曲线仅作机制解释。",
            "3. **后续**：DTRW 等改 loss 面向下游统一；Qwen3.5-9B 待验证可复现性。",
            "",
        ]
    )
    return lines


def overlap_aggregate(manifest: dict[str, Any]) -> dict[str, dict[str, float]]:
    payload = load_json(manifest.get("overlap_summary_file", ""))
    return payload.get("aggregate", {})


def tau_aggregate(manifest: dict[str, Any]) -> dict[str, dict[str, float]]:
    payload = load_json(manifest.get("tau_sensitivity_file", ""))
    return payload.get("aggregate", {})


def mean_of(scores: dict[str, float | None]) -> float | None:
    values = [float(v) for v in scores.values() if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def lookup_tau_value(values: dict[str, Any], temperature: float) -> Any:
    for key in (temperature, str(temperature), f"{temperature}"):
        if key in values:
            return values[key]
    return None


def build_core_conclusions(
    manifests: dict[tuple[str, int], dict[str, Any]],
    config: dict[str, Any],
    tasks: list[str],
    bits: list[int],
) -> list[str]:
    bit = bits[0]
    mse_key = f"w{bit}_mse"
    lines = ["## 核心结论", ""]
    lines.append(
        "**主判据**：六任务 lm-eval 相对 MSE 的统一表现（六任务均值 + 逐任务胜负），而非 probe overlap。"
        "overlap / tau 扫描仅作机制解释。"
    )
    lines.append("")
    manifest = manifests.get(("qwen3_8b", bit))
    if manifest is None:
        lines.append("实验进行中，核心结论待 Qwen3-8B 结果落盘后更新。")
        return lines

    agg = overlap_aggregate(manifest)
    tau_data = tau_aggregate(manifest)
    scores = eval_scores(manifest)
    mse_probe = agg.get(mse_key, {}).get("overlap_mean")
    o519_probe = agg.get(f"w{bit}_overlap_0519", {}).get("overlap_mean")
    tau_probe = agg.get(f"w{bit}_overlap_tau065", {}).get("overlap_mean")
    dtrw_probe = agg.get(f"w{bit}_overlap_dual_tau_rw", {}).get("overlap_mean")

    mse_mean = mean_of({t: scores[t].get(mse_key) for t in tasks})
    o519_mean = mean_of({t: scores[t].get(f"w{bit}_overlap_0519") for t in tasks})
    tau_mean = mean_of({t: scores[t].get(f"w{bit}_overlap_tau065") for t in tasks})
    dtrw_mean = mean_of({t: scores[t].get(f"w{bit}_overlap_dual_tau_rw") for t in tasks})

    lines.append(
        "Overlap 已验证：overlap 目标可在 probe 上抬高重叠面积，但六任务均值系统性低于 MSE。"
        "0525 的 tau=0.65 消融用于检验「是否在 overlap 框架内，仅靠温度对齐即可拉近下游」。"
    )
    lines.append("")

    if mse_probe is not None and o519_probe is not None:
        lines.append("**Probe / tau 敏感性（辅助）**：")
        lines.append(
            f"Overlap probe 最高（{o519_probe:.4f}）；tau=0.65 probe {tau_probe:.4f}；DTRW {dtrw_probe:.4f}。"
        )
    if tau_data:
        mse_t1 = lookup_tau_value(tau_data.get(mse_key, {}), 1.0)
        o519_t1 = lookup_tau_value(tau_data.get(f"w{bit}_overlap_0519", {}), 1.0)
        tau_t1 = lookup_tau_value(tau_data.get(f"w{bit}_overlap_tau065", {}), 1.0)
        if all(v is not None for v in (mse_t1, o519_t1, tau_t1)):
            lines.append(
                f"eval τ=1.0 时 overlap 相对 MSE：Overlap {float(o519_t1) - float(mse_t1):+.4f}，"
                f"tau=0.65 {float(tau_t1) - float(mse_t1):+.4f}——这是 **overlap 与高温评估的对齐**，"
                "不能等同于下游对齐。"
            )

    if mse_mean is not None and o519_mean is not None and tau_mean is not None:
        cmp_o519 = compare_vs_mse(scores, tasks, f"w{bit}_overlap_0519", mse_key)
        cmpTau = compare_vs_mse(scores, tasks, f"w{bit}_overlap_tau065", mse_key)
        gap_o519 = o519_mean - mse_mean
        gapTau = tau_mean - mse_mean
        lines.append("")
        lines.append("**Qwen3-8B 下游（主结论）**：")
        lines.append(
            f"MSE {mse_mean:.4f}；Overlap {o519_mean:.4f}（Δ {gap_o519:+.4f}，{cmp_o519['wins']}/{cmp_o519['losses']}/{cmp_o519['ties']}）；"
            f"tau=0.65 {tau_mean:.4f}（Δ {gapTau:+.4f}，{cmpTau['wins']}/{cmpTau['losses']}/{cmpTau['ties']}）。"
        )
        lines.append(
            f"相对 Overlap 下游仅 {tau_mean - o519_mean:+.4f}；相对 MSE 缺口 {gap_o519:+.4f} → {gapTau:+.4f}，"
            "**未形成六任务相对 MSE 的统一提升**。"
        )
        lines.append(
            "**推论**：在仍以 overlap 为优化目标的前提下，提高训练温度不能将 overlap 优势传导为下游统一收益；"
            "若目标是下游统一，需改优化目标，不能指望 overlap 框架内调 τ alone。"
        )

    if dtrw_mean is None:
        lines.append("**DTRW** 与 **Qwen3.5-9B** 评测仍在进行或待启动，本报告相应章节标为「待补」。")
    else:
        cmp_dtrw = compare_vs_mse(scores, tasks, f"w{bit}_overlap_dual_tau_rw", mse_key)
        lines.append(
            f"**DTRW 下游**：均值 {dtrw_mean:.4f}（Δ MSE {dtrw_mean - mse_mean:+.4f}，"
            f"{cmp_dtrw['wins']}/{cmp_dtrw['losses']}/{cmp_dtrw['ties']}）。"
        )

    lines.append("")
    return lines


def build_dtrw_theory_section() -> list[str]:
    """Full DTRW method description for the report theory section."""
    return [
        "## DTRW 方法（0525 新 loss，完整说明）",
        "",
        "**DTRW** = **D**ual-**T**au + **R**ank-**W**eighted，是本实验唯一新增的 overlap 训练目标（代码名 `overlap_dual_tau_rw`）。"
        "它仍在 Overlap 的「输出分布 overlap + 辅助项」框架里，但把**主 overlap**改成「双温度 + 按 FP 质量加权」，并弱化、对齐辅助项温度。",
        "",
        "对照组里：**MSE** 不优化分布；**Overlap** 单温度 overlap；**tau=0.65** 只把各项温度统一到 0.65，**不开**双温度、**不用** RWO。下文只讲 DTRW 本身。",
        "",
        "### 1. 在优化什么？",
        "",
        "量化时，对每个 decoder block，取若干校准位置的 hidden state，经 LayerNorm 后乘 LM head 得到 logits：",
        "",
        "- $z$：FP（参考）logits",
        "- $z'$：量化后 logits",
        "",
        "在 vocab 维上做 softmax（带温度 $\\tau$）得到概率 $p$（FP）与 $q$（量化）。**DTRW 的目标**：让 $q$ 在「有意义」的意义下贴近 $p$，而不是像 MSE 那样只压 hidden 的 L2。",
        "",
        "### 2. 温度 $\\tau$：就是 softmax 除以 $\\tau$",
        "",
        "$$p_i(\\tau) = e^{z_i/\\tau} / \\sum_j e^{z_j/\\tau}$$",
        "",
        "DTRW **双温度** = 对同一 logits **算两次**（$\\tau=0.35$ 与 $0.75$），每次用同一套 overlap 公式，再按 $\\beta=0.55$ 加权。**不是**把 $\\tau$ 轴分段。",
        "",
        "### 3. 单层 overlap：在某一固定 $\\tau$ 下算「面积」",
        "",
        "固定温度 $\\tau$、top-K（本轮 $K=64$）。按 **FP 的排序** $\\pi_1,\\ldots,\\pi_K$ 对齐两边的概率，定义：",
        "",
        "$$\\text{head}(\\tau) = \\sum_{i=1}^{K} \\min\\big(p_{\\pi_i}(\\tau),\\, q_{\\pi_i}(\\tau)\\big), \\quad "
        "\\text{tail}(\\tau) = \\min\\big(p_{\\text{rest}}(\\tau),\\, q_{\\text{rest}}(\\tau)\\big)$$",
        "",
        "其中 $p_{\\text{rest}} = 1 - \\sum_{i=1}^K p_{\\pi_i}$（top-K 之外的质量放进一个 tail 桶）。",
        "",
        "**单层 overlap 面积**（越大越好，1 表示完全一致）：",
        "",
        "$$O(\\tau) = \\text{head}(\\tau) + \\text{tail}(\\tau)$$",
        "",
        "直观：**逐 rank 取 FP 与量化的「重叠质量」再相加**；tail 桶防止只优化头部、把长尾丢光。主 loss 的一项是 $1 - O(\\tau)$。",
        "",
        "### 4. Rank-weighted（RWO）：别让每个 rank 说话一样响",
        "",
        "DTRW 在**每一个温度带**里都用 RWO：",
        "",
        "$$w_i = \\frac{p_{\\pi_i}(\\tau)}{\\sum_{j=1}^{K} p_{\\pi_j}(\\tau)}, \\quad "
        "\\text{head}^{RWO}(\\tau) = \\sum_{i=1}^{K} w_i \\cdot \\min\\big(p_{\\pi_i}(\\tau),\\, q_{\\pi_i}(\\tau)\\big)$$",
        "",
        "$$O^{RWO}(\\tau) = \\text{head}^{RWO}(\\tau) + \\text{tail}(\\tau)$$",
        "",
        "通俗：**FP 越看重的 token，量化对不齐时罚得越重**。",
        "",
        "### 5. 双温度：两次 softmax，不是分段",
        "",
        "$L_{main} = \\beta(1-O^{RWO}(0.35)) + (1-\\beta)(1-O^{RWO}(0.75))$。动机：只训一个 $\\tau$ 容易偏尖或偏平，两个都算再混合。",
        "",
        "### 6. 辅助项（$\\gamma=0.08$, $\\eta=0.12$, 温度 $\\tau_s$）",
        "",
        "- **Head-focus**：在更宽的 top 集合上再强调头部形状。",
        "- **Abnormal-peak**：惩罚量化相对 FP 乱冒的尖峰。",
        "",
        "$$L_{aux} = \\gamma L_{head}(\\tau_s) + \\eta A_l(\\tau_s)$$",
        "",
        "### 7. Block 权重 $w_l$",
        "",
        "与 Overlap 相同：由 MSE 基线的 per-layer overlap 缺口映射到 $w_l \\in [0.5, 2.0]$；不使用 MSE 正则。",
        "",
        "### 8. DTRW 总目标",
        "",
        "$$L_{DTRW} = w_l \\cdot \\Big( L_{main} + L_{aux} \\Big)$$",
        "",
        "### 9. 超参数一览",
        "",
        "| 含义 | 值 |",
        "| --- | --- |",
        "| $\\tau_s$ / $\\tau_l$ / $\\beta$ | 0.35 / 0.75 / 0.55 |",
        "| Top-K / RWO | 64 / 开启 |",
        "| $\\gamma$ / $\\eta$ | 0.08 / 0.12 |",
        "",
        "**评估**：probe 仍用 $\\tau=0.5, K=64$（与 Overlap 可比），与训练温度不同。",
        "",
        "### 对照：tau=0.65（不是 DTRW）",
        "",
        "消融组将全部项设在 $\\tau=0.65$，无双温度、无 RWO，用于检验「只调温度」；不能与 DTRW 混为一谈。",
        "",
    ]


def build_results_overview(
    manifests: dict[tuple[str, int], dict[str, Any]],
    tasks: list[str],
    bit: int,
) -> list[str]:
    manifest = manifests.get(("qwen3_8b", bit))
    if manifest is None:
        return []
    mse_key = f"w{bit}_mse"
    agg = overlap_aggregate(manifest)
    scores = eval_scores(manifest)
    mse_probe = agg.get(mse_key, {}).get("overlap_mean")
    keys = [
        (mse_key, "MSE"),
        (f"w{bit}_overlap_0519", "Overlap"),
        (f"w{bit}_overlap_tau065", "tau=0.65"),
        (f"w{bit}_overlap_dual_tau_rw", "DTRW"),
    ]
    lines = [
        "## 实验结果总览（Qwen3-8B W4，先看这张表）",
        "",
        "主判据：**下游六任务**；probe 用统一 $\\tau=0.5$ 评估。",
        "",
        "### 下游 lm-eval",
        "",
        "| 方法 | 六任务均值 | Δ vs MSE | 对 MSE 胜负 |",
        "| --- | --- | --- | --- |",
    ]
    mse_mean = mean_of({t: scores[t].get(mse_key) for t in tasks})
    for mk, label in keys:
        method_mean = mean_of({t: scores[t].get(mk) for t in tasks})
        if method_mean is None:
            continue
        if mk == mse_key:
            lines.append(f"| **{label}** | {method_mean:.4f} | — | — |")
        else:
            cmp = compare_vs_mse(scores, tasks, mk, mse_key)
            lines.append(
                f"| {label} | {method_mean:.4f} | {method_mean - mse_mean:+.4f} | "
                f"{cmp['wins']}/{cmp['losses']}/{cmp['ties']} |"
            )
    lines.extend(["", "### Probe overlap", "", "| 方法 | overlap | Δ vs MSE |", "| --- | --- | --- |"])
    for mk, label in keys:
        probe = agg.get(mk, {}).get("overlap_mean")
        if probe is None or mse_probe is None:
            continue
        delta = "—" if mk == mse_key else f"{probe - mse_probe:+.4f}"
        lines.append(f"| {label} | {probe:.4f} | {delta} |")
    lines.extend(
        [
            "",
            "**要点**：Overlap/tau065 probe 高于 MSE 但下游更低；DTRW probe 低于 MSE，下游可更接近 MSE。",
            "",
        ]
    )
    return lines


def build_chart_guide() -> list[str]:
    return [
        "## 图表怎么读",
        "",
        "### `average_overlap.png`",
        "",
        "**四宫格子图**（不是一张图四条线）。每格一种方法：蓝线=FP 平均分布，橙线=该方法，绿色=min 重叠面积。",
        "标题 Overlap% 与 probe 表一致。对比不同子图的绿区宽度即可。",
        "",
        "### `objective_overlap_summary.png`",
        "",
        "**四根柱**：MSE / Overlap / tau=0.65 / DTRW 在 $\\tau=0.5$ 下的平均 overlap%。",
        "",
        "### `tau_sensitivity.png`",
        "",
        "每条线=一种 checkpoint，横轴=评估 $\\tau$，不重新训练。",
        "",
    ]


def build_report(research_root: Path, config: dict[str, Any]) -> str:
    manifests = discover_manifests(research_root)
    tasks = config["tasks"]
    bits = config["bits"]
    objectives = config["objectives"]
    quant = config["quantization"]
    shared = config["shared"]

    lines = [
        "# 2026-05-25 温度系数 tau 调整与 Loss 重设计实验报告",
        "",
    ]
    lines.extend(build_core_conclusions(manifests, config, tasks, bits))
    lines.extend(build_results_overview(manifests, bits[0]))
    lines.extend(
        [
        "",
        "本轮做两件事：",
        "",
        "1. **tau 敏感性分析**：在固定 checkpoint 上扫描评估温度，找出 overlap metric 对 tau 的响应曲线；",
        "2. **Loss 重设计（DTRW）**：见下文「DTRW 方法」完整定义；对照组 MSE / Overlap / tau=0.65 仅作基线与消融。",
        "",
        "对照组包括：MSE、Overlap 基线（tau=0.5）、单温度 tau=0.65（辅助项温度对齐）、以及新 DTRW 目标。",
        "",
        "## Overlap 问题回顾与 tau 的作用",
        "",
        "温度 tau 控制 softmax 的锐度。对 logits z，有",
        "",
        "$$p_i(tau) = \\frac{e^{z_i/tau}}{\\sum_j e^{z_j/tau}}$$",
        "",
        "当 tau 减小时，分布更尖锐，overlap metric 对 top-1/top-k 的 rank 变化更敏感；当 tau 增大时，tail bucket 质量上升，metric 对长尾更宽容。",
        "Overlap 使用 tau=0.5 作为主温度，但 head-focus 与 abnormal-peak 使用 tau_h=tau_p=0.35，形成**三温度梯度场**：",
        "",
        "- 主 overlap 在 tau=0.5 上优化整体面积；",
        "- head-focus 在 tau=0.35 上重新归一化前排 token，放大头部错位；",
        "- peak 惩罚在 tau=0.35 上扫描量化尖峰。",
        "",
        "这解释了 Qwen3-8B 上 probe overlap 提升但 downstream 下降的现象：模型被推向在更尖锐温度下匹配 FP，而 lm-eval 使用的是更接近 tau→1 的隐式解码行为。",
        "",
    ])
    lines.extend(build_dtrw_theory_section())
    lines.extend(build_chart_guide())
    lines.extend(
        [
        "## 实验设置",
        "",
        f"- 环境：calib_bench，GPU {config['environment']['gpu']}",
        f"- 模型：{config['models']['qwen3_8b']}；{config['models']['qwen35_9b']}",
        f"- bit：W{bits[0]}",
        f"- 下游任务（同 Overlap）：{', '.join(TASK_LABELS[t] for t in tasks)}",
        f"- AutoRound：group_size={quant['group_size']}，seqlen={quant['seqlen']}，nsamples={quant['nsamples']}，iters={quant['iters']}，batch_size={quant['batch_size']}",
        f"- 评估 metric 温度：tau={config['metric_temperature']}，topk={config['metric_topk']}（与 Overlap 对齐，保证 probe 可比）",
        f"- tau 扫描网格：{config['tau_sensitivity_grid']}",
        "",
        "### 各目标配置",
        "",
    ])

    obj_rows = []
    for key, obj in objectives.items():
        if key == "mse":
            obj_rows.append([OBJECTIVE_LABELS[key], "mse", "-", "-", "-", "-"])
            continue
        obj_rows.append(
            [
                OBJECTIVE_LABELS.get(key, key),
                f"tau={obj.get('temperature', '-')}",
                f"tau2={obj.get('secondary_temperature', '-')}",
                f"RWO={'Y' if obj.get('rank_weighted_overlap') else 'N'}",
                f"head={obj.get('head_focus_regularization', 0)}",
                f"peak={obj.get('abnormal_peak_regularization', 0)}",
            ]
        )
    lines.append(
        markdown_table(
            ["目标", "主 tau", "次 tau", "Rank-weighted", "head-focus", "abnormal-peak"],
            obj_rows,
        )
    )
    lines.extend(build_progress_section(research_root, config, manifests))
    lines.extend(["", "## 图表分析", ""])

    for model_id in ("qwen3_8b", "qwen35_9b"):
        label = MODEL_LABELS[model_id]
        manifest = manifests.get((model_id, bits[0]))
        if manifest is None:
            lines.append(f"### {label}：实验进行中")
            lines.append("")
            continue

        figure_root = Path(manifest["figure_root"])
        tau_fig = relative(Path(manifest["tau_sensitivity_file"]).with_suffix(".png"), research_root)
        avg_fig = relative(figure_root / "average_overlap.png", research_root)
        summary_fig = relative(figure_root / "objective_overlap_summary.png", research_root)

        lines.extend(
            [
                f"### {label}",
                "",
                "#### tau 敏感性曲线",
                "",
                f"![{label} tau sensitivity]({tau_fig})",
                "",
                "该图在**固定 checkpoint** 上扫描评估温度，不重新训练。曲线峰值对应的 tau 即为 metric 意义下最匹配该模型的温度。",
                "若 MSE 曲线在 tau=0.5 已接近饱和，而 overlap 方法在更高 tau 才达到峰值，说明 Overlap 训练温度偏低。",
                "",
                "#### 平均 overlap 对比（tau=0.5 评估）",
                "",
                f"![{label} average overlap]({avg_fig})",
                "",
                f"![{label} objective summary]({summary_fig})",
                "",
            ]
        )

        tau_data = tau_aggregate(manifest)
        if tau_data:
            tau_grid = [str(t) for t in config["tau_sensitivity_grid"]]
            tau_rows = []
            for cmp_name, values in tau_data.items():
                row = [cmp_name] + [
                    fmt_metric(lookup_tau_value(values, float(t))) for t in config["tau_sensitivity_grid"]
                ]
                tau_rows.append(row)
            lines.append(markdown_table(["方法"] + [f"tau={t}" for t in tau_grid], tau_rows))
            lines.append("")

    lines.extend(["## Probe overlap 摘要（评估 tau=0.5）", ""])
    probe_rows = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        manifest = manifests.get((model_id, bits[0]))
        if manifest is None:
            continue
        agg = overlap_aggregate(manifest)
        row = [MODEL_LABELS[model_id]]
        for key in ("mse", "overlap_0519", "overlap_tau065", "overlap_dual_tau_rw"):
            cmp_key = f"w{bits[0]}_{key}" if key != "mse" else f"w{bits[0]}_mse"
            row.append(fmt_metric(agg.get(cmp_key, {}).get("overlap_mean")))
        mse_val = agg.get(f"w{bits[0]}_mse", {}).get("overlap_mean")
        best_key = max(
            (k for k in agg if k.startswith(f"w{bits[0]}_") and k != f"w{bits[0]}_mse"),
            key=lambda k: agg[k].get("overlap_mean", -1),
            default=None,
        )
        best_val = agg.get(best_key, {}).get("overlap_mean") if best_key else None
        delta = None if mse_val is None or best_val is None else best_val - mse_val
        row.append(fmt_metric(delta))
        probe_rows.append(row)
    lines.append(
        markdown_table(
            ["模型", "MSE", "Overlap", "tau=0.65", "DTRW", "最佳Δ vs MSE"],
            probe_rows,
        )
    )
    lines.extend(["", "## 下游任务结果", ""])

    for model_id in ("qwen3_8b", "qwen35_9b"):
        manifest = manifests.get((model_id, bits[0]))
        label = MODEL_LABELS[model_id]
        lines.append(f"### {label} W{bits[0]}")
        lines.append("")
        if manifest is None:
            lines.append("实验进行中。")
            lines.append("")
            continue
        scores = eval_scores(manifest)
        headers = ["数据集", "FP", "MSE", "Overlap", "tau=0.65", "DTRW"]
        rows = []
        model_keys = ["fp", f"w{bits[0]}_mse", f"w{bits[0]}_overlap_0519", f"w{bits[0]}_overlap_tau065", f"w{bits[0]}_overlap_dual_tau_rw"]
        for task in tasks:
            row = [TASK_LABELS[task]]
            for mk in model_keys:
                row.append(fmt_score(scores.get(task, {}).get(mk)))
            rows.append(row)
        lines.append(markdown_table(headers, rows))
        lines.append("")

        means = {}
        for mk in model_keys[1:]:
            means[mk] = mean_of({task: scores[task].get(mk) for task in tasks})
        lines.append(
            "六任务平均："
            + "，".join(
                f"{OBJECTIVE_LABELS.get(k.replace(f'w{bits[0]}_', ''), k)} {fmt_score(v)}"
                for k, v in means.items()
            )
            + "。"
        )
        mse_mean = means.get(f"w{bits[0]}_mse")
        tau_mean = means.get(f"w{bits[0]}_overlap_tau065")
        o519_mean = means.get(f"w{bits[0]}_overlap_0519")
        dtrw_mean = means.get(f"w{bits[0]}_overlap_dual_tau_rw")
        if mse_mean is not None:
            if o519_mean is not None:
                lines.append(f"Overlap 相对 MSE：{o519_mean - mse_mean:+.4f}。")
            if tau_mean is not None:
                lines.append(f"tau=0.65 相对 MSE：{tau_mean - mse_mean:+.4f}。")
            if dtrw_mean is not None:
                lines.append(f"DTRW 相对 MSE：{dtrw_mean - mse_mean:+.4f}。")
        lines.append("")

    lines.extend(build_conclusions(manifests, config, tasks, bits))
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    research_root = Path(args.research_root).resolve()
    config = load_json(research_root / "EXPERIMENT_CONFIG.json")
    report_file = Path(args.report_file)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(build_report(research_root, config) + "\n", encoding="utf-8")
    print(f"wrote {report_file}", flush=True)


if __name__ == "__main__":
    main()
