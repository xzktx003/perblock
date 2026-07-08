#!/usr/bin/env python3
"""Generate patent technical disclosure DOCX: W4-MSE → LOQ → LALW+ALS."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT_0612 = Path(__file__).resolve().parents[1]
ROOT_0609 = ROOT_0612.parent / "research_0609"
FIG_0609 = ROOT_0609 / "results/figures"
FIG_0612 = ROOT_0612 / "results/figures"
OUT = Path(__file__).resolve().parents[3] / "一种数据偏移下鲁棒的量化目标函数方法.docx"
FLOWCHART = FIG_0612 / "patent_full_pipeline.png"

L35 = {"mse": 0.881, "full_rkl": 0.498, "huber": 0.896, "loq": 0.902}
EVAL_0612 = ROOT_0612 / "results/qwen3_8b/bit4"
REF_0609 = ROOT_0609 / "results/qwen3_8b"
BIASED_CALIB_EVAL = (
    ROOT_0612.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)

TASKS_7 = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
EVAL_TASKS = TASKS_7 + ["humaneval_plus"]
TASK_ZH = {
    "agieval": "agieval（综合考试）",
    "mmlu": "mmlu（多学科知识）",
    "gsm8k": "gsm8k（数学推理）",
    "bbh": "bbh（复杂推理）",
    "truthfulqa_mc2": "truthfulqa_mc2（事实性）",
    "arc_challenge": "arc_challenge（科学常识）",
    "mathqa": "mathqa（数学选择）",
    "humaneval_plus": "humaneval_plus（代码生成，pass@1）",
}

MSE_HE_KEY = {"pile": "w4_mse_pile", "arabic": "w4_mse_arabic", "gsm8k": "w4_mse_gsm8k"}
LALW_HE_KEY = {"pile": "lalw_als_pile", "arabic": "lalw_als_arabic", "gsm8k": "lalw_als_gsm8k"}
MSE_7_KEY = {"arabic": "w4_arabic_mse", "gsm8k": "w4_gsm8k_math_mse"}


def _task_metrics_from_json(path: Path, model_key: str | None = None) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    results = data.get("results", {})
    if model_key and model_key in results:
        tm = results[model_key].get("task_metrics", {})
    elif "fp" in results:
        tm = results["fp"].get("task_metrics", {})
    else:
        tm = {}
        for key, val in results.items():
            if key == "fp":
                continue
            if isinstance(val, dict) and "task_metrics" in val:
                tm = val["task_metrics"]
                break
    return {t: info["primary_score"] for t, info in tm.items()}


def load_fp_scores() -> dict[str, float]:
    scores = _task_metrics_from_json(REF_0609 / "fp_eval.json", "fp")
    scores.update(_task_metrics_from_json(EVAL_0612 / "eval.fp_new_tasks.json", "fp"))
    return {t: scores[t] for t in EVAL_TASKS if t in scores}


def load_w4_mse_scores(calib: str) -> dict[str, float]:
    if calib == "pile":
        scores = _task_metrics_from_json(REF_0609 / "bit4/eval.partial.w4_mse.json", "w4_mse")
    else:
        data = json.loads(BIASED_CALIB_EVAL.read_text())
        tm = data["results"][MSE_7_KEY[calib]]["task_metrics"]
        scores = {t: tm[t]["primary_score"] for t in TASKS_7 if t in tm}
    he = _task_metrics_from_json(EVAL_0612 / "eval.hard_tasks_g1_rem.json", MSE_HE_KEY[calib])
    scores.update(he)
    return scores


def load_lalw_als_scores(calib: str) -> dict[str, float]:
    scores = _task_metrics_from_json(EVAL_0612 / f"eval.lalw_als_{calib}.json", LALW_HE_KEY[calib])
    he = _task_metrics_from_json(EVAL_0612 / "eval.hard_tasks_g3_rem.json", LALW_HE_KEY[calib])
    scores.update(he)
    return scores


def mean_score(scores: dict[str, float]) -> float | None:
    vals = [scores[t] for t in EVAL_TASKS if t in scores]
    return sum(vals) / len(vals) if vals else None


def fmt_score(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "—"


def build_eval_table_rows(
    fp: dict[str, float], mse: dict[str, float], lalw: dict[str, float]
) -> list[list[str]]:
    rows = []
    for task in EVAL_TASKS:
        rows.append([
            TASK_ZH[task],
            fmt_score(fp.get(task)),
            fmt_score(mse.get(task)),
            fmt_score(lalw.get(task)),
        ])
    rows.append([
        "八任务均值",
        fmt_score(mean_score(fp)),
        fmt_score(mean_score(mse)),
        fmt_score(mean_score(lalw)),
    ])
    return rows


def set_doc_font(doc: Document, name: str = "宋体", size: int = 12) -> None:
    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(size)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_title(doc: Document, text: str, size: int = 16) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14 if level == 1 else 12)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_para(doc: Document, text: str, bold: bool = False, indent: bool = True) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(12)
    r.font.name = "宋体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.5


def add_formula_block(doc: Document, formula: str, symbols: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(formula)
    r.font.size = Pt(11)
    r.font.name = "Times New Roman"
    r.italic = True
    add_para(doc, f"式中：{symbols}", indent=False)


def add_figure(doc: Document, image_path: Path, caption: str, analysis: str, width_cm: float = 14.5) -> None:
    if not image_path.exists():
        add_para(doc, f"【附图缺失：{image_path}】{caption}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.font.size = Pt(10.5)
    r.font.name = "宋体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    add_para(doc, analysis)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = val
    doc.add_paragraph()


def draw_full_pipeline(path: Path) -> None:
    """Three-stage evolution: W4-MSE → LOQ → LALW+ALS."""
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#E8F4FD", ec="#2B6CB0", fs=8.5):
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
            linewidth=1.3, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.3))

    box(0.3, 7.8, 3.0, 1.6,
        "Stage I: W4-MSE\nAll blocks: MSE(h, ĥ)\nNo logits alignment",
        fc="#FEEBC8", ec="#C05621")
    box(3.8, 7.8, 3.2, 1.6,
        "Stage II: LOQ\nMid: Huber(h, ĥ; δ=1)\nLast: Band-RKL(p̃, q̃)",
        fc="#C6F6D5", ec="#276749")
    box(7.5, 7.8, 3.2, 1.6,
        "Stage III: LALW+ALS\nMid: α_l·L_l^ALS\nLast: Band-RKL",
        fc="#E9D8FD", ec="#6B46C1")

    arrow(3.3, 8.6, 3.8, 8.6)
    arrow(7.0, 8.6, 7.5, 8.6)
    ax.text(3.55, 8.95, "Stage II", fontsize=8, ha="center")
    ax.text(7.25, 8.95, "Stage III", fontsize=8, ha="center")

    box(0.5, 5.5, 10.0, 1.8,
        "Per-block cascade PTQ (AutoRound)\n"
        "S0: FP weight stats → κ_l, r_l, d_l, α_l, κ_thresh\n"
        "S1–S2: Calib sample + cascade init\n"
        "S3: For l=0..N-2 optimize rounding; l=N-1 Band-RKL\n"
        "S4–S5: Export W4A16",
        fc="#EBF8FF", ec="#2B6CB0", fs=8)

    box(0.5, 3.2, 4.8, 1.5,
        "Protection Point A\n"
        "Mid hidden: Huber (robust cascade)\n"
        "Last block ONLY: Band-RKL\n"
        "No logits KL on mid blocks",
        fc="#FED7D7", ec="#C53030", fs=8)
    box(5.7, 3.2, 4.8, 1.5,
        "Protection Point B\n"
        "ALS: κ_l vs median → MSE/Huber\n"
        "LALW: α_l from κ_l, r_l\n"
        "Auto threshold, no manual labels",
        fc="#FED7D7", ec="#C53030", fs=8)

    arrow(5.5, 5.5, 2.9, 4.7)
    arrow(5.5, 5.5, 8.1, 4.7)

    ax.set_title("Evolution: W4-MSE → LOQ (Huber+Band-RKL) → LALW+ALS", fontsize=11, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build() -> None:
    draw_full_pipeline(FLOWCHART)
    fp = load_fp_scores()
    fp_mean = mean_score(fp) or 0.0

    doc = Document()
    set_doc_font(doc)

    add_title(doc, "发明专利申请技术交底书", 18)
    doc.add_paragraph()
    add_para(doc, "本专利发明人: 陈志轩，杨大卫，吴强")
    add_para(doc, "技术交底书撰写人: 陈志轩")
    add_para(doc, "技术问题联系人: 陈志轩，联系人电话: 15951612571")
    add_para(doc, "E-mail: zhixuan.chen@houmo.ai")
    doc.add_paragraph()

    add_heading(doc, "一、发明名称")
    add_para(doc, "一种数据偏移下鲁棒的自适应分层量化目标函数方法")

    # ── 二、背景 ──
    add_heading(doc, "二、相关技术背景（背景技术），与本发明最相近似的现有实现方案（现有技术）")
    add_heading(doc, "1、背景技术", level=2)
    add_para(
        doc,
        "大语言模型（LLMs）权重通常以 FP16/BF16 存储，单模型可达数十 GB。"
        "后训练量化（PTQ）通过少量校准样本逐 block 优化舍入（rounding）参数，"
        "是工业部署的关键技术。AutoRound 等方案将每个 Transformer block 视为独立优化单元，"
        "比较浮点 block 输出与量化 block 输出的差异以驱动 rounding 更新。"
        "当 enable_quanted_input 开启时，上游已量化 block 的输出作为下游输入，"
        "形成 cascade 误差传播——中间层目标函数选择不当将沿深度放大，"
        "最终体现为末层 next-token 分布偏移与下游任务精度下降。"
    )
    add_para(
        doc,
        "本发明所针对的技术演进脉络分为三个阶段："
        "（I）行业基线 W4-MSE——全网络 hidden MSE；"
        "（II）LOQ（Layerwise Objective Quantization）——中间层 Huber + 末层 Band-RKL 的接口分层；"
        "（III）LALW+ALS——基于 FP 权重分布统计的自适应损失加权与损失类型选择。"
        "现有技术停留在阶段 I 或阶段 II 的固定配置，未解决层间量化难度异质性与校准域偏移下的鲁棒退化。"
    )

    add_heading(doc, "2、与本发明相关的现有技术", level=2)
    add_heading(doc, "2.1 阶段 I：全网络 hidden MSE（W4-MSE）", level=2)
    add_para(
        doc,
        "方案 A 对每一 block 输出 hidden 与浮点参考计算逐维 MSE。"
        "该方案与 cascade 路径兼容，七任务评测均值约 0.6457，相对浮点基线 "
        f"{fp_mean:.4f} 仅损失约 0.87 个百分点。但其未在末层 norm→lm_head 接口约束词表概率，"
        f"末层 L35 分布 overlap 仅约 {L35['mse']:.3f}；"
        "中间层纯 MSE 对 outlier 维度施以二次惩罚，少数大残差维度主导梯度（见图3）。"
    )

    add_heading(doc, "2.2 阶段 II 对照：全网络 Band-RKL 的接口错位", level=2)
    add_para(
        doc,
        "方案 B 在每一个 block 输出上经 norm 与 lm_head 旁路计算 logits，"
        "施加 Band-RKL 分布损失。由于中间 block 的真实下游读取 hidden 而非 logits，"
        "旁路梯度与 cascade 主路径竞争，导致中层（L9–L17）overlap 系统性塌陷。"
        "实测七任务均值约 0.32，末层 overlap 约 0.50，几乎丧失可用性。"
    )
    add_figure(
        doc,
        FIG_0609 / "report_mse_vs_fullrkl_blocks.png",
        "图2  现有技术：全网络 Band-RKL 相对 hidden MSE 的逐层分布 overlap 塌陷",
        "横轴为 block 索引（0–35），纵轴为逐层输出分布 overlap（与浮点参考的重叠面积，1.0 为完全一致）。"
        "蓝色曲线为 W4-MSE，橙色为全网络 Band-RKL。"
        "可见全网络 RKL 在中层 L9–L17 出现明显塌陷（overlap 骤降），"
        "证明将 logits 分布损失套用于中间 hidden 层存在结构性接口错位；"
        "本发明仅在末层 block 施加 Band-RKL，从设计上规避该缺陷。",
        width_cm=15.0,
    )

    add_figure(
        doc,
        FIG_0609 / "report_huber_vs_mse.png",
        "图3  中间层 MSE 的 outlier 敏感性与 Huber 损失的梯度饱和机制",
        "子图展示 MSE 与 Huber（δ=1.0）的损失曲线及梯度行为。"
        "MSE 对大残差 r 的惩罚以 r² 增长、梯度 ∝ r 无上界，"
        "在 4-bit cascade 中少数 outlier 维度会「绑架」优化方向；"
        "Huber 在 |r|>δ 时转入线性区，梯度饱和为 ±δ，"
        "使 bulk 维度仍可获得有效对齐梯度。"
        "这是本发明保护点 A 中「中间层 Huber 对齐」的理论依据。",
    )

    add_heading(doc, "2.3 阶段 II 的局限：固定 LOQ 忽略层间异质性", level=2)
    add_para(
        doc,
        "LOQ 已验证「中间 Huber + 末层 Band-RKL」优于 W4-MSE："
        f"L35 overlap 由 {L35['mse']:.3f} 提至 {L35['loq']:.3f}。"
        "但 LOQ 对全部中间层使用相同 Huber 损失与相同隐式权重（=1），"
        "忽略了各层权重分布 kurtosis 跨越 3 个数量级（29～34,772）的量化难度差异。"
        "当校准语料由 pile-10k 切换为 Arabic（跨语言）或 GSM8K（跨域）时，"
        "固定 LOQ 的七任务 gap 仍可达 +2.08%（Arabic），"
        "W4-MSE 在 agieval 等任务上退化可达 +2.43%。"
    )

    add_heading(doc, "2.4 现有技术的缺点（小结）", level=2)
    add_para(doc, "（1）W4-MSE 不能显式恢复末层 next-token 分布，且 outlier 主导 MSE 梯度。")
    add_para(doc, "（2）全网络 Band-RKL 存在接口错位，中层 overlap 塌陷、下游精度崩溃。")
    add_para(doc, "（3）固定 LOQ 未按层分配优化预算，也未按层选择 MSE/Huber。")
    add_para(doc, "（4）校准集分布与测试域不一致时，固定损失策略退化加剧。")

    # ── 三、发明内容 ──
    add_heading(doc, "三、本发明技术方案的详细阐述（发明内容）")
    add_para(
        doc,
        "本发明在 LOQ 接口分层原则之上，提出 LALW（Layer-Adaptive Loss Weighting）"
        "与 ALS（Adaptive Loss Selection）两种互补策略，形成完整技术演进："
        "W4-MSE → LOQ（Huber + 末层 Band-RKL）→ LALW+ALS（自适应加权 + 自适应损失选择）。"
        "欲保护的核心技术点有两块："
        "（A）中间层 Huber hidden 对齐 + 末层 Band-RKL 分布对齐的接口分层方法；"
        "（B）基于 FP 权重分布统计（kurtosis、outlier 比例）自动确定 ALS 阈值与 LALW 权重的自适应策略。"
    )

    add_heading(doc, "1、本发明所要解决的技术问题（发明目的）", level=2)
    add_para(doc, "问题 P1：如何在 cascade PTQ 中同时获得中层稳定与末层分布恢复？——LOQ 接口分层。")
    add_para(doc, "问题 P2：如何识别并区别对待量化难度差异巨大的各层？——LALW 自适应权重。")
    add_para(doc, "问题 P3：高 kurtosis 层与低 kurtosis 层是否应使用相同损失？——ALS 自适应选择。")
    add_para(doc, "问题 P4：校准域偏移（Arabic/GSM8K）下如何缓解下游退化？——LALW+ALS 组合。")

    add_heading(doc, "2、本发明完整技术方案的阐述", level=2)

    add_figure(
        doc,
        FLOWCHART,
        "图1  本发明完整技术演进与算法流程（W4-MSE → LOQ → LALW+ALS）",
        "三阶段横向演进：阶段 I 全 MSE → 阶段 II LOQ 接口分层 → 阶段 III LALW+ALS 自适应。"
        "下方标注两个保护点："
        "（A）中间 Huber + 末层 Band-RKL，禁止中间层 logits KL；"
        "（B）基于 κ_l、r_l 的 ALS 阈值选择与 LALW 权重分配。"
        "Per-block cascade PTQ 流程 S0–S5 与 AutoRound 框架兼容。",
        width_cm=14.0,
    )

    add_heading(doc, "2.1 符号定义与 per-block 量化框架", level=2)
    add_para(
        doc,
        "设模型含 L 个 Transformer block（本实施例 L=36，索引 l=0,…,L−1）。"
        "第 l 层 block 内所有 weight 参数展平拼接为向量 w=(w_1,…,w_N)。"
        "校准集为 D_calib，第 l 层 rounding 参数为 θ_l，浮点/量化 block 输出 hidden 分别为 "
        "h_l^fp、h_l^quant∈R^d。"
    )
    add_formula_block(
        doc,
        "θ_l* = argmin_{θ_l}  L_l(θ_l; D_calib)",
        "θ_l 为第 l 层 rounding 参数；D_calib 为校准集；L_l 为第 l 层损失函数（由 ALS/LALW/LOQ 规则确定）。",
    )

    add_heading(doc, "2.2 阶段 I 基线：全网络 MSE", level=2)
    add_formula_block(
        doc,
        "L_l^MSE = (1/d) Σ_{i=1}^{d} (h_{l,i}^fp − h_{l,i}^quant)²",
        "d 为 hidden 维度；h_{l,i}^fp、h_{l,i}^quant 分别为浮点/量化 block 输出的第 i 维；"
        "对所有 l=0,…,L−1 均使用 MSE，不在末层 norm→lm_head 接口施加分布损失。",
    )

    add_heading(doc, "2.3 阶段 II：LOQ——中间 Huber + 末层 Band-RKL（保护点 A）", level=2)
    add_heading(doc, "2.3.1 接口分层原则", level=2)
    add_para(
        doc,
        "第 0 至 L−2 层输出被下一 block 作为 hidden 读取，量化目标限定在 R^d 上的 hidden 对齐；"
        "仅第 L−1 层输出经 norm 与 lm_head 映射为 next-token 概率，量化目标限定在词表分布对齐。"
        "中间层禁止任何经 lm_head 的 KL/RKL——这是与全网络 Band-RKL 的本质区别。"
    )

    add_heading(doc, "2.3.2 中间层 Huber 损失", level=2)
    add_formula_block(
        doc,
        "ℓ_δ(r) = ½r²  (|r|≤δ);   ℓ_δ(r) = δ(|r|−½δ)  (|r|>δ);   L_Huber = (1/d) Σ_i ℓ_δ(h_{l,i}^fp − h_{l,i}^quant)",
        "r 为残差；δ 为 Huber 阈值（推荐 δ=1.0，与 hidden 数值尺度同量级）；"
        "小残差区保持 MSE 精细对齐，大残差区梯度饱和为 ±δ，抑制 outlier 主导。",
    )

    add_heading(doc, "2.3.3 末层 Band-RKL 损失", level=2)
    add_para(
        doc,
        "末层 block 输出 h_{L−1} 经 norm 与 lm_head 得词表概率 p（浮点）、q（量化）。"
        "按 p 降序取 top-K token（K=64），其余 token 概率聚合为 tail 桶，"
        "得到 (K+1) 维 band 分布 p̃、q̃ 并重归一化。"
    )
    add_formula_block(
        doc,
        "L_last = KL(q̃‖p̃)_band + λ · KL(p̃‖q̃)_band",
        "p̃、q̃ 为 (K+1) 维 band 概率（K 个 head token + 1 个 tail 桶）；"
        "KL(q̃‖p̃) 为 reverse KL，驱动 q̃ 覆盖 p̃ 高概率模式；"
        "λ 为 forward KL 权重（推荐 λ=0.1）；"
        "logits 施加温度 τ=0.65 后再 softmax。"
        "Band-RKL 仅在 l=L−1 触发，不在全词表或未归一化 top-K 上直接计算。",
    )
    add_formula_block(
        doc,
        "L_l^LOQ = { L_Huber(h_l^fp, h_l^quant; δ=1.0),  l=0,…,L−2;   L_last(Band-RKL),  l=L−1 }",
        "LOQ 即中间 Huber 与末层 Band-RKL 的分层组合；"
        "实验上 L35 overlap 由 MSE 的 0.881 提至 LOQ 的 0.902。",
    )

    add_figure(
        doc,
        FIG_0609 / "report_l35_output_curves.png",
        "图4  末层 L35 输出分布曲线：LOQ 最接近浮点参考",
        "横轴为按浮点概率降序排列的 token 索引，纵轴为概率质量。"
        "W4-MSE（蓝）在 head rank 区域整体低于浮点（黑虚线），"
        "LOQ（Huber+Band-RKL，绿）曲线与浮点最为贴合。"
        "说明保护点 A 中末层 Band-RKL 有效恢复 next-token 分布接口，"
        "弥补 W4-MSE 仅做 hidden MSE 的不足。",
        width_cm=15.0,
    )

    add_figure(
        doc,
        FIG_0609 / "report_mid_huber_l35_zoom.png",
        "图5  中间层 Huber 对末层 head rank 分布的间接提升",
        "仅将中间层换为 Huber（末层仍为 MSE）时，L35 overlap 由 0.881 提至 0.896。"
        "说明 cascade 中 hidden 鲁棒对齐是末层分布恢复的必要前序条件；"
        "但仅靠 Huber 不足以完全恢复末层接口，仍需 Band-RKL（见表1、图4）。",
    )

    add_heading(doc, "2.4 阶段 III：权重分布异质性分析（保护点 B 的数据基础）", level=2)
    add_para(
        doc,
        "本发明对 FP 模型各 block 权重做分布统计，作为 ALS/LALW 的先验输入。"
        "对第 l 层权重向量 w 计算："
    )
    add_formula_block(
        doc,
        "μ = (1/N)Σ w_i,   σ = sqrt((1/N)Σ(w_i−μ)²),   κ_l = (1/N)Σ(w_i−μ)⁴ / (σ⁴+ε)",
        "N 为第 l 层 weight 元素总数；μ、σ 为均值与标准差；"
        "κ_l 为 Pearson 峰度（非 excess kurtosis，正态分布 κ≈3）；"
        "κ_l≫3 表示 heavy tail，量化时 MSE 易被 outlier 主导。",
    )
    add_formula_block(
        doc,
        "r_l = (1/N) Σ_i  1[|w_i| > 3σ]",
        "r_l 为 outlier 比例，即绝对值超过 3 倍标准差的权重元素占比。",
    )
    add_para(
        doc,
        "Qwen3-8B 实测：κ_l 范围 29.03～34,771.66（跨 3 个数量级），"
        "高 kurtosis 层集中在 L0、L33–L35；r_l 范围 0.098%～1.58%。"
    )

    add_figure(
        doc,
        FIG_0612 / "layer_weight_stats.png",
        "图6  逐层权重分布统计：Kurtosis、LALW 权重 α_l 与 Outlier 比例",
        "三子图横轴均为 layer index（0–35）。"
        "（a）Kurtosis（对数刻度）：红色柱 κ_l>84.52（全网中位数，黑色虚线）→ ALS 选用 Huber；"
        "蓝色柱 κ_l≤84.52 → ALS 选用 MSE。"
        "（b）LALW 权重 α_l：虚线 α=1 为均匀加权；L0、L33–L35 的 α 显著高于 1。"
        "（c）Outlier ratio：L1–L3 占比最高，与 kurtosis 高峰层位不同——"
        "kurtosis 反映 outlier 极端幅度，r_l 反映 outlier 数量占比；"
        "LALW 以 kurtosis 为主、r_l 为辅。",
        width_cm=15.0,
    )

    add_heading(doc, "2.5 策略 A：LALW 自适应损失加权（保护点 B-1）", level=2)
    add_formula_block(
        doc,
        "d_l = (κ_l / κ̄) · (1 + β · r_l / r̄)",
        "d_l 为第 l 层量化难度得分；κ̄=(1/L)Σκ_j、r̄=(1/L)Σr_j 为全网均值；"
        "β 为 outlier 敏感度（默认 β=0.5）。",
    )
    add_formula_block(
        doc,
        "α_l = d_l / ((1/L) Σ_j d_j),   L_l^LALW = α_l · L_l^LOQ",
        "α_l 为自适应损失权重，满足 (1/L)Σα_l=1（平均权重为 1，不改变总梯度量级）；"
        "κ_l>κ̄ 的层 α_l>1，梯度被放大，优先优化 cascade 瓶颈层；"
        "Qwen3-8B 中 L0 的 α≈7.2，L33 的 α≈11.8。",
    )
    add_para(
        doc,
        "LALW 与 Huber 正交互补：Huber 解决层内 outlier 维度主导，"
        "LALW 解决层间优化预算分配不均。"
        "Arabic 校准下 agieval gap 由 W4-MSE 的 2.43% 降至 LALW 的 1.29%。"
    )

    add_heading(doc, "2.6 策略 B：ALS 自适应损失选择（保护点 B-2）", level=2)
    add_formula_block(
        doc,
        "L_l^ALS = { Huber(h_l^fp, h_l^quant; δ=1.0),  κ_l > κ_thresh;   MSE(h_l^fp, h_l^quant),  κ_l ≤ κ_thresh }",
        "κ_thresh 为 ALS 阈值，取全网中间层 kurtosis 中位数：κ_thresh = median({κ_l}_{l=0}^{L−2})。"
        "Qwen3-8B 实测 κ_thresh=84.52，划分 18 层 Huber + 18 层 MSE。"
        "低 kurtosis 层残差近似高斯→MSE 为 MLE 最优；"
        "高 kurtosis 层 heavy tail→Huber 为 robust 估计。",
    )
    add_para(
        doc,
        "阈值由 FP 权重分布自动确定，无需人工标注，可迁移至其他 LLM。"
        "Arabic 校准下 ALS 七任务均值 gap +1.16%，arc_challenge gap 仅 0.34%（几乎无损）。"
    )

    add_heading(doc, "2.7 策略 C：LALW+ALS 组合", level=2)
    add_formula_block(
        doc,
        "L_l^LALW+ALS = α_l · L_l^ALS,   l=0,…,L−2;   L_{L−1} = L_last(Band-RKL)",
        "先由 ALS 按 κ_l 选择 MSE/Huber（因材施教），"
        "再由 LALW 按 d_l 分配损失权重（分配优化预算）；"
        "末层仍用 Band-RKL，中间层禁止 logits KL/RKL。",
    )

    add_figure(
        doc,
        FIG_0612 / "adaptive_methods_overview.png",
        "图7  自适应方法原理示意：LALW 权重分配与 ALS 阈值选择",
        "（a）逐层 kurtosis 分布；（b）LALW 自适应权重 α_l；"
        "（c）MSE 与 Huber 损失曲线对比；（d）ALS 以 kurtosis 中位数为阈值划分 Huber/MSE 层。"
        "四子图共同说明保护点 B 的完整逻辑链："
        "观察 FP 权重分布 → 计算 κ_l、r_l → 确定 κ_thresh 与 α_l → 逐层配置量化损失。",
        width_cm=15.0,
    )

    add_heading(doc, "2.8 算法步骤", level=2)
    add_para(doc, "步骤 S0：对 FP 模型逐 block 计算 κ_l、r_l、d_l、α_l 及 κ_thresh，缓存供量化使用。")
    add_para(doc, "步骤 S1：从 D_calib 采样校准序列，缓存各 block 浮点 hidden h_l^fp。")
    add_para(doc, "步骤 S2：l=0，开启 enable_quanted_input；lm_head 与最终 norm 保持浮点。")
    add_para(doc, "步骤 S3：l≠L−1 时，L_mid=α_l·L_l^ALS（MSE 或 Huber）；禁止 lm_head KL。")
    add_para(doc, "步骤 S4：l=L−1 时，按 §2.3.3 构造 band 分布并计算 L_last。")
    add_para(doc, "步骤 S5：Adam 优化 rounding 参数 iters=200 次，cosine 学习率；l←l+1 直至 L。")
    add_para(doc, "步骤 S6：导出 W4A16 模型部署。")

    add_heading(doc, "2.9 实验佐证", level=2)
    add_para(
        doc,
        "实验模型：Qwen3-8B，W4A16，group=128，iters=200。"
        "分别在 pile-10k（域内）、Arabic（跨语言偏移）、GSM8K（跨域偏移）三种校准语料上训练量化模型，"
        "并在统一的八项下游任务上评测：agieval、mmlu、gsm8k、bbh、truthfulqa_mc2、"
        "arc_challenge、mathqa 及 humaneval_plus（pass@1）。"
        "对比对象为浮点基线（FP）、行业基线 W4-MSE 与本发明 LALW+ALS。"
        "表中数值为各任务 primary score，八任务均值为八项得分算术平均。"
    )

    calib_tables = [
        ("pile-10k", "pile", "表1"),
        ("Arabic", "arabic", "表2"),
        ("GSM8K", "gsm8k", "表3"),
    ]
    for calib_name, calib_key, table_label in calib_tables:
        mse_scores = load_w4_mse_scores(calib_key)
        lalw_scores = load_lalw_als_scores(calib_key)
        add_para(doc, f"{table_label}  {calib_name} 校准下的八任务评测结果")
        add_table(
            doc,
            ["测试任务", "FP", "W4-MSE", "LALW+ALS"],
            build_eval_table_rows(fp, mse_scores, lalw_scores),
        )

    add_heading(doc, "3、本发明技术方案带来的有益效果", level=2)
    add_para(doc, f"（1）接口分层（保护点 A）：LOQ 使 L35 overlap 由 {L35['mse']:.3f} 提至 {L35['loq']:.3f}，避免全网络 RKL 的 cascade 污染。")
    add_para(doc, "（2）层间自适应（保护点 B）：LALW 分配优化预算，ALS 自动选择 MSE/Huber，阈值与权重均由 FP 权重统计确定。")
    add_para(
        doc,
        "（3）数据偏移鲁棒：表1–表3 显示，在 pile-10k、Arabic、GSM8K 三种校准下，"
        "LALW+ALS 的八任务均值均不低于 W4-MSE；"
        "尤其在 Arabic 校准下，LALW+ALS 八任务均值为 0.6421，高于 W4-MSE 的 0.6249。"
    )
    add_para(doc, "（4）工程可集成：仅改 PTQ 校准目标，W4A16 推理不变；与 AutoRound per-block 框架兼容。")

    add_heading(doc, "四、本发明的技术关键点和欲保护点是什么")
    add_para(doc, "按重要程度排序：")
    add_para(
        doc,
        "【保护点 A-1】块级联 PTQ 中的接口分层目标函数配置："
        "中间 block（l=0,…,L−2）的量化损失限定为 hidden 空间 Huber 对齐损失；"
        "末层 block（l=L−1）的量化损失限定为经 norm 与 lm_head 映射后的 Band-RKL 分布对齐损失；"
        "分布对齐损失不在中间 block 上计算。Huber 阈值 δ 使大残差区梯度饱和。"
    )
    add_para(
        doc,
        "【保护点 A-2】末层 Band-RKL 构造：按浮点概率降序取 top-K token 并聚合 tail 为第 (K+1) 维，"
        "重归一化得 band 分布 p̃、q̃，计算 KL(q̃‖p̃)_band + λ·KL(p̃‖q̃)_band；"
        "区别于全词表 RKL 与未归一化 naive top-K RKL；仅在最后一个 Transformer block 触发。"
    )
    add_para(
        doc,
        "【保护点 B-1】基于 FP 权重 kurtosis 中位数的 ALS 方法："
        "计算各层 κ_l，以 median({κ_l}) 为阈值 κ_thresh；"
        "κ_l>κ_thresh 时中间层用 Huber，κ_l≤κ_thresh 时用 MSE。"
    )
    add_para(
        doc,
        "【保护点 B-2】基于 FP 权重分布统计的 LALW 方法："
        "计算 κ_l、r_l 及难度得分 d_l=(κ_l/κ̄)·(1+β·r_l/r̄)，"
        "自适应权重 α_l=d_l/均值(d)，对第 l 层 hidden 对齐损失乘以 α_l。"
    )
    add_para(
        doc,
        "【保护点 B-3】LALW+ALS 组合：L_l=α_l·L_l^ALS（中间层），末层 Band-RKL；"
        "κ_thresh 与 α_l 均由 FP 权重统计自动确定，无需人工标注。"
    )
    add_para(doc, "【保护点 C】计算机设备/存储介质，执行上述步骤组合，提升校准域偏移下的下游任务精度。")

    add_heading(doc, "五、是否还有别的替代方案同样能完成发明目的")
    add_para(doc, "（1）β、δ、λ、τ、K、κ_thresh 分位数选取可在预设范围内调节；基础损失可为 Smooth L1 等。")
    add_para(doc, "（2）EFW（Error-Feedback Weighting）等后验加权策略可与 LALW 组合。")
    add_para(doc, "（3）可扩展至多模态 LLM 语言主干等存在 cascade + 末层离散决策接口的网络。")

    add_heading(doc, "六、其他有助于理解本申请提案的技术资料")
    add_para(doc, "（1）《AutoRound: Learning to Round for Post-Training Quantization》")
    add_para(doc, "（2）《GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers》")

    doc.save(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
