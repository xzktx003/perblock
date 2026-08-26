#!/usr/bin/env python3
"""Generate the 2026-08-13 patent technical disclosure and editable source.

The generator deliberately separates measured repository evidence from proposed
embodiments.  It reuses the reference disclosure's section order, but the
technical content is specific to PerBlock quantization.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
STAMP = "20260813-003008"
TITLE = "一种基于双视图校准探针和跨块误差债务闭环的大语言模型量化方法、装置及存储介质"
DOCX = OUT_DIR / f"双视图校准探针与跨块误差债务闭环_专利技术交底书_{STAMP}.docx"
MD = OUT_DIR / f"双视图校准探针与跨块误差债务闭环_专利技术交底书_{STAMP}.md"
FIG_DIR = OUT_DIR / f"figures_{STAMP}"


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "figure.dpi": 160,
    })


def draw_box(ax, x, y, w, h, text, fc="#E8F1FB", ec="#255A8B", fs=8.1):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2, label=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.25, color="#435466"))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label, ha="center", fontsize=7.5)


def make_figures() -> list[Path]:
    configure_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    # Fig. 1: overall pipeline.
    p = FIG_DIR / "fig1_pipeline.png"
    fig, ax = plt.subplots(figsize=(11.2, 4.0)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    boxes = [
        (0.2, 2.8, 2.0, 1.1, "FP model +\nquantization config"),
        (2.6, 2.8, 2.0, 1.1, "Paired dual-view\ncalibration probes"),
        (5.0, 2.8, 2.0, 1.1, "Blockwise candidate\nquantization"),
        (7.4, 2.8, 2.0, 1.1, "Interface projection +\ndebt measurement"),
        (9.8, 2.8, 2.0, 1.1, "Accept / rollback /\nre-quantize"),
    ]
    for b in boxes: draw_box(ax, *b)
    for a,b in zip(boxes, boxes[1:]): arrow(ax, a[0]+a[2], a[1]+a[3]/2, b[0], b[1]+b[3]/2)
    draw_box(ax, 5.0, 0.6, 2.0, 1.0, "Debt controller\n(step / iterations / trust region)", "#FFF1D5", "#AD6A00")
    arrow(ax, 8.4, 2.8, 6.7, 1.6, "feedback")
    draw_box(ax, 9.8, 0.6, 2.0, 1.0, "Export low-bit model\n+ audit ledger", "#E6F4EA", "#2D7D46")
    arrow(ax, 10.8, 2.8, 10.8, 1.6)
    ax.set_title("Fig. 1  Closed-loop blockwise quantization", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Fig. 2: dual-view probe.
    p = FIG_DIR / "fig2_dual_view_probe.png"
    fig, ax = plt.subplots(figsize=(10.5, 4.3)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.5); ax.axis("off")
    draw_box(ax, .4, 2.2, 2.0, 1.2, "Semantic seed x")
    draw_box(ax, 3.2, 3.6, 2.5, 1.0, "Reference view x_ref\n(general / source domain)")
    draw_box(ax, 3.2, 1.0, 2.5, 1.0, "Shift view x_shift\n(language / task perturbation)", "#FCE8E6", "#A33A2B")
    draw_box(ax, 6.5, 3.6, 2.0, 1.0, "FP interface\ndistribution p_ref")
    draw_box(ax, 6.5, 1.0, 2.0, 1.0, "FP interface\ndistribution p_shift")
    draw_box(ax, 9.1, 2.2, 1.5, 1.2, "Paired probe\nrecord")
    arrow(ax,2.4,2.8,3.2,4.1); arrow(ax,2.4,2.8,3.2,1.5)
    arrow(ax,5.7,4.1,6.5,4.1); arrow(ax,5.7,1.5,6.5,1.5)
    arrow(ax,8.5,4.1,9.1,3.2); arrow(ax,8.5,1.5,9.1,2.4)
    ax.set_title("Fig. 2  Paired dual-view calibration probe", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Fig. 3: legal band distribution.
    p = FIG_DIR / "fig3_band_distribution.png"
    fig, ax = plt.subplots(figsize=(10.6, 4.0)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.8); ax.axis("off")
    draw_box(ax, .3, 1.8, 2.2, 1.1, "Full vocabulary\nprobability p, q")
    draw_box(ax, 3.1, 1.8, 2.2, 1.1, "FP-ranked Top-K\ntoken indices")
    draw_box(ax, 5.9, 1.8, 2.2, 1.1, "Aggregate remaining\nmass into tail bucket")
    draw_box(ax, 8.7, 1.8, 2.0, 1.1, "Normalized (K+1)-D\nband distribution", "#E6F4EA", "#2D7D46")
    arrow(ax,2.5,2.35,3.1,2.35); arrow(ax,5.3,2.35,5.9,2.35); arrow(ax,8.1,2.35,8.7,2.35)
    ax.text(5.5, .75, "D_band = KL(q_tilde || p_tilde) + lambda * KL(p_tilde || q_tilde)", ha="center", fontsize=10)
    ax.set_title("Fig. 3  Probability-simplex-preserving band construction", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Fig. 4: debt accumulation and rollback.
    p = FIG_DIR / "fig4_debt_ledger.png"
    fig, ax = plt.subplots(figsize=(10.6, 4.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.axis("off")
    x = [0.4, 2.5, 4.6, 6.7, 8.8]
    labels = ["Block l-1\naccepted", "Quantize block l", "Measure local\ninterface increment", "Update cumulative\ndebt B_l", "Gate decision"]
    for i,(xx,lab) in enumerate(zip(x,labels)):
        fc,ec = ("#FFF1D5","#AD6A00") if i in (2,3) else ("#E8F1FB","#255A8B")
        draw_box(ax,xx,2.7,1.7,1.0,lab,fc,ec)
        if i: arrow(ax,x[i-1]+1.7,3.2,xx,3.2)
    draw_box(ax,6.7,.7,1.7,1.0,"B_l <= tau_l\naccept")
    draw_box(ax,8.8,.7,1.7,1.0,"B_l > tau_l\nrollback + tighten", "#FCE8E6", "#A33A2B")
    arrow(ax,9.65,2.7,7.55,1.7); arrow(ax,9.65,2.7,9.65,1.7)
    ax.set_title("Fig. 4  Cross-block interface-error debt ledger", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Fig. 5: optimizer-effective controller.
    p = FIG_DIR / "fig5_controller.png"
    fig, ax = plt.subplots(figsize=(10.6, 4.3)); ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.axis("off")
    draw_box(ax,.4,2.6,2.0,1.1,"Layer difficulty\nkurtosis / outliers")
    draw_box(ax,3.1,2.6,2.0,1.1,"Debt margin\ntau_l - B_l")
    draw_box(ax,5.8,2.6,2.0,1.1,"Optimizer-effective\ncontrol law", "#FFF1D5", "#AD6A00")
    draw_box(ax,8.5,3.5,2.0,1.0,"Learning-rate\nmultiplier eta_l")
    draw_box(ax,8.5,2.0,2.0,1.0,"Iteration count /\nearly stopping")
    draw_box(ax,8.5,.5,2.0,1.0,"Rounding trust region /\nbitwidth fallback")
    arrow(ax,2.4,3.15,5.8,3.15); arrow(ax,5.1,3.15,5.8,3.15)
    arrow(ax,7.8,3.15,8.5,4.0); arrow(ax,7.8,3.15,8.5,2.5); arrow(ax,7.8,3.15,8.5,1.0)
    ax.set_title("Fig. 5  Optimizer-effective adaptive control", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Fig. 6: device modules.
    p = FIG_DIR / "fig6_device.png"
    fig, ax = plt.subplots(figsize=(10.6, 4.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.axis("off")
    modules = [(0.3,3.1,"Probe builder"),(2.5,3.1,"Statistic analyzer"),(4.7,3.1,"Block quantizer"),(6.9,3.1,"Debt evaluator"),(9.1,3.1,"Gate / rollback")]
    for xx,yy,lab in modules: draw_box(ax,xx,yy,1.6,.9,lab)
    for a,b in zip(modules,modules[1:]): arrow(ax,a[0]+1.6,a[1]+.45,b[0],b[1]+.45)
    draw_box(ax,2.5,1.0,1.6,.9,"FP model cache")
    draw_box(ax,4.7,1.0,1.6,.9,"Quantized state")
    draw_box(ax,6.9,1.0,1.6,.9,"Audit ledger")
    arrow(ax,3.3,1.9,3.3,3.1); arrow(ax,5.5,1.9,5.5,3.1); arrow(ax,7.7,3.1,7.7,1.9)
    ax.set_title("Fig. 6  Quantization device modules and stored states", fontsize=12, weight="bold")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill); tc_pr.append(shd)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr(); el = OxmlElement("w:tblHeader"); el.set(qn("w:val"), "true"); tr_pr.append(el)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, sep, end]); paragraph.add_run(" 页")


class Writer:
    def __init__(self, doc: Document):
        self.doc = doc
        self.md: list[str] = []

    def title(self, text: str):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.bold = True; r.font.size = Pt(18); r.font.name = "黑体"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        p.paragraph_format.space_after = Pt(18); self.md += [f"# {text}", ""]

    def h(self, text: str, level: int = 1):
        p = self.doc.add_paragraph(); r = p.add_run(text); r.bold = True
        r.font.name = "黑体"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体"); r.font.size = Pt(14 if level == 1 else 12)
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(10 if level == 1 else 6); p.paragraph_format.space_after = Pt(4)
        self.md += [f"{'#'*(level+1)} {text}", ""]

    def p(self, text: str, *, indent=True, bold=False):
        p = self.doc.add_paragraph(); r = p.add_run(text); r.bold = bold
        r.font.name = "宋体"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体"); r.font.size = Pt(11.5)
        p.paragraph_format.line_spacing = 1.45; p.paragraph_format.space_after = Pt(3)
        if indent: p.paragraph_format.first_line_indent = Cm(.74)
        self.md += [text, ""]

    def formula(self, expression: str, symbols: str):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(expression); r.font.name = "Cambria Math"; r.font.size = Pt(10.5); r.italic = True
        self.p(f"式中：{symbols}", indent=False); self.md += [f"`{expression}`", ""]

    def figure(self, path: Path, caption: str, note: str):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(path), width=Cm(14.5))
        cap = self.doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption); r.font.name = "宋体"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体"); r.font.size = Pt(10); r.bold = True
        self.p(note); self.md += [f"![{caption}]({path.relative_to(OUT_DIR).as_posix()})", "", note, ""]

    def table(self, headers: list[str], rows: list[list[str]]):
        table = self.doc.add_table(rows=1, cols=len(headers)); table.style = "Table Grid"; set_repeat_table_header(table.rows[0])
        for i,h in enumerate(headers):
            table.rows[0].cells[i].text = h; set_cell_shading(table.rows[0].cells[i], "D9EAF7")
        for row in rows:
            cells = table.add_row().cells
            for i,v in enumerate(row): cells[i].text = v
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(9.5); r.font.name = "宋体"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        self.doc.add_paragraph()
        self.md += ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"]
        self.md += ["| " + " | ".join(row) + " |" for row in rows]; self.md.append("")


def build() -> tuple[Path, Path, list[Path]]:
    figures = make_figures()
    doc = Document()
    sec = doc.sections[0]; sec.page_width = Cm(21); sec.page_height = Cm(29.7); sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0); sec.left_margin = Cm(2.6); sec.right_margin = Cm(2.2)
    normal = doc.styles["Normal"]; normal.font.name = "宋体"; normal.font.size = Pt(11.5); normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    sec.header.paragraphs[0].text = "发明专利申请技术交底书（内部评审稿）"
    for r in sec.header.paragraphs[0].runs: r.font.size=Pt(9); r.font.color.rgb=RGBColor(100,100,100)
    add_page_number(sec.footer.paragraphs[0])
    w = Writer(doc)

    w.title("发明专利申请技术交底书")
    w.h("一、发明名称"); w.p(TITLE, indent=False, bold=True)
    w.h("二、发明人及联系方式")
    for line in ["发明人：待补充", "技术交底书撰写人：待补充", "联系人电话：待填写", "电子邮箱：待填写", f"文档版本：{STAMP}"]:
        w.p(line, indent=False)

    w.h("三、技术领域")
    w.p("本发明涉及人工智能、神经网络模型压缩和大语言模型部署技术领域，尤其涉及一种在无须重新训练完整模型的条件下，利用成对双视图校准探针测量量化误差的域偏移敏感性，在逐块量化过程中维护真实输出接口的跨块误差债务，并据此动态调节量化优化步长、迭代次数、取整信赖域或量化精度的后训练量化方法。本发明可应用于自回归语言模型、视觉语言模型、多模态模型及其他具有级联计算块和离散输出接口的神经网络模型。")

    w.h("四、背景技术")
    for t in [
        "后训练低比特量化可将大语言模型的浮点权重映射为二至八比特的离散表示，降低模型存储、显存带宽和推理成本。AutoRound、GPTQ、AWQ、OmniQuant 等方法通常只需要少量无标签校准样本，因而适合部署前压缩。",
        "现有逐块重建方法一般依次优化 Transformer block，并以当前块的浮点隐藏状态和量化隐藏状态之间的均方误差作为目标。该局部目标计算高效，但真实生成质量由最终归一化层、语言模型头和词表概率分布共同决定；局部隐藏误差较小，不必然意味着最终 next-token 分布稳定。",
        "当校准数据与部署输入在语言、任务形式、推理长度或语体上发生偏移时，单一校准视图可能诱导量化参数过拟合该视图。逐块级联还会使前序量化误差改变后续块输入；若每一块均独立接受局部最优解，跨块累积误差可能在末端输出接口被放大。",
        "此外，不同 block 的权重重尾程度、异常值比例和误差放大能力存在明显差异。若仅把正标量乘到单块损失上，而优化器采用无动量 SignSGD，则该标量不改变梯度符号和更新轨迹，表面上的层级加权可能实际不生效。因此需要一种可观测、可回滚且对所用优化器真实有效的闭环量化机制。",
    ]: w.p(t)

    w.h("五、最接近的现有技术及其不足")
    w.h("5.1 最接近的现有技术", 2)
    w.table(["现有技术类别", "主要做法", "与本发明的边界"], [
        ["逐层/逐块重建量化", "用局部隐藏状态 MSE、Gram/Hessian 或取整优化逐层量化", "通常没有成对域偏移探针，也不维护接受门控所需的跨块接口债务"],
        ["输出感知量化", "利用输出交叉熵、端到端 KL 或其 Hessian 近似指导量化", "通常把输出损失用作一次性目标/重要性度量，不形成逐块接受—回滚闭环"],
        ["混合精度与层敏感度分配", "根据层重要性分配 bit 数、裁剪率或优化资源", "通常不利用成对校准视图的差分漂移，也不以累计接口债务决定回滚"],
        ["重尾/异常值感知量化", "保护显著权重、裁剪异常值或选择鲁棒损失", "处理局部权重分布，但没有把该统计与接口债务共同映射到有效控制量"],
    ])
    w.h("5.2 现有技术不足", 2)
    for t in [
        "第一，单视图校准难以区分对所有输入共同存在的量化误差与仅在域偏移下急剧放大的误差，因而缺少域偏移风险的直接观测量。",
        "第二，局部块损失没有对跨块级联误差进行记账；前序块引入的误差可能被后续局部重建暂时掩盖，却在最终词表接口累积。",
        "第三，传统量化流程在一个块优化结束后通常直接提交其量化状态，缺少基于全局接口预算的接受、回滚和重算机制。",
        "第四，层自适应参数经常停留在 loss scalar；对 SignSGD 等只使用梯度符号的优化器，该做法可能为无效控制。",
        "第五，未归一化的 Top-K 概率截断不位于合法概率单纯形，直接计算 KL 可能出现负损失或失去散度语义。",
    ]: w.p(t)

    w.h("六、发明目的")
    w.p("本发明旨在提供一种基于双视图校准探针和跨块误差债务闭环的神经网络量化方法，在限定压缩规格和校准成本的前提下，显式观测量化误差对域偏移的敏感性，阻止不可恢复的接口漂移继续向后级联，并保证层级自适应控制对实际优化器生效。")
    for i,t in enumerate([
        "构造语义关联但分布不同的成对校准视图，使每个块同时接受基准视图和偏移视图的量化探测；",
        "将当前部分量化模型投影到真实输出接口，在合法 K+1 维 band 概率分布上测量两视图漂移；",
        "把每个候选块造成的增量漂移写入跨块误差债务账本，并在块级和全局阈值下执行接受或回滚；",
        "将权重重尾统计和债务余量映射为学习率、迭代次数、取整信赖域或 bit 宽等优化器有效参数；",
        "输出包含块状态、债务值、回滚原因和最终量化配置的可审计记录。",
    ],1): w.p(f"{i}. {t}", indent=False)

    w.h("七、技术方案")
    w.h("7.1 总体方案", 2)
    w.p("本发明将量化过程组织为‘探针构造—候选量化—接口测量—债务更新—接受/回滚—导出审计’闭环。对第 l 个计算块，先在当前已接受的部分量化前缀状态下生成候选量化参数；再分别输入成对双视图探针，取得浮点参考模型和候选量化模型在真实输出接口处的概率分布；计算该块引起的基准漂移、偏移漂移及二者差分，将其合成为增量债务。仅当块级增量和累计债务均满足预算时提交候选状态，否则回滚并采用更保守配置重新量化。")
    w.figure(figures[0], "图1  本发明闭环逐块量化总体流程图", "该流程的关键不是在损失中增加一个固定项，而是将真实输出接口测量结果变成块状态是否提交的控制信号。")

    w.h("7.2 成对双视图校准探针", 2)
    w.p("从无标签校准样本或合成语义种子 x 构造参考视图 x_ref 与偏移视图 x_shift。两者优选保持目标语义、答案约束或关键实体一致，同时在语言、任务模板、语体、上下文长度、噪声或推理表达上至少一项不同。参考视图可取通用英文文本，偏移视图可取其阿拉伯语转换、数学推理模板化版本、代码化表达或长上下文扰动版本。也可从两个实际业务域中按语义嵌入、标签或教师输出进行配对。")
    w.formula("P = {(x_ref^i, x_shift^i)}_(i=1..N)", "P 为探针对集合；两视图共享语义约束但具有预设分布偏移。")
    w.p("为抑制视图本身难度差异，可在浮点模型上筛除输出语义不一致或 KL 超过上限的配对，并为保留探针存储浮点 top-K 索引、尾部概率质量及可选隐藏状态摘要。")
    w.figure(figures[1], "图2  成对双视图校准探针结构示意图", "双视图差分使控制器能够识别‘两域共同误差’和‘偏移域额外放大误差’，后者是单视图校准无法直接提供的。")

    w.h("7.3 层级难度统计与初始控制量", 2)
    w.p("对第 l 个块内的浮点权重集合计算 Pearson 峰度 κ_l、异常值比例 r_l、量化前后局部重建残差 e_l 和可选的接口敏感度 s_l。以全模型中位数或稳健分位数归一化，得到难度 d_l。")
    w.formula("d_l = clip[(kappa_l / median(kappa))^a * (1 + beta*r_l/median(r)) * (1 + gamma*s_l), d_min, d_max]", "a、beta、gamma 为非负系数；clip 防止极端层获得失控参数。")
    w.p("峰度高于阈值的块可采用 Huber/Smooth-L1 隐藏对齐，峰度不高的块采用 MSE。该选择改变梯度响应曲线，区别于只乘正标量。末端输出块或触发复核的块使用真实接口分布对齐。")

    w.h("7.4 合法 band 概率接口", 2)
    w.p("令浮点模型在探针上的词表概率为 p，候选量化模型为 q。按 p 选择 top-K token 索引集合 K，并把其余 token 的概率质量聚合为 tail bucket，从而分别形成 K+1 维向量 p_tilde 和 q_tilde；随后进行数值下限裁剪和归一化。")
    w.formula("p_tilde=[p_k1,...,p_kK,1-sum(p_ki)]; q_tilde=[q_k1,...,q_kK,1-sum(q_ki)]", "最后一维为尾部概率质量；两向量归一化后位于同一概率单纯形。")
    w.formula("D_band(p,q)=KL(q_tilde||p_tilde)+lambda_f*KL(p_tilde||q_tilde)", "反向项约束量化模型的过度集中，前向项约束参考模式覆盖；lambda_f 可为零至一。")
    w.figure(figures[2], "图3  保持概率单纯形的 band 分布构造示意图", "该构造保留高概率 token 的细粒度差异，同时以单个尾桶表达长尾总质量，避免未归一化 Top-K KL 的非法散度。")

    w.h("7.5 跨块接口误差债务", 2)
    w.p("在量化第 l 块前保存当前已接受模型状态 Q_(l-1)。候选状态 Q_l^cand 只改变当前块。分别在参考视图和偏移视图上测量候选状态相对 Q_(l-1) 或相对浮点模型的接口漂移，并计算域偏移放大量。")
    w.formula("Delta_ref,l = max(0, D_ref(Q_l^cand)-D_ref(Q_(l-1)))", "D_ref 为参考视图平均 band 散度。")
    w.formula("Delta_shift,l = max(0, D_shift(Q_l^cand)-D_shift(Q_(l-1)))", "D_shift 为偏移视图平均 band 散度。")
    w.formula("A_l = max(0, Delta_shift,l - rho*Delta_ref,l)", "A_l 为域偏移额外放大量；rho 用于补偿两视图固有难度差异。")
    w.formula("b_l = w_r*Delta_ref,l + w_s*Delta_shift,l + w_a*A_l + w_h*e_l", "b_l 为当前块增量债务；e_l 为局部隐藏重建项。")
    w.formula("B_l = mu*B_(l-1) + b_l", "B_l 为累计债务；mu 可取 0 至 1，或按剩余深度设定。")
    w.p("阈值 τ_l 可按全局接口预算 T、剩余块数和块敏感度分配。若 b_l≤τ_inc,l 且 B_l≤τ_cum,l，则提交候选量化状态；否则恢复 Q_(l-1)，收紧取整信赖域、提高 bit 数、减小学习率或增加迭代次数后重算。达到最大重试次数仍不满足时，可保留该块为更高精度或浮点。")
    w.figure(figures[3], "图4  跨块接口误差债务账本与回滚示意图", "每个块的提交均受接口预算门控，因此前序块的损伤不会在无人记账的情况下继续级联。")

    w.h("7.6 对优化器有效的自适应控制", 2)
    w.p("控制器至少改变一种会实际改变候选状态的参数，而不是仅把正数乘到 SignSGD 的损失上。优选根据难度 d_l 和债务余量 m_l=τ_cum,l−B_(l-1)确定学习率倍率、迭代次数和取整信赖域。")
    w.formula("eta_l = eta_0 * clip[(1+c_d*(d_l-1))*(1-c_b*B_(l-1)/tau_cum,l), eta_min, eta_max]", "eta_l 直接改变 SignSGD 步长；c_d、c_b 为控制系数。")
    w.formula("I_l = clip[ceil(I_0*(1+u_d*d_l+u_b*b_l/tau_inc,l)), I_min, I_max]", "I_l 为当前块迭代次数或最大函数评估次数。")
    w.p("当债务逼近阈值时，控制器还可缩小 rounding offset、scale 或 clipping 参数相对初值的允许变化范围；当某块多次失败时提高该块 bit 数或缩小 group size。对于 Adam 等幅值敏感优化器，也可叠加 loss weighting，但不得把该 weighting 作为唯一控制手段。")
    w.figure(figures[4], "图5  优化器有效的层级自适应控制示意图", "难度统计决定初始资源，接口债务决定反馈修正；二者共同作用于真实改变取整轨迹或量化配置的参数。")

    w.h("7.7 块级接受、回滚与终局复核", 2)
    w.p("每次接受前保存当前块的量化参数、优化器状态摘要和随机种子；拒绝时恢复该快照。所有块处理完毕后，在完整双视图探针和可选第三验证视图上执行终局复核。若全局接口债务超过预算，可按单位存储收益对应的债务贡献从高到低选择若干块重新量化，形成二次修复。")
    w.p("为降低计算开销，正常块可仅用探针子集进行快速门控；当块峰度、局部残差或快速债务超过预警阈值时，再启用全探针复核。浮点模型的接口概率、top-K 索引和部分中间状态可缓存，并以分片或 CPU offload 方式存储。")

    w.h("7.8 审计记录与模型导出", 2)
    w.p("系统为每个块记录：量化位宽、group size、loss 类型、学习率、迭代次数、局部残差、参考视图漂移、偏移视图漂移、放大量、增量债务、累计债务、接受/拒绝次数、回滚原因和最终配置。导出低比特模型时，将摘要写入配置文件或模型元数据，使量化过程可复现、可追责。")

    w.h("7.9 装置方案", 2)
    w.p("相应装置包括探针构造模块、统计分析模块、逐块量化模块、接口投影模块、债务评估模块、门控回滚模块、审计导出模块，以及存储浮点参考状态、候选量化状态和误差账本的存储器。上述模块可由一个或多个 CPU、GPU、NPU、加速卡或分布式计算节点实现。")
    w.figure(figures[5], "图6  量化装置模块及状态存储示意图", "接口投影与债务评估属于部署前量化阶段；导出的推理模型不必携带这些模块，因此不增加正常低比特推理开销。")

    w.h("7.10 算法伪代码", 2)
    pseudo = (
        "输入：浮点模型 F，成对探针 P，量化配置 C，全局债务预算 T\n"
        "Q ← F；B ← 0\n"
        "for l = 1 ... L:\n"
        "    计算块难度 d_l，选择 hidden loss 和初始有效控制参数\n"
        "    保存状态 snapshot(Q,l)\n"
        "    for retry = 0 ... R:\n"
        "        Q_cand ← QuantizeBlock(Q,l,C_l)\n"
        "        在 P 的两视图上计算 D_ref、D_shift、A_l、b_l 与 B_cand\n"
        "        if b_l ≤ tau_inc,l and B_cand ≤ tau_cum,l:\n"
        "            Q ← Q_cand；B ← B_cand；记录 ACCEPT；break\n"
        "        else:\n"
        "            Q ← restore(snapshot)；收紧 C_l；记录 ROLLBACK\n"
        "    若重试耗尽：提高位宽、减小 group size 或保留高精度\n"
        "终局双视图复核；必要时按债务贡献二次修复；导出 Q 和审计账本"
    )
    p = doc.add_paragraph(); r=p.add_run(pseudo); r.font.name="Consolas"; r.font.size=Pt(9); p.paragraph_format.left_indent=Cm(.6)
    w.md += ["```text", pseudo, "```", ""]

    w.h("八、有益效果")
    for t in [
        "第一，双视图探针直接提供域偏移放大量，不依赖下游标签即可发现只在偏移输入上恶化的候选量化块。",
        "第二，跨块债务把局部优化与最终 next-token 接口连接起来，并通过接受—回滚机制限制误差级联。",
        "第三，band 分布始终位于合法概率单纯形，保持 KL 非负和可解释的梯度语义。",
        "第四，自适应控制直接作用于学习率、迭代次数、信赖域或 bit 宽，对 SignSGD 等优化器真实生效。",
        "第五，块级回滚与高精度回退形成安全阀，不要求所有块在同一低比特配置下强制通过。",
        "第六，审计账本精确记录量化决策及原因，便于模型版本管理和质量追溯。",
        "第七，本方法只增加部署前校准开销；导出的低比特模型仍可使用既有整数/低比特推理内核。",
    ]: w.p(t)
    w.p("说明：上述效果中的‘合法 band 分布、重尾层鲁棒损失选择、层级学习率会改变 SignSGD 轨迹’已有本仓库代码或实验支持；‘双视图债务门控相对基线进一步提高跨域精度’属于本发明新增方案的预期效果，需通过后续对照实验验证，不在本交底书中虚构实验数值。", bold=True)

    w.h("九、附图说明")
    for i,t in enumerate([
        "本发明闭环逐块量化总体流程图。", "成对双视图校准探针结构示意图。", "保持概率单纯形的 band 分布构造示意图。", "跨块接口误差债务账本与回滚示意图。", "优化器有效的层级自适应控制示意图。", "量化装置模块及状态存储示意图。",
    ],1): w.p(f"图{i}：{t}", indent=False)

    w.h("十、具体实施方式")
    w.p("以下实施例用于说明本发明而非限制保护范围。参数可根据模型规模、压缩率、硬件和校准预算调整。")
    embodiments = [
        ("实施例1：Qwen 类模型的双视图 W4A16 逐块量化", [
            "选择包含 36 个 Transformer block 的自回归模型，目标配置为 W4A16、group size 128。准备 128 个语义种子，每个种子形成通用英文参考视图和跨语言或数学模板偏移视图，序列长度为 512；接口探针可截取末端 64 至 256 个有效 token。",
            "计算各块峰度与异常值比例，以峰度中位数划分 MSE/Huber；末端块和触发复核的块计算 K=64 的 band 分布，lambda_f=0.1。",
            "按块候选量化，令 w_r=0.4、w_s=0.4、w_a=0.2；累计债务阈值按剩余深度和块敏感度分配。若候选失败，依次采用：学习率减半、迭代数增加 50%、rounding offset 信赖域缩小、该块升至五比特。",
        ]),
        ("实施例2：基于稳健统计的自动阈值分配", [
            "先以快速 RTN 或少迭代候选测得所有块的 b_l 预估值。用中位数和中位绝对偏差构造初始阈值 τ_inc,l，并按敏感度对全局预算 T 做归一化分配，使所有 τ_cum,l 单调不减且最终值等于 T。",
            "早期块因其误差会进入更多后续块，可乘以较高的传播权重；末端若直接连接输出接口，则也提高其敏感度，形成数据驱动而非固定 U 形预算。",
        ]),
        ("实施例3：快速探针与完整探针两级门控", [
            "每块先用 16 对探针、K=16 计算快速债务。若债务低于阈值的 60%，直接接受；处于 60% 至 100% 区间时，用 128 对探针、K=64 复核；超过阈值时直接回滚。",
            "该级联可减少输出接口计算，同时将更多资源用于高风险块。快速与完整探针使用同一浮点 top-K 缓存。",
        ]),
        ("实施例4：混合精度回退和二次修复", [
            "初次量化目标为四比特。对连续两次回滚的块，候选集合依次包括四比特小 group、五比特和八比特；选择满足债务阈值且模型存储开销最小的配置。",
            "终局复核若失败，按 b_l/额外存储位数排序，优先提升单位存储代价可最大降低债务的块，直到满足全局预算。",
        ]),
        ("实施例5：多模态模型", [
            "参考视图为原图像—文本对，偏移视图为保持语义的图像压缩、裁剪、文本改写或语言转换版本。对视觉编码块使用任务头或跨模态投影接口，对语言块使用词表 band 接口；两类债务可加权合并。",
        ]),
        ("实施例6：无生成配对条件下的两域匹配", [
            "当不能对同一样本自动改写时，分别从源域和目标域抽取样本，通过教师模型的语义嵌入、预测标签或输出分布进行最近邻匹配，并剔除浮点接口差异过大的配对。后续步骤与成对生成视图相同。",
        ]),
    ]
    for h,ps in embodiments:
        w.h(h,2)
        for t in ps: w.p(t)

    w.h("十一、欲保护的技术要点（权利要求建议稿）")
    claims = [
        "1. 一种神经网络模型量化方法，其特征在于，包括：获取待量化浮点神经网络模型及成对校准探针，每一成对校准探针包括语义约束关联且输入分布不同的参考视图和偏移视图；按照所述模型的计算块顺序，对当前计算块生成候选量化状态；将所述参考视图和偏移视图分别输入包含所述候选量化状态的部分量化模型，并在所述模型的真实输出接口获得候选接口分布；根据所述候选接口分布相对于浮点参考接口分布或前一已接受量化状态的接口分布的差异，确定当前计算块的参考视图漂移、偏移视图漂移及域偏移放大量；基于所述参考视图漂移、偏移视图漂移及域偏移放大量确定当前计算块的增量接口误差债务，并更新跨计算块累计接口误差债务；在所述增量接口误差债务和累计接口误差债务满足对应阈值时提交所述候选量化状态，在至少一个债务不满足对应阈值时回滚所述候选量化状态并以更新后的量化控制参数重新量化当前计算块；完成各计算块处理后输出低比特模型。",
        "2. 如权利要求1所述的方法，其特征在于，所述参考视图和偏移视图保持语义、目标答案、关键实体或教师模型预测中的至少一项一致，并在语言、任务模板、语体、序列长度、模态扰动或推理表达中的至少一项不同。",
        "3. 如权利要求1所述的方法，其特征在于，所述真实输出接口包括最终归一化层和语言模型头，或包括神经网络的任务输出头，而不是仅对中间计算块的隐藏状态进行投影所得的反事实接口。",
        "4. 如权利要求1所述的方法，其特征在于，所述候选接口分布由以下方式获得：根据浮点参考接口概率选择 K 个概率项，将其余概率项聚合为尾部概率桶，并对所述 K 个概率项和尾部概率桶进行归一化，形成 K+1 维 band 概率分布。",
        "5. 如权利要求4所述的方法，其特征在于，接口分布差异包括所述 band 概率分布之间的反向 KL 散度与正向 KL 散度的加权和。",
        "6. 如权利要求1所述的方法，其特征在于，所述域偏移放大量由偏移视图增量漂移超过经难度补偿的参考视图增量漂移的正值部分确定。",
        "7. 如权利要求1所述的方法，其特征在于，所述增量接口误差债务进一步基于当前计算块的隐藏状态重建残差、权重峰度、异常值比例或输出接口敏感度中的至少一项确定。",
        "8. 如权利要求1所述的方法，其特征在于，所述累计接口误差债务通过对前一累计接口误差债务进行衰减并叠加当前增量接口误差债务得到；所述阈值基于全局接口误差预算、剩余计算块数量和计算块敏感度进行分配。",
        "9. 如权利要求1所述的方法，其特征在于，所述更新后的量化控制参数包括学习率、优化迭代次数、提前停止条件、取整偏移信赖域、裁剪范围、量化位宽或量化分组大小中的至少一项。",
        "10. 如权利要求9所述的方法，其特征在于，当采用基于梯度符号更新的优化器时，至少将计算块难度或接口误差债务映射到学习率、优化迭代次数、取整偏移信赖域、量化位宽或量化分组大小中的一项，以改变实际量化优化轨迹。",
        "11. 如权利要求1所述的方法，其特征在于，在当前计算块的权重峰度高于稳健统计阈值时采用 Huber 损失或 Smooth-L1 损失对齐隐藏状态，在不高于所述阈值时采用均方误差对齐隐藏状态。",
        "12. 如权利要求1所述的方法，其特征在于，对候选量化状态的债务评估包括快速探针评估和完整探针复核，只有快速探针评估结果落入预设风险区间时执行所述完整探针复核。",
        "13. 如权利要求1所述的方法，其特征在于，在全部计算块完成后执行终局接口债务复核，并根据各计算块的债务贡献和精度提升带来的存储代价，对至少一个计算块执行更高位宽或更小分组大小的二次量化。",
        "14. 如权利要求1所述的方法，其特征在于，记录每一计算块的量化配置、接口漂移、域偏移放大量、增量债务、累计债务、接受结果、回滚次数和回滚原因，并将记录作为审计信息与低比特模型关联存储。",
        "15. 一种神经网络模型量化装置，包括处理器和存储器，所述存储器中存储有计算机程序，所述计算机程序被所述处理器执行时实现权利要求1至14任一项所述的方法。",
        "16. 一种计算机可读存储介质，其上存储有计算机程序，所述计算机程序被处理器执行时实现权利要求1至14任一项所述的方法。",
        "17. 一种计算机程序产品，包括计算机程序，所述计算机程序被处理器执行时实现权利要求1至14任一项所述的方法。",
    ]
    for c in claims: w.p(c, indent=False)

    w.h("十二、可替代方案")
    alternatives = [
        "双视图不限于样本级一一配对，也可按语义簇、教师输出簇或统计分桶形成组级配对；可扩展为三个及以上视图。",
        "接口距离不限于 band KL，还可采用 Jensen-Shannon 散度、Hellinger 距离、总变差、top-K 排序距离、任务头交叉熵增量或其组合。",
        "误差债务可采用非负加权和、指数滑动累计、最大值、分位数、条件风险价值 CVaR、向量债务或多约束拉格朗日乘子。",
        "块可为 Transformer block、注意力子层、前馈子层、线性层、专家、视觉编码块或硬件编译子图。",
        "候选量化可采用均匀/非均匀量化、对称/非对称量化、RTN、GPTQ、AWQ、AutoRound、OmniQuant、向量量化或混合精度量化。",
        "回滚后可改变优化参数，也可保留高精度、跳过量化、冻结部分敏感通道、减小 group size 或更换量化算法。",
        "重尾统计不限于 Pearson 峰度，可采用 excess kurtosis、尾部指数、分位距、最大值比率、MAD、Hessian/Fisher、梯度能量或量化扰动。",
        "探针可来自通用语料、领域语料、翻译/改写模型、规则模板、实际流量、对抗扰动或教师模型生成。",
        "本方法可与 KV cache 量化、激活量化、混合精度搜索、稀疏化、剪枝、低秩分解和蒸馏组合。",
    ]
    for t in alternatives: w.p(t)

    w.h("十三、工业实用性")
    w.p("本发明能够由现有服务器、工作站、边缘设备或云端训练集群执行，输入为已训练模型、无标签校准数据和量化规格，输出为可供现有推理引擎加载的低比特模型及审计记录。探针构造、接口测量和回滚仅发生于模型部署前的量化阶段，低比特模型在推理时无需执行误差债务控制器，因此不引入持续在线开销。")
    w.p("本发明适用于显存容量、带宽、能耗或时延受限的大模型部署，并能在跨语言、跨任务、长上下文和多模态等校准域偏移场景下提供可配置的质量保护边界，具有明确的工程实现路径和重复实施条件。")

    w.h("十四、已有证据、待验证项与现有技术检索记录")
    w.h("14.1 本仓库已有证据",2)
    w.table(["证据", "仓库结论", "在本专利中的使用边界"], [
        ["Band-RKL / LOQ", "合法 K+1 维 band 概率可避免朴素 top-K RKL 的负 loss 与崩溃；末层接口分层更稳定", "作为接口测量/末端目标的基础构件，不单独声称为本次新增闭环创新"],
        ["ALS", "Qwen3-8B 各块峰度差异大；按峰度选择 MSE/Huber 会改变梯度响应", "作为块难度和局部损失选择的实施方式"],
        ["LALW no-op 审计", "无动量 SignSGD 下，正 loss scalar 不改变更新轨迹；真实 tiny checkpoint 完全相同", "明确排除把 loss scalar 作为唯一自适应手段"],
        ["LALR 实验", "层级学习率能改变 checkpoint，但当前完整七任务均值未超过 ALS/LALW+ALS", "证明控制量真实生效；不宣称其单独带来全面精度收益"],
    ])
    w.h("14.2 本发明新增且待验证的部分",2)
    w.p("双视图域偏移放大量、跨块债务预算、接受—回滚门控和基于债务的二次修复尚未在本仓库形成完整对照实验。申请文本可基于其可实施结构和预期技术效果撰写，但对外提交前建议补充：W4-MSE、ALS、固定末层 Band-RKL、无回滚双视图、完整债务闭环五组对照；至少覆盖 Pile/Arabic/GSM8K 三类校准、两个模型和三个随机种子。")
    w.h("14.3 初步现有技术检索",2)
    w.p("检索日：2026-08-13。初步检索用于收窄区别特征，不替代专利代理人的正式新颖性/创造性检索。检索发现输出感知量化、端到端 KL/Hessian、逐层裁剪和混合精度已有公开方案，因此独立权利要求不应只写‘输出感知’或‘逐层自适应’。本稿把区别特征集中在成对双视图探针、域偏移额外放大量、跨块接口债务、块状态接受/回滚以及优化器有效反馈控制的闭环组合。")
    w.table(["文献/公开", "公开要点", "本发明拟强调的差异"], [
        ["OAC: Output-adaptive Calibration (AAAI 2025 / arXiv:2405.15025)", "以输出交叉熵失真的 Hessian 近似校准权重、识别显著权重", "本发明使用成对视图差分和逐块债务门控，不以 Hessian 权重更新为必要条件"],
        ["YAQA / Model-Preserving Adaptive Rounding (arXiv:2505.22988)", "以端到端 KL Hessian 的 Kronecker 近似指导自适应取整", "本发明在每块提交前测量两域接口债务并支持回滚重算，而非一次性 Hessian 取整"],
        ["US20240428006A1 Large language model quantization", "逐层计算裁剪范围并量化 LLM", "本发明的核心不是逐层裁剪，而是双视图债务闭环及状态提交控制"],
    ])

    w.h("十五、其他有助于理解本申请的技术资料")
    for t in [
        "仓库文档：docs/perblock_iclr_paper_draft_cn.md。",
        "仓库文档：docs/perblock_lalr_experiment_report_2026-07-14.md。",
        "仓库实现：code/research_rkd/research_0612/scripts/quantize_adaptive.py。",
        "仓库测试：code/research_rkd/research_0612/tests/test_quantize_adaptive_lalr.py。",
        "初步检索：OAC (arXiv:2405.15025)、YAQA (arXiv:2505.22988)、US20240428006A1。",
    ]: w.p(t, indent=False)

    # Improve document metadata and save.
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "大语言模型后训练量化专利技术交底书"
    doc.core_properties.keywords = "大语言模型; 后训练量化; 双视图校准; 接口误差债务; 回滚; Band-KL"
    doc.core_properties.comments = "内部评审稿；新增方案的预期效果需要后续实验验证。"
    doc.save(DOCX)
    MD.write_text("\n".join(w.md), encoding="utf-8")
    return DOCX, MD, figures


if __name__ == "__main__":
    docx, md, figures = build()
    print(docx)
    print(md)
    for p in figures: print(p)
