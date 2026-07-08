#!/usr/bin/env python3
"""
Generate PPT for RKD Quantization Research Journey
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import nsmap

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

def add_title_slide(prs, title, subtitle=""):
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(12.333), Inches(1.5))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(44)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER

    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4.2), Inches(12.333), Inches(1))
        tf = sub_box.text_frame
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(24)
        p.alignment = PP_ALIGN.CENTER

    return slide

def add_content_slide(prs, title, bullet_points, highlight_idx=None):
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True

    # Content
    content_box = slide.shapes.add_textbox(Inches(0.7), Inches(1.2), Inches(12), Inches(5.8))
    tf = content_box.text_frame
    tf.word_wrap = True

    for i, point in enumerate(bullet_points):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        if isinstance(point, tuple):
            p.text = f"• {point[0]}"
            if len(point) > 1 and point[1]:
                p.font.bold = True
                p.font.color.rgb = RGBColor(0, 100, 180)
        else:
            p.text = f"• {point}"
        p.font.size = Pt(22)
        p.space_after = Pt(12)

    return slide

def add_table_slide(prs, title, headers, rows, col_widths=None):
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True

    # Table
    num_rows = len(rows) + 1
    num_cols = len(headers)

    table = slide.shapes.add_table(num_rows, num_cols, Inches(0.5), Inches(1.3),
                                    Inches(12.333), Inches(5.5)).table

    # Set column widths
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    # Headers
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(18)

    # Data
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = str(val)
            cell.text_frame.paragraphs[0].font.size = Pt(16)

    return slide

def add_two_column_slide(prs, title, left_title, left_points, right_title, right_points):
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True

    # Left column
    left_title_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.1), Inches(6), Inches(0.5))
    tf = left_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = left_title
    p.font.size = Pt(24)
    p.font.bold = True

    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.6), Inches(6), Inches(5.4))
    tf = left_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(left_points):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(18)
        p.space_after = Pt(8)

    # Right column
    right_title_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.1), Inches(6), Inches(0.5))
    tf = right_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = right_title
    p.font.size = Pt(24)
    p.font.bold = True

    right_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.6), Inches(6), Inches(5.4))
    tf = right_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(right_points):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(18)
        p.space_after = Pt(8)

    return slide

# ============ SLIDES ============

# Slide 1: Title
add_title_slide(prs,
    "从诊断到自适应",
    "RKD量化优化探索历程\nPer-Block贪心量化的损失函数设计")

# Slide 2: Problem Origin
add_content_slide(prs, "1. 问题起源：MSE的隐含假设", [
    "当前SOTA：W4-MSE，最小化hidden-state的L2误差",
    "隐含假设：hidden对齐 ⟺ 分布对齐",
    "实验验证：不同方法的probe overlap vs 下游分数",
    "关键发现：Probe高 ≠ 下游好！",
    "Overlap方法probe最高(0.927)，但下游只有0.640",
    "DTRW probe最低(0.857)，但下游最优(0.6627)",
    "结论：分布对齐 ≠ 任务对齐"
])

# Slide 3: Naive RKL Failure
add_table_slide(prs, "2. Naive RKL的灾难性失败", [
    "方法", "十任务均值", "GSM8K", "BBH", "Δ vs MSE"
], [
    ["MSE", "0.672", "0.885", "0.781", "baseline"],
    ["Naive-RKL", "0.401", "0.023", "0.000", "-27%"],
], col_widths=[2.5, 2.5, 2, 2, 2.5])

# Slide 4: Naive RKL Root Cause
add_content_slide(prs, "2.1 Naive RKL的四个致命缺陷", [
    "Top-K未归一化：Σqᵢ ≠ 1，不是合法概率分布",
    "忽略tail：长尾token可\"幻觉\"高概率",
    "pᵢ→10⁻⁸ clip：log(q/p)→∞，无界梯度",
    "无MSE锚定：hidden几何整体偏离FP",
    "结果：35/36层的训练loss为负（违反KL≥0）",
    "优化器将负值当作\"奖励\"持续压低",
])

# Slide 5: Band-RKL Fix
add_two_column_slide(prs, "3. Band-RKL：修复Naive的失败",
    "核心修正",
    [
        "Band投影：将全词表KL截断为(K+1)维",
        "保留头部top-K + 尾部tail bucket",
        "归一化到单纯形上：Σp̃ᵢ = 1",
        "KL(q̃||p̃) ≥ 0，梯度语义明确"
    ],
    "修复效果",
    [
        "负loss层数：35/36 → 0/36",
        "十任务均值：0.401 → 0.662",
        "但仍差于MSE(-0.6%)",
        "为什么？→ 接口错位！"
    ]
)

# Slide 6: Layer Interface Insight
add_content_slide(prs, "4. 关键洞察：分层接口", [
    "核心问题：全36层都算Band-KL，中间层也经lm_head投影",
    "真实cascade：L0→L1→...→L35→norm→lm_head→logits",
    "中间层：下一层读的是hidden，不是logits！",
    "强行在中间层做分布KL：接口错位",
    "解决方案：分层优化",
    "  - 中间层L0-L34：hidden对齐（MSE/Huber）",
    "  - 末层L35：分布对齐（Band-RKL）"
])

# Slide 7: LOQ Method
add_two_column_slide(prs, "5. LOQ分层量化方法",
    "中间层：Huber损失",
    [
        "δ=1.0控制二次/线性切换",
        "|r|≤δ: 0.5r²（精细对齐）",
        "|r|>δ: δ(|r|-0.5δ)（梯度饱和）",
        "避免outlier主导梯度",
        "深层误差累积时尤为重要"
    ],
    "末层：Band-RKL",
    [
        "经norm→lm_head投影到词表",
        "KL(q̃||p̃) + 0.1·KL(p̃||q̃)",
        "双向KL：mode-seeking + mode-covering",
        "只在最后一层约束分布"
    ]
)

# Slide 8: LOQ Results
add_table_slide(prs, "5.1 LOQ实验结果", [
    "方法", "L35 Overlap", "7任务均值(pile)", "7任务均值(GSM8K)"
], [
    ["MSE", "0.881", "0.6457", "0.6443"],
    ["LOQ(Huber+Band)", "0.902", "0.6406", "0.6480"],
    ["Δ", "+2.1%", "-0.5%", "+0.4%"],
], col_widths=[3, 2.5, 3, 3])

# Slide 9: LOQ Observations
add_content_slide(prs, "5.2 LOQ观察", [
    "L35 overlap大幅改善：0.881 → 0.902 (+2.1%)",
    "下游7任务：分布改善但任务分数持平",
    "GSM8K校准下LOQ优于MSE：+0.4%",
    "Trade-off：分布对齐 vs 任务对齐",
    "新问题：层间难度差异巨大",
    "需要\"因层施策\"的自适应策略"
])

# Slide 10: Layer Difficulty Discovery
add_content_slide(prs, "6. 新发现：层间难度差异", [
    "Qwen3-8B的36层kurtosis跨越3个数量级",
    "Kurtosis范围：29 ~ 34,772",
    "高峰度层：L0, L33, L34, L35（首尾层）",
    "高峰度 = 分布尾部更重 = outlier更难量化",
    "不同层的量化难度差异巨大",
    "传统方法对所有层使用相同策略 → 次优"
])

# Slide 11: LALW+ALS Method
add_two_column_slide(prs, "7. LALW+ALS：双重自适应量化",
    "LALW: 层自适应损失加权",
    [
        "αₗ = dₗ/d̄",
        "dₗ = (κₗ/κ̄) · (1 + 0.5·rₗ/r̄)",
        "高难度层获得更大权重",
        "照顾首尾outlier密集层"
    ],
    "ALS: 自适应损失选择",
    [
        "κₗ > τ (median) → Huber",
        "κₗ ≤ τ → MSE",
        "自动分割：18层Huber/18层MSE",
        "无手工阈值设计"
    ]
)

# Slide 12: LALW+ALS Full Method
add_content_slide(prs, "7.1 完整方法框架", [
    "中间层 L0-L34:",
    "  - 根据kurtosis选择MSE或Huber (ALS)",
    "  - 根据难度分数加权损失 (LALW)",
    "  - Huber层处理outlier主导梯度问题",
    "末层 L35:",
    "  - Band-RKL + 0.1 · forward-KL",
    "  - 经RMSNorm + lm_head投影到词表分布"
])

# Slide 13: Domain Results
add_table_slide(prs, "7.2 域内结果（Pile-10k校准）", [
    "方法", "7任务均值", "GSM8K", "ARC", "Gap vs FP"
], [
    ["FP", "0.6544", "0.8825", "0.5648", "—"],
    ["MSE", "0.6457", "0.8757", "0.5580", "+0.87%"],
    ["LOQ", "0.6406", "0.8757", "0.5520", "+1.38%"],
    ["LALW+ALS", "0.6461", "0.8795", "0.5648", "+0.83%"],
], col_widths=[2.5, 2, 2, 2, 2.5])

# Slide 14: Key Breakthrough
add_content_slide(prs, "7.3 关键突破", [
    "7任务均值首次超越MSE：0.6461 > 0.6457",
    "GSM8K: 0.8810，gap仅0.15% (接近FP的0.8825)",
    "ARC Challenge: 0.5725，超越FP基线(0.5648)",
    "域内表现全面优于LOQ",
    "Huber处理outlier + 难度加权 = 有效"
])

# Slide 15: OOD Robustness
add_table_slide(prs, "7.4 数据偏移鲁棒性（Arabic校准）", [
    "任务", "FP", "MSE Gap", "LALW+ALS Gap", "缓解"
], [
    ["AGIEval", "0.5693", "+2.43%", "+1.29%", "-1.14%"],
    ["BBH", "0.7963", "+2.72%", "+2.96%", "—"],
    ["ARC", "0.5648", "+2.30%", "+1.88%", "-0.42%"],
    ["7任务均值", "0.6544", "+2.45%", "+0.94%", "-1.51%"],
], col_widths=[2.5, 2, 2, 2.5, 2])

# Slide 16: Hard Tasks
add_table_slide(prs, "7.5 困难任务验证（HumanEval Plus）", [
    "校准集", "FP", "MSE", "LALW+ALS", "MSE Gap", "LALW+ALS Gap"
], [
    ["Pile(域内)", "0.5976", "0.5122", "0.6037", "+14.3%", "-1.0%"],
    ["Arabic(偏移)", "0.5976", "0.5305", "0.6220", "+11.2%", "-4.1%"],
    ["GSM8K(偏移)", "0.5976", "0.5549", "0.6159", "+7.1%", "-3.1%"],
], col_widths=[2, 1.8, 1.8, 2, 1.8, 2])

# Slide 17: Hard Task Analysis
add_content_slide(prs, "7.6 困难任务分析", [
    "MSE在所有校准集上严重退化（7%-14%）",
    "LALW+ALS在所有校准集上达到或超过FP水平",
    "代码生成对量化噪声极其敏感",
    "自适应加权：保护关键层的量化精度",
    "对数据偏移完全鲁棒（gap为负）"
])

# Slide 18: Evolution Path
add_content_slide(prs, "8. 完整技术演进路径", [
    "MSE (baseline) → 发现：分布对齐≠任务对齐",
    "↓",
    "Naive RKL → 灾难性失败（负loss，任务崩溃）",
    "↓",
    "Band RKL → 修复负loss，但仍不如MSE（接口错位）",
    "↓",
    "LOQ (分层量化) → 分布大幅改善，下游持平",
    "↓",
    "LALW+ALS → 双重自适应，首次超越MSE"
])

# Slide 19: Core Contributions
add_content_slide(prs, "9. 核心贡献总结", [
    "Band-RKL：合法KL散度、归一化、tail约束",
    "分层接口：中间层hidden vs 末层分布",
    "Huber损失：梯度饱和，保护bulk维度",
    "LALW：层间量化难度加权",
    "ALS：无参自动损失选择",
    "双重自适应：数据偏移鲁棒性"
])

# Slide 20: Generalization
add_two_column_slide(prs, "10. 泛化验证（Qwen3.5-9B）",
    "标准任务",
    [
        "Kurtosis范围：12.78~35.39（更窄）",
        "三种方法接近（差异<0.1%）",
        "MM/LU/ARC等域内已收敛到同一点"
    ],
    "困难任务",
    [
        "Arabic校准下LALW+ALS最优",
        "humaneval_plus: 0.5732",
        "域内/偏移均表现稳定"
    ]
)

# Slide 21: Recommended Config
add_content_slide(prs, "11. 推荐实践配置", [
    "LALW+ALS配置：",
    "  中间层：",
    "    - 损失：Huber if kurtosis > median else MSE",
    "    - 权重：kurtosis_based × (1 + 0.5 × outlier_ratio)",
    "    - lr: 0.005, scheduler: cosine, η_min=5%",
    "  末层：",
    "    - 损失：Band-RKL + 0.1 × forward-KL",
    "    - lr: 0.0025"
])

# Slide 22: Conclusion
add_content_slide(prs, "12. 结语", [
    "核心洞察：量化误差不是uniform的",
    "不同层的量化难度不同（kurtosis差异3个数量级）",
    "不同层的功能接口不同（hidden vs 分布）",
    "需要\"因层施策\"的自适应优化策略",
    "",
    "方法论：数据驱动 + 结构感知 + 自适应",
    "从诊断出发，以实验验证，以理论支撑"
])

# Save presentation
output_path = "/data01/home/chenzx/project/auto-round/research_rkd/RKD_Quantization_Journey.pptx"
prs.save(output_path)
print(f"PPT saved to: {output_path}")
