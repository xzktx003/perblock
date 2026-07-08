#!/usr/bin/env python3
"""
Generate Comprehensive PPT for RKD Quantization Research Journey
Complete story from MSE through Band-RKL, LOQ, to LALW+ALS
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import nsmap
from pptx.oxml import parse_xml
import os

# Paths to research reports and figures
BASE_DIR = "/data01/home/chenzx/project/auto-round/research_rkd"
RESEARCH_0605 = os.path.join(BASE_DIR, "research_0605")
RESEARCH_0609 = os.path.join(BASE_DIR, "research_0609")
RESEARCH_0612 = os.path.join(BASE_DIR, "research_0612")
RESEARCH_0626 = os.path.join(BASE_DIR, "research_0626")

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Color scheme
COLOR_PRIMARY = RGBColor(0, 51, 102)      # Dark blue
COLOR_SECONDARY = RGBColor(0, 100, 180)  # Medium blue
COLOR_ACCENT = RGBColor(220, 50, 50)     # Red for emphasis
COLOR_SUCCESS = RGBColor(34, 139, 34)     # Green
COLOR_WARNING = RGBColor(255, 140, 0)     # Orange
COLOR_TEXT = RGBColor(33, 33, 33)        # Near black
COLOR_LIGHT_BG = RGBColor(245, 245, 250) # Light blue-gray
COLOR_BORDER = RGBColor(200, 200, 210)

def add_gradient_title_slide(prs, title, subtitle="", section_title=""):
    """Add a title slide with gradient-like background effect"""
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Background rectangle (simulated gradient)
    bg_shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height
    )
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = RGBColor(0, 40, 80)
    bg_shape.line.fill.background()

    # Decorative line
    line_shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(3.8), prs.slide_width, Inches(0.02)
    )
    line_shape.fill.solid()
    line_shape.fill.fore_color.rgb = RGBColor(0, 150, 220)
    line_shape.line.fill.background()

    # Main title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.8), Inches(12.333), Inches(1.8))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER

    # Subtitle
    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4.0), Inches(12.333), Inches(1.5))
        tf = sub_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(24)
        p.font.color.rgb = RGBColor(180, 220, 255)
        p.alignment = PP_ALIGN.CENTER

    # Section indicator
    if section_title:
        sec_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(12.333), Inches(0.5))
        tf = sec_box.text_frame
        p = tf.paragraphs[0]
        p.text = section_title
        p.font.size = Pt(14)
        p.font.color.rgb = RGBColor(100, 180, 220)
        p.alignment = PP_ALIGN.CENTER

    return slide

def add_section_divider(prs, section_num, section_title, description=""):
    """Add a section divider slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0, 60, 100)
    bg.line.fill.background()

    # Section number
    num_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.0), Inches(12.333), Inches(1.5))
    tf = num_box.text_frame
    p = tf.paragraphs[0]
    p.text = f"Part {section_num}"
    p.font.size = Pt(28)
    p.font.color.rgb = RGBColor(100, 180, 220)
    p.alignment = PP_ALIGN.CENTER

    # Section title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.8), Inches(12.333), Inches(1.5))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = section_title
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER

    # Description
    if description:
        desc_box = slide.shapes.add_textbox(Inches(1), Inches(4.5), Inches(11.333), Inches(1.5))
        tf = desc_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = description
        p.font.size = Pt(18)
        p.font.color.rgb = RGBColor(180, 210, 230)
        p.alignment = PP_ALIGN.CENTER

    return slide

def add_toc_slide(prs):
    """Add table of contents slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = "目录 Contents"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY
    p.alignment = PP_ALIGN.CENTER

    # TOC items
    toc_items = [
        ("1", "Per-Block微调量化原理", "OmniQuant与AutoRound方法介绍", COLOR_PRIMARY),
        ("2", "MSE目标函数的缺陷", "隐含假设与验证", COLOR_SECONDARY),
        ("3", "对齐分布的必要性", "为何仅hidden对齐不足", COLOR_SECONDARY),
        ("4", "RKL分布对齐", "Band-RKL理论与实验", COLOR_ACCENT),
        ("5", "LOQ分层对齐", "分层接口与Huber损失", COLOR_ACCENT),
        ("6", "自适应对齐", "LALW+ALS双重自适应", COLOR_ACCENT),
    ]

    y_pos = 1.3
    for num, title, desc, color in toc_items:
        # Number circle
        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(y_pos), Inches(0.5), Inches(0.5))
        circle.fill.solid()
        circle.fill.fore_color.rgb = color
        circle.line.fill.background()

        # Number text
        num_box = slide.shapes.add_textbox(Inches(0.8), Inches(y_pos + 0.05), Inches(0.5), Inches(0.4))
        tf = num_box.text_frame
        p = tf.paragraphs[0]
        p.text = num
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER

        # Title
        title_tb = slide.shapes.add_textbox(Inches(1.5), Inches(y_pos), Inches(5), Inches(0.5))
        tf = title_tb.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = color

        # Description
        desc_tb = slide.shapes.add_textbox(Inches(6.5), Inches(y_pos + 0.05), Inches(6), Inches(0.5))
        tf = desc_tb.text_frame
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(16)
        p.font.color.rgb = COLOR_TEXT

        y_pos += 0.85

    # Footer
    footer_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.8), Inches(12.333), Inches(0.4))
    tf = footer_box.text_frame
    p = tf.paragraphs[0]
    p.text = "RKD量化优化探索历程 | 2026"
    p.font.size = Pt(12)
    p.font.color.rgb = RGBColor(120, 120, 120)
    p.alignment = PP_ALIGN.CENTER

    return slide

def add_two_column_slide(prs, title, left_title, left_points, right_title, right_points):
    """Add a two-column content slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title with underline
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Underline
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.95), Inches(12.333), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_SECONDARY
    line.line.fill.background()

    # Left column title
    lt_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.1), Inches(6), Inches(0.5))
    tf = lt_box.text_frame
    p = tf.paragraphs[0]
    p.text = left_title
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY

    # Left column content
    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.65), Inches(6), Inches(5.4))
    tf = left_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(left_points):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(16)
        p.space_after = Pt(10)
        p.font.color.rgb = COLOR_TEXT

    # Divider
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.5), Inches(1.1), Inches(0.03), Inches(6))
    div.fill.solid()
    div.fill.fore_color.rgb = COLOR_BORDER
    div.line.fill.background()

    # Right column title
    rt_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.1), Inches(6), Inches(0.5))
    tf = rt_box.text_frame
    p = tf.paragraphs[0]
    p.text = right_title
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY

    # Right column content
    right_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.65), Inches(6), Inches(5.4))
    tf = right_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(right_points):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(16)
        p.space_after = Pt(10)
        p.font.color.rgb = COLOR_TEXT

    return slide

def add_content_slide(prs, title, bullet_points, highlight_idx=None, two_column=False,
                       left_title="", left_points=None, right_title="", right_points=None):
    """Add a content slide with bullet points or two-column layout"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title with underline
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Underline
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.95), Inches(12.333), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_SECONDARY
    line.line.fill.background()

    if two_column and left_points and right_points:
        # Two column layout
        # Left column title
        lt_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.1), Inches(6), Inches(0.4))
        tf = lt_box.text_frame
        p = tf.paragraphs[0]
        p.text = left_title
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = COLOR_SECONDARY

        # Left column content
        left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.55), Inches(6), Inches(5.4))
        tf = left_box.text_frame
        tf.word_wrap = True
        for i, point in enumerate(left_points):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {point}"
            p.font.size = Pt(16)
            p.space_after = Pt(8)
            p.font.color.rgb = COLOR_TEXT

        # Divider
        div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.6), Inches(1.1), Inches(0.02), Inches(6))
        div.fill.solid()
        div.fill.fore_color.rgb = COLOR_BORDER
        div.line.fill.background()

        # Right column title
        rt_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.1), Inches(6), Inches(0.4))
        tf = rt_box.text_frame
        p = tf.paragraphs[0]
        p.text = right_title
        p.font.size = Pt(18)
        p.font.bold = True
        p.font.color.rgb = COLOR_SECONDARY

        # Right column content
        right_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.55), Inches(6), Inches(5.4))
        tf = right_box.text_frame
        tf.word_wrap = True
        for i, point in enumerate(right_points):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {point}"
            p.font.size = Pt(16)
            p.space_after = Pt(8)
            p.font.color.rgb = COLOR_TEXT
    else:
        # Single column layout
        content_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.1), Inches(12.2), Inches(6))
        tf = content_box.text_frame
        tf.word_wrap = True

        for i, point in enumerate(bullet_points):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()

            if isinstance(point, tuple):
                p.text = f"• {point[0]}"
                if len(point) > 1 and point[1]:  # Bold flag
                    p.font.bold = True
                    p.font.color.rgb = COLOR_SECONDARY
            else:
                p.text = f"• {point}"
                p.font.color.rgb = COLOR_TEXT

            p.font.size = Pt(18)
            p.space_after = Pt(10)

    return slide

def add_table_slide(prs, title, headers, rows, col_widths=None, highlight_rows=None):
    """Add a slide with a formatted table"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Table
    num_rows = len(rows) + 1
    num_cols = len(headers)

    # Calculate available width and positions
    total_width = Inches(12)
    table_top = Inches(1.1)
    table_left = Inches(0.7)
    row_height = Inches(0.45)

    table = slide.shapes.add_table(num_rows, num_cols, table_left, table_top,
                                    total_width, Inches(row_height * num_rows)).table

    # Set column widths
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    else:
        col_w = total_width / num_cols
        for i in range(num_cols):
            table.columns[i].width = col_w

    # Style header row
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_PRIMARY
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(14)
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER

    # Style data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = str(val)

            # Highlight specific rows
            if highlight_rows and r_idx in highlight_rows:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(230, 245, 255)
                p = cell.text_frame.paragraphs[0]
                p.font.bold = True
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255)

            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(13)
            p.font.color.rgb = COLOR_TEXT
            p.alignment = PP_ALIGN.CENTER

    return slide

def add_image_slide(prs, title, image_path, caption=""):
    """Add a slide with an embedded image"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Add image
    if os.path.exists(image_path):
        # Calculate image size to fit nicely
        img_width = Inches(11)
        img_left = Inches(1.2)
        img_top = Inches(1.0)

        slide.shapes.add_picture(image_path, img_left, img_top, width=img_width)

        # Caption
        if caption:
            cap_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.8), Inches(12.333), Inches(0.5))
            tf = cap_box.text_frame
            p = tf.paragraphs[0]
            p.text = caption
            p.font.size = Pt(12)
            p.font.color.rgb = RGBColor(100, 100, 100)
            p.alignment = PP_ALIGN.CENTER
    else:
        # Placeholder
        placeholder = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(2), Inches(2), Inches(9), Inches(4)
        )
        placeholder.fill.solid()
        placeholder.fill.fore_color.rgb = RGBColor(240, 240, 240)
        placeholder.line.color.rgb = COLOR_BORDER

        text_box = slide.shapes.add_textbox(Inches(2), Inches(3.5), Inches(9), Inches(1))
        tf = text_box.text_frame
        p = tf.paragraphs[0]
        p.text = f"[图片待加载]\n{image_path}"
        p.font.size = Pt(14)
        p.font.color.rgb = RGBColor(150, 150, 150)
        p.alignment = PP_ALIGN.CENTER

    return slide

def add_image_with_overlay_slide(prs, title, image_path, overlay_text, caption=""):
    """Add a slide with image and key finding overlay"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12.333), Inches(0.6))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Add image
    if os.path.exists(image_path):
        img_width = Inches(7.5)
        img_left = Inches(0.5)
        img_top = Inches(0.9)

        slide.shapes.add_picture(image_path, img_left, img_top, width=img_width)

    # Key finding box on the right
    finding_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.2), Inches(0.9), Inches(4.8), Inches(6.2)
    )
    finding_box.fill.solid()
    finding_box.fill.fore_color.rgb = RGBColor(245, 250, 255)
    finding_box.line.color.rgb = COLOR_SECONDARY

    # Finding title
    ft_box = slide.shapes.add_textbox(Inches(8.4), Inches(1.0), Inches(4.4), Inches(0.5))
    tf = ft_box.text_frame
    p = tf.paragraphs[0]
    p.text = "关键发现"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY

    # Finding content
    fc_box = slide.shapes.add_textbox(Inches(8.4), Inches(1.5), Inches(4.4), Inches(5.4))
    tf = fc_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = overlay_text
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_TEXT

    # Caption
    if caption:
        cap_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(7), Inches(0.4))
        tf = cap_box.text_frame
        p = tf.paragraphs[0]
        p.text = caption
        p.font.size = Pt(11)
        p.font.color.rgb = RGBColor(100, 100, 100)

    return slide

def add_formula_slide(prs, title, formula_sections, observations):
    """Add a slide with mathematical formulas and observations"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Formula sections
    y_pos = 1.1
    for section_title, formula_text in formula_sections:
        # Section header
        sec_box = slide.shapes.add_textbox(Inches(0.5), Inches(y_pos), Inches(6), Inches(0.4))
        tf = sec_box.text_frame
        p = tf.paragraphs[0]
        p.text = section_title
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = COLOR_SECONDARY
        y_pos += 0.35

        # Formula (as text - LaTeX rendering would need external library)
        formula_box = slide.shapes.add_textbox(Inches(0.7), Inches(y_pos), Inches(5.8), Inches(0.8))
        tf = formula_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = formula_text
        p.font.size = Pt(12)
        p.font.name = "Courier New"
        p.font.color.rgb = COLOR_TEXT
        y_pos += 0.85

    # Observations box
    obs_shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.1), Inches(6), Inches(6)
    )
    obs_shape.fill.solid()
    obs_shape.fill.fore_color.rgb = RGBColor(255, 250, 240)
    obs_shape.line.color.rgb = COLOR_WARNING

    # Observations header
    obs_header = slide.shapes.add_textbox(Inches(7.0), Inches(1.2), Inches(5.6), Inches(0.4))
    tf = obs_header.text_frame
    p = tf.paragraphs[0]
    p.text = "观察与结论"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_WARNING

    # Observations content
    obs_content = slide.shapes.add_textbox(Inches(7.0), Inches(1.65), Inches(5.6), Inches(5.3))
    tf = obs_content.text_frame
    tf.word_wrap = True
    for i, obs in enumerate(observations):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"✓ {obs}"
        p.font.size = Pt(13)
        p.space_after = Pt(8)
        p.font.color.rgb = COLOR_TEXT

    return slide

def add_comparison_slide(prs, title, methods, metrics, data, highlight_best=True):
    """Add a slide comparing multiple methods across metrics"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Build table
    headers = ["方法"] + metrics
    rows = []
    for method, values in data.items():
        row = [method] + values
        rows.append(row)

    # Create table
    num_rows = len(rows) + 1
    num_cols = len(headers)
    table = slide.shapes.add_table(num_rows, num_cols, Inches(0.5), Inches(1.0),
                                    Inches(12.333), Inches(5.5)).table

    # Set column widths
    col_width = Inches(12.333) / num_cols
    for i in range(num_cols):
        table.columns[i].width = col_width

    # Header
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_PRIMARY
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(13)
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER

    # Data
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = str(val)

            # Highlight best values in each metric column
            if highlight_best and c_idx > 0:
                try:
                    vals = [float(data[m][c_idx-1]) for m in methods]
                    if float(val) == max(vals):
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = RGBColor(200, 255, 200)
                        p = cell.text_frame.paragraphs[0]
                        p.font.bold = True
                        p.font.color.rgb = COLOR_SUCCESS
                    else:
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
                        p = cell.text_frame.paragraphs[0]
                        p.font.color.rgb = COLOR_TEXT
                except (ValueError, TypeError):
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255)

            p = cell.text_frame.paragraphs[0]
            if not (highlight_best and c_idx > 0):
                p.font.color.rgb = COLOR_TEXT
            p.font.size = Pt(12)
            p.alignment = PP_ALIGN.CENTER

    return slide

def add_timeline_slide(prs, title, timeline_items):
    """Add a timeline/progression slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Timeline line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.5), Inches(1.2), Inches(10.5), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_SECONDARY
    line.line.fill.background()

    # Timeline items
    y_pos = 1.5
    for i, (date, title, desc, color) in enumerate(timeline_items):
        # Circle marker
        x_pos = 1.5 + (i % 5) * 2.4
        if i >= 5:
            y_pos = 3.8

        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x_pos - 0.15), Inches(1.05), Inches(0.3), Inches(0.3))
        circle.fill.solid()
        circle.fill.fore_color.rgb = color
        circle.line.fill.background()

        # Date
        date_box = slide.shapes.add_textbox(Inches(x_pos - 0.6), Inches(1.4), Inches(1.2), Inches(0.3))
        tf = date_box.text_frame
        p = tf.paragraphs[0]
        p.text = date
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = color
        p.alignment = PP_ALIGN.CENTER

        # Title
        item_title = slide.shapes.add_textbox(Inches(x_pos - 0.9), Inches(1.7), Inches(1.8), Inches(0.6))
        tf = item_title.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = COLOR_TEXT
        p.alignment = PP_ALIGN.CENTER

        # Description
        if desc:
            desc_box = slide.shapes.add_textbox(Inches(x_pos - 0.9), Inches(2.25), Inches(1.8), Inches(0.8))
            tf = desc_box.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = desc
            p.font.size = Pt(9)
            p.font.color.rgb = RGBColor(100, 100, 100)
            p.alignment = PP_ALIGN.CENTER

    return slide

# ============================================================================
# SLIDE 1: Title
# ============================================================================
add_gradient_title_slide(prs,
    "从诊断到自适应",
    "RKD量化优化探索历程\nPer-Block贪心量化的损失函数设计",
    "技术分享 | 2026")

# ============================================================================
# SLIDE 2: Table of Contents
# ============================================================================
add_toc_slide(prs)

# ============================================================================
# PART 1: Per-Block Quantization Theory
# ============================================================================
add_section_divider(prs, "1", "Per-Block微调量化原理",
                     "OmniQuant与AutoRound方法介绍")

# Slide 4: Per-Block Quantization Overview
add_content_slide(prs, "1.1 Per-Block微调量化概述", [
    "核心思想：逐个block优化量化参数，其他部分保持浮点",
    "优势：搜索空间小、收敛快、精度损失可控",
    "与全模型量化的对比：精度更高，但需要多次前向传播",
    "",
    "关键组件：",
    "  • 量化方案：W4A16（权重4bit，激活16bit）",
    "  • Group大小：group=128（每128个元素共享量化参数）",
    "  • 优化对象：每个block的rounding参数",
    "  • 级联传递：enable_quanted_input=True，保证逐层量化感知"
])

# Slide 5: OmniQuant Method
add_two_column_slide(prs, "1.2 OmniQuant方法",
    "核心思想",
    [
        "可学习的量化Scale和Zero-point",
        "梯度通过Straight-Through Estimator (STE)传递",
        "对所有层使用相同的MSE损失",
        "优化效率高，但忽略了层间差异"
    ],
    "优化形式",
    [
        "min_θ L = Σ||h_fp - Q(h_fp; θ)||²",
        "Q: 量化函数（round, scale, zero-point）",
        "θ: 可学习的量化参数",
        "Block-wise独立优化，贪心级联"
    ]
)

# Slide 6: AutoRound Method
add_two_column_slide(prs, "1.3 AutoRound方法",
    "核心思想",
    [
        "通过梯度下降优化rounding阈值",
        "保留更细粒度的权重分布信息",
        "Per-block贪心量化策略",
        "兼容多种量化位宽和激活精度"
    ],
    "技术特点",
    [
        "Rounding优化替代固定取整",
        "Cosine学习率调度",
        "Layer-wise Learning Rate调整",
        "支持Chevalier格式导出"
    ]
)

# ============================================================================
# PART 2: MSE Objective Function Disadvantages
# ============================================================================
add_section_divider(prs, "2", "MSE目标函数的缺陷",
                     "隐含假设与验证")

# Slide 8: MSE Current State
add_content_slide(prs, "2.1 MSE当前SOTA状态", [
    "W4-MSE：当前主流方法，最小化hidden-state的L2误差",
    "",
    "优点：",
    "  • 训练稳定，无NaN风险",
    "  • Cascade传递可靠，逐层对齐",
    "  • 域内7任务均值：0.6457",
    "",
    "核心问题：不直接约束末层logits分布"
])

# Slide 9: MSE Hidden Assumption
add_content_slide(prs, "2.2 MSE的隐含假设", [
    "隐含假设：hidden对齐 ⟺ 分布对齐",
    "",
    "MSE做了什么：",
    "  • 每层单独优化hidden向量",
    "  • 期望\"局部对齐\"自动带来\"全局分布对齐\"",
    "  • 假设：hidden几何对齐会自动导致输出分布对齐",
    "",
    "这个假设成立吗？",
    "  • 需要实验验证！"
])

# Slide 10: Probe vs Downstream Mismatch
add_image_with_overlay_slide(prs, "2.3 假设验证：Probe与下游不匹配",
    os.path.join(RESEARCH_0609, "results/figures/report_mse_vs_fullrkl_blocks.png"),
    "分布对齐 ≠ 任务对齐",
    "Probe overlap vs 下游任务分数的不一致发现：\n\n"
    "• Overlap方法probe最高(0.927)，但下游只有0.640\n\n"
    "• DTRW probe最低(0.857)，但下游最优(0.6627)\n\n"
    "• 结论：分布对齐 ≠ 任务对齐\n\n"
    "• MSE虽然probe不是最高，但下游任务表现稳定"
)

# Slide 11: Four Fatal Flaws (Preview)
add_content_slide(prs, "2.4 MSE的四重局限", [
    ("局限1：仅优化hidden空间", True),
    "不直接约束输出词表分布",
    "",
    ("局限2：忽略层间功能差异", True),
    "中间层hidden vs 末层logits，接口不同但损失相同",
    "",
    ("局限3：不区分量化难度", True),
    "所有层使用相同权重，高kurtosis层未被特殊照顾",
    "",
    ("局限4：无自适应机制", True),
    "无法根据数据分布动态调整优化策略"
])

# ============================================================================
# PART 3: Necessity of Distribution Alignment
# ============================================================================
add_section_divider(prs, "3", "对齐分布的必要性",
                     "为何仅hidden对齐不足")

# Slide 13: Why Distribution Matters
add_two_column_slide(prs, "3.1 为何需要分布对齐",
    "Hidden对齐的局限",
    [
        "优化空间：d维连续空间",
        "几何对齐 ≠ 语义对齐",
        "中间层hidden不直接决定下游任务",
        "逐层MSE可能累积几何误差"
    ],
    "分布对齐的价值",
    [
        "优化空间：V维词表概率分布",
        "直接约束next-token预测",
        "与任务损失函数一致",
        "可能获得更好的任务性能"
    ]
)

# Slide 14: Layer Interface Insight
add_content_slide(prs, "3.2 分层接口的关键洞察", [
    "真实Cascade：L0输出hidden → L1输入 → ... → L35输出 → norm → lm_head → logits",
    "",
    "中间层：下一层读取的是hidden，不是logits！",
    "",
    "强行在中间层做分布KL → 接口错位！",
    "",
    "正确分层原则：",
    "  • 中间层(L0-L34)：hidden对齐（MSE/Huber）",
    "  • 末层(L35)：分布对齐（Band-RKL）"
])

# ============================================================================
# PART 4: RKL Distribution Alignment
# ============================================================================
add_section_divider(prs, "4", "RKL分布对齐",
                     "Band-RKL理论与实验")

# Slide 16: Naive RKL Temptation
add_content_slide(prs, "4.1 Naive RKL的诱惑", [
    "直觉：直接对齐输出分布！",
    "",
    "公式：L = Σ q_i · log(q_i / p_i)",
    "",
    "期望：",
    "  • 直接优化词表空间概率分布",
    "  • 更好地对齐next-token预测",
    "  • 可能提升下游任务性能",
    "",
    "结果：？"
])

# Slide 17: Naive RKL Disaster
add_table_slide(prs, "4.2 Naive RKL的灾难性失败", [
    "方法", "十任务均值", "GSM8K", "BBH", "Δ vs MSE"
], [
    ["MSE", "0.672", "0.885", "0.781", "baseline"],
    ["Naive-RKL", "0.401", "0.023", "0.000", "-27%"],
], col_widths=[2.5, 2.5, 2, 2, 2.5], highlight_rows=[1])

# Slide 18: Naive RKL Four Fatal Flaws
add_content_slide(prs, "4.3 Naive RKL的四个致命缺陷", [
    ("缺陷1：Top-K未归一化", True),
    "Σq_i ≠ 1，不是合法概率分布",
    "",
    ("缺陷2：忽略tail", True),
    "长尾token可\"幻觉\"高概率",
    "",
    ("缺陷3：无界梯度", True),
    "p_i→10⁻⁸时，log(q/p)→∞，梯度爆炸",
    "",
    ("缺陷4：无MSE锚定", True),
    "hidden几何整体偏离FP流形"
])

# Slide 19: Naive RKL Loss Analysis
add_image_with_overlay_slide(prs, "4.4 Naive RKL训练loss异常",
    os.path.join(RESEARCH_0605, "results/figures/naive_layer_loss.png"),
    "负loss违反KL≥0",
    "35/36层的训练loss为负（违反KL≥0）：\n\n"
    "• 优化器将负值当作\"奖励\"持续压低\n\n"
    "• 全36层全部收敛到负值区域\n\n"
    "• 不是量化精度问题，是目标函数定义错误"
)

# Slide 20: Downstream Collapse
add_image_with_overlay_slide(prs, "4.5 下游任务崩塌",
    os.path.join(RESEARCH_0605, "results/figures/naive_downstream_compare.png"),
    "GSM8K/BBH近乎归零",
    "推理密集型任务最严重：\n\n"
    "• GSM8K: 0.885 → 0.023 (-86%)\n\n"
    "• BBH: 0.781 → 0.000 (-78%)\n\n"
    "• 十任务均值从0.672跌至0.401\n\n"
    "• 知识类任务(MMLU)相对温和(-12%)"
)

# Slide 21: Band-RKL Solution
add_formula_slide(prs, "4.6 Band-RKL核心修正",
    [
        ("Band投影", "将全词表KL截断为(K+1)维"),
        ("", "p̃_i = p_πi, p̃_{K+1} = 1 - Σp_πi"),
        ("", "q̃_i = q_πi, q̃_{K+1} = 1 - Σq_πi"),
        ("Band-RKL", "L = KL(q̃ || p̃) = Σ q̃_i · log(q̃_i/p̃_i)"),
        ("", "归一化到单纯形上，Σp̃_i = 1"),
    ],
    [
        "KL(q̃||p̃) ≥ 0，梯度语义明确",
        "保留FP排序的头部质量",
        "尾部tail bucket约束总概率质量",
        "是全词表KL的一致截断",
        "训练loss全程非负"
    ]
)

# Slide 22: Band-RKL Fix Results
add_table_slide(prs, "4.7 Band-RKL修复效果", [
    "指标", "Naive-RKL", "Band-RKL", "MSE"
], [
    ["负loss层数", "35/36", "0/36", "0/36"],
    ["十任务均值", "0.401", "0.662", "0.672"],
    ["Δ vs MSE", "-27%", "-0.9%", "baseline"],
], col_widths=[3, 2.5, 2.5, 2.5], highlight_rows=[1, 2])

# Slide 23: Band-RKL Method Variants
add_table_slide(prs, "4.8 Band-RKL变体对比", [
    "方法", "十任务均值", "gsm8k", "bbh", "Δ vs MSE"
], [
    ["W4-MSE", "0.6718", "0.8848", "0.7807", "baseline"],
    ["Band-RKL", "0.6625", "0.8848", "0.7521", "-0.93%"],
    ["Band-RKL(lr×0.25)", "0.6627", "0.8764", "0.7481", "-0.91%"],
    ["Band-RKL(rel-p)", "0.6636", "0.8779", "0.7655", "-0.82%"],
    ["MSE+Band-RKL", "0.6658", "0.8643", "0.7710", "-0.60%"],
], col_widths=[3, 2, 2, 2, 2])

# ============================================================================
# PART 5: LOQ Layer-wise Quantization
# ============================================================================
add_section_divider(prs, "5", "LOQ分层对齐",
                     "分层接口与Huber损失")

# Slide 25: LOQ Layer Interface Insight
add_content_slide(prs, "5.1 分层接口：关键洞察", [
    "核心问题：全36层都算Band-KL，中间层也经lm_head投影",
    "",
    "真实cascade：L0→L1→...→L35→norm→lm_head→logits",
    "",
    "中间层：下一层读的是hidden，不是logits！",
    "",
    "强行在中间层做分布KL → 接口错位",
    "",
    "解决方案：分层优化",
    "  • 中间层L0-L34：hidden对齐（MSE/Huber）",
    "  • 末层L35：分布对齐（Band-RKL）"
])

# Slide 26: Huber Loss
add_formula_slide(prs, "5.2 Huber损失函数",
    [
        ("定义", "ℓ_δ(r) = {½r², |r|≤δ; δ(|r|-½δ), |r|>δ}"),
        ("", "δ=1.0 控制二次/线性切换点"),
        ("", "逐维平均：L = (1/d)·Σ ℓ_δ(r_i)"),
        ("为什么有效", "|r|≤δ: 0.5r² 精细对齐（小误差）"),
        ("", "|r|>δ: δ(|r|-0.5δ) 梯度饱和（大误差）"),
    ],
    [
        "MSE对outlier梯度无界（∝r²）",
        "Huber在|r|>δ时梯度饱和（=±δ）",
        "避免少数极端维度主导梯度",
        "深层误差累积时尤为重要",
        "保护bulk维度的精细对齐"
    ]
)

# Slide 27: Huber vs MSE Chart
add_image_with_overlay_slide(prs, "5.3 Huber vs MSE对比分析",
    os.path.join(RESEARCH_0609, "results/figures/report_huber_vs_mse.png"),
    "Huber优于MSE",
    "逐维损失与梯度对比：\n\n"
    "(a) 损失形状：Huber在|r|>δ时线性而非二次\n\n"
    "(b) 梯度：Huber梯度饱和，MSE无界放大\n\n"
    "(c) 维度贡献：Huber封顶outlier，保护bulk"
)

# Slide 28: LOQ Method Design
add_content_slide(prs, "5.4 LOQ完整方法设计", [
    ("中间层 L0-L34：Huber损失", True),
    "  • δ=1.0控制二次/线性切换",
    "  • 避免outlier主导梯度",
    "  • 深层误差累积时尤为重要",
    "",
    ("末层 L35：Band-RKL + Forward-KL", True),
    "  • 经norm→lm_head投影到词表分布",
    "  • KL(q̃||p̃) + 0.1·KL(p̃||q̃)",
    "  • 双向KL：mode-seeking + mode-covering",
    "  • 只在最后一层约束分布"
])

# Slide 29: LOQ L35 Distribution
add_image_with_overlay_slide(prs, "5.5 LOQ L35输出分布曲线",
    os.path.join(RESEARCH_0609, "results/figures/report_l35_output_curves.png"),
    "L35 overlap大幅改善",
    "五组方法在L35的分布曲线：\n\n"
    "• FP参考曲线：rank-1概率最高，快速衰减\n\n"
    "• LOQ(Huber+Band): overlap=0.902 (+2.1%)\n\n"
    "• 仅中间Huber: overlap=0.896 (+1.5%)\n\n"
    "• 仅末层RKL: overlap=0.889 (+0.8%)\n\n"
    "• W4-MSE: overlap=0.881 (baseline)"
)

# Slide 30: LOQ Results
add_table_slide(prs, "5.6 LOQ实验结果（Pile校准）", [
    "方法", "7任务均值", "GSM8K", "BBH", "Gap vs FP"
], [
    ["FP", "0.6544", "0.8825", "0.7963", "—"],
    ["W4-MSE", "0.6457", "0.8757", "0.7853", "+0.87%"],
    ["仅末层RKL", "0.6456", "0.8999", "0.7721", "+0.87%"],
    ["仅中间Huber", "0.6405", "0.8681", "0.7802", "+1.38%"],
    ["LOQ(Huber+Band)", "0.6406", "0.8757", "0.7767", "+1.38%"],
], col_widths=[2.5, 2, 2, 2, 2])

# Slide 31: LOQ Observations
add_content_slide(prs, "5.7 LOQ观察与发现", [
    ("分布vs下游的trade-off", True),
    "L35 overlap大幅改善：0.881 → 0.902 (+2.1%)",
    "但下游7任务：分布改善但任务分数持平",
    "",
    ("关键发现", True),
    "LOQ在GSM8K校准下优于MSE：+0.4%",
    "末层RKL对数学域有益",
    "",
    ("新问题浮现", True),
    "域内表现与MSE接近，但未超越",
    "需要\"因层施策\"的自适应策略"
])

# ============================================================================
# PART 6: Adaptive Alignment - LALW+ALS
# ============================================================================
add_section_divider(prs, "6", "自适应对齐",
                     "LALW+ALS双重自适应")

# Slide 33: Layer Difficulty Discovery
add_image_with_overlay_slide(prs, "6.1 新发现：层间难度差异",
    os.path.join(RESEARCH_0612, "results/figures/layer_weight_stats.png"),
    "Kurtosis跨3个数量级",
    "Qwen3-8B的36层kurtosis分析：\n\n"
    "• Kurtosis范围：29 ~ 34,772 (跨3个数量级)\n\n"
    "• 高峰度层：L0, L33, L34, L35（首尾层）\n\n"
    "• 高峰度 = 分布尾部更重 = outlier更难量化\n\n"
    "• ALS自动分割：18层Huber / 18层MSE"
)

# Slide 34: LALW Method
add_two_column_slide(prs, "6.2 LALW：层自适应损失加权",
    "核心公式",
    [
        "α_l = d_l / d̄",
        "d_l = (κ_l/κ̄) · (1 + 0.5·r_l/r̄)",
        "κ_l: 层l的kurtosis",
        "r_l: 层l的outlier ratio"
    ],
    "设计动机",
    [
        "高难度层获得更大权重",
        "照顾首尾outlier密集层",
        "LALW同时考虑outlier幅度和占比",
        "以kurtosis为主、outlier ratio为辅"
    ]
)

# Slide 35: ALS Method
add_two_column_slide(prs, "6.3 ALS：自适应损失选择",
    "选择规则",
    [
        "κ_l > τ (median=84.52) → Huber",
        "κ_l ≤ τ → MSE",
        "无手工阈值设计",
        "自动将模型分为两组"
    ],
    "理论依据",
    [
        "高kurtosis：尾部更重，outlier主导梯度",
        "Huber：梯度饱和保护bulk维度",
        "低kurtosis：分布接近正态，MSE足够",
        "数据驱动的自动分割"
    ]
)

# Slide 36: LALW+ALS Overview
add_image_with_overlay_slide(prs, "6.4 LALW+ALS完整框架",
    os.path.join(RESEARCH_0612, "results/figures/adaptive_methods_overview.png"),
    "双重自适应机制",
    "自适应方法原理图：\n\n"
    "(a) 逐层kurtosis分布（对数刻度）\n\n"
    "(b) LALW自适应权重（基于d_l）\n\n"
    "(c) MSE vs Huber损失函数对比\n\n"
    "(d) ALS阈值选择（中位数=84.5）"
)

# Slide 37: LALW+ALS Full Method
add_content_slide(prs, "6.5 LALW+ALS完整方法", [
    ("中间层 L0-L34：", True),
    "  • 根据kurtosis选择MSE或Huber（ALS）",
    "  • 根据难度分数加权损失（LALW）",
    "  • Huber层处理outlier主导梯度问题",
    "",
    ("末层 L35：", True),
    "  • Band-RKL + 0.1 × forward-KL",
    "  • 经RMSNorm + lm_head投影到词表分布",
    "",
    ("控制变量：", True),
    "  • lr: 0.005, scheduler: cosine, η_min=5%"
])

# Slide 38: Pile Results
add_image_with_overlay_slide(prs, "6.6 域内结果（Pile-10k校准）",
    os.path.join(RESEARCH_0612, "results/figures/eval_gap_comparison_pile.png"),
    "LALW+ALS域内最优",
    "7任务均值对比：\n\n"
    "• LALW+ALS: 0.6461, gap +0.83%\n\n"
    "• W4-MSE: 0.6457, gap +0.87%\n\n"
    "• 首次超越MSE！\n\n"
    "• GSM8K: 0.8810 (gap仅0.15%)\n\n"
    "• ARC: 0.5725 (超过FP基线)"
)

# Slide 39: Arabic OOD Results
add_image_with_overlay_slide(prs, "6.7 数据偏移鲁棒性（Arabic校准）",
    os.path.join(RESEARCH_0612, "results/figures/eval_gap_comparison_arabic.png"),
    "显著缓解跨语言偏移退化",
    "关键任务gap对比：\n\n"
    "• AGIEval: MSE +2.43% → LALW +1.29%\n\n"
    "• BBH: MSE +2.72% → LALW +2.96%\n\n"
    "• ARC: MSE +2.30% → LALW +1.88%\n\n"
    "• 7任务均值: MSE +2.45% → LALW +0.94%"
)

# Slide 40: Hard Task Results
add_table_slide(prs, "6.8 困难任务验证（HumanEval Plus）", [
    "校准集", "FP", "MSE", "LOQ", "LALW+ALS"
], [
    ["Pile(域内)", "0.5976", "0.5122", "0.6159", "0.6037"],
    ["Arabic(偏移)", "0.5976", "0.5305", "0.6220", "0.6220"],
    ["GSM8K(偏移)", "0.5976", "0.5549", "0.5915", "0.6159"],
], col_widths=[2, 1.8, 1.8, 1.8, 1.8])

# Slide 41: Hard Task Analysis
add_content_slide(prs, "6.9 困难任务分析", [
    ("HumanEval Plus（代码生成）", True),
    "MSE在所有校准集上严重退化（+7%~+14%）",
    "LALW+ALS在所有校准集上达到或超过FP水平",
    "代码生成对量化噪声极其敏感",
    "",
    ("关键发现", True),
    "自适应加权：保护关键层的量化精度",
    "对数据偏移完全鲁棒（gap为负）",
    "证明了自适应策略的核心价值"
])

# Slide 42: Arabic Detailed Results
add_table_slide(prs, "6.10 Arabic校准详细对比", [
    "任务", "FP", "W4-MSE Gap", "LALW+ALS Gap", "缓解"
], [
    ["AGIEval", "0.5693", "+2.43%", "+1.29%", "-1.14%"],
    ["BBH", "0.7963", "+2.72%", "+2.96%", "—"],
    ["ARC", "0.5648", "+2.30%", "+1.88%", "-0.42%"],
    ["7任务均值", "0.6544", "+2.45%", "+0.94%", "-1.51%"],
], col_widths=[2.5, 2, 2.5, 2.5, 2])

# ============================================================================
# PART 7: Complete Evolution Path
# ============================================================================
add_section_divider(prs, "7", "完整技术演进路径",
                     "从诊断到自适应")

# Slide 44: Evolution Timeline
add_timeline_slide(prs, "7.1 完整技术演进", [
    ("0525", "MSE", "基线方法", COLOR_PRIMARY),
    ("0530", "发现问题", "分布≠任务", COLOR_SECONDARY),
    ("0601", "Naive RKL", "灾难失败", COLOR_ACCENT),
    ("0605", "Band-RKL", "修复负loss", COLOR_SECONDARY),
    ("0608", "分层接口", "LOQ方法", COLOR_SECONDARY),
    ("0612", "LALW+ALS", "双重自适应", COLOR_SUCCESS),
])

# Slide 45: Complete Path
add_content_slide(prs, "7.2 完整演进路径详解", [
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

# Slide 46: Core Contributions
add_content_slide(prs, "7.3 核心贡献总结", [
    ("Band-RKL：合法KL散度", True),
    "归一化、tail约束、梯度语义明确",
    "",
    ("分层接口：中间层hidden vs 末层分布", True),
    "接口对齐原则",
    "",
    ("Huber损失：梯度饱和", True),
    "保护bulk维度，避免outlier主导",
    "",
    ("LALW：层间量化难度加权", True),
    "根据kurtosis自适应调整",
    "",
    ("ALS：无参自动损失选择", True),
    "数据驱动的MSE/Huber分割"
])

# ============================================================================
# PART 8: SimSelect-LOQ Extension
# ============================================================================
add_section_divider(prs, "8", "SimSelect-LOQ扩展",
                     "基于hidden-state相似度的层选择")

# Slide 48: SimSelect Motivation
add_content_slide(prs, "8.1 SimSelect动机", [
    ("问题：LOQ只对末层L35施加分布监督", True),
    "忽略层间的语义耦合",
    "",
    ("观察：某些中间层的post-residual hidden", True),
    "在方向上已与末层输出接近",
    "形成一个\"输出语义簇\"",
    "",
    ("假设", True),
    "对这些层，hidden对齐不如词表分布对齐更契合其功能"
])

# Slide 49: SimSelect Method
add_two_column_slide(prs, "8.2 SimSelect-LOQ方法",
    "Hidden-state相似度分析",
    [
        "计算每个block输出与L35输出的余弦相似度",
        "pile-10k: L34=0.905, L33=0.843",
        "Arabic: L34=0.774, L33=0.706",
        "选择top-2相似层加入Band监督"
    ],
    "层选择结果",
    [
        "三个校准集top-2一致：{L33, L34}",
        "构成稳定的\"输出语义簇\"",
        "Band层集：B = {L33, L34, L35}",
        "其余中间层保持LALW+ALS"
    ]
)

# ============================================================================
# PART 9: Conclusions
# ============================================================================
add_section_divider(prs, "9", "结语与展望", "")

# Slide 51: Key Insights
add_content_slide(prs, "9.1 核心洞察", [
    ("洞察1：量化误差不是uniform的", True),
    "不同层的量化难度差异巨大（kurtosis跨3个数量级）",
    "",
    ("洞察2：不同层有不同功能接口", True),
    "中间层hidden传递 vs 末层分布输出",
    "",
    ("洞察3：需要\"因层施策\"的自适应优化", True),
    "根据层特征动态调整损失函数和权重",
    "",
    ("洞察4：数据驱动+结构感知", True),
    "从诊断出发，以实验验证，以理论支撑"
])

# Slide 52: Recommended Configuration
add_content_slide(prs, "9.2 推荐实践配置", [
    ("LALW+ALS配置：", True),
    "",
    "中间层：",
    "  • 损失：Huber if kurtosis > median else MSE",
    "  • 权重：kurtosis_based × (1 + 0.5 × outlier_ratio)",
    "  • lr: 0.005, scheduler: cosine, η_min=5%",
    "",
    "末层：",
    "  • 损失：Band-RKL + 0.1 × forward-KL",
    "  • lr: 0.0025"
])

# Slide 53: Future Directions
add_two_column_slide(prs, "9.3 未来方向",
    "理论方向",
    [
        "更精细的层分组策略",
        "动态调整vs静态配置的权衡",
        "理论保证的损失函数设计",
        "与其他量化方法的结合"
    ],
    "实践方向",
    [
        "扩展到更大模型(Qwen3-14B等)",
        "W4A8等更激进量化方案",
        "任务特定的校准策略",
        "与蒸馏/剪枝的联合优化"
    ]
)

# ============================================================================
# Final Slide: Thank You
# ============================================================================
add_gradient_title_slide(prs,
    "谢谢！",
    "Questions & Discussion",
    "RKD量化优化探索历程 | 2026")

# Save presentation
output_path = os.path.join(BASE_DIR, "RKD_Quantization_Journey_Complete.pptx")
prs.save(output_path)
print(f"PPT saved to: {output_path}")
print(f"Total slides: {len(prs.slides)}")
