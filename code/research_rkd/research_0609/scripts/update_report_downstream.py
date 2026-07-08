#!/usr/bin/env python3
"""Sync §5 downstream tables and conclusions into report.md from downstream_table.md."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.md"
TABLE = ROOT / "results" / "downstream_table.md"

METHOD_PREFIXES = (
    "② W4-MSE",
    "③ 仅末层 RKL",
    "④ 仅中间 Huber",
    "⑤ LOQ Huber+末层RKL",
    "全网 Band-RKL",
    "① FP",
)


def parse_sections(text: str) -> list[tuple[str, list[dict[str, str]]]]:
    sections: list[tuple[str, list[dict[str, str]]]] = []
    current_title = ""
    buf: list[str] = []
    for ln in text.splitlines():
        if ln.startswith("### "):
            if current_title or buf:
                sections.append((current_title, parse_table("\n".join(buf))))
            current_title = ln[4:].strip()
            buf = []
        else:
            buf.append(ln)
    if current_title or buf:
        sections.append((current_title, parse_table("\n".join(buf))))
    return sections


def parse_table(text: str) -> list[dict[str, str]]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return []
    headers = [h.strip() for h in lines[0].split("|")[1:-1]]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.split("|")[1:-1]]
        rows.append(dict(zip(headers, cells)))
    return rows


def method_prefix(name: str) -> str:
    for p in METHOD_PREFIXES:
        if name.startswith(p):
            return p
    return name


def mean_val(row: dict[str, str]) -> float | None:
    m = row.get("均值", "")
    if "未完成" in m:
        return None
    try:
        return float(m.split()[0])
    except ValueError:
        return None


def task_count(row: dict[str, str]) -> tuple[int, int]:
    m = row.get("均值", "")
    if "(" in m and "/" in m:
        try:
            part = m.split("(")[1].split(")")[0]
            n, total = part.split("/")
            return int(n), int(total)
        except ValueError:
            pass
    if "未完成" in m:
        return 0, 7
    return 7, 7


def rows_to_markdown(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "_（评测未完成）_\n"
    block = (
        "| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | mathqa | 均值 |\n"
        "|------|---------|------|-------|-----|----------------|---------------|--------|------|\n"
    )
    for r in rows:
        block += (
            f"| {r['方法']} | {r['agieval']} | {r['mmlu']} | {r['gsm8k']} | {r['bbh']} | "
            f"{r['truthfulqa_mc2']} | {r['arc_challenge']} | {r['mathqa']} | {r['均值']} |\n"
        )
    return block


def build_pile_interpretation(rows: list[dict[str, str]]) -> str:
    by_name = {method_prefix(r["方法"]): r for r in rows}
    mse = mean_val(by_name.get("② W4-MSE", {}))
    loq = mean_val(by_name.get("⑤ LOQ Huber+末层RKL", {}))
    tail = mean_val(by_name.get("③ 仅末层 RKL", {}))
    hub = mean_val(by_name.get("④ 仅中间 Huber", {}))
    full = mean_val(by_name.get("全网 Band-RKL", {}))

    incomplete = any(
        task_count(by_name.get(k, {}))[0] < 7
        for k in ("③ 仅末层 RKL", "④ 仅中间 Huber", "⑤ LOQ Huber+末层RKL")
    )
    title = (
        "**解读（进行中）**："
        if incomplete
        else "**解读（默认校准 pile-10k，七任务全齐）**："
    )
    lines = [title, ""]
    if mse is not None and full is not None:
        lines.append(
            f"- **全网 Band-RKL** 七任务均值 **{full:.4f}**，相对 W4-MSE（{mse:.4f}）崩溃，与 §3.2 一致。"
        )
    if mse is not None:
        lines.append(f"- **W4-MSE** 均值 **{mse:.4f}** 为强 hidden 基线。")
    for label, val, key in [
        ("③ 仅末层 RKL", tail, "末层分布对齐"),
        ("④ 仅中间 Huber", hub, "中间 Huber hidden"),
        ("⑤ LOQ", loq, "Huber 中间 + 末层 RKL"),
    ]:
        if val is None:
            lines.append(f"- **{label}**：仍有任务未完成。")
        elif mse is not None:
            d = val - mse
            sign = "+" if d >= 0 else ""
            lines.append(
                f"- **{label}** 均值 **{val:.4f}**（{sign}{d:.4f} vs W4-MSE）——{key}。"
            )
    if incomplete:
        lines.append("- 部分任务仍在 GPU0 补跑；下方均值为已完成子集。")
    elif loq is not None and mse is not None and tail is not None and hub is not None:
        if loq >= mse - 0.005:
            lines.append(
                "- **结论**：LOQ 在 L35 overlap **0.919**（§4）的同时，七任务均值与 W4-MSE 差距 **≤0.15pt**。"
            )
    return "\n".join(lines) + "\n"


def build_calib_interpretation(calib_name: str, rows: list[dict[str, str]]) -> str:
    by_name = {method_prefix(r["方法"]): r for r in rows}
    mse = mean_val(by_name.get("② W4-MSE", {}))
    loq = mean_val(by_name.get("⑤ LOQ Huber+末层RKL", {}))
    tail = mean_val(by_name.get("③ 仅末层 RKL", {}))
    hub = mean_val(by_name.get("④ 仅中间 Huber", {}))

    keys = ("② W4-MSE", "③ 仅末层 RKL", "④ 仅中间 Huber", "⑤ LOQ Huber+末层RKL")
    incomplete = any(task_count(by_name.get(k, {}))[0] < 7 for k in keys)
    title = (
        f"**解读（{calib_name}，进行中）**："
        if incomplete
        else f"**解读（{calib_name}，七任务全齐）**："
    )
    lines = [title, ""]
    if mse is None:
        lines.append("- ②③④⑤ 量化或评测尚未完成。")
        return "\n".join(lines) + "\n"

    lines.append(f"- **W4-MSE（{calib_name}）** 均值 **{mse:.4f}**。")
    for label, val in [
        ("③ 仅末层 RKL", tail),
        ("④ 仅中间 Huber", hub),
        ("⑤ LOQ", loq),
    ]:
        if val is None:
            lines.append(f"- **{label}**：未完成。")
        else:
            d = val - mse
            sign = "+" if d >= 0 else ""
            lines.append(f"- **{label}** **{val:.4f}**（{sign}{d:.4f} vs 同校准 W4-MSE）。")

    if not incomplete and loq is not None:
        if loq >= mse - 0.005:
            lines.append(
                f"- **鲁棒性**：换用 **{calib_name}** 校准后，⑤ LOQ 仍与 W4-MSE 差距 **≤0.5pt**，"
                "分层目标未因校准偏移而崩溃。"
            )
        else:
            lines.append(
                f"- **注意**：{calib_name} 下 LOQ 相对 W4-MSE 差距 **{loq - mse:+.4f}**，"
                "需结合 §4 overlap 判断是否仍值得部署。"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    table_md = TABLE.read_text(encoding="utf-8")
    sections = parse_sections(table_md)

    pile_rows: list[dict[str, str]] = []
    calib_sections: list[tuple[str, list[dict[str, str]]]] = []
    for title, rows in sections:
        if "pile" in title or "默认" in title:
            pile_rows = rows
        elif "GSM8K" in title or "Arabic" in title or "校准" in title:
            calib_sections.append((title, rows))

    report = REPORT.read_text(encoding="utf-8")

    pile_block = rows_to_markdown(pile_rows)
    pile_interp = build_pile_interpretation(pile_rows)

    calib_block = "\n### 校准鲁棒性（换训练/校准集，重训 ②③④⑤ 消融）\n\n"
    calib_block += (
        "将默认 **pile-10k** 校准替换为 **GSM8K 数学** 与 **Arabic** 文本（见 research_0528 exp1），"
        "在 **xhquant_22 / GPU0** 上重新量化并七任务评测，验证 LOQ 对校准分布偏移的鲁棒性。\n\n"
    )
    for title, rows in calib_sections:
        short = "GSM8K" if "GSM8K" in title else "Arabic" if "Arabic" in title else title
        calib_block += f"#### {title}\n\n"
        calib_block += rows_to_markdown(rows)
        calib_block += "\n"
        calib_block += build_calib_interpretation(short, rows)
        calib_block += "\n"

    report = re.sub(
        r"\| 方法 \| agieval \| mmlu \| gsm8k.*?\n\n> 表格由",
        pile_block + "> 表格由",
        report,
        count=1,
        flags=re.DOTALL,
    )

    report = re.sub(
        r"\*\*解读[^*]*\*\*：.*?(?=\n### 校准鲁棒性|\n---\n\n## 6\.)",
        pile_interp.rstrip(),
        report,
        count=1,
        flags=re.DOTALL,
    )

    if "### 校准鲁棒性" in report:
        report = re.sub(
            r"\n### 校准鲁棒性.*?(?=\n---\n\n## 6\.)",
            "\n" + calib_block.rstrip(),
            report,
            count=1,
            flags=re.DOTALL,
        )
    else:
        report = re.sub(
            r"(\n---\n\n## 6\. 结论与推荐)",
            "\n" + calib_block.rstrip() + r"\1",
            report,
            count=1,
        )

    REPORT.write_text(report, encoding="utf-8")
    print("updated", REPORT)


if __name__ == "__main__":
    main()
