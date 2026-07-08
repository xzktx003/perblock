#!/usr/bin/env python3
"""Sync §3 / §4 distribution numbers from figure JSON into report.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.md"
FIG = ROOT / "results" / "figures"
L35 = FIG / "l35_output_curves_summary.json"
BLOCK = FIG / "blockwise_overlap_summary.json"

L35_LABEL = {
    "w4_mse": "② W4-MSE",
    "full_rkl": "全网 Band-RKL",
    "last_rkl": "③ 仅末层 RKL",
    "mid_huber": "④ 仅中间 Huber",
    "loq": "⑤ LOQ Huber+末层RKL",
}


def load_l35() -> dict[str, float]:
    if not L35.exists():
        return {}
    data = json.loads(L35.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for m in data.get("methods", []):
        out[m["key"]] = float(m["overlap_mean_gate"])
    return out


def load_block_l35() -> dict[str, float]:
    if not BLOCK.exists():
        return {}
    data = json.loads(BLOCK.read_text(encoding="utf-8"))
    layers = {b["block_index"]: b["metrics"] for b in data.get("blocks", [])}
    l35 = layers.get(35, {})
    means: dict[str, float] = {}
    net: dict[str, float] = {}
    for b in data.get("blocks", []):
        for name, met in b.get("metrics", {}).items():
            net.setdefault(name, []).append(float(met["overlap_mean"]))
    for name, vals in net.items():
        means[name] = sum(vals) / len(vals)
    return {
        "w4_mse_net": means.get("w4_mse"),
        "full_rkl_net": means.get("full_band"),
        "w4_mse_l35": float(l35.get("w4_mse", {}).get("overlap_mean", 0)) if l35 else None,
        "full_rkl_l35": float(l35.get("full_band", {}).get("overlap_mean", 0)) if l35 else None,
    }


def patch_section3(report: str, blk: dict) -> str:
    if not blk.get("w4_mse_net"):
        return report
    mse_n, rkl_n = blk["w4_mse_net"], blk["full_rkl_net"]
    mse_l, rkl_l = blk.get("w4_mse_l35"), blk.get("full_rkl_l35")
    if mse_l is None or rkl_l is None:
        return report
    table = (
        "| 方法 | 整网 overlap mean | L35 overlap |\n"
        "|------|-------------------|-------------|\n"
        f"| W4-MSE | {mse_n:.3f} | {mse_l:.3f} |\n"
        f"| 全网 Band-RKL | {rkl_n:.3f} | {rkl_l:.3f} |"
    )
    return re.sub(
        r"\| 方法 \| 整网 overlap mean \| L35 overlap \|.*?\| 全网 Band-RKL \| [^\n]+ \|",
        table,
        report,
        count=1,
        flags=re.DOTALL,
    )


def patch_section4(report: str, l35: dict[str, float]) -> str:
    if not l35 or "w4_mse" not in l35:
        return report
    base = l35["w4_mse"]
    rows = []
    for key in ("w4_mse", "full_rkl", "last_rkl", "mid_huber", "loq"):
        if key not in l35:
            continue
        ov = l35[key]
        delta = ov - base
        label = L35_LABEL[key]
        bold = "**" if key in ("last_rkl", "mid_huber", "loq") else ""
        rows.append(
            f"| {bold}{label}{bold} | {bold}{ov:.3f}{bold} | {delta:+.3f} |"
            if bold
            else f"| {label} | {ov:.3f} | {delta:+.3f} |"
        )
    table = (
        "| 对照组 | L35 overlap | Δ vs W4-MSE |\n"
        "|--------|-------------|-------------|\n" + "\n".join(rows)
    )
    report = re.sub(
        r"\| 对照组 \| L35 overlap \| Δ vs W4-MSE \|.*?(?=\n\n\*\*读图\*\*)",
        table + "\n",
        report,
        count=1,
        flags=re.DOTALL,
    )
    # §4.2 mid huber table
    if "mid_huber" in l35 and "w4_mse" in l35:
        hub = l35["mid_huber"]
        mse = l35["w4_mse"]
        sub = (
            "| 中间层目标（末层=MSE） | L35 overlap |\n"
            "|------------------------|-------------|\n"
            f"| MSE | {mse:.3f} |\n"
            f"| **Huber** | **{hub:.3f}** |"
        )
        report = re.sub(
            r"\| 中间层目标（末层=MSE） \| L35 overlap \|.*?\| \*\*Huber\*\* \| \*\*[\d.]+\*\* \|",
            sub,
            report,
            count=1,
            flags=re.DOTALL,
        )
    return report


def main() -> None:
    report = REPORT.read_text(encoding="utf-8")
    report = patch_section3(report, load_block_l35())
    report = patch_section4(report, load_l35())
    REPORT.write_text(report, encoding="utf-8")
    print("updated figure tables in", REPORT)


if __name__ == "__main__":
    main()
