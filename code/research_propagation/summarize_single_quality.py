"""Compare one frozen candidate lane with its anchor and write a report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    anchor_root = args.anchor_root.resolve()
    names = ("wikitext2_ppl_full.json", "c4_ppl_128x2048.json", "six_tasks_full.json", "effective_bitwidth.json")
    aw, ac, ax, ab = [load(anchor_root / name) for name in names]
    rw, rc, rx, rb = [load(run / "dcep" / name) for name in names]
    wiki_a, c4_a, macro_a = float(aw["perplexity"]), float(ac["perplexity"]), float(ax["macro_average_accuracy"])
    wiki_r, c4_r, macro_r = float(rw["perplexity"]), float(rc["perplexity"]), float(rx["macro_average_accuracy"])
    bpw_a = float(ab["packed_checkpoint"]["effective_average_bits"])
    bpw_r = float(rb["packed_checkpoint"]["effective_average_bits"])
    summary = {
        "anchor": {"wiki_ppl": wiki_a, "c4_ppl": c4_a, "macro_accuracy": macro_a, "effective_bits": bpw_a},
        "dcep_block35": {"wiki_ppl": wiki_r, "c4_ppl": c4_r, "macro_accuracy": macro_r, "effective_bits": bpw_r},
        "delta": {
            "wiki_relative_percent": 100 * (wiki_r / wiki_a - 1),
            "c4_relative_percent": 100 * (c4_r / c4_a - 1),
            "macro_delta_pp": 100 * (macro_r - macro_a),
            "effective_bits_gap": bpw_r - bpw_a,
        },
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        f"""# DCEP-Sketch Qwen3-14B block-35 质量试验

## 实验目的

Gate-0 在 Qwen3-14B train fold 上选出 block 35。本轮只训练并评估这个冻结 top-1 候选，判断是否值得扩展到 K=6；不做种子消融，不把结果称为 SOTA。

## 方法与配置

- 源模型：`/data01/datasets/Qwen3-14B`；锚点：AutoRound W3/G128。
- 冻结选择：DCEP-Sketch Gate-0，`[35]`，selection 与 hash manifest 在训练前写入。
- 候选：LOQ + SignSGD，Pile-10k，32×2048，50 steps，seed=42，W3/G128，QDQ displacement 0.1。
- 评估：WikiText-2 test（seqlen=2048）、C4 validation 128×2048、lm_eval 六任务、有效平均位宽。

## 结果

| 指标 | AutoRound anchor | DCEP block 35 | DCEP−anchor |
|---|---:|---:|---:|
| WikiText-2 PPL | {wiki_a:.6f} | {wiki_r:.6f} | {summary['delta']['wiki_relative_percent']:.3f}% |
| C4 PPL | {c4_a:.6f} | {c4_r:.6f} | {summary['delta']['c4_relative_percent']:.3f}% |
| 六任务 macro | {100*macro_a:.4f}% | {100*macro_r:.4f}% | {summary['delta']['macro_delta_pp']:.3f} pp |
| 有效平均位宽 | {bpw_a:.6f} | {bpw_r:.6f} | {summary['delta']['effective_bits_gap']:.6f} |

## 解释边界

这是单模型、单候选的质量试验；它只能判断 DCEP top-1 是否值得扩展，不能证明 K=6 组合、跨模型泛化或论文级 SOTA。完整原始结果在 `{run}`，选择冻结证据为 `manifest.json`、`dcep/selection.json` 与 `frozen_selection_manifest.json`。
""",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
