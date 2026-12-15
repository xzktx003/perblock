"""Write the timestamped BIR-TCAP-Synth result report after quality evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    anchor_root = args.anchor_root.resolve()
    pilot = json.loads((run_dir / "pilot/manifest.json").read_text())
    prefilter = json.loads((run_dir / "pilot/bir_prefilter/selection.json").read_text())
    tcap = json.loads((run_dir / "pilot/tcap_prefilter/probe.json").read_text())
    selection = json.loads((run_dir / "pilot/selection_finite_resolution/tcap_prefilter_selection.json").read_text())
    bir = json.loads(Path(pilot["bir_probe"]).read_text())
    hist = json.loads(Path(pilot["historical_full_probe"]).read_text())
    hist_top4 = [
        int(row["block"])
        for row in sorted(
            hist["summary"],
            key=lambda row: (-float(row["acquisition_score"]), int(row["block"])),
        )[:4]
    ]
    aw = json.loads((anchor_root / "wikitext2_ppl_full.json").read_text())
    ac = json.loads((anchor_root / "c4_ppl_128x2048.json").read_text())
    asix = json.loads((anchor_root / "six_tasks_full.json").read_text())
    ab = json.loads((anchor_root / "effective_bitwidth.json").read_text())
    fw = json.loads((run_dir / "final/wikitext2_ppl_full.json").read_text())
    fc = json.loads((run_dir / "final/c4_ppl_128x2048.json").read_text())
    fsix = json.loads((run_dir / "final/six_tasks_full.json").read_text())
    fb = json.loads((run_dir / "final/effective_bitwidth.json").read_text())
    # Older TCAP probe manifests called this quantity ``w3_wrapped_source_blocks``
    # (the number of blocks actually evaluated), while newer manifests may expose
    # an explicit ``probed_blocks`` list.  Keep the report backward-compatible and
    # derive the count from the canonical audit field when present.
    probed_blocks = tcap["audit"].get("probed_blocks")
    if probed_blocks is None:
        probed_blocks = tcap["audit"].get("w3_wrapped_source_blocks")
    if probed_blocks is None:
        probed_blocks = len(tcap.get("selected_blocks", []))
    if isinstance(probed_blocks, int):
        probed_block_count = probed_blocks
    else:
        probed_block_count = len(probed_blocks)
    cost = {
        "bir_prefilter_seconds": float(bir["elapsed_seconds"]),
        "tcap_shortlist_probe_seconds": float(tcap["cost"]["elapsed_seconds"]),
        "tcap_shortlist_probed_blocks": probed_block_count,
        "full_tcap_reference_probed_blocks": len(hist["summary"]),
        "candidate_parent_models": 0,
        "one_step_candidates_materialized": int(tcap["audit"]["parent_candidates_materialized"]),
    }
    (run_dir / "cost_summary.json").write_text(json.dumps(cost, indent=2) + "\n")
    wiki = 100.0 * (float(fw["perplexity"]) / float(aw["perplexity"]) - 1.0)
    c4 = 100.0 * (float(fc["perplexity"]) / float(ac["perplexity"]) - 1.0)
    macro = 100.0 * (float(fsix["macro_average_accuracy"]) - float(asix["macro_average_accuracy"]))
    bpw = float(fb["packed_checkpoint"]["effective_average_bits"]) - float(ab["packed_checkpoint"]["effective_average_bits"])
    args.report.write_text(
        f"""# BIR-TCAP-Synth Qwen3-14B shortlist cascade result

## 冻结选择与候选成本

- BIR train-only shortlist（20/40）：`{prefilter['selected_blocks']}`。
- TCAP-Synth shortlist top-4：`{tcap['selected_blocks']}`；全层参考 top-4：`{hist_top4}`。
- CIRS accepted blocks：`{selection.get('accepted_blocks', [])}`；选择和 CIRS provenance 在 held-out 前冻结。
- BIR prefilter：{cost['bir_prefilter_seconds']:.4f}s；shortlist TCAP probe：{cost['tcap_shortlist_probe_seconds']:.4f}s；50-step parent models：0；one-step materialized candidates：{cost['one_step_candidates_materialized']}。

## 同位宽完整质量

| 指标 | AutoRound anchor | BIR-TCAP-Synth | 相对变化 |
|---|---:|---:|---:|
| WikiText-2 test PPL | {aw['perplexity']:.6f} | {fw['perplexity']:.6f} | {wiki:+.4f}% |
| C4 validation PPL | {ac['perplexity']:.6f} | {fc['perplexity']:.6f} | {c4:+.4f}% |
| 六任务 macro | {asix['macro_average_accuracy']:.6f} | {fsix['macro_average_accuracy']:.6f} | {macro:+.4f} pp |
| packed effective average bits | {ab['packed_checkpoint']['effective_average_bits']:.6f} | {fb['packed_checkpoint']['effective_average_bits']:.6f} | {bpw:+.6f} |

## 边界

BIR 只负责缩小 TCAP-Synth 的搜索域，不直接决定部署块，也不是损失上界。墙钟成本按实际 probe/CIRS/评测字段报告；20/40 的块比例不直接等同于 2× 加速。
""",
        encoding="utf-8",
    )
    print(json.dumps({"wiki_relative_percent": wiki, "c4_relative_percent": c4, "macro_delta_pp": macro, "bpw_gap": bpw}, indent=2))


if __name__ == "__main__":
    main()
