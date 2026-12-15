#!/usr/bin/env python3
"""Re-evaluate an existing Qwen3-32B SPCR checkpoint under pinned lm-eval 0.4.4."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RUNTIME_CODE = RUNTIME / "code"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run(command: list[str], *, cwd: Path) -> None:
    print("command=", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def write_report(path: Path, *, args: argparse.Namespace, result: dict | None, status: str) -> None:
    tasks = "ARC-C, ARC-E, HellaSwag, LAMBADA, PIQA, WinoGrande"
    score_rows = [
        "| 指标 | 结果 |",
        "|---|---:|",
    ]
    if result is None:
        score_rows.extend(
            [
                "| 六任务宏平均准确率 | 待实验 |",
                "| WikiText-2 test PPL | 待实验 |",
                "| C4 validation PPL（128×2048） | 待实验 |",
                "| 有效平均位宽 | 待实验 |",
            ]
        )
    else:
        score_rows.extend(
            [
                f"| 六任务宏平均准确率 | {100 * result['six_task_macro']:.4f}% |",
                f"| WikiText-2 test PPL | {result['wikitext2_ppl']:.6f} |",
                f"| C4 validation PPL（128×2048） | {result['c4_ppl_128x2048']:.6f} |",
                f"| 有效平均位宽 | {result['effective_average_bits']:.6f} |",
            ]
        )
    rows = [
        "# Qwen3-32B SPCR 六任务准确率协议校正报告",
        "",
        "## 实验目的",
        "",
        "对既有 Qwen3-32B SPCR 最终检查点按仓库实验协议重新执行六任务准确率评测，固定 lm-eval 版本为 0.4.4。该评测用于形成可与锚点逐任务对比的论文结果。",
        "",
        "## 实验原理",
        "",
        "模型、CIRS 接受块与已完成的困惑度评测保持来自同一冻结候选。只重新运行准确率任务，任务配置由 lm-eval 0.4.4 提供，数据集使用本机缓存；评测输出记录版本、各任务主指标、样本数和宏平均。已有 0.4.12 部分结果仅作为旧协议日志保留，不并入本次汇总。",
        "",
        "## 实验步骤",
        "",
        "1. 校验原始质量目录中的最终模型、CIRS 接受块、组合清单及 WikiText-2/C4 PPL 文件。",
        "2. 用 lm-eval 0.4.4 运行六项准确率任务并保存逐样本输出。",
        "3. 校验六项任务均完成且版本元数据为 0.4.4；随后审计实际 checkpoint 平均位宽。",
        "4. 汇总结果与文件路径，生成本报告。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        f"| 模型 | Qwen3-32B SPCR；候选 `{args.lane}` |",
        "| 锚点 | AutoRound W3A16/G128 |",
        "| 数据集 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；另复用同一冻结模型的 WikiText-2/C4 PPL |",
        f"| 评测工具 | lm-eval {result['lm_eval_version'] if result else '0.4.4'}；batch size={args.batch_size}；dtype=bfloat16 |",
        f"| GPU | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '未设置')}；device-map=auto；每卡上限={args.max_memory_per_gpu} |",
        "| 量化配置 | W3A16/G128；packed checkpoint |",
        f"| 状态 | {status} |",
        "",
        "## 实验结果",
        "",
        *score_rows,
        "",
        "## 产物位置",
        "",
        f"- 结果目录：`{result['result_dir'] if result else args.result_dir}`",
        f"- 六任务明细：`{result['six_task_result'] if result else '运行后生成'}`",
        f"- 汇总 JSON：`{result['summary_path'] if result else '运行后生成'}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--max-memory-per-gpu", default="24GiB")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    args.candidate_dir = args.candidate_dir.resolve()

    quality_run_dir = args.candidate_dir / "quality"
    source_run_dir = args.candidate_dir / "run"
    previous_quality = quality_run_dir / "quality"
    final_dir = previous_quality / "final"
    model = final_dir / "model"
    required = [
        model / "config.json",
        model / "model.safetensors.index.json",
        previous_quality / "cirs_selection" / f"{args.lane}_selection.json",
        final_dir / "composition_manifest.json",
        final_dir / "wikitext2_ppl_full.json",
        final_dir / "c4_ppl_128x2048.json",
        source_run_dir / "exact" / args.lane / "result_summary.json",
        source_run_dir / "frozen" / "freeze_manifest.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing checkpoint or completed quality artifact(s):\n" + "\n".join(missing))

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    result_dir = quality_run_dir / f"rescore_lm_eval_0_4_4_{stamp}"
    result_dir.mkdir(parents=True, exist_ok=False)
    args.result_dir = result_dir
    report_path = PROJECT / "report" / f"{args.lane}_lm_eval_0_4_4_{stamp}.md"
    write_report(report_path, args=args, result=None, status="运行中")

    try:
        evaluator = RUNTIME_CODE / "research_propagation/evaluate_six_tasks.py"
        six_task_result = result_dir / "six_tasks_full.json"
        samples_dir = result_dir / "samples"
        run(
            [
                str(PYTHON),
                "-u",
                str(evaluator),
                "--model",
                str(model),
                "--model-key",
                args.model_key,
                "--output",
                str(six_task_result),
                "--samples-dir",
                str(samples_dir),
                "--device",
                "cuda:0",
                "--device-map",
                "auto",
                "--max-memory-per-gpu",
                args.max_memory_per_gpu,
                "--batch-size",
                str(args.batch_size),
                "--dtype",
                "bfloat16",
                "--trust-remote-code",
            ],
            cwd=RUNTIME,
        )
        six = read_json(six_task_result)
        if six.get("lm_eval_version") != "0.4.4" or six.get("complete") is not True or six.get("completed_tasks") != 6:
            raise RuntimeError(
                "invalid six-task result: "
                f"version={six.get('lm_eval_version')!r}, complete={six.get('complete')!r}, "
                f"completed_tasks={six.get('completed_tasks')!r}"
            )

        bitwidth_path = result_dir / "effective_bitwidth.json"
        run(
            [
                str(PYTHON),
                "code/public_baselines/audit_effective_bitwidth.py",
                "--reference-model",
                str(args.source),
                "--packed-model",
                str(model),
                "--method",
                f"Qwen3-32B-SPCR-{args.lane}-W3A16-G128",
                "--bits",
                "3",
                "--group-size",
                "128",
                "--scale-bits",
                "16",
                "--zero-bits",
                "3",
                "--residual-bits",
                "16",
                "--output",
                str(bitwidth_path),
            ],
            cwd=PROJECT,
        )
        bits = read_json(bitwidth_path)
        bitwidth = bits.get("packed_checkpoint") or bits.get("algorithmic")
        if not isinstance(bitwidth, dict) or "effective_average_bits" not in bitwidth:
            raise RuntimeError("effective bitwidth audit did not emit an average bitwidth")

        selection = read_json(previous_quality / "cirs_selection" / f"{args.lane}_selection.json")
        composition = read_json(final_dir / "composition_manifest.json")
        source_summary = read_json(source_run_dir / "exact" / args.lane / "result_summary.json")
        freeze = read_json(source_run_dir / "frozen" / "freeze_manifest.json")
        wiki = read_json(final_dir / "wikitext2_ppl_full.json")
        c4 = read_json(final_dir / "c4_ppl_128x2048.json")
        summary = {
            "method": "RAUBA-SPCR-fused-topk-band-v1",
            "pipeline_method": "RAUBA-SPCR-fused-topk-band-v1",
            "selector_method": source_summary.get("selector_method", source_summary.get("method")),
            "lane": args.lane,
            "model": str(model),
            "status": "complete",
            "accepted_blocks": sorted(int(block) for block in selection.get("accepted_blocks", [])),
            "cirs_formal_accepted_blocks": sorted(int(block) for block in selection.get("accepted_blocks", [])),
            "source_run_dir": str(source_run_dir),
            "source_exact_probe": str((source_run_dir / "exact" / args.lane / "probe.json").resolve()),
            "source_freeze_manifest": str((source_run_dir / "frozen" / "freeze_manifest.json").resolve()),
            "frozen_candidate_blocks": sorted(int(block) for block in freeze.get("frozen_candidate_blocks", [])),
            "exact_selected_blocks": sorted(int(block) for block in source_summary["exact_selected_blocks"]),
            "quality_metrics_run": True,
            "historical_quality_reuse": False,
            "quality_metric_provenance": {
                "six_task_accuracy": str(six_task_result.resolve()),
                "lm_eval_version": six["lm_eval_version"],
                "wikitext2_ppl": str((final_dir / "wikitext2_ppl_full.json").resolve()),
                "c4_ppl_128x2048": str((final_dir / "c4_ppl_128x2048.json").resolve()),
            },
            "quality_metrics_used_for_selection": False,
            "wikitext2_ppl": wiki["perplexity"],
            "c4_ppl_128x2048": c4["perplexity"],
            "six_task_macro": six["macro_average_accuracy"],
            "lm_eval_version": six["lm_eval_version"],
            "task_metrics": six["task_metrics"],
            "effective_average_bits": bitwidth["effective_average_bits"],
            "effective_bitwidth_basis": "measured_packed_payload",
            "anchor_representation": "packed",
            "composition_audit": {
                "replaced_tensors": composition.get("replaced_tensors"),
                "replaced_payload_bytes": composition.get("replaced_payload_bytes"),
                "accepted_block_index_entries": None,
                "patch_shard": composition.get("patch_shard"),
            },
            "final_dir": str(final_dir.resolve()),
            "result_dir": str(result_dir.resolve()),
            "recorded_at_unix": time.time(),
        }
        summary_path = result_dir / "result_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (result_dir / "COMPLETED.txt").write_text(
            f"completed_at={datetime.now().astimezone().isoformat()}\nlm_eval_version=0.4.4\n",
            encoding="utf-8",
        )
        write_report(report_path, args=args, result=summary, status="完成")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    except BaseException as exc:
        (result_dir / "FAILED.txt").write_text(
            f"failed_at={datetime.now().astimezone().isoformat()}\n{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )
        write_report(report_path, args=args, result=None, status=f"失败：{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
