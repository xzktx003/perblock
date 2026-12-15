#!/usr/bin/env python3
"""Write the timestamped experiment report for a Table 3 deployment run."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--report-root", type=Path)
    args = parser.parse_args()
    benchmark = read_json(args.benchmark)
    config = benchmark.get("run_config", {})
    environment = benchmark.get("environment", {})
    models = benchmark.get("models", [])
    selection = read_json(args.selection) if args.selection and args.selection.is_file() else None

    lines = [
        f"# {args.label} 部署效率实验报告", "",
        "## 实验目的", "",
        "按飞书论文第5.5节部署协议，成对测量当前主表模型锚点与SPCR输出的原生W3推理开销；记录Prefill延迟、KV缓存Decode吞吐及峰值显存。", "",
        "## 实验原理", "",
        "Prefill对固定长度输入执行完整因果语言模型前向并创建KV缓存；Decode在该缓存上执行固定127次前向，首个输出token由Prefill产生。每种工作负载先预热，再以同步墙钟中位数报告计时。有效位宽来自对应checkpoint的独立审计，不由量化配置名推断。", "",
        "## 实验配置", "",
        f"- 状态：`{benchmark.get('status')}`；主机：`{environment.get('hostname')}`。",
        f"- GPU：{environment.get('device_name')}；物理卡：`{environment.get('physical_gpu')}`；数据类型：`{config.get('dtype')}`。",
        f"- Loader：`{config.get('loader')}`；batch：`{config.get('batch_sizes')}`；输入长度：`{config.get('context_lengths')}`；输出token：{config.get('output_tokens')}。",
        f"- 预热/计时次数：{config.get('warmup_iters')}/{config.get('measure_iters')}；工具：`code/research_propagation/benchmark_spcr_deployment_20261012.py`。",
        f"- 原始结果：`{args.benchmark.resolve()}`。",
    ]
    if selection:
        lines.extend([f"- Qwen3-32B参数选择收据：`{args.selection.resolve()}`；{selection.get('selection_rule')}。"])
    lines.extend(["", "## 实验步骤", "",
                  "1. 核对锚点和SPCR checkpoint的架构、原生打包格式、有效位宽审计及接受块集合。",
                  "2. 在指定A100单卡上逐个加载模型，完成batch=1/4与输入512/2048的四种工作负载。",
                  "3. 每种工作负载执行固定预热和计时；保存逐次样本、CUDA峰值内存、模型元数据和peer隔离记录。",
                  "4. 复核配对元数据、工作负载完整性及decode吞吐重算结果。", "",
                  "## 实验结果", "",
                  "| 模型/方法 | 接受块 | 有效位宽(bit/param) | Prefill median(ms) | Decode token/s | 峰值allocated(GiB) |",
                  "|---|---|---:|---:|---:|---:|"])
    for model in models:
        spec = model.get("spec", {})
        workload = next((w for w in model.get("workloads", [])
                         if (w.get("batch_size"), w.get("context_length")) == (1, 2048)), None)
        if workload and workload.get("status") == "complete":
            prefill = f"{workload['timings']['prefill_wall_ms']['median_ms']:.3f}"
            decode = f"{workload['throughput']['decode_tokens_per_second']:.3f}"
            peak = f"{workload['cuda_memory']['peak_allocated_bytes'] / 2**30:.3f}"
        else:
            prefill = decode = peak = "待实验"
        blocks = ",".join(map(str, spec.get("accepted_blocks", []))) or "—"
        lines.append("| " + " | ".join([
            spec.get("label", "未知"), blocks,
            f"{float(spec.get('effective_bitwidth', float('nan'))):.4f}" if spec.get("effective_bitwidth") is not None else "待审计",
            prefill, decode, peak,
        ]) + " |")
    lines.extend(["", "### 完整工作负载", "",
                  "| 方法 | Batch | 输入长度 | Prefill median/p95(ms) | Decode median/p95(ms) | Decode token/s | 峰值allocated(GiB) | 状态 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    for model in models:
        label = model.get("spec", {}).get("label", "未知")
        for workload in model.get("workloads", []):
            if workload.get("status") != "complete":
                lines.append(f"| {label} | {workload.get('batch_size')} | {workload.get('context_length')} | — | — | — | — | {workload.get('status')} |")
                continue
            timing = workload["timings"]
            lines.append("| " + " | ".join([
                label, str(workload["batch_size"]), str(workload["context_length"]),
                f"{timing['prefill_wall_ms']['median_ms']:.3f}/{timing['prefill_wall_ms']['p95_ms']:.3f}",
                f"{timing['decode_wall_ms']['median_ms']:.3f}/{timing['decode_wall_ms']['p95_ms']:.3f}",
                f"{workload['throughput']['decode_tokens_per_second']:.3f}",
                f"{workload['cuda_memory']['peak_allocated_bytes'] / 2**30:.3f}",
                workload["status"],
            ]) + " |")
    lines.extend(["", "## 限制", "",
                  "部署时延只描述本报告的checkpoint、单卡、dtype、loader和工作负载；它不替代离线修复成本，也不外推到未测模型。若只有锚点完成，SPCR单元格仍留空。", ""])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_root = args.report_root or ROOT / "report"
    output = report_root / f"{args.label}_{stamp}_实验报告.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(output), "status": benchmark.get("status")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
