#!/usr/bin/env python3
"""Write a timestamped report for a hybrid-attention modulewise reload diagnostic."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_report(preflight: Path, job_id: str) -> Path:
    result = json.loads(preflight.read_text(encoding="utf-8"))
    checks = result.get("checks", {})
    whole = checks.get("whole_packed_export_reload", {})
    modulewise = checks.get("modulewise_reload_diagnostics", {})
    layerwise = checks.get("layerwise_reload_diagnostics", {})
    weight_roundtrip = checks.get("packed_weight_roundtrip", {})
    config = result.get("config", {})
    environment = result.get("environment", {})
    source_path = str(config.get("full_source", ""))
    model_label = "Qwen3.8-27B" if "Qwen3.8-27B" in source_path else "Qwen3.5-9B"

    lines = [
        f"# {job_id} {model_label}逐线性层重载诊断报告",
        "",
        "## 实验目的",
        "",
        f"定位 {model_label} 内存候选与 AutoGPTQ 打包后重载模型之间的首个线性层输出差异，为正式质量评测的工程门控查明具体模块。该诊断不产生论文质量指标。",
        "",
        "## 实验原理",
        "",
        "在完全相同的固定输入上，逐一比较内存 WrapperLinearV2 候选与物化、重载 checkpoint 中同名线性模块的输出；同时保留 decoder block hidden-state、整模 logits 和 next-token NLL 比较。门限保持预注册值，不根据诊断结果调整。",
        "",
        "## 实验步骤",
        "",
        f"1. 从固定 seed42 的 {model_label} AutoRound W3/G128 锚点构造 block 0 linear-attention 与 block 3 full-attention 候选。",
        "2. 记录候选替换后的逐层输出和所选线性模块输出。",
        f"3. 以 AutoGPTQ W3/G128 格式物化两个候选，再通过同一 {model_label} loader 重载。",
        "4. 在相同 token 输入下重放并比较逐模块、逐层及整模误差；仅将诊断报告留存，不填论文质量表。",
        "5. 对比包装器 QDQ 权重、打包后的整数码和 scale；分别按 FP32 与存储 scale dtype 执行解量化，以免把乘法精度差异误报成整数码序列化错误。",
        "",
        "## 实验配置",
        "",
        f"- 模型：{model_label}；锚点：AutoRound W3/G128；校准及诊断随机数固定为 seed42。",
        f"- 输入长度：{config.get('seqlen')}；dtype：{config.get('dtype')}；物理 GPU：{environment.get('physical_gpu')}。",
        f"- 逐层 logits 门限：atol={config.get('packed_logit_atol')}、rtol={config.get('packed_logit_rtol')}；NLL atol={config.get('packed_nll_atol')}。",
        f"- 逐模块预期数量：{modulewise.get('expected_module_count')}；匹配数量：{modulewise.get('matched_module_count')}；覆盖率：{modulewise.get('coverage_fraction')}。",
        "",
        "## 实验结果",
        "",
        f"- 诊断状态：{result.get('status')}；正式生产门控：{result.get('production_gate_passed')}。",
        f"- 首个不一致 decoder block：{layerwise.get('first_divergent_layer')}。",
        f"- 首个不一致线性模块：{modulewise.get('first_divergent_wrapped_linear')}。",
        f"- 整模最大 logits 绝对误差：{whole.get('max_abs_logit_error')}；NLL 绝对误差：{whole.get('absolute_nll_error')}。",
        "- packed 权重逐元素回环：",
        "",
        "| Decoder block | 通过 | 存储dtype权重完全相同 | 整数码完全相同 | 检查模块数 |",
        "|---:|---|---:|---:|---:|",
    ]
    for block, values in weight_roundtrip.items():
        lines.append(
            f"| {block} | {values.get('passed')} | {values.get('exact_module_count')} | "
            f"{values.get('exact_code_module_count', '')} | {values.get('expected_module_count')} |"
        )
    lines.extend([
        "",
        "| 线性模块 | 整数码错误数 | scale相同 | zero相同 | 存储dtype解量化相同 | FP32解量化相同 | FP32最大误差 | 存储dtype最大误差 |",
        "|---|---:|---|---|---|---|---:|---:|",
    ])
    for values in weight_roundtrip.values():
        for name, item in values.get("per_module", {}).items():
            lines.append(
                f"| {name} | {item.get('packed_code_mismatched_elements', '')} | "
                f"{item.get('source_scale_equal_after_pack_cast', '')} | "
                f"{item.get('packed_zero_points_match_wrapper', '')} | "
                f"{item.get('exact_after_packed_scale_dtype_arithmetic', item.get('exact_after_model_dtype_cast', ''))} | "
                f"{item.get('exact_after_fp32_dequant', '')} | "
                f"{item.get('fp32_dequant_max_abs_error', item.get('max_abs_weight_error', ''))} | "
                f"{item.get('packed_dtype_dequant_max_abs_error', '')} |"
            )
    lines.extend([
        "",
        "| 线性模块 | 最大输出绝对误差 | 平均输出绝对误差 | RMS输出误差 | 输出形状 |",
        "|---|---:|---:|---:|---|",
    ])
    for name, values in modulewise.get("per_module", {}).items():
        lines.append(
            f"| {name} | {values.get('max_abs_output_error', '')} | "
            f"{values.get('mean_abs_output_error', '')} | "
            f"{values.get('rms_output_error', '')} | {values.get('output_shape', '')} |"
        )
    lines.extend([
        "",
        "## 结果解释与限制",
        "",
        f"本任务只用于定位 checkpoint 打包/重载边界上的工程差异。门控不通过时，不启动 {model_label} 正式 PPL/六任务 SPCR 生产评测；不以短输入误差替代全长质量评测，也不通过放宽门限获得通过。若逐模块比较无法匹配，需先修复诊断覆盖再解释结果。",
        "",
        "## 原始证据",
        "",
        f"- 诊断 JSON：`{preflight.resolve()}`",
        f"- 输入 token hash：`{result.get('input_ids_sha256')}`",
        f"- 诊断脚本 hash：`{result.get('script_sha256')}`",
        "",
        f"未执行的候选线性层：{modulewise.get('expected_modules_not_executed', [])}。",
        f"重载模型中缺失的目标线性层：{modulewise.get('missing_reloaded_modules', [])}。",
        "",
    ])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = ROOT / "report" / f"{job_id}_{stamp}_实验报告.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    target = write_report(args.preflight, args.job_id)
    result = json.loads(args.preflight.read_text(encoding="utf-8"))
    print(json.dumps({"report": str(target), "status": result.get("status")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
