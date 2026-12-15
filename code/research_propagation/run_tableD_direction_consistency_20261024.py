"""Measure first-order direction agreement for two frozen mid-block candidates."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation import run_spcr_fused_objective_ablation_20261021 as fused_runner
from research_propagation.spcr_fused_objective_20261015 import fused_components


def _make_backend_args(out: Path, source: Path, anchor: Path, selector: Path, manifest: Path):
    base = fused_runner._load_base_runner()
    fused_runner._patch_runner(base)
    values = [
        "--source", str(source), "--anchor", str(anchor), "--train-selector", str(selector),
        "--run-dir", str(out / "unused_backend_run"), "--lane", f"tableD_{out.name}",
        "--validation-folds", "1,2,3,4", "--min-folds", "2", "--candidate-limit", "4",
        "--fixed-budget", "--bits", "3", "--group-size", "128", "--seqlen", "2048",
        "--source-fold-count", "4", "--suffix-linear-weight", "1", "--suffix-norm-matching",
        "--anchor-proximal-weight", "0", "--trust-remote-code", "--data-role-manifest", str(manifest),
        "--candidate-objective", "joint", "--qdq-displacement-ratio", "0.10",
        "--terminal-feedback", "exact", "--fused-nu", "1", "--fused-gamma", "1",
        "--fused-beta", "0.1", "--fused-temperature", "0.65", "--fused-topk", "64",
        "--fused-bucket-floor", "1e-12", "--source-shard-gpus", "2", "--anchor-shard-gpus", "1",
    ]
    args = base.build_parser().parse_args(values)
    base._validate_numeric_args(args)
    return base, args


def _initial_wrapped_block(backend: Any, block_index: int):
    import torch
    from auto_round.alg_ext import wrapper_block_v2
    from research_propagation.probe_tcap_suffix_counterfactual import (
        _attach_imatrix, _average_linear_imatrix, configure_w3_linears,
    )
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(backend.source_model.model.layers[block_index], recurse=True)
    torch.manual_seed(42 + block_index)
    torch.cuda.manual_seed_all(42 + block_index)
    block = copy.deepcopy(backend.source_model.model.layers[block_index]).to(backend.device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    source_records = [rows[block_index] for rows in backend.source_contexts]
    imatrix = _average_linear_imatrix(block, source_records, device=backend.device)
    _attach_imatrix(block, imatrix)
    configure_w3_linears(block, bits=backend.args.bits, group_size=backend.args.group_size)
    wrapper_block_v2(block, enable_minmax_tuning=True, enable_norm_bias_tuning=False,
                     enable_torch_compile=False, device=backend.device)
    del imatrix
    return block


def _score_state(backend: Any, block_index: int, candidate_block: Any, state: str) -> list[dict[str, Any]]:
    import torch
    from research_propagation.probe_tcap_suffix_counterfactual import _as_hidden, tree_detach_to

    config = backend.fused_objective_config
    original_layer = backend.anchor.model.layers[block_index]
    candidate_block = candidate_block.to(backend.device).eval()
    anchor_components = backend.cost["anchor_fused_components_by_task_window"]
    rows = []
    for fold, (records, task_input, teacher_target) in enumerate(
        zip(backend.anchor_contexts, backend.task_inputs, backend.teacher_targets)
    ):
        record = records[block_index]
        args = tree_detach_to(record["args"], backend.device)
        kwargs = tree_detach_to(record["kwargs"], backend.device)
        with torch.no_grad():
            anchor_output = _as_hidden(record["output"]).to(backend.device).float()
            cotangent = record["cotangent"].to(backend.device).float()
            candidate_output = _as_hidden(candidate_block(*args, **kwargs)).float()
            predicted = float(((candidate_output - anchor_output) * cotangent).sum().cpu())
            backend.anchor.model.layers[block_index] = candidate_block
            try:
                ids = task_input.to(backend.device)
                logits = backend.anchor(input_ids=ids, use_cache=False).logits
                phi, components = fused_components(
                    logits, ids, teacher_target, nu=config["nu"], gamma=config["gamma"],
                    beta=config["beta_reverse_kl"], temperature=config["temperature"],
                    bucket_floor=config["bucket_floor"],
                )
                actual = float(phi.detach().cpu()) - float(anchor_components[fold]["phi"])
            finally:
                backend.anchor.model.layers[block_index] = original_layer
        pred_sign = 0 if abs(predicted) < 1e-12 else (1 if predicted > 0 else -1)
        actual_sign = 0 if abs(actual) < 1e-12 else (1 if actual > 0 else -1)
        rows.append({
            "block": int(block_index), "candidate_state": state, "fold": fold + 1,
            "anchor_phi": float(anchor_components[fold]["phi"]),
            "predicted_first_order_delta_phi": predicted, "actual_full_model_delta_phi": actual,
            "predicted_sign": pred_sign, "actual_sign": actual_sign,
            "direction_sign_agreement": bool(pred_sign == actual_sign and pred_sign != 0),
            "actual_nll_delta": float(components["nll"].detach().cpu()) - float(anchor_components[fold]["nll"]),
            "actual_band_kl_delta": float(components["band_kl"].detach().cpu()) - float(anchor_components[fold]["band_kl"]),
        })
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    base, backend_args = _make_backend_args(args.output, args.source, args.anchor, args.selector, args.manifest)
    backend = base.RealGpuBackend(backend_args)
    started = time.perf_counter()
    initial = updated = None
    rows: list[dict[str, Any]] = []
    try:
        backend.setup()
        if not 0 <= args.block < backend.depth:
            raise ValueError(f"block {args.block} outside model depth {backend.depth}")
        initial = _initial_wrapped_block(backend, args.block)
        rows += _score_state(backend, args.block, initial, "rtn_wrapped_initial")
        initial.to("cpu")
        del initial
        initial = None
        updated = backend.construct_candidate(args.block)
        rows += _score_state(backend, args.block, updated._candidate_block, "one_step_spcr_qdq")
        aggregates = []
        for state in ("rtn_wrapped_initial", "one_step_spcr_qdq"):
            subset = [row for row in rows if row["candidate_state"] == state]
            predicted = [row["predicted_first_order_delta_phi"] for row in subset]
            actual = [row["actual_full_model_delta_phi"] for row in subset]
            aggregates.append({
                "block": int(args.block), "candidate_state": state, "fold_count": len(subset),
                "mean_predicted_delta_phi": sum(predicted) / len(predicted),
                "mean_actual_delta_phi": sum(actual) / len(actual),
                "mean_absolute_linearization_error": sum(abs(a - p) for a, p in zip(actual, predicted)) / len(predicted),
                "direction_sign_matches": sum(row["direction_sign_agreement"] for row in subset),
                "direction_sign_total": len(subset),
            })
        result = {
            "status": "complete", "purpose": "first-order direction consistency on the registered task-gradient windows",
            "model": str(args.source), "anchor": str(args.anchor), "block": int(args.block),
            "candidate_update": "one SignSGD step on source reconstruction plus exact anchor fused-Phi cotangent; QDQ ratio 0.10",
            "objective": backend.fused_objective_config, "data_role_manifest": str(args.manifest),
            "data_role_hashes": {"source_reconstruction_sha256": backend.cost.get("source_segments_sha256"),
                                 "task_gradient_sha256": backend.cost.get("validation_segments_sha256")},
            "rows": rows, "aggregate": aggregates, "elapsed_seconds": time.perf_counter() - started,
            "backend_cost": backend.cost,
        }
        return result
    finally:
        if updated is not None:
            updated.close()
        if initial is not None:
            initial.to("cpu")
        backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        initial_files = list(args.output.iterdir()) if args.output.is_dir() else []
        config = args.output / "config.txt"
        if (
            len(initial_files) != 1
            or initial_files[0].name != "config.txt"
            or not config.is_file()
            or f"block={args.block}\n" not in config.read_text(encoding="utf-8")
        ):
            raise SystemExit(f"refusing to reuse output: {args.output}")
    else:
        args.output.mkdir(parents=True)
    for path in (args.source / "config.json", args.anchor / "config.json", args.selector, args.manifest):
        if not path.is_file():
            raise SystemExit(f"missing required input: {path}")
    result = run(args)
    result_path = args.output / "direction_consistency.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        f"# Table D 方向一致性诊断：block {args.block}", "", "## 实验目的",
        "比较锚点输出处一阶预测 $\\langle g,\\delta\\rangle$ 与只替换该块后的完整模型目标变化 $\\Delta\\Phi$。",
        "", "## 实验原理",
        "在锚点块输入上计算候选输出位移与精确全模型目标余切的内积；随后固定其余层、仅替换该块重放完整模型，测量真实目标增量。",
        "", "## 实验步骤",
        "1. 载入冻结数据角色、BF16 源模型与 AutoRound 锚点，捕获四个 task-gradient 窗口的锚点余切。",
        f"2. 构造 block {args.block} 的更新前 W3 包装候选及一次 SignSGD + QDQ 更新候选。",
        "3. 对相同四个窗口记录一阶预测、完整模型实际目标变化、NLL 与 band-KL 变化及方向符号一致性。",
        "", "## 实验配置", "| 项目 | 配置 |", "|---|---|",
        f"| 模型 / 锚点 | `{args.source}` / `{args.anchor}` |",
        "| 格式 / 更新 | W3A16/G128；SignSGD 一步；QDQ displacement ratio 0.10 |",
        "| Objective | $\\nu=1,\\gamma=1,\\beta=0.1,T=0.65,K=64$ |",
        f"| 数据 | `{args.manifest}`；4 个 task-gradient 窗口，seqlen=2048 |",
        "| 测量 | 局部一阶预测 vs 全模型实际增量；不读取测试集 |", "",
        "## 实验结果", "| 候选状态 | folds | 平均预测 ΔΦ | 平均实际 ΔΦ | 平均绝对误差 | 方向一致 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["aggregate"]:
        lines.append(f"| {row['candidate_state']} | {row['fold_count']} | {row['mean_predicted_delta_phi']:.8g} | {row['mean_actual_delta_phi']:.8g} | {row['mean_absolute_linearization_error']:.8g} | {row['direction_sign_matches']}/{row['direction_sign_total']} |")
    lines += ["", f"逐折结果：`{result_path}`。运行时长：{result['elapsed_seconds']:.1f} 秒。", "",
              "## 限制", "该诊断只覆盖指定中间块、四个 task-gradient 窗口和一个冻结锚点；它检验局部方向，不替代整模型 PPL/准确率或跨模型结论。"]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output / "COMPLETED.txt").write_text(f"status=complete\nblock={args.block}\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "block": args.block, "output": str(args.output)}))


if __name__ == "__main__":
    main()
