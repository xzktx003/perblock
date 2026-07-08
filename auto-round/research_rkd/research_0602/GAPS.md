# Qwen3-8B 实验查漏补缺（2026-06-04）

## 总览

| 类别 | 状态 |
|------|------|
| 量化（5 种新 loss + MSE symlink） | **全部完成** |
| 评测（4 种待跑满十任务） | **进行中**（GPU0 已启动续跑） |
| 报告（RKL $p$/$q$ 分析 + 阶段性结论） | **已写**；全量结论待评测结束 |
| Qwen3.5-9B | **暂缓** |

## 评测明细（lm-eval 十任务）

| 方法 | 完成 | 已完成任务 | 待跑（7 项相同） |
|------|------|------------|------------------|
| FP / W4-MSE / Naive-RKL | 10/10 | 全任务 | —（MSE/RKL 复用 exp2） |
| **MSE+CH** | 3/10 | agieval, mmlu, gsm8k | bbh → mathqa |
| **MSE+RCA** | 3/10 | 同上 | 同上 |
| **CH-RKL** | 3/10 | 同上（gsm8k=0.0 待全量复核） | 同上 |
| **T-RKL** | 1/10 | agieval | 其余 9 项 |

**下一瓶颈**：BBH（6511 条 generate，单模型约 10h+）。2026-06-05 并行续跑（~70min）在 BBH ~7% 时进程退出，**完成度仍为 3/10**；已改 **单进程顺序** 续跑（`run_eval_sequential.sh`）。

## 产物路径

```
results/qwen3_8b/bit4/
  eval.json
  eval.partial.w4_mse_chrkl.json
  eval.partial.w4_mse_rca.json
  eval.partial.w4_chrkl.json
  # T-RKL 尚无独立 partial，进度在 eval.json 内 w4_trunc_rkl
logs/qwen3_8b_eval_parallel/*.log
logs/gpu0_qwen3_eval_*.log
figures/qwen3_8b_qp_*.png   # Naive-RKL p/q 失效分析图
```

## 续跑与收尾（GPU0 空闲时）

```bash
cd /data01/home/chenzx/project/auto-round
MAX_PARALLEL=2 CUDA_VISIBLE_DEVICES=0 \
  bash research_rkd/research_0602/scripts/run_eval_parallel_gpu.sh 0 qwen3_8b

# 全部完成后
python research_rkd/research_0602/scripts/merge_eval_partials.py qwen3_8b
SKIP_QP_FIGURES=1 python research_rkd/research_0602/scripts/build_report.py
```

## 阶段性可读结论（勿作最终排序）

- **Naive-RKL**：十任务均值 ~0.40，BBH/GSM8K 近零；$p$/$q$ 图见 report §Naive-RKL 失效分析。
- **MSE+CH / MSE+RCA**（3/10）：部分均值略高于 W4-MSE，**不可**与全量基线比；待 BBH 等 7 项。
- **CH-RKL**（3/10）：前三项极差，需全量确认是否评测/权重异常。
