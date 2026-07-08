# 0605 实验缺口清单

更新：2026-06-08（Band 四方法下游 10/10 已完成）

## 已完成

| 类别 | 项 | 状态 |
|---|---|---|
| 量化 | band_rkl / band_rkl_lr025 / band_rkl_rel / mse_band_rkl | ✓ 4/4 |
| 量化 | mse（symlink exp2） | ✓ |
| 量化 | naive_rkl（symlink exp2，同 checkpoint） | ✓ |
| 训练诊断 | loss_dynamics.json（5 目标 + naive 日志） | ✓ |
| 理论 | THEORY.md | ✓ |
| 评测 | W4-MSE 十任务 | ✓ 复用 exp2 |
| 评测 | Naive-RKL 十任务 | ✓ 复用 exp2（`w4_rkl`） |
| 评测 | **Band-RKL** | ✓ 10/10（2026-06-07 GPU0） |
| 评测 | **Band-RKL (lr×0.25)** | ✓ 10/10（2026-06-08 GPU6） |
| 评测 | **Band-RKL (rel-p)** | ✓ 10/10（2026-06-08 GPU6） |
| 评测 | **MSE+Band-RKL** | ✓ 10/10（2026-06-08 GPU6） |

## 未完成 / 可选

| 项 | 说明 |
|---|---|
| 0602 T-RKL 全量对照 | 0602 仅 1/10，非阻塞；0605 Band 已显著优于其部分均值 |
| Naive 本轮续评 | **可跳过**（与 exp2 同权重，已有 `w4_rkl` 全量） |

## 结果文件

- 合并评测：`results/qwen3_8b/bit4/eval.json`
- 分模型 partial：`results/qwen3_8b/bit4/eval.partial.w4_*.json`
- 报告：`report.md`

## 汇总命令

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0605
python3 scripts/merge_eval_partials.py
python3 scripts/build_report.py
```
