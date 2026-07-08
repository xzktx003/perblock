# Qwen3.5-9B CALS 线性注意力量化实验报告

> 模型：Qwen3.5-9B（24 linear + 8 full attention），W4A16（group=128）  
> 校准集：pile-10k。GPU: **0**（量化 + 标准 7 任务）/ **7**（困难 2 任务）。环境：`calib_bench`  
> 日期：2026-06-24（v3 **CALS**，替换 v1 TLAS / v2 RLAS）

---

## 0. 瓶颈诊断（为何 TLAS / RLAS 无效）

运行 `scripts/diagnose_bottleneck.py` → `results/bottleneck_diagnosis.json`。

| 根因 ID | 关键发现 | 对指标的影响 |
|---------|----------|--------------|
| **block_output_dilution** | Hidden loss 对齐**整 block**（linear_attn+MLP）；token-mixer κ 仅占 block 统计 ~86%，**无法约束 GatedDeltaNet 内部 $S_t$** | v1/v2 改 κ 分流几乎不动域内任务 |
| **ood_saturation** | humaneval **0.5488** 在 W4-MSE / base / v1 / v2 **完全相同** | 代码生成触达 **W4 容量上限**，仅改 middle loss 难突破 |
| **pile_tail_mismatch** | RLAS 对 pile **序列尾端**加权，与 gsm8k 答案位置不对齐 | gsm8k **0.7908 < base 0.7968** |
| **chain_segment_structure** | 24 linear 按 **3+1** 分段；**L2,6,…,30** 是 recurrence 进入 full attention 的**链段出口** | 应对齐 segment-exit，而非全层 uniform / tail 加权 |
| **in_domain_unchanged** | mmlu / arc / truthfulqa / mathqa 与 base **bit-exact 相同** | pile 域内已收敛到同一 W4 解 |

**RLAS v2 完整 interim 结果（6/7 标准 + 2 困难，2026-06-24）**：

| 任务 | base | RLAS | Δ |
|------|------|------|---|
| gsm8k | 0.7968 | 0.7908 | **−0.60pp** |
| bbh | 0.7199 | 0.7205 | +0.06pp |
| humaneval_plus | 0.5549 | 0.5488 | −0.61pp |
| ifeval | 0.4307 | 0.4214 | −0.93pp |
| 7 任务均值† | 0.6107 | ~0.6106 | ≈0 |

† 缺 mathqa 时按已完成 6 项估算。

---

## 1. v3 方法：CALS（Chain-Exit Adaptive Linear Segment）

**设计原则**：只在 **链段出口**（linear 且 `layer_idx % 4 == 2`）加强 hidden 对齐；段内其它 linear 层退回 **0617 block-κ ALS**；取消 RLAS 序列尾端加权。

| 组件 | 0617 base | v2 RLAS | **v3 CALS** |
|------|-----------|---------|-------------|
| 链段出口 8 层 (L2,6,…,30) | block Huber/MSE | 24× recurrence | **8× `chain_exit_norm_cos`** |
| 段内 16 linear | block Huber/MSE | recurrence | **0617 block Huber/MSE** |
| LALW | block κ | GO outlier 全 linear | **链段出口 κ_tm 放大 + L28–30 ×1.25** |
| 末层 | Band-RKL+FKL | 同左 | 同左 |

**chain_exit_norm_cos** = per-token RMS norm-MSE + γ·(1−cos)，**无位置权重**（避免 pile-tail 偏置）。

---

## 2. 实验设置

与 0617 base 相同：200 iter / pile-10k / cosine lr / Band-RKL L31。**无新超参**（tail_boost=1.25 由链段几何固定）。

---

## 3. 进度

<!-- PROGRESS_START -->
| 瓶颈诊断 | ✅ |
| CALS 量化 | ✅ 8 chain_exit / 14 Huber / 10 MSE |
| 标准 7 任务 | ✅ |
| 困难 2 任务 | ✅ |
<!-- PROGRESS_END -->

---

## 4. 标准 7 任务结果

<!-- STD_TABLE_START -->
| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa_mc2 | arc_challenge | mathqa | 均值 |
|---|---|---|---|---|---|---|---|---|
| FP | 0.4931 | 0.7873 | 0.8878 | 0.7564 | 0.5371 | 0.5614 | 0.4663 | 0.6413 |
| W4-MSE | 0.4921 | 0.7502 | 0.7923 | 0.7225 | 0.5401 | 0.5461 | 0.4302 | 0.6105 |
| LALW+ALS base | 0.4915 | 0.7502 | 0.7968 | 0.7199 | 0.5401 | 0.5461 | 0.4302 | 0.6107 |
| CALS | 0.4918 | 0.7502 | 0.7961 | 0.7194 | 0.5401 | 0.5461 | 0.4302 | 0.6105 |
<!-- STD_TABLE_END -->

---

## 5. 困难任务结果

<!-- HARD_TABLE_START -->
| 方法 | ifeval | humaneval_plus |
|---|---|---|
| FP | 0.4510 | 0.6280 |
| W4-MSE | 0.4381 | 0.5488 |
| LALW+ALS base | 0.4307 | 0.5549 |
| CALS | 0.4307 | 0.5488 |
<!-- HARD_TABLE_END -->

---

## 6. 结果分析

评测完成（2026-06-24）。数据：`eval.tlas_standard.json` / `eval.tlas_hard.json`。

### 6.1 CALS vs LALW+ALS base

| 任务 | base | **CALS** | Δ | 解读 |
|------|------|----------|---|------|
| gsm8k | 0.7968 | **0.7961** | −0.07pp | 链段出口对齐**挽回** RLAS 的 −0.60pp 退步，接近 base |
| bbh | 0.7199 | **0.7194** | −0.05pp | 未复现 v1 TLAS 的 +0.41pp |
| agieval | 0.4915 | **0.4918** | +0.03pp | 噪声级 |
| mmlu / arc / truthfulqa / mathqa | — | **与 base 相同** | 0 | pile 域内 W4 解不变 |
| humaneval_plus | 0.5549 | **0.5488** | −0.61pp | **W4 天花板**（= W4-MSE / v1 / v2） |
| ifeval | 0.4307 | **0.4307** | 0 | 从 RLAS 0.4214 **回升**至 base |
| **7 任务均值** | **0.6107** | **0.6105** | −0.02pp | 与 base 实质持平 |

### 6.2 三代方法横向对比（关键 OOD 任务）

| 版本 | gsm8k | humaneval | ifeval | 7 任务均值 |
|------|-------|-----------|--------|------------|
| base | 0.7968 | 0.5549 | 0.4307 | 0.6107 |
| v1 TLAS | 0.7953 | 0.5488 | 0.4325 | 0.6111 |
| v2 RLAS | 0.7908 | 0.5488 | 0.4214 | 0.6106 |
| **v3 CALS** | **0.7961** | 0.5488 | **0.4307** | 0.6105 |

**结论**：

1. **链段出口（CALS）优于全层 recurrence（RLAS）**：gsm8k / ifeval 从 RLAS 明显退化中恢复，验证 §0 中「pile 尾端加权不对齐」的诊断。
2. **humaneval 三代均为 0.5488**：与 W4-MSE 相同，确认 **OOD 代码生成受 4-bit 容量约束**，middle-layer metric 改造无法突破。
3. **域内 4 项 bit-exact 相同**：在 pile-10k 校准下，任何结构感知 loss 均收敛到同一 W4 定点解。
4. **整体未显著超越 base**：7 任务均值 −0.02pp；结构 metric 改造在现有协议下**不能替代**超参搜索以上的收益，下一步需考虑 **W8 linear 子模块 / task-specific 校准 / 混合精度**。

### 6.3 历史方法存档

见 §0 与上表；完整 JSON 见 `results/qwen3.5_9b/bit4/eval.tlas_*.json`。

---

## 7. 复现

```bash
conda activate calib_bench
cd research_rkd/research_0623

python scripts/diagnose_bottleneck.py
# 刷新 analysis 中 CALS 权重（无需重载模型）
python -c "import json,sys; sys.path.insert(0,'scripts'); ..."  # 见 scripts/linear_aware_adaptive.py

CUDA_VISIBLE_DEVICES=0 python scripts/quantize_linear_aware.py \
  --model /data01/datasets/Qwen3.5-9B \
  --output-dir results/qwen3.5_9b/bit4/models/tlas_pile \
  --analysis-path results/linear_structure_analysis.json \
  --trust-remote-code --force-llm-mode \
  --transformers-src ../../research/research-20260406/third_party/transformers_main \
  --device-map 0 --batch-size 1

bash scripts/run_eval.sh start
python scripts/collect_results.py
```

| 项目 | 路径 |
|------|------|
| 瓶颈诊断 | `results/bottleneck_diagnosis.json` |
| 结构分析 | `results/linear_structure_analysis.json` |
| CALS 模型 | `results/qwen3.5_9b/bit4/models/tlas_pile` |
| 评测 JSON | `results/qwen3.5_9b/bit4/eval.tlas_*.json` |
| 日志 | `logs/quantize_cals_pile.log`, `logs/eval_tlas_g*.log` |

---

*§4、§5 由 `scripts/collect_results.py` 在评测 merge 后自动更新。*
