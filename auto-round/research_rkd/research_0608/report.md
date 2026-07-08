# Band-RKL 分布门控与第二轮调参实验

> 更新：2026-06-09。数据汇总：`results/summary.json`。

## 1. 问题与策略

**目标**：在 W4 量化下，用 Band-RKL 或其变体使**整网输出分布**更接近浮点 teacher，并（门控通过后）在十任务下游超过 **W4-MSE** 基线。

**第一轮结论**（保守参数）：纯 Band-RKL、小 λ 的 RKL+KL 联合，均在 Phase-1 overlap 上**系统性弱于 W4-MSE**，不进入大规模下游验证。

**第二轮调整**（本计划）：

1. **更大胆的超参**：峰值学习率 α 从 0.25 提到 **0.5–0.75**；forward-KL 权重 λ_fwd 从 0.05 提到 **0.15–0.25**；迭代 **300**（原 200）。
2. **Cosine 学习率衰减**：替代 AutoRound 默认的线性 1→0 衰减；floor = **5% × peak lr**，后期细调、前期大步探索。
3. **仍坚持门控**：任何新配置必须先过 Phase-1 overlap，再跑十任务。

## 2. 方法对照表

| 方法 | 训练目标 | lr 峰值 | LR 调度 | τ | λ_fwd | 备注 |
|---|---|---|---|---|---|---|
| **W4-MSE** | hidden MSE | 1/iters | 线性 | — | — | 分布 / 下游参照 |
| Band-RKL（保守） | KL(q‖p)_band | 0.25/iters | 线性 | 0.65 | — | 已测，overlap 0.808 |
| RKL+KL 联合（保守） | RKL + λ·FKL | 0.25/iters | 线性 | 0.65 | 0.05 | 已测，overlap 0.806 |
| **RKL+KL + cosine（计划）** | 同上 | **0.5/iters** | **cosine** | 0.65 | **0.15–0.25** | Phase-2 主力 |
| **MSE + 联合（计划）** | MSE + 0.1×联合 | 0.5/iters | cosine | 0.65 | 0.15 | 锚定 hidden |
| **Band-RKL + cosine（计划）** | KL(q‖p)_band | **0.75/iters** | cosine | 0.65 | — | 纯 Band 大胆版 |

联合 loss：\(L = \mathrm{KL}(q\|p)_{\mathrm{band}} + \lambda_{\mathrm{fwd}}\cdot\mathrm{KL}(p\|q)_{\mathrm{band}}\)

Cosine LR：\( \eta_t = \eta_{\min} + (\eta_{\max}-\eta_{\min})\cdot\frac{1+\cos(\pi t/T)}{2}\)，其中 \(\eta_{\max}=\alpha/\mathrm{iters}\)，\(\eta_{\min}=0.05\,\eta_{\max}\)。

## 3. 实验流程

```mermaid
flowchart TD
  Q[全量量化 GPU0] --> P1[Phase-1: 收敛曲线 + overlap vs FP]
  P1 --> G{overlap ≥ MSE?}
  G -->|是| E[早停: agieval + mmlu]
  E --> F[十任务全评]
  G -->|否| N[淘汰 / 调参]
```

**Phase-1 门控标准**（满足其一）：

- 整网 `overlap_mean` ≥ W4-MSE（当前 MSE = **0.8413**）；或
- 超过 50% 的 block overlap 优于 MSE。

## 4. 已完成结果（保守参数轮）

### 4.1 Phase-1 分布门控

| 方法 | overlap mean | Δ vs MSE | 优于 MSE 层数 | 门控 |
|---|---|---|---|---|
| W4-MSE | **0.8413** | — | — | 参照 |
| Band-RKL（lr×0.25，线性） | 0.8084 | −0.0329 | 2/36 | 未通过 |
| RKL+KL 联合（λ_fwd=0.05，线性） | 0.8061 | −0.0352 | 0/36 | 未通过 |

![per-block overlap](results/figures/overlap_vs_fp.png)

![overlap 相对 MSE](results/figures/overlap_delta_vs_mse.png)

中层 block（约 L9–L17）与 MSE 差距最大；加大 λ_fwd 的 mode-covering 项**未**改善 overlap。

### 4.2 训练收敛（示意）

![逐层 final loss](results/figures/layer_final_loss.png)

![相对 loss 下降](results/figures/layer_rel_drop.png)

| 方法 | final mean（各自 loss） | 解读 |
|---|---|---|
| W4-MSE | 0.183（MSE） | — |
| Band-RKL（保守） | 0.044（band-KL） | 目标更低 ≠ 更贴 FP |
| RKL+KL 联合（保守） | 0.047 | 略差于纯 Band |

### 4.3 十任务下游（仅完整评测的方法）

| 方法 | 十任务均值 | Δ vs W4-MSE |
|---|---|---|
| W4-MSE | 0.6718 | — |
| Band-RKL（lr×0.25，线性） | 0.6627 | −0.0091 |

与 Phase-1 一致：Band 族训练 loss 更优，但分布与下游均未超过 MSE。

## 5. 第二轮候选配置（待跑，GPU 0）

详见 `EXPERIMENT_CONFIG.json` → `phase2_candidates`。

| 优先级 | 名称 | 要点 |
|---|---|---|
| P1 | `joint_cos_l015` | λ_fwd=**0.15**，α=**0.5**，cosine，τ=0.65，iters=300 |
| P1 | `joint_cos_l025` | λ_fwd=**0.25**，其余同上 |
| P1 | `mse_joint_cos` | **MSE + 0.1×**联合 loss，λ_fwd=0.15 |
| P2 | `joint_cos_l025_tau55` | λ_fwd=0.25，**τ=0.55**（更尖分布） |
| P2 | `band_cos_bold` | 纯 Band，α=**0.75**，cosine |

**执行顺序**：按 P1 → P2；每个候选量化后立即 Phase-1；**仅门控通过者**进入早停与十任务。

## 6. 已放弃的方向

| 方向 | 原因 |
|---|---|
| α/τ 网格扫参（α=0.15/0.35，τ=0.5/0.8） | overlap 未超 MSE，与基线无本质差异 |
| 保守 RKL+KL（λ_fwd=0.05） | overlap 0.806，差于纯 Band |
| 未过门控方法的十任务全评 | 避免浪费算力 |

## 7. 结论与下一步

1. **保守参数 + 线性 LR 走不通**：MSE 在分布 probe 上领先约 3.3 pp overlap。
2. **第二轮必须更激进**：更大 peak lr、更大 λ_fwd、**cosine 衰减**、可选 MSE 锚定。
3. **门控不变**：先 overlap，后下游。

## 8. 复现（GPU 0）

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0608
export CUDA_VISIBLE_DEVICES=0

# 汇总已有结果
python3 scripts/collect_results.py

# Phase-1 图（已有 checkpoint）
python3 scripts/plot_tune_figures.py --gpu 0 --force-overlap

# 第二轮：单个候选（示例 joint_cos_l015）
bash scripts/run_phase2_candidate.sh joint_cos_l015 0

# 或手动量化
python3 scripts/quantize_joint_rkl.py \
  --model /data01/datasets/Qwen3-8B \
  --output-dir results/qwen3_8b/bit4/models/joint_cos_l015 \
  --objective band_rkl_kl_joint \
  --lambda-fwd-kl 0.15 --lr-alpha 0.5 \
  --lr-scheduler cosine --eta-min-ratio 0.05 \
  --temperature 0.65 --iters 300 \
  --device-map 0 --trust-remote-code --force-llm-mode
```
