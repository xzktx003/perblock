# SimSelect-LOQ (Hidden-State Similarity) — research_0626

## 目标

在 Qwen3-8B (W4A16, group=128) 上验证一种**校准集自适应的 Band-RKL 层选择**方法：
用每个 transformer block 求完 residual 后的 hidden-state 与最后一层输出 hidden-state 的
余弦相似度，选出最相似的若干中间层，对这些层 + 最后一层使用 Band-RKL 损失
（经 RMSNorm + lm_head 投影到词表分布），其余中间层沿用 `research_0612` 的 LALW+ALS。

## 方法

### 层选择（按校准集独立）

对每个校准集（pile-10k / arabic / gsm8k）：

1. 用 FP 模型跑一遍校准样本（seqlen=512, nsamples=128, seed=42）。
2. hook 每个 transformer block 的输出（即 post-residual hidden-state）。
3. 计算每个 block 输出与最后一层（`model.layers.35`）输出的**逐 token 余弦相似度**，
   再对所有有效 token 取平均，得到 `cos_hiddenstate`。
4. 按相似度从高到低排序，取 top-2 中间层（排除最后一层本身）作为 **band middle layers**。
5. 保存 `hiddenstate_sim_<calib>.json` 与可视化 PNG。

### 损失分配（量化阶段）

- **band middle + last layer**：Band-RKL（`band_rkl_kl_joint`），通过 RMSNorm + lm_head
  将该层 hidden-state 投影到词表概率分布，与 FP 参考分布对齐。学习率按比例缩放。
- **其余中间层**：LALW + ALS（复用 `research_0612` 的 `weight_distribution_analysis.json`）。
  按 kurtosis 自适应选择 MSE / Huber，并按 LALW 权重缩放。

### 与权重相似度版本的区别

| 维度 | 旧版（权重相似度） | 新版（hidden-state 相似度） |
|---|---|---|
| 信号来源 | 静态权重 | 动态激活（post-residual hidden-state） |
| 是否随校准集变化 | 否（权重固定） | 是（每个校准集独立选层） |
| 物理含义 | 参数空间几何接近 | 语义空间接近输出表示 |
| 旧版选层 | L33/L34/L35（固定） | 各校准集可能不同 |

旧版基于权重相似度量化出的 3 个模型已废弃，按 hidden-state 相似度重新量化。

## 实验配置

- 模型：Qwen3-8B
- 量化：W4A16, group=128, sym, iters=200, seqlen=512, nsamples=128
- GPU：全部在 GPU 7（GPU 0 已按要求空出）
- 校准集：pile-10k（in-domain）、arabic（cross-language）、gsm8k（cross-domain）
- sim_topk：2（band middle = top-2 most similar + last）

## 对比方法（基线复用 0612 数据，不重测）

- FP
- W4-MSE
- LOQ
- LALW+ALS

## 评测任务

- 7 标准任务：agieval, mmlu, gsm8k, bbh, truthfulqa_mc2, arc_challenge, mathqa
- 2 困难任务：ifeval, humaneval_plus

## 流水线

1. `analyze_hiddenstate_similarity.py` ×3 校准集 → `hiddenstate_sim_{pile,arabic,gsm8k}.json`
2. `quantize_simselect.py` ×3（各自 band 层）→ `models/simselect_{pile,arabic,gsm8k}/`
3. `run_eval_all_gpu7.sh` 评测 7 标准 + 2 困难任务（`--allow-missing-fp` 断点续跑）
4. `collect_results.py` / `finalize_report.py` 汇总填表

## 预期

hidden-state 相似度比权重相似度更能反映"该层输出对最终预测分布的语义贡献"，
因此选出的 band middle layer 在投影到词表后与 FP 分布对齐时应更有效；
尤其在 cross-domain / cross-language 校准集上，自适应选层可能比固定末尾两层更有优势。
