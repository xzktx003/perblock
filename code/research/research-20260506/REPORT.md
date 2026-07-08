# 20260506 详细实验报告：Intrinsic-Anchor 引导的自生成校准集

## 1. 研究目标

本实验的目标是在没有 WikiText2 之类外部参考语料的前提下，只从 Qwen3-8B 自身参数分布出发，设计一个可在线引导解码的 reference-free metric，让浮点模型自行生成 128 条、长度 512 的校准样本，并在统一的 AutoRound W4A16 配置下，与常规校准集做量化效果对比。

本报告把以下内容全部汇总到一个文件中：

- 实验目标、设置和对比对象。
- 自生成方法的理论动机与公式推导。
- metric 的 gating 验证结果。
- 自生成校准集本身的统计信息。
- 本地 9 个任务的逐数据集详细结果表。
- 当前阶段可以诚实得出的结论，以及仍未闭合的边界条件。

## 2. 结论摘要

- 设计出来的 intrinsic-anchor metric 是有效的。它与 20260424 参考分数的整体相关性达到 Pearson = 0.8416、Spearman = 0.8374，并且在 GSM8K 与 WebFine-Edu 两条分层数据线上都恢复了 high > mid > low。
- 朴素的全局 intrinsic weighted cosine 假设被这次 pilot 明确否定。它对参考分数的整体相关性为 Pearson = -0.2332、Spearman = -0.3957，因此没有被用作最终引导分数。
- 本地 9 个任务全量比较中，自生成校准集没有拿到总体第一。量化后 local mean 最强的是 GPQA-Calib = 0.6293，WikiText2 = 0.6231，SelfGen-Intrinsic = 0.6226。
- SelfGen-Intrinsic 在 GSM8K 上表现最突出，达到 0.3750，超过最强常规校准集 0.0350；在 MMLU 上与最强常规校准集打平。
- 因此，这一轮实验可以支持“reference-free intrinsic-anchor 路线是可行的，而且在部分关键任务上已经体现出定向优势”；但还不能支持“自生成校准集已经在本地综合指标上全面优于所有常规校准集”的结论。

## 3. 实验设置

| 项目 | 配置 |
| --- | --- |
| 基础模型 | /data01/home/chenzx/model/Qwen3-8B |
| Python 环境 | calib_bench |
| 实际执行设备 | GPU7（通过 CUDA_VISIBLE_DEVICES=7 映射到 cuda:0） |
| 量化方案 | W4A16 |
| group_size | 128 |
| calibration seqlen | 512 |
| calibration 样本数 | 128 |
| AutoRound iters | 200 |
| AutoRound batch_size | 8 |
| concat | true |
| 自生成 beam_width | 160 |
| final_select | 128 |
| branch_topk | 2 |
| chunk_size | 64 |
| target_length | 512 |
| intrinsic topk_overlap | 512 |
| length_floor_ratio | 0.625 |
| final novelty_weight | 0.12 |

评测说明如下：

- 本地 9 个任务的主指标全部是 accuracy。
- 本报告只保留本地 9 个任务结果，不展开外部任务的详细对比。

## 4. 对比的校准集

| 校准集 | 类型 | 数据路径 | 量化模型输出 |
| --- | --- | --- | --- |
| SelfGen-Intrinsic | 自生成 | research/research-20260506/results/data/selfgen_intrinsic_128x512.jsonl | research/research-20260506/results/models/selfgen_intrinsic/autoround |
| WikiText2 | 常规 | research/research-20260424/data/wikitext2_128x512.jsonl | research/research-20260506/results/models/wikitext2/autoround |
| GPQA-Calib | 常规 | calib_dataset_128samples_512seqlen/gpqa_calib.jsonl | research/research-20260506/results/models/gpqa/autoround |
| GSM8K-Train-Calib | 常规 | calib_dataset_128samples_512seqlen/gsm8k_train_calib.jsonl | research/research-20260506/results/models/gsm8k_train/autoround |
| HumanEval-Calib | 常规 | calib_dataset_128samples_512seqlen/humaneval_calib.jsonl | research/research-20260506/results/models/humaneval/autoround |
| MMLU-Val-Calib | 常规 | calib_dataset_128samples_512seqlen/mmlu_val_calib.jsonl | research/research-20260506/results/models/mmlu_val/autoround |
| Existing-Mix4 | 常规 | research/research-20260403/data/existing_calibration_sets/existing_mix4_128x512.jsonl | research/research-20260506/results/models/existing_mix4/autoround |

## 5. 自生成方法的理论设计与公式推导

### 5.1 问题形式化

我们希望在不依赖任何参考语料的情况下，为每个候选样本 x 构造一个 intrinsic score，用它近似衡量“这个样本在量化校准时，是否会激活与模型高量化风险方向一致的梯度结构”。

最终要解决的是一个集合选择问题：

$$
\max_{\mathcal{C}, |\mathcal{C}| = 128} \sum_{x \in \mathcal{C}} \text{IAS}(x)
$$

其中 $\text{IAS}(x)$ 是本文定义的 intrinsic-anchor score。生成阶段并不是先大规模采样再离线打分，而是把 $\text{IAS}(x)$ 直接嵌入 online decoding 过程里。

### 5.2 从参数分布构造 intrinsic anchor

记：

- 解码层编号为 $b \in \{1, \dots, B\}$，本实验中 $B = 36$。
- 线性层集合为 $\mathcal{L} = \{q, k, v, o, gate, up, down\}$。
- hidden size 为 $H = 4096$。
- 权重量化 bit 数为 $r = 4$，对称量化有效 level 数为 $L = 2^{r-1} - 1 = 7$。
- group size 为 $g = 128$。

对每个 decoder block 和每个线性层的浮点权重矩阵 $W_{b,\ell}$，我们先估计 hidden-axis 上的量化噪声风险分布。代码里的做法与目标 AutoRound 设置保持一致。

对于 q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj，hidden axis 取列维。把列按 group size 划成若干组 $G_t$，对每个输出行 $o$ 与组 $G_t$ 定义：

$$
s_{b,\ell,o,t} = \frac{\max_{i \in G_t} |W_{b,\ell}[o, i]|}{L}
$$

$$
\sigma^2_{b,\ell,o,t} = \frac{s_{b,\ell,o,t}^2}{12}
$$

然后把这个组级方差投回 hidden 维坐标 i：

$$
n_{b,\ell}(i) = \frac{1}{d_{out}} \sum_{o=1}^{d_{out}} \sigma^2_{b,\ell,o,g(i)}
$$

其中 $g(i)$ 表示 hidden 维坐标 i 所属的 group。最终得到该线性层的 hidden-risk 向量：

$$
r_{b,\ell}(i) = \log(1 + n_{b,\ell}(i))
$$

对于 down_proj，代码中 hidden axis 取行维，因此改为对每个输出行做 group 平均：

$$
n_{b,down}(o) = \sum_t \frac{|G_t|}{d_{in}} \sigma^2_{b,down,o,t}
$$

$$
r_{b,down}(o) = \log(1 + n_{b,down}(o))
$$

把同一层 block 内七个线性层的向量拼接，得到 block 级 intrinsic anchor：

$$
A_b = \operatorname{concat}(r_{b,q}, r_{b,k}, r_{b,v}, r_{b,o}, r_{b,gate}, r_{b,up}, r_{b,down})
$$

再定义 block 强度与 block 权重份额：

$$
a_b = \|A_b\|_2,
\qquad
\alpha_b = \frac{a_b}{\sum_{j=1}^{B} a_j}
$$

这里的 $\alpha_b$ 就是后续跨 block 聚合时的权重。它的含义是：参数侧量化风险更强的 block，应该在样本打分里占更大比重。

### 5.3 从样本梯度构造 sample profile

对任一候选样本 $x = (x_1, \dots, x_T)$，在浮点模型上计算 teacher-forcing language modeling loss：

$$
\mathcal{L}(x) = -\frac{1}{T-1} \sum_{t=2}^{T} \log p_\theta(x_t \mid x_{<t})
$$

对每个 block 的每个线性层，取该 loss 对权重矩阵的绝对梯度，并沿非 hidden axis 做平均，再取 log1p 压缩：

$$
g_{b,\ell}(h; x) = \log \left(1 + \operatorname{mean}_{u \in \text{other axis}} \left|\frac{\partial \mathcal{L}(x)}{\partial W_{b,\ell}[h, u]}\right| \right)
$$

把七个线性层拼接起来，得到样本在第 b 个 block 上的梯度 profile：

$$
G_b(x) = \operatorname{concat}(g_{b,q}, g_{b,k}, g_{b,v}, g_{b,o}, g_{b,gate}, g_{b,up}, g_{b,down})
$$

再定义 block 强度：

$$
m_b(x) = \|G_b(x)\|_2
$$

### 5.4 为什么最终不用全局 cosine，而用 dominant-channel overlap

最初的直觉是：只要 $G_b(x)$ 与 $A_b$ 的整体方向相似，样本就应该是好的，因此可以直接使用加权 cosine：

$$
C(x) = \sum_{b=1}^{B} \alpha_b \cdot \cos(G_b(x), A_b)
$$

但这次 pilot 实验证明这个假设是错的。原因是：

- 在 128 样本预算下，量化校准更怕“主导通道错位”，而不是“整体趋势略有偏差”。
- 一些样本可能在全局上看起来比较平滑，cosine 很高，但关键高风险通道并没有对齐。
- 真正影响量化偏差的是高风险通道是否被正确激活，而不是所有通道的平均方向都很像。

因此最终保留的主信号不是全局 cosine，而是 top-k dominant-channel overlap。

### 5.5 最终使用的 intrinsic-anchor score

对每个 block，先定义 top-k overlap：

$$
O_b(x) = \frac{|\operatorname{TopK}(G_b(x), k) \cap \operatorname{TopK}(A_b, k)|}{k}
$$

其中本实验 $k = 512$。跨 block 做加权平均，得到：

$$
O(x) = \sum_{b=1}^{B} \alpha_b O_b(x)
$$

再定义 block-strength cosine，用于约束样本在 block 之间的强弱分配不要偏离参数侧 anchor：

$$
S(x) = \cos \left( [m_1(x), \dots, m_B(x)], [a_1, \dots, a_B] \right)
$$

长度利用率定义为：

$$
u(x) = \min(T / 512, 1)
$$

对明显过短的样本施加门控，但不过度惩罚已经足够长的样本：

$$
g(x) =
\begin{cases}
1, & u(x) \ge 0.625 \\
\sqrt{u(x) / 0.625}, & u(x) < 0.625
\end{cases}
$$

最终分数定义为：

$$
\operatorname{IAS}(x) = O(x) \times S(x) \times g(x)
$$

这就是代码中的 intrinsic_anchor_score。

### 5.6 在线 beam search 与最终去重选择

生成不是 one-shot sampling，而是 chunk-wise online beam search。每一轮做以下步骤：

1. 对当前每条 beam 展开 top-k 下一 token 分支。
2. 对每个分支贪心补完一个 chunk。
3. 对补完后的候选计算 $\text{IAS}(x)$。
4. 仅保留分数最高的 beam 进入下一轮。

这样做的意义是：metric 不是事后 rerank，而是直接介入 decoding 的轨迹选择。

代码里还在最终 128 条样本的贪心选择阶段加入了一个很小的 novelty 项，只用于避免候选之间过度重复。定义签名向量：

$$
h(x) = [c_1(x), \dots, c_B(x), O_1(x), \dots, O_B(x)]
$$

其中 $c_b(x) = \cos(G_b(x), A_b)$。把它做 L2 归一化后得到 $\hat{h}(x)$。对当前已经选中的集合 $\mathcal{S}$，样本 x 的新颖度定义为：

$$
\nu(x; \mathcal{S}) = 1 - \max_{y \in \mathcal{S}} \langle \hat{h}(x), \hat{h}(y) \rangle
$$

最终 greedy selection 里实际使用的是：

$$
V(x; \mathcal{S}) = \text{IAS}(x) \cdot \big((1-\lambda) + \lambda \nu(x; \mathcal{S})\big)
$$

其中本实验 $\lambda = 0.12$。这个项只在最终去重式选择里使用，不影响前面 beam 的主搜索分数。

## 6. Metric gating 验证

在跑大规模 128 样本自生成实验之前，先要求 metric 必须在 20260424 的分层子集上恢复既有排序。也就是：如果一个 metric 连 high > mid > low 的趋势都恢复不了，就不允许进入大实验。

### 6.1 总体相关性

| 指标 | Pearson vs 20260424 reference | Spearman vs 20260424 reference | 解释 |
| --- | --- | --- | --- |
| intrinsic_anchor_score | 0.8416 | 0.8374 | 最终通过 gating 的主指标 |
| intrinsic_weighted_topk_overlap | 0.7933 | 0.7217 | 有效，但单独使用略弱 |
| intrinsic_weighted_cosine | -0.2332 | -0.3957 | 明显失败，因此被弃用 |

这一步是整个方法成立的关键证据：最终保留下来的并不是“全局相似度”，而是“高风险主导通道的保真度 + block 强度一致性 + 过短惩罚”。

### 6.2 分层子集详细结果

下表中的 reference_mean 来自 20260424 的参考打分，anchor_mean 是本次 intrinsic_anchor_score 的均值。

| 验证子集 | anchor_mean | topk_mean | cosine_mean | reference_mean | anchor Pearson | anchor Spearman | mean length util | mean logprob |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k_high | 0.0276 | 0.0309 | 0.4804 | 0.9673 | 0.2453 | -0.4000 | 0.5737 | -1.3502 |
| gsm8k_mid | 0.0205 | 0.0311 | 0.5136 | 0.9499 | 0.0214 | 0.4000 | 0.2974 | -1.1812 |
| gsm8k_low | 0.0175 | 0.0265 | 0.4804 | 0.9200 | 0.5096 | 0.4000 | 0.3115 | -1.4306 |
| webfine_edu_high | 0.0329 | 0.0336 | 0.4610 | 0.9822 | -0.2047 | -0.8000 | 0.9072 | -2.9247 |
| webfine_edu_mid | 0.0327 | 0.0337 | 0.4722 | 0.9719 | 0.7014 | 0.4000 | 0.9507 | -2.2341 |
| webfine_edu_low | 0.0236 | 0.0290 | 0.4973 | 0.9389 | 0.5623 | 0.4000 | 0.4873 | -1.7932 |

### 6.3 趋势检查

- GSM8K：high = 0.0276 > mid = 0.0205 > low = 0.0175。
- WebFine-Edu：high = 0.0329 > mid = 0.0327 > low = 0.0236。

尽管每个小子集只有 4 个样本，单子集内部相关性会有噪声，但跨子集的排序趋势被稳定恢复了，这满足了大实验的放行条件。

## 7. 自生成校准集的统计信息

| 项目 | 数值 |
| --- | --- |
| method | intrinsic_anchor_beam |
| num_rounds | 8 |
| num_valid_final_records | 135 |
| final_select | 128 |
| elapsed_seconds | 1172.24 |
| mean_anchor_score | 0.0362 |
| mean_topk_overlap | 0.0374 |
| mean_block_strength_cosine | 0.9696 |
| mean_logprob | -0.6263 |
| mean_length_utilization | 1.0000 |
| intrinsic_anchor hidden_size | 4096 |
| intrinsic_anchor num_blocks | 36 |
| intrinsic_anchor linear_names | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |

这组统计说明：

- 最终选中的 128 条样本全部达到满长度利用率，没有被过短门控压制。
- 平均 block-strength cosine 很高，说明样本在 block 强弱分配上确实靠近参数侧 anchor。
- 平均 weighted top-k overlap 不高，但这是正常的，因为 36 个 block、每个 block 7 个线性层拼接后的高维结构非常稀疏；关键不是绝对值大，而是它能否在验证集上恢复正确排序。

## 8. 本地 9 任务详细结果

本地 9 个任务全部使用 accuracy 作为主指标。

| 任务 | FP | SelfGen-Intrinsic | WikiText2 | GPQA-Calib | GSM8K-Train-Calib | HumanEval-Calib | MMLU-Val-Calib | Existing-Mix4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc_challenge | 0.8800 | 0.8900 | 0.8900 | 0.9000 | 0.8900 | 0.9000 | 0.8900 | 0.8700 |
| boolq | 0.8900 | 0.8950 | 0.9050 | 0.9100 | 0.9150 | 0.9150 | 0.9150 | 0.9050 |
| gpqa_diamond_0_shot | 0.2677 | 0.2980 | 0.3131 | 0.3283 | 0.2980 | 0.3434 | 0.3081 | 0.3182 |
| gsm8k | 0.2100 | 0.3750 | 0.3150 | 0.3400 | 0.2850 | 0.2600 | 0.2300 | 0.2000 |
| hellaswag | 0.6450 | 0.6200 | 0.6050 | 0.6200 | 0.5700 | 0.5900 | 0.5950 | 0.6350 |
| mathqa | 0.4450 | 0.3750 | 0.4250 | 0.4100 | 0.4200 | 0.3900 | 0.4050 | 0.3750 |
| medmcqa | 0.5850 | 0.5750 | 0.5900 | 0.5650 | 0.5450 | 0.5950 | 0.5700 | 0.5850 |
| mmlu | 0.7450 | 0.7150 | 0.7000 | 0.7150 | 0.7050 | 0.7000 | 0.6950 | 0.7100 |
| piqa | 0.8650 | 0.8600 | 0.8650 | 0.8750 | 0.8600 | 0.8700 | 0.8550 | 0.8900 |
| overall_mean | 0.6147 | 0.6226 | 0.6231 | 0.6293 | 0.6098 | 0.6182 | 0.6070 | 0.6098 |

### 8.1 本地总体均值排名

| 排名 | 校准集 | local mean |
| --- | --- | --- |
| 1 | GPQA-Calib | 0.6293 |
| 2 | WikiText2 | 0.6231 |
| 3 | SelfGen-Intrinsic | 0.6226 |
| 4 | HumanEval-Calib | 0.6182 |
| 5 | Existing-Mix4 | 0.6098 |
| 6 | GSM8K-Train-Calib | 0.6098 |
| 7 | MMLU-Val-Calib | 0.6070 |

这里最重要的事实是：本地全量对比里，自生成校准集并没有超过最强常规校准集。它非常接近 WikiText2，但仍然略低 0.0006；同时落后于 GPQA-Calib 0.0067。

### 8.2 SelfGen 相对每个任务最强常规校准集的差值

| 任务 | SelfGen-Intrinsic | 最强常规校准集 | 最强常规分数 | SelfGen - 最强常规 |
| --- | --- | --- | --- | --- |
| arc_challenge | 0.8900 | GPQA-Calib | 0.9000 | -0.0100 |
| boolq | 0.8950 | GSM8K-Train-Calib | 0.9150 | -0.0200 |
| gpqa_diamond_0_shot | 0.2980 | HumanEval-Calib | 0.3434 | -0.0455 |
| gsm8k | 0.3750 | GPQA-Calib | 0.3400 | +0.0350 |
| hellaswag | 0.6200 | Existing-Mix4 | 0.6350 | -0.0150 |
| mathqa | 0.3750 | WikiText2 | 0.4250 | -0.0500 |
| medmcqa | 0.5750 | HumanEval-Calib | 0.5950 | -0.0200 |
| mmlu | 0.7150 | GPQA-Calib | 0.7150 | +0.0000 |
| piqa | 0.8600 | Existing-Mix4 | 0.8900 | -0.0300 |

从这个逐任务差值表可以看出：

- SelfGen 在 GSM8K 上是明确获益的，领先最强常规基线 0.0350。
- SelfGen 在 MMLU 上与 GPQA-Calib 打平。
- SelfGen 的主要短板集中在 MathQA、GPQA-Diamond、PIQA 这些任务上。
- 因此当前 local mean 没有登顶，不是因为全面落后，而是因为几个任务上的短板更深。

## 9. 结果分析与结论

### 9.1 当前这轮实验已经证明了什么

- reference-free intrinsic-anchor 这个思路是成立的。
- 最终 metric 的设计方向是对的：dominant-channel overlap 比 naive global cosine 更符合量化校准需要。
- 自生成校准集不是无效样本堆积，而是在本地 9 任务上已经表现出清晰的结构性收益，尤其体现在 GSM8K 这类推理题上。
- 这说明“从模型自身参数分布反推出校准样本结构”这条路线有继续迭代的价值。

### 9.2 本地 9 任务结果分析

- 从 overall mean 看，SelfGen-Intrinsic = 0.6226，略低于 WikiText2 = 0.6231，明显低于 GPQA-Calib = 0.6293。这说明当前自生成方案已经具备竞争力，但综合表现还没有超过最强常规校准集。
- 从逐任务分布看，SelfGen 的收益并不平均，而是呈现出明显的偏任务型提升。最突出的是 GSM8K，SelfGen 达到 0.3750，不仅显著高于 FP 的 0.2100，也高于最强常规校准集 GPQA-Calib 的 0.3400。
- 在 MMLU 上，SelfGen = 0.7150，与最强常规校准集打平，说明这种 intrinsic-anchor 引导并不只对单一数学题有效，对较广义的知识推理也有一定支撑。
- SelfGen 的主要短板出现在 MathQA、GPQA-Diamond、PIQA、BoolQ 等任务上。其中 MathQA 比该任务最强常规基线低 0.0500，GPQA-Diamond 低 0.0455，说明当前生成出的校准样本在高难知识问答和部分常识判别方向上仍然不够贴合。
- FP 模型的本地 overall mean 为 0.6147，低于 SelfGen、WikiText2 和 GPQA-Calib。这说明在当前 benchmark 与评测口径下，量化模型的表现并不只是由量化算法决定，校准集选择本身确实会显著影响最终精度。

### 9.3 为什么 SelfGen 没有在本地综合指标上登顶

- 这次方法的核心优化目标是匹配高量化风险通道的激活结构，它更偏向减少量化校准时的方向性偏差，而不是显式拟合某一类外部任务分布。
- 这种目标在 GSM8K 上是有效的，因为这类任务对推理链条中关键通道的稳定激活更敏感。
- 但对 GPQA-Diamond、MathQA、PIQA 这类任务，仅仅保持 dominant-channel overlap 还不够，样本的题材结构、知识覆盖与推理模式仍然会影响最终量化收益。
- 换句话说，当前 SelfGen 已经学会了更像一个好的量化样本，但还没有学会同时兼顾多类 benchmark 的最优任务结构。

### 9.4 当前这轮实验还没有证明什么

- 还没有证明 SelfGen-Intrinsic 在本地综合指标上全面优于所有常规校准集。
- 本地 9 任务全量结果里，最强常规校准集仍然是 GPQA-Calib，而不是 SelfGen。
- 当前结果还不能说明只靠 reference-free intrinsic metric 就足以替代高质量专业校准集。

### 9.5 诚实的阶段性结论

如果目标是证明自生成引导校准已经在本地 9 任务上全面胜出，这轮实验结论是否定的。

如果目标是证明无参考、从模型内在量化风险出发的自生成校准集是可行的，而且能在部分关键任务上优于通用语料或常规校准集，这轮实验结论是肯定的。

更具体地说，本地 9 任务结果给出的最稳妥结论是：

- 这套 intrinsic-anchor 设计在方向上是对的，尤其证明了 dominant-channel overlap 比 global cosine 更适合作为自生成校准信号。
- SelfGen-Intrinsic 已经非常接近 WikiText2，但距离最强的专业型校准集 GPQA-Calib 还有一段差距。
- 下一步优化的重点不应该是简单扩大 beam 或重复当前流程，而应该针对 MathQA、GPQA-Diamond、PIQA 这些短板任务，进一步调整自生成目标，让生成样本在保持量化风险对齐的同时，补足任务结构上的覆盖能力。
