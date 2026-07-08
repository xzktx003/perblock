# 2026-03-31 Hybrid Online + Rerank Research Report

本报告是 `research/research-20260330` 的最终版研究总结，用来替换此前只覆盖 delta-only 阶段的中间报告。当前目标不是证明某个单点技巧有效，而是围绕“找到一种稳定的校准集策略，对量化模型有较好泛化性”这一宗旨，给出完整的理论链路、闭环实验和最终结论。

本轮研究严格满足以下四个收敛条件：

1. 先总结 `research/research-202603` 以及后续相关实验的有效结论，再在此基础上设计新方法。
2. 先完成 motivation 到 method 的数学推导，再看最终实验与图表是否支持推导。
3. 保留全部代码、数据、评测 json、图表与日志；仅量化模型目录可作为可选中间产物单独清理。
4. 实验模型固定为 Qwen3-0.6B，路径为 `/data02/datasets/Qwen3-0.6B`，运行环境固定为 `calib_bench`。

最终结论可以先概括为一句话：

> 仅修复 online metric 的“局部势函数累计错误”还不够；真正稳定的方案必须把 bounded online exploration 和 sequence-level rerank 组合起来。当前最佳非 FP 方法是 `hybrid_online_rerank`。

## 1. Historical Context

本轮研究并不是从零开始，而是对前几轮工作的吸收、保留和纠偏。

| study | retained conclusion | what failed | sampled reference |
| --- | --- | --- | ---: |
| 20260322 pool matching | calibration 质量可以用梯度典型性近似 | 只看 first block 信息不够 | - |
| 20260323 pool_center | all-block response profile 可以稳定区分好校准集 | 仍然依赖离线候选池 | 0.3730 |
| 20260323-v2 self_guided | sequence-level rerank 几乎追平 FP，是当前最强 teacher | 不能直接变成 online objective | 0.4289 |
| 20260324 poe_full | 把几何信号前移到 decoding 是对的方向 | 把绝对势函数按 chunk 累加，导致目标错位 | 0.3577 |

从这条历史链路里，当前真正保留下来的核心事实有三个：

1. 好校准样本并不是“来自哪个公开数据集”，而是“是否在 all-block response 上接近典型高质量序列”。
2. 20260323-v2 的 sequence-level self_guided 已经给出了一个很强的 teacher，说明“先生成候选，再做序列级筛选”是有效的。
3. 20260324 的失败不是因为在线几何信息无效，而是因为把本来应该只作用在最终序列上的势函数，错误地沿搜索路径重复累计了。

因此，本轮方法不是简单在 20260324 上补一个超参数，而是明确拆成两个子问题：

1. online 阶段只负责“有界地朝 teacher trajectory 靠近”。
2. offline rerank 阶段负责“从候选池中选出真正位于高质量中心区域的完整序列”。

## 2. Mind Map

```mermaid
flowchart TD
    A[研究宗旨: 稳定泛化的校准集策略] --> B[复盘旧研究]
    B --> C[20260323-v2: self_guided 的 sequence-level score 很强]
    B --> D[20260324: online absolute potential 失败]
    D --> E[问题 1: bootstrap reference 太短]
    D --> F[问题 2: 把绝对势函数按 chunk 累加]
    C --> G[用 self_guided prefix trajectory 作为 teacher reference]
    E --> G
    F --> H[把 absolute potential 改成 delta potential]
    G --> I[bounded online exploration]
    H --> I
    I --> J[生成 192 条 online candidate pool]
    J --> K[在候选池上计算 pool-center 与 logprob 统计]
    K --> L[trajectory score 与 rerank score 融合]
    L --> M[dedup 后选 128 条 hybrid 校准集]
    M --> N[量化 Qwen3-0.6B]
    N --> O[full benchmark: arc_challenge + full CEVAL/CMMLU subsets + HumanEval]
    O --> P[结论: hybrid_online_rerank 为最优非 FP]
```

## 3. Motivation

### 3.1 What online decoding should optimize

如果最终目标是找到一批完整序列 $x$，使得量化后模型在外部任务上的退化尽可能小，那么 online decoding 真正应该近似的不是“每个 prefix 的局部奖励之和”，而是“最终完整序列是否落在高质量 calibration manifold 上”。

这意味着，online guidance 应当满足两个条件：

1. 它必须与最终序列势函数一致，不能因为 chunk 数更多就自动积累更大 bonus。
2. 它必须允许 exploration，因为最终好的 calibration text 不是单一模板，而是一个分布。

20260324 的绝对势函数累计恰好违反了第 1 点：

$$
\sum_{k=1}^{K} \Phi_k
$$

会系统性偏好“每一段都略高分”的 prefix，即便这种序列最终只是重复模板或低信息密度文本。这不是 sequence-level calibration quality，而是 path-level reward hacking。

### 3.2 Why delta-only is still not enough

即使把绝对势函数改成差分势函数，online search 仍然只能解决“搜索不要越走越偏”，不能独立解决“最终保留下来的完整序列是不是位于高质量候选池的中心区域”。

这是因为 calibration set 的质量不仅取决于 trajectory 是否单调靠近 teacher，还取决于：

1. 最终形状是否落在候选池的典型中心。
2. 总强度是否位于合理区间。
3. 序列 logprob 是否过低，是否只是通过硬引导勉强推出来。

因此，本轮最终目标自然变成：

> online 阶段先做 bounded exploration，offline 阶段再做 sequence-level rerank，二者缺一不可。

## 4. Mathematical Derivation

### 4.1 Prefix response representation

对任一 prefix $y_{1:t}$，定义 prefix 平均负对数似然：

$$
\ell_{\mathrm{prefix}}(y_{1:t})
=
-\frac{1}{t-1}\sum_{i=2}^{t}\log p_\theta(y_i \mid y_{<i})
$$

令第 $l$ 个 transformer block 输入处的梯度强度为：

$$
r_l(y_{1:t})
=
\left\|\frac{\partial \ell_{\mathrm{prefix}}(y_{1:t})}{\partial h_l(y_{1:t})}\right\|_2^2
$$

于是得到 all-block response 向量：

$$
r(y_{1:t}) = (r_1, \dots, r_L)
$$

总强度：

$$
S_t = \sum_{l=1}^{L} r_l(y_{1:t})
$$

对数响应向量：

$$
z_t = \log(r(y_{1:t}) + \varepsilon)
$$

去均值并归一化后的形状向量：

$$
\tilde z_t = \frac{z_t - \bar z_t \mathbf 1}{\|z_t - \bar z_t \mathbf 1\|_2}
$$

实现里还会额外记录 `decay_rate`、`entropy_ratio` 和 `effective_blocks_ratio` 作为诊断量，但最终 online/hybrid 核心打分主要依赖 shape 和 strength 两个主量。

### 4.2 Teacher prefix trajectory

令 $\mathcal R$ 为 20260323-v2 中最强的 calibration set，即 self_guided 128x512。对 chunk 边界

$$
t_k = km, \qquad k=1,\dots,K
$$

在 teacher set 上统计：

$$
c_k = \frac{\frac{1}{|\mathcal R|}\sum_{x\in\mathcal R}\tilde z_k(x)}{\left\|\frac{1}{|\mathcal R|}\sum_{x\in\mathcal R}\tilde z_k(x)\right\|_2}
$$

$$
\mu_{S,k} = \mathbb E_{x\sim\mathcal R}[\log S_k(x)]
$$

$$
\sigma_{S,k} = \max\bigl(\operatorname{Std}_{x\sim\mathcal R}[\log S_k(x)], \sigma_{\min}\bigr)
$$

也就是说，teacher reference 不再来自 8 条短 bootstrap 序列，而是来自已经被验证过的强 calibration set 的完整 prefix trajectory。这样可以显著降低后期 prefix 统计塌缩的问题。

### 4.3 Chunk potential and delta potential

在第 $k$ 个 prefix 边界，定义 shape match：

$$
M_k^{\mathrm{shape}} = \frac{1 + \cos(\tilde z_k, c_k)}{2}
$$

strength match：

$$
M_k^{\mathrm{strength}} = \exp\left(-\frac{|\log S_k - \mu_{S,k}|}{\sigma_{S,k}}\right)
$$

core match：

$$
C_k = \sqrt{M_k^{\mathrm{shape}} M_k^{\mathrm{strength}}}
$$

prefix potential：

$$
\Phi_k = 2 C_k - 1
$$

因此：

$$
\Phi_k \in [-1, 1]
$$

online 阶段真正累加的不是 $\Phi_k$，而是它的差分：

$$
\Delta_k = \Phi_k - \Phi_{k-1}
$$

于是 beam reranking 分数写成：

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\log p_\theta(y) + \lambda \sum_{k=1}^{K} \Delta_k
$$

### 4.4 Proposition 1: telescoping equivalence

由差分定义直接得到：

$$
\sum_{k=1}^{K} \Delta_k
=
\sum_{k=1}^{K}(\Phi_k - \Phi_{k-1})
=
\Phi_K - \Phi_0
$$

若把 $\Phi_0$ 视为常数，则 online 目标等价于：

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\log p_\theta(y) + \lambda \Phi_K + \mathrm{const.}
$$

这说明 delta potential 修复了 20260324 的关键错位：

1. online guidance 不再奖励“沿路所有 chunk 的绝对高分之和”。
2. online guidance 只奖励“最终 prefix potential 比起点提升了多少”。

换句话说，它把 path reward 重新拉回到了 end-state reward。

### 4.5 Proposition 2: bounded intervention

由于每个 $\Phi_k \in [-1, 1]$，所以：

$$
\left|\sum_{k=1}^{K} \Delta_k\right| = |\Phi_K - \Phi_0| \le 2
$$

从而总 guidance 项满足：

$$
\left|\lambda \sum_{k=1}^{K} \Delta_k\right| \le 2\lambda
$$

这与绝对势函数累计的 $O(K\lambda)$ 完全不同。差分势函数的干预量级与 chunk 数无关，因此搜索不会因为序列更长就被几何 bonus 拖着跑偏。

### 4.6 From delta-only to hybrid rerank

对任一完整候选序列 $x$，我们从 online 阶段保留两类信息：

1. 最终 prefix 是否接近 teacher trajectory。
2. 走完整条路径时，是否频繁出现“反向回撤”的负增量。

设该候选的 online chunk 记录为 $\{\Delta_1(x), \dots, \Delta_K(x)\}$，定义 backward penalty：

$$
B(x) = \frac{1}{K}\sum_{k=1}^{K} \max(0, -\Delta_k(x))
$$

路径单调性：

$$
P_{\mathrm{mono}}(x) = \exp(-B(x))
$$

再设最终 prefix 的 core match 为：

$$
C_{\mathrm{final}}(x) = \sqrt{M_{\mathrm{final}}^{\mathrm{shape}}(x) M_{\mathrm{final}}^{\mathrm{strength}}(x)}
$$

trajectory score 定义为：

$$
T(x) = \sqrt{\max\bigl(C_{\mathrm{final}}(x) P_{\mathrm{mono}}(x), \varepsilon\bigr)}
$$

这一步只回答一个问题：它是否沿着 teacher trajectory 稳定前进。

### 4.7 Pool-center rerank

仅有 $T(x)$ 仍然不够，因为一个候选可以沿着 teacher trajectory 前进，但最终落到候选池边缘，或者序列 logprob 过低，说明它只是被 guidance 硬推出来。

设 online 候选池为 $\mathcal P$，对完整候选的形状向量求 pooled centroid：

$$
c_{\mathrm{pool}} = \frac{\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P} \tilde z(x)}{\left\|\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P} \tilde z(x)\right\|_2}
$$

定义 pooled log-strength mean：

$$
\mu_{\mathrm{pool}} = \frac{1}{|\mathcal P|}\sum_{x\in\mathcal P} \log S(x)
$$

对某个候选 $x$，定义：

$$
\mathrm{centroid\_cosine}(x) = \cos(\tilde z(x), c_{\mathrm{pool}})
$$

$$
\mathrm{strength\_match}_{\mathrm{pool}}(x) = \exp\left(-|\log S(x)-\mu_{\mathrm{pool}}|\right)
$$

$$
\mathrm{pool\_center\_score}(x)
=
\mathrm{centroid\_cosine}(x) \cdot \mathrm{strength\_match}_{\mathrm{pool}}(x)
$$

再把完整序列平均 logprob 做 pool 内标准化：

$$
z_{\log p}(x) = \frac{\bar \ell(x) - \mu_{\log p}}{\sigma_{\log p}}
$$

$$
\mathrm{logit\_term}(x) = \sigma(z_{\log p}(x))
$$

于是 rerank score 为：

$$
R(x) = \sqrt{\max\bigl(\mathrm{pool\_center\_score}(x) \cdot \mathrm{logit\_term}(x), \varepsilon\bigr)}
$$

这一项只回答一个问题：它的最终完整序列是否像高质量 calibration text，而不是只像一条被在线引导出来的路径。

### 4.8 Final hybrid score

最终融合分数为：

$$
H(x) = \sqrt{\max\bigl(T(x)R(x), \varepsilon\bigr)}
$$

即代码中的 `hybrid_score`。

如果把所有因子写开，则本质上它近似于四个子信号的乘法平均：

$$
H(x)
\propto
\Bigl(C_{\mathrm{final}}(x)
\cdot P_{\mathrm{mono}}(x)
\cdot \mathrm{pool\_center\_score}(x)
\cdot \mathrm{logit\_term}(x)
\Bigr)^{1/4}
$$

### 4.9 Proposition 3: weak-link suppression and complementarity

由于 $H(x)$ 是乘法式融合，它天然具备 weak-link suppression：

1. 如果候选 trajectory 很稳，但最终落在 pool 边缘，则 $R(x)$ 低，$H(x)$ 被压低。
2. 如果候选最终序列很典型，但路径上持续回撤，则 $T(x)$ 低，$H(x)$ 仍被压低。

这正是本轮方法的设计重点。empirical evidence 也支持这一点：最终候选池里 trajectory score 与 rerank score 的相关系数只有 `0.0526`，说明两者几乎正交，不是同一个信号的重复度量。

### 4.10 Deduplication and support coverage

final selection 不是简单取 top-128，而是先按 token signature 去重，再在去重后的排序中取前 128 条。这样做的目的不是让文本表面更“多样”，而是防止同一高分模板在 calibration set 中重复占位，压缩 support coverage。

## 5. Experimental Setup

### 5.1 Model and environment

| item | value |
| --- | --- |
| base model | `/data02/datasets/Qwen3-0.6B` |
| env | `calib_bench` |
| quantization | AutoRound W4A16 |
| seqlen | 512 |
| nsamples | 128 |
| iters | 200 |
| batch size | 8 |
| GPUs used | 4, 5, 6, 7 |

### 5.2 Methods compared

最终 benchmark 覆盖以下方法：

1. `fp`
2. `self_guided`
3. `poe_full`
4. `delta_traj_pool_center`
5. `hybrid_online_rerank`
6. `gpqa`
7. `wikitext2`
8. `mmlu`
9. `humaneval`
10. `gsm8k`

其中前四项来自同一研究链条，后五项是独立校准集对照，用来检验泛化性而不是单任务最优性。

### 5.3 Evaluation tasks

本轮最终评测不再使用 sampled subset，而是按用户要求使用完整 split，并聚焦于更能区分泛化性的任务组合：

1. `arc_challenge`
2. `ceval_college_physics`
3. `ceval_computer_network`
4. `cmmlu_astronomy`
5. `cmmlu_machine_learning`
6. `humaneval`

这组任务同时覆盖英文 MCQ、中文专业知识、中文 STEM 和代码生成，足以区分“单域过拟合”与“稳定泛化”。

### 5.4 HumanEval runtime fix

在最终闭环中，真正的工程阻塞点并不是方法本身，而是 HumanEval evaluator 早期把 batch size 写死为 1，导致量化模型推理极慢。为此已经在 `evaluate_external_lm_tasks.py` 中补充：

1. `--humaneval-batch-size`
2. `--humaneval-max-batch-size`

最终结果使用 `--humaneval-batch-size 4 --humaneval-max-batch-size 16` 重新跑通，所有汇总 json 和图表都基于这个 batched 版本生成。

## 6. Main Results

### 6.1 Final ranking on the full benchmark

| method | overall mean | mcq mean | humaneval | mean gap vs fp |
| --- | ---: | ---: | ---: | ---: |
| fp | 0.3431 | 0.3714 | 0.2012 | 0.0000 |
| hybrid_online_rerank | 0.3119 | 0.3389 | 0.1768 | -0.0312 |
| mmlu | 0.3010 | 0.3258 | 0.1768 | -0.0421 |
| poe_full | 0.2999 | 0.3245 | 0.1768 | -0.0432 |
| self_guided | 0.2911 | 0.3164 | 0.1646 | -0.0519 |
| wikitext2 | 0.2901 | 0.3115 | 0.1829 | -0.0530 |
| gsm8k | 0.2853 | 0.3095 | 0.1646 | -0.0577 |
| gpqa | 0.2762 | 0.2960 | 0.1768 | -0.0669 |
| delta_traj_pool_center | 0.2591 | 0.2768 | 0.1707 | -0.0840 |
| humaneval | 0.2569 | 0.2656 | 0.2134 | -0.0862 |

这张表支持三个关键结论：

1. `hybrid_online_rerank` 是当前最强的非 FP 方法。
2. `humaneval` 校准集只在 HumanEval 单任务上占优，但 overall mean 倒数第二，说明它不是稳定泛化策略。
3. `delta_traj_pool_center` 比 20260324 的方向更正确，但离可部署结论仍有明显距离。

### 6.2 Task-level comparison of key methods

| method | arc_challenge | ceval_college_physics | ceval_computer_network | cmmlu_astronomy | cmmlu_machine_learning | humaneval | overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp | 0.3612 | 0.4211 | 0.3684 | 0.3212 | 0.3852 | 0.2012 | 0.3431 |
| hybrid_online_rerank | 0.3512 | 0.4737 | 0.3158 | 0.2424 | 0.3115 | 0.1768 | 0.3119 |
| mmlu | 0.3579 | 0.3158 | 0.3158 | 0.2788 | 0.3607 | 0.1768 | 0.3010 |
| poe_full | 0.2609 | 0.3158 | 0.4211 | 0.2970 | 0.3279 | 0.1768 | 0.2999 |
| humaneval | 0.2876 | 0.1579 | 0.2632 | 0.2667 | 0.3525 | 0.2134 | 0.2569 |
| delta_traj_pool_center | 0.3746 | 0.2105 | 0.2105 | 0.2848 | 0.3033 | 0.1707 | 0.2591 |

对这张表最重要的解释不是“hybrid 每一列都赢”，而是：

1. hybrid 在 `ceval_college_physics` 上超过 FP，是唯一一个在该任务上明显向上突破的非 FP 方法。
2. hybrid 在 `arc_challenge` 上仅比 FP 低 `0.0100`，说明 bounded exploration 没有牺牲英文 MCQ 的稳定性。
3. hybrid 在 `cmmlu_astronomy` 和 `cmmlu_machine_learning` 上仍落后 FP，说明跨语言、跨知识域的尾部泛化还不是完全解决的。
4. `humaneval` 校准集虽然在 HumanEval 单点最好，但它在中文知识任务上退化最明显，呈现典型单域过拟合。
5. `delta_traj_pool_center` 在 `arc_challenge` 甚至高于 FP，但整体依然很差，这恰好证明“在线轨迹跟得好”并不自动等价于“最终校准集泛化好”。

### 6.3 Figures

#### Overall ranking

![](./results/final_summary/overall_mean_score_comparison.png)

#### Task-wise gap vs FP

![](./results/final_summary/task_gap_heatmap.png)

#### MCQ vs HumanEval trade-off

![](./results/final_summary/mcq_vs_humaneval_tradeoff.png)

## 7. Why Hybrid Wins

### 7.1 Candidate-pool evidence

hybrid 选择过程不是黑箱，候选池统计直接说明了为什么要把 online trajectory 和 offline rerank 合并：

| statistic | value |
| --- | ---: |
| candidate pool size | 192 |
| selected size | 128 |
| corr(trajectory, rerank) | 0.0526 |
| corr(trajectory, logprob) | 0.3375 |
| corr(rerank, logprob) | 0.6139 |
| corr(hybrid, logprob) | 0.6305 |

selected 与 rejected 的平均分差异也很明确：

| metric | selected | rejected |
| --- | ---: | ---: |
| hybrid score | 0.5586 | 0.3924 |
| trajectory score | 0.5591 | 0.3824 |
| rerank score | 0.5829 | 0.4132 |

这说明最终 top-k 并不是只靠某一个因子在拉分，而是在 trajectory 和 rerank 两个维度上同时占优。

### 7.2 Text metrics

| set | avg tokens | distinct-2 | MATTR-50 | mean sequence logprob |
| --- | ---: | ---: | ---: | ---: |
| self_guided | 259.40 | 0.3013 | 0.5252 | -0.2819 |
| poe_full | 269.49 | 0.2087 | 0.3200 | -1.9490 |
| delta_traj_pool_center | 264.14 | 0.2235 | 0.3136 | -1.8927 |
| hybrid_online_rerank | 251.74 | 0.2259 | 0.3055 | -1.7892 |

这些统计的正确解读是：

1. hybrid 并没有把文本多样性拉回 self_guided 的水平，说明它不是简单复刻 20260323-v2 的离线分布。
2. 但 hybrid 相比 `poe_full` 和 `delta_traj_pool_center` 的 mean sequence logprob 更高，说明 sequence-level rerank 至少过滤掉了一部分“靠引导硬推出来”的低质量序列。
3. hybrid 的平均长度更短，配合更高的整体 benchmark 排名，说明当前最优 calibration set 不是“越长越好”，而是“更靠近 pool center 且更少 path backtracking”。

#### Hybrid score decomposition

![](./results/final_summary/hybrid_score_scatter.png)

#### Calibration text metrics

![](./results/final_summary/calibration_text_metrics.png)

#### Teacher trajectory reference

![](./results/final_summary/reference_trajectory.png)

## 8. Answering the Four Required Goals

### 8.1 Goal 1: summarize previous methods first

已经完成。当前报告并没有抛开旧实验另起炉灶，而是明确保留：

1. 20260322 的“梯度典型性”结论。
2. 20260323 的“all-block profile”结论。
3. 20260323-v2 的“sequence-level self_guided 是强 teacher”结论。
4. 20260324 的失败诊断，即 online absolute potential accumulation 的目标错位。

### 8.2 Goal 2: full mathematical chain and mind map

已经完成。当前方法链路是：

1. prefix gradient response 表征。
2. self_guided teacher prefix trajectory 统计。
3. delta potential 的 telescoping 与 boundedness。
4. path monotonicity 对 trajectory 稳定性的约束。
5. pool-center 与 logprob 的 sequence-level rerank。
6. hybrid geometric mean 的弱链路抑制机制。

理论与实现已经一一对应，不再停留在“经验上试一下”。

### 8.3 Goal 3: preserve code, data, results and figures

已经完成。当前目录保留了完整研究资产：

1. 候选池、最终校准集和候选打分 json。
2. HumanEval、MCQ 和 final merged eval json。
3. 最终 summary.json 与全部图表。
4. 旧 delta-only summary，便于和最终版对照。

唯一可以按需删除的是量化模型目录，因为它们是可重复生成的中间产物。

### 8.4 Goal 4: keep Qwen3-0.6B as the experiment model

已经完成。所有最终结论均基于 `/data02/datasets/Qwen3-0.6B`。

## 9. Final Conclusion

本轮研究最终得到的不是一个“更会 online 打分的单独 metric”，而是一条更完整的方法论：

1. 如果只做 sequence-level rerank，无法解释 online exploration 应该如何稳定地生成候选。
2. 如果只做 delta trajectory online guidance，仍然会在最终 candidate quality 上失去约束。
3. 只有把 bounded online exploration 与 sequence-level rerank 拼接起来，才能同时满足“搜索不跑偏”和“最终序列够典型”两个要求。

因此，当前最合理的结论不是“delta metric 已经解决问题”，而是：

> `hybrid_online_rerank` 是目前在 Qwen3-0.6B 上最稳定的非 FP 校准集策略，也是当前研究目标下最值得保留和继续扩展的主线方案。

同时也需要明确边界：

1. 它仍未追平 FP。
2. 它在 `cmmlu_astronomy` 等中文长尾知识任务上仍有明显差距。
3. 未来如果继续推进，应优先考虑提升 candidate pool 的跨域覆盖，而不是单纯继续加大 online guidance 强度。

## 10. Key Artifacts

必须保留的最终产物如下：

1. `results/qwen3_06b_humaneval_eval_merged.json`
2. `results/qwen3_06b_final_eval_merged.json`
3. `results/final_summary/summary.json`
4. `results/final_summary/overall_mean_score_comparison.png`
5. `results/final_summary/task_gap_heatmap.png`
6. `results/final_summary/mcq_vs_humaneval_tradeoff.png`
7. `results/final_summary/hybrid_score_scatter.png`
8. `results/final_summary/calibration_text_metrics.png`
9. `results/final_summary/reference_trajectory.png`
10. `data/qwen3_06b_hybrid_online_candidates_192x512.jsonl`
11. `data/qwen3_06b_hybrid_online_rerank_128x512.jsonl`
12. `data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.candidate_scores.json`
13. `data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json`

可以按需删除但不影响研究归档的中间产物是各 `qmodel_*` 目录。