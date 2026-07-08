# hybrid_rerank_online 是怎么做出来的

## 先说结论

先把名字统一一下：你说的 `hybrid_rerank_online`，在仓库和研究报告里的正式名字是 `hybrid_online_rerank`。

当前 research 主线里，它仍然是“最强非 FP 方法”。证据有两层：

1. 在 20260330 的正式总结里，它在 6 个任务上的 overall mean 是 `0.3119`，是非 FP 方法第一名，见 [research/research-20260330/REPORT.md 第 427 行](research/research-20260330/REPORT.md#L427) 和 [research/research-20260330/results/final_summary/summary.json 第 255-258 行](research/research-20260330/results/final_summary/summary.json#L255-L258)。
2. 在 20260331 的后续 teacher-free 研究里，新方法 `intrinsic_equilibrium_dopt` 没有超过它；`hybrid_online_rerank` 仍排第 2，而新方法排第 11，见 [research/research-20260331/METHOD_COMPARISON.md 第 262-282 行](research/research-20260331/METHOD_COMPARISON.md#L262-L282)。

一句话理解它的核心思路：

> 先用上一轮已经验证过的强校准集，提炼出一条“老师 prefix 轨迹”；再在线生成 192 条候选文本，让每 128 个 token 的前缀尽量沿着这条轨迹前进；最后不是直接拿在线分最高的，而是再做一次终局重排，只保留“路径走得稳，而且最后成品也像高质量校准文本”的样本。

这套方法最后输出的正式校准集文件是：

- [research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl)
- 对应的元数据在 [research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json)
- 全部候选分数在 [research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.candidate_scores.json](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.candidate_scores.json)

## 一张流程图看懂

```mermaid
flowchart LR
    A[self_guided 128x512 teacher set] --> B[提取 128/256/384/512 的 prefix 轨迹统计]
    B --> C[在线生成 192 条候选]
    C --> D[按 delta potential 做 online guidance]
    D --> E[对完整序列算 trajectory score]
    E --> F[对候选池再算 rerank score]
    F --> G[hybrid score 排序 + 去重]
    G --> H[选出 128 条最终 calibration set]
```

## 1. 这套方法到底在优化什么

研究里的基本判断是：

1. 好的校准样本，不是“看起来像自然语言”就够了。
2. 更关键的是，它要让模型内部各层看到的梯度响应分布，接近高质量样本的典型形状。
3. 但也不能只看内部梯度几何，否则容易选到被硬引导出来、表面很怪的序列。

所以 `hybrid_online_rerank` 实际上同时优化两件事：

1. 路径质量：生成过程中，prefix 有没有越来越接近高质量 teacher 轨迹。
2. 终局质量：最后整条 512-token 序列，是不是落在高质量候选池的中心区域，而且 logprob 也不太差。

这一点在方法对比文档里说得很直接：

- [research/research-20260330/METHOD_COMPARISON.md 第 299 行](research/research-20260330/METHOD_COMPARISON.md#L299)
- [research/research-20260330/METHOD_COMPARISON.md 第 406 行](research/research-20260330/METHOD_COMPARISON.md#L406)
- [research/research-20260330/METHOD_COMPARISON.md 第 421 行](research/research-20260330/METHOD_COMPARISON.md#L421)

## 2. 先看最核心的数学量

下面这些量是整套方法的骨架。先读懂它们，后面的步骤就顺了。

### 2.1 prefix loss 和 block response

对前缀 $y_{1:t}$，定义 prefix 平均负对数似然：

$$
\ell_{\mathrm{prefix}}(y_{1:t})
=
-\frac{1}{t-1}\sum_{i=2}^{t}\log p_\theta(y_i\mid y_{<i})
$$

对第 $l$ 个 Transformer block 输入处的梯度强度，定义为：

$$
r_l(y_{1:t})
=
\left\|\frac{\partial \ell_{\mathrm{prefix}}(y_{1:t})}{\partial h_l(y_{1:t})}\right\|_2^2
$$

把所有 block 拼起来，就得到 all-block response 向量：

$$
r(y_{1:t})=(r_1,\dots,r_L)
$$

总强度：

$$
S_t=\sum_{l=1}^{L} r_l(y_{1:t})
$$

对数响应向量：

$$
z_t = \log(r(y_{1:t}) + \varepsilon)
$$

去均值并归一化后的形状向量：

$$
\tilde z_t = \frac{z_t - \bar z_t\mathbf 1}{\|z_t - \bar z_t\mathbf 1\|_2}
$$

参数说明：

1. $y_{1:t}$ 是当前前缀 token 序列，长度为 $t$。
2. $p_\theta$ 是模型的条件分布，$\theta$ 是模型参数。
3. $h_l(y_{1:t})$ 是第 $l$ 个 Transformer block 输入处对应这个前缀的 hidden state。
4. $L$ 是总 block 数。
5. $r_l(y_{1:t})$ 是第 $l$ 层对 prefix loss 的梯度能量。
6. $S_t$ 是所有层梯度能量之和，也就是总响应强度。
7. $z_t$ 是对各层响应取对数后的向量，$\varepsilon$ 是防止取对数时数值不稳定的很小常数。
8. $\bar z_t$ 是 $z_t$ 各维分量的平均值，$\mathbf 1$ 是全 1 向量。

物理 / 几何意义：

1. $\ell_{\mathrm{prefix}}$ 可以看成“这个前缀让模型有多吃力”的平均能量；越大说明模型越不确定。
2. $r_l$ 可以看成“如果第 $l$ 层的表示发生一个极小扰动，prefix loss 会被放大多少”；越大说明这一层对当前前缀更敏感。
3. $S_t$ 是整条前缀在全网里的总受力大小，像一个整体能量标尺。
4. $\tilde z_t$ 丢掉了绝对大小，只保留“各层之间怎么分配能量”的相对形状；几何上它是落在单位球面上的一个方向向量。

直白理解：

1. $S_t$ 看“整体激活强不强”。
2. $\tilde z_t$ 看“28 层之间的相对形状像不像好样本”。
3. 这两个量比单纯看文本表面更接近量化真正关心的内部响应几何。

对应实现：

- 提取 block hidden 并保留梯度：[research/research-20260330/online_metric_utils.py 第 182-210 行](research/research-20260330/online_metric_utils.py#L182-L210)
- 真正算出 `response`、`total_strength`、`shape_vector`：[research/research-20260330/online_metric_utils.py 第 211-259 行](research/research-20260330/online_metric_utils.py#L211-L259)

### 2.2 shape match、strength match、core match、potential

在某个 chunk 边界 $t_k$，用 teacher reference 里的统计量和当前 prefix 做比较。

shape match：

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

参数说明：

1. $k$ 是第 $k$ 个 chunk 边界，当前研究里对应 $128/256/384/512$ 四个前缀检查点。
2. $\tilde z_k$ 是当前 prefix 在 chunk $k$ 的形状向量。
3. $c_k$ 是 teacher reference 在同一个 chunk 位置上的形状中心，也就是参考轨迹在单位球面上的“目标方向”。
4. $S_k$ 是当前 prefix 的总响应强度。
5. $\mu_{S,k}, \sigma_{S,k}$ 分别是 teacher reference 在 chunk $k$ 的对数强度均值和标准差。
6. $M_k^{\mathrm{shape}}$ 衡量当前方向与 teacher 方向的夹角相似度，范围在 $[0,1]$。
7. $M_k^{\mathrm{strength}}$ 衡量当前总强度与 teacher 典型强度的接近程度，范围也在 $[0,1]$。
8. $C_k$ 是两者的几何平均，要求形状和强度同时不能差。
9. $\Phi_k$ 把 $C_k$ 映射到 $[-1,1]$，正值表示“比中性状态更像 teacher”，负值表示“还偏得比较远”。

物理 / 几何意义：

1. $M_k^{\mathrm{shape}}$ 本质上是在看“当前 prefix 的多层响应方向，有没有沿着 teacher 轨迹所在的方向走”。
2. $M_k^{\mathrm{strength}}$ 本质上是在看“总能量尺度对不对”，避免只学到外形像、但力度完全不对的假匹配。
3. $C_k$ 用几何平均融合，表示只有当“方向”和“半径”都对时，当前 prefix 才算真的接近 teacher manifold。
4. $\Phi_k$ 可以理解成 prefix 在 teacher 几何场里的势函数值；值越大，说明它越靠近高质量轨迹的稳定区。

对应代码就在这里：

- [research/research-20260330/online_metric_utils.py 第 262-300 行](research/research-20260330/online_metric_utils.py#L262-L300)

其中关键行非常集中：

- `shape_match`：[research/research-20260330/online_metric_utils.py 第 267 行](research/research-20260330/online_metric_utils.py#L267)
- `strength_match`：[research/research-20260330/online_metric_utils.py 第 268 行](research/research-20260330/online_metric_utils.py#L268)
- `core_match`：[research/research-20260330/online_metric_utils.py 第 285 行](research/research-20260330/online_metric_utils.py#L285)
- `potential`：[research/research-20260330/online_metric_utils.py 第 286 行](research/research-20260330/online_metric_utils.py#L286)

### 2.3 delta potential

`hybrid_online_rerank` 的在线阶段，不是把每个 chunk 的绝对潜力都加起来，而是只加“净提升”：

$$
\Delta_k = \Phi_k - \Phi_{k-1}
$$

于是 online score 变成：

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\log p_\theta(y) + \lambda \sum_{k=1}^{K}\Delta_k
$$

它最关键的数学好处是 telescoping：

$$
\sum_{k=1}^{K}\Delta_k = \Phi_K - \Phi_0
$$

因此 guidance 不会随着 chunk 数越来越多而无限累加；它只关心“终点比起点提升了多少”。

再因为每个 $\Phi_k\in[-1,1]$，所以：

$$
\left|\lambda\sum_{k=1}^{K}\Delta_k\right| \le 2\lambda
$$

参数说明：

1. $K$ 是 chunk 总数，当前设置下 $K=4$。
2. $\Delta_k$ 是第 $k$ 个 chunk 边界的净势能提升。
3. $\Phi_0$ 是初始前缀的势函数值。
4. $\lambda$ 是 guidance scale，控制几何引导相对 token logprob 的权重。
5. $\log p_\theta(y)$ 是整条候选序列在模型下的对数概率。

物理 / 几何意义：

1. $\Delta_k$ 不是累计“走了多少路”，而是在看“这一段到底有没有净进步”。
2. telescoping 性质说明整个几何引导只和起点、终点有关，不会因为中途切得更细就平白多拿分。
3. 有界性 $|\lambda\sum_k\Delta_k|\le 2\lambda$ 说明几何引导更像一个受控的外力修正，而不是会压倒语言模型本身的无限奖励项。

这就是为什么它比 `poe_full` 更稳：`poe_full` 会奖励一路刷过程分，`delta` 只奖励真正的终点改进。

研究报告中这段推导在：

- [research/research-20260330/REPORT.md 第 164-235 行](research/research-20260330/REPORT.md#L164-L235)

## 3. 校准集是怎么一步步生成出来的

这里按真正的流水线讲，不绕弯。

### 第 1 步：先做 teacher trajectory reference

这一步不是直接生成最终校准集，而是先从“上一轮最强的 teacher 校准集”里提炼出一条老师轨迹。

teacher 数据来自：

- [research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl](research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl)

先补一句很多人第一次看都会误会的地方：这个 teacher set 也不是人工写出来的，它本身也是一套“先自生成，再筛选”的结果。只是它不是裸采样，而是经过了比较强的离线重排，所以能当作下一轮的老师。

#### 补充：这个 teacher set 自己是怎么构建的

`self_guided_mix128` 的来源可以分成两步：

1. 先生成 `160` 条候选。
2. 再按 sequence-level 几何分数重排，取前 `128` 条。

第 1 步用的是：

- [research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py)

它先随机采一个很短的前缀，再 greedy completion 到完整长度，最终得到候选池。关键实现位置在：

- 短前缀采样：[research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py 第 74-108 行](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py#L74-L108)
- greedy completion：[research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py 第 109-135 行](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py#L109-L135)
- 接受并写出 160 条候选：[research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py 第 204-244 行](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py#L204-L244)

第 2 步用的是：

- [research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py](research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py)

它先给每条候选算一个 purely gradient 的 prior-free 分数：

$$
\operatorname{score}_{\mathrm{prior}}(x)
=
\frac{S(x)}{1+S(x)}
\cdot B_{\mathrm{eff}}(x)
\cdot
\exp\left(-\operatorname{mean}\left|\Delta^2 z(x)\right|\right)
$$

再算 pool-center 和 logprob 融合分数：

$$
\operatorname{score}_{\mathrm{pool}}(x)
=
\cos(\tilde z(x), c_{\mathrm{pool}})
\cdot
\exp\left(-\left|\log S(x)-\mu_{\log S}\right|\right)
$$

$$
\operatorname{logit\_term}(x)
=
\sigma\left(\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}\right)
$$

$$
\operatorname{score}_{\mathrm{guided}}(x)
=
\sqrt{\max\left(\operatorname{score}_{\mathrm{pool}}(x)\operatorname{logit\_term}(x),\varepsilon\right)}
$$

参数说明：

1. $x$ 是一条完整候选序列。
2. $S(x)$ 是它的总响应强度。
3. $B_{\mathrm{eff}}(x)$ 是 effective-block ratio，表示有多少层真正参与了响应，而不是只压在前几层。
4. $\Delta^2 z(x)$ 是对数响应曲线的二阶差分；如果它很大，说明曲线很抖，不够平滑。
5. $c_{\mathrm{pool}}$ 是 160 条候选共同形成的形状中心。
6. $\mu_{\log S}$ 是候选池中对数总强度的均值。
7. $\bar \ell(x)$ 是这条序列的平均 logprob。
8. $\mu_{\log p}, \sigma_{\log p}$ 分别是候选池里平均 logprob 的均值和标准差。
9. $\sigma(\cdot)$ 是 sigmoid，把 z-score 压到 $(0,1)$。

物理 / 几何意义：

1. $\operatorname{score}_{\mathrm{prior}}$ 偏好“总能量不弱、跨层覆盖更广、层间曲线更平滑”的样本。
2. $\operatorname{score}_{\mathrm{pool}}$ 偏好“几何上位于主流候选云团中心附近”的样本，避免离群怪样本。
3. $\operatorname{logit\_term}$ 是语言模型自然度过滤器，避免低概率怪串靠几何分数硬上榜。
4. $\operatorname{score}_{\mathrm{guided}}$ 用几何平均融合，意思是“几何典型性”和“文本自然性”必须两边都过关。

最后真正写出 `self_guided_mix128` 的位置是：

- 分数构造：[research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py 第 112-156 行](research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py#L112-L156)
- 排序并写出 `self_guided_mix128`：[research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py 第 159-164 行](research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py#L159-L164)
- 研究报告解释：[research/calib_grad_study_20260323-v2/REPORT.md 第 142-166 行](research/calib_grad_study_20260323-v2/REPORT.md#L142-L166)

所以最直白的理解就是：teacher set 的“标准”并不是外部人工答案，而是“在模型自己生成的 160 条候选里，挑出那些内部响应几何更典型、logprob 更自然、层间结构更平滑的 128 条”，再把这 128 条作为下一轮 online guidance 的参考源。

研究里明确用它来做 teacher trajectory reference，见：

- [research/research-20260330/README.md 第 142-160 行](research/research-20260330/README.md#L142-L160)

具体怎么做：

1. 读入 128 条 `self_guided` 样本。
2. 每条样本长度是 512，chunk size 设为 128，所以每条样本会取 4 个前缀检查点：128、256、384、512。
3. 对每个检查点，都算一次 `shape_vector`、`log_strength`、`decay_rate`、`effective_blocks_ratio`、`entropy_ratio`。
4. 把同一个 chunk_end 上的 128 条统计聚合，得到这个位置的 reference center 和 mean/std。

这一步如果拆开讲，最容易卡住的其实就是下面三个问题。

#### 问题 1：teacher 数据集到底是怎么选出来的

这里的 teacher 不是人工标注数据，也不是现成 benchmark 文本，而是 20260323-v2 里先自生成、再筛出来的 `self_guided_mix128`。

完整过程是：

1. 用 [research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py) 先生成 `160` 条候选。
2. 生成方式是：先随机采样 `4` 到 `8` 个 token 的短前缀，再 greedy completion 到精确 `512` token，同时去重，只保留严格长度对齐的样本，见 [research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py#L74-L135) 和 [research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py](research/calib_grad_study_20260323-v2/generate_self_guided_candidates.py#L204-L244)。
3. 对这 `160` 条候选逐条计算 sequence-level 几何分数和平均 logprob。
4. 最终按 `guided_score` 从高到低排序，取前 `128` 条作为 teacher set，见 [research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py](research/calib_grad_study_20260323-v2/build_generated_calibration_sets.py#L146-L164)。

真正决定能不能入选 teacher set 的分数是：

$$
\operatorname{guided\_score}(x)
=
\sqrt{\max\left(\operatorname{pool\_center\_score}(x)\operatorname{logit\_term}(x),\varepsilon\right)}
$$

其中：

$$
\operatorname{pool\_center\_score}(x)
=
\cos(\tilde z(x), c_{\mathrm{pool}})
\cdot
\exp\left(-\left|\log S(x)-\mu_{\log S}\right|\right)
$$

$$
\operatorname{logit\_term}(x)
=
\sigma\left(\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}\right)
$$

参数说明：

1. $x$ 是一条完整候选序列。
2. $\tilde z(x)$ 是该序列的 all-block 形状向量。
3. $c_{\mathrm{pool}}$ 是 `160` 条候选的形状中心。
4. $S(x)$ 是总响应强度，$\mu_{\log S}$ 是候选池对数强度均值。
5. $\bar \ell(x)$ 是平均 logprob，$\mu_{\log p},\sigma_{\log p}$ 是候选池内平均 logprob 的均值和标准差。

直白理解就是：

1. 先找“内部梯度几何形状更像主流好样本”的候选。
2. 再过滤掉 logprob 太差、文本太怪的候选。
3. 最后按这个融合分数排，取前 `128` 条，这就是 teacher 数据集的标准。

补一句：它同时还算了一个 purely gradient 的 `prior_free_score`，但那是对照基线，不是最终 teacher set 的筛选标准，见 [research/calib_grad_study_20260323-v2/REPORT.md](research/calib_grad_study_20260323-v2/REPORT.md#L142-L166)。

#### 问题 2：五个统计量分别是什么，和上面公式怎么对应

这五个量里，真正直接进入 20260330 online potential 主公式的，是 `shape_vector` 和 `log_strength`。另外三个是同步保存下来的辅助轨迹统计，用来做 reference 描述、画图、分析，也会在代码里算出对应 match，但当前 `core_match` 没有把它们乘进去。

先定义每层梯度响应：

$$
r_l(y_{1:t})
=
\left\|\frac{\partial \ell_{\mathrm{prefix}}(y_{1:t})}{\partial h_l(y_{1:t})}\right\|_2^2
$$

把所有层拼起来得到：

$$
r(y_{1:t})=(r_1,\dots,r_L)
$$

1. `shape_vector`

$$
z_t = \log(r(y_{1:t}) + \varepsilon)
$$

$$
\widetilde{z}_t = \frac{z_t - \bar z_t\mathbf 1}{\|z_t - \bar z_t\mathbf 1\|_2}
$$

这里的 $\widetilde{z}_t$ 和上面 2.1、2.2 里写的 $\tilde z_t$ 是同一个量，只是记号换了一下，直接用于：

$$
M_k^{\mathrm{shape}} = \frac{1 + \cos(\tilde z_k, c_k)}{2}
$$

含义：只看“层间相对形状”，不看绝对强度。

2. `log_strength`

$$
S_t=\sum_{l=1}^{L} r_l(y_{1:t}),
\qquad
\log\_strength = \log S_t
$$

它直接用于：

$$
M_k^{\mathrm{strength}} = \exp\left(-\frac{|\log S_k - \mu_{S,k}|}{\sigma_{S,k}}\right)
$$

含义：看当前 prefix 的总响应能量，和 teacher 在这个位置的典型能量有多接近。

3. `decay_rate`

代码里先把层编号写成 $l=0,1,\dots,L-1$，再对 $(l, z_l)$ 做一次线性拟合：

$$
z_l = a l + b
$$

然后定义：

$$
\operatorname{decay\_rate} = -a
$$

也就是 [research/research-20260330/online_metric_utils.py](research/research-20260330/online_metric_utils.py#L245-L258) 里 `polyfit` 得到的斜率取负号。

含义：如果前层强、后层弱，那么 $z_l$ 会往下掉，斜率 $a$ 为负，所以 `decay_rate` 为正。值越大，表示“响应越快衰减到后层”。

4. `effective_blocks_ratio`

先把响应归一化成层分布：

$$
p_l = \frac{r_l}{\sum_j r_j}
$$

再定义熵对应的有效层数比例：

$$
\operatorname{effective\_blocks\_ratio}
=
\frac{\exp\left(-\sum_l p_l\log p_l\right)}{L}
$$

对应实现就在 [research/research-20260330/online_metric_utils.py](research/research-20260330/online_metric_utils.py#L159-L166)。

含义：如果响应只压在极少数几层，这个值就小；如果更多层都参与了，这个值就大。

5. `entropy_ratio`

同样用 $p_l$，定义归一化熵：

$$
\operatorname{entropy\_ratio}
=
\frac{-\sum_l p_l\log p_l}{\log L}
$$

对应实现是 [research/research-20260330/online_metric_utils.py](research/research-20260330/online_metric_utils.py#L150-L157)。

含义：它和 `effective_blocks_ratio` 很像，都是看响应分布是“集中”还是“分散”；区别是 `entropy_ratio` 更像信息论写法，`effective_blocks_ratio` 更像“等效有多少层在工作”。

它们和 2.2 的关系可以总结成一句话：

1. `shape_vector` 对应形状主项 $M_k^{\mathrm{shape}}$。
2. `log_strength` 对应强度主项 $M_k^{\mathrm{strength}}$。
3. `decay_rate`、`effective_blocks_ratio`、`entropy_ratio` 是当前实现里额外记录的轨迹统计。
4. 代码确实也算了 `decay_match`、`coverage_match`、`entropy_match`，但当前 `core_match` 只用了 shape 和 strength，见 [research/research-20260330/online_metric_utils.py](research/research-20260330/online_metric_utils.py#L271-L286)。

#### 问题 3：为什么说只取了 4 个检查点，但 JSON 里又写了 512 条 chunk records

这是“原始记录数”和“聚合后 summary 数”混在一起看时最容易误解的地方。

真正的结构其实是这样的：

1. 每条 teacher 样本会产生 4 条原始 prefix 记录，分别对应 chunk_end = `128/256/384/512`。
2. 一共有 `128` 条 teacher 样本。
3. 所以原始 prefix 记录总数是：

$$
128 \times 4 = 512
$$

这就是 [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json#L14) 里 `num_chunk_records = 512` 的含义。它表示“总共写出了 512 条逐样本逐检查点的原始记录”，不是说最终 summary 里有 512 个中心。

这些原始记录真正写在单独的文件里：

- [research/research-20260330/results/self_guided_prefix_reference_records.jsonl](research/research-20260330/results/self_guided_prefix_reference_records.jsonl)

而 summary JSON 里真正聚合后的 `chunks` 数组，实际上只有 4 个对象，分别对应 `128/256/384/512` 这 4 个检查点。每个对象里包括：

1. 一个 `shape_center`，它是 28 维向量，因为模型有 28 个 block。
2. 四个标量统计的 mean/std：`log_strength`、`decay_rate`、`effective_blocks_ratio`、`entropy_ratio`。

其中 `shape_center` 的聚合方式是：

$$
c_k
=
\frac{\frac{1}{128}\sum_{i=1}^{128}\tilde z_k^{(i)}}{\left\|\frac{1}{128}\sum_{i=1}^{128}\tilde z_k^{(i)}\right\|_2}
$$

参数说明：

1. $k$ 表示 chunk 位置，比如 `128`、`256`、`384`、`512`。
2. $\tilde z_k^{(i)}$ 是第 $i$ 条 teacher 样本在这个 chunk 位置上的 `shape_vector`。
3. $c_k$ 是这 `128` 条向量平均后再归一化得到的 reference center。

其余标量就是普通均值和标准差：

$$
\mu_{S,k}=\frac{1}{128}\sum_{i=1}^{128}\log S_k^{(i)}
$$

$$
\sigma_{S,k}=\max\left(\operatorname{Std}\left[\log S_k^{(i)}\right],\sigma_{\min}\right)
$$

所以对你贴出来的那段 `shape_center` 数值，正确的理解不是“有 512 个中心中的一部分”，而是：

1. 它属于 `chunk_end = 128` 这一组 summary。
2. 它是这个位置上 `128` 条 teacher prefix 的 28 维平均形状中心中的前几维。
3. 之所以看起来是一串 28 个数字，是因为每个数字对应一个 Transformer block 在这个中心向量上的坐标。

对应代码：

- 参数和入口：[research/research-20260330/compute_reference_trajectory.py 第 16-60 行](research/research-20260330/compute_reference_trajectory.py#L16-L60)
- 逐样本、逐 chunk 提取统计：[research/research-20260330/compute_reference_trajectory.py 第 81-121 行](research/research-20260330/compute_reference_trajectory.py#L81-L121)
- 聚合成 `summary_chunks`：[research/research-20260330/compute_reference_trajectory.py 第 125-141 行](research/research-20260330/compute_reference_trajectory.py#L125-L141)
- 写出最终 reference JSON：[research/research-20260330/compute_reference_trajectory.py 第 143-154 行](research/research-20260330/compute_reference_trajectory.py#L143-L154)

最后输出文件是：

- [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json)

这个 reference 文件里能看到几个很关键的事实：

1. 它确实是 `128` 条 teacher 样本聚合出来的：[research/research-20260330/results/self_guided_prefix_reference.json 第 13 行](research/research-20260330/results/self_guided_prefix_reference.json#L13)
2. `num_chunk_records = 512` 说的是原始逐样本记录总数，也就是 `128` 条样本乘以 `4` 个检查点：[research/research-20260330/results/self_guided_prefix_reference.json 第 14 行](research/research-20260330/results/self_guided_prefix_reference.json#L14)
3. 真正聚合后的 `chunks` 只有 `4` 组，位置就是 `128/256/384/512`，第一组从 [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json#L17) 开始，最后一组从 [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json#L143) 开始。
4. 每一组里那个 `shape_center` 都是一个 `28` 维向量，因为 Qwen3-0.6B 这里有 `28` 个 block；你看到的那串 `0.5623, 0.2607, ...` 就是 `chunk_end = 128` 这一组 shape center 的前几维。
5. teacher 的 `log_strength_mean` 会随着 prefix 变长明显下降，从 `2.0186` 降到 `-0.3066`，见 [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json#L49) 和 [research/research-20260330/results/self_guided_prefix_reference.json](research/research-20260330/results/self_guided_prefix_reference.json#L175)。这就是后面 online guidance 要追的“轨迹”。

研究时的原始命令是：

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research/research-20260330/compute_reference_trajectory.py \
  --model /data02/datasets/Qwen3-0.6B \
  --dataset research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl \
  --out-file research/research-20260330/results/self_guided_prefix_reference.json \
  --records-file research/research-20260330/results/self_guided_prefix_reference_records.jsonl \
  --chunk-size 128 \
  --max-samples 128 \
  --loss-mode prefix
```

补一句：研究里模型路径写的是 `/data02/datasets/Qwen3-0.6B`，你当前 workspace 里也有一份 [Qwen3-0.6B](Qwen3-0.6B)，本地复现时把 `--model` 换成本地路径就行。

### 第 2 步：在线生成 192 条候选文本

这一段其实沿用的是 `delta_traj_pool_center` 的 online search。也就是说：

> `hybrid_online_rerank` 不是重新写了一个全新的在线生成器，而是先用 `delta_traj_pool_center` 的方式把候选池生成出来，再额外加上一个更强的终局 rerank。

这一步的脚本是：

- [research/research-20260330/guided_decoding_delta_trajectory.py](research/research-20260330/guided_decoding_delta_trajectory.py)

流程非常具体：

1. 先从模型本身随机采样一个 4 到 8 token 的短前缀。
2. 然后从这个短前缀开始做 beam search，目标长度拉到 512。
3. 每生成到 128、256、384、512 这几个边界，就算一次当前 prefix 的 `potential`。
4. 不加绝对 `potential`，只加 `delta_potential = current_potential - last_potential`。
5. 每次只保留分数最高的 beams，直到长度到 512。
6. 同样的流程跑两次，每次出 96 条，总共合并成 192 条候选池。

最关键的代码位置：

- 参数：[research/research-20260330/guided_decoding_delta_trajectory.py 第 28-62 行](research/research-20260330/guided_decoding_delta_trajectory.py#L28-L62)
- beam 状态定义：[research/research-20260330/guided_decoding_delta_trajectory.py 第 65-69 行](research/research-20260330/guided_decoding_delta_trajectory.py#L65-L69)
- chunk 边界重排并加入 `delta_potential`：[research/research-20260330/guided_decoding_delta_trajectory.py 第 113-143 行](research/research-20260330/guided_decoding_delta_trajectory.py#L113-L143)
- 主搜索循环：[research/research-20260330/guided_decoding_delta_trajectory.py 第 145-198 行](research/research-20260330/guided_decoding_delta_trajectory.py#L145-L198)
- 重新算整条序列的平均 logprob：[research/research-20260330/guided_decoding_delta_trajectory.py 第 201-209 行](research/research-20260330/guided_decoding_delta_trajectory.py#L201-L209)
- 接受样本并写出 `chunk_records`：[research/research-20260330/guided_decoding_delta_trajectory.py 第 257-352 行](research/research-20260330/guided_decoding_delta_trajectory.py#L257-L352)
- 写出 `.meta.json`：[research/research-20260330/guided_decoding_delta_trajectory.py 第 353-380 行](research/research-20260330/guided_decoding_delta_trajectory.py#L353-L380)

这一步真正优化的 online score 可以直白理解成：

$$
\text{beam 分数} = \text{token logprob 累加} + \text{每个 chunk 的净提升 bonus}
$$

研究里实际复现命令在 README 中写得很完整：

- 第一批 96 条：[research/research-20260330/README.md 第 163-189 行](research/research-20260330/README.md#L163-L189)
- 第二批 96 条：[research/research-20260330/README.md 第 192-218 行](research/research-20260330/README.md#L192-L218)

最终合并后的候选池是：

- [research/research-20260330/data/qwen3_06b_hybrid_online_candidates_192x512.jsonl](research/research-20260330/data/qwen3_06b_hybrid_online_candidates_192x512.jsonl)

### 第 3 步：对 192 条候选做一次真正的 hybrid rerank

这一步才是 `hybrid_online_rerank` 和 `delta_traj_pool_center` 真正拉开差距的地方。

脚本是：

- [research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py)

这一段如果只看公式，会觉得很绕。其实它做的事可以先压缩成一句话：

> 前面的 online decoding 只告诉我们“这条样本生成时有没有沿着 teacher 轨迹前进”；第 3 步要额外回答“它最后整条 512-token 文本到底像不像真正高质量的 calibration text”。

所以它不是简单地把 online 分数拿来再排一次，而是重新做一轮“完整样本体检”。

更清楚的流程其实只有 6 步。

#### 先用最直白的话讲一遍这 6 步

对候选池里的每一条样本 $x$，脚本会做：

1. 先把这条样本的 `chunk_records` 准备好。
如果原文件里已经带了 chunk 记录，就直接用；如果不完整，就重新按 `128/256/384/512` 四个检查点算一遍，见 [research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L61-L96)。

2. 先看“路径有没有走稳”。
也就是：这条样本是不是一路朝 teacher trajectory 前进，而不是中间经常倒退。

3. 再看“最后终点是不是还像 teacher”。
也就是最终 `512` token 那个位置，内部响应形状和强度还像不像 teacher 的终点状态。

4. 再把 192 条候选整体看成一个池子，求出这个池子的“中心”。
因为有些样本虽然 teacher 分高，但最后会落在候选池边缘，看起来像被 guidance 硬推出来的离群点。

5. 再看这条样本在候选池里是不是居中，而且 logprob 是不是也还过得去。
这一层完全是在补“终局质量”判断。

6. 最后把“路径质量”和“终局质量”合并成一个总分，再排序、去重、取前 128 条。

如果只记一句最短的话：

1. trajectory score 负责问：这条路走得稳不稳。
2. rerank score 负责问：最后成品像不像正常高质量校准文本。
3. hybrid score 负责问：两件事是不是同时成立。

#### 3.1 路径分数 trajectory score

先说这一步为什么要新增 metric。

前面的 online decoding 已经有 `delta_potential` 了，乍一看好像已经知道“这条路行不行”。但它只是在生成时做局部 beam 重排，不等于最后保留下来的完整样本真的是一条稳定的好路径。

最容易出现的两个问题是：

1. 最后终点看起来还行，但中间其实多次回撤，说明这条路径不稳。
2. 某条样本最后一个 chunk 靠近 teacher，但前面几段一直摇摆，像“最后硬拐回来”的样本。

所以这里额外加了两个专门描述路径稳定性的量：`backward_penalty` 和 `path_monotonicity`。

先看这条序列在整个生成路径上有没有频繁回撤。

定义 backward penalty：

$$
B(x)=\frac{1}{K}\sum_{k=1}^{K}\max(0,-\Delta_k(x))
$$

路径单调性：

$$
P_{\mathrm{mono}}(x)=\exp(-B(x))
$$

最终 chunk 的 core match：

$$
C_{\mathrm{final}}(x)=\sqrt{M_{\mathrm{final}}^{\mathrm{shape}}(x)M_{\mathrm{final}}^{\mathrm{strength}}(x)}
$$

于是 trajectory score：

$$
T(x)=\sqrt{\max(C_{\mathrm{final}}(x)P_{\mathrm{mono}}(x),\varepsilon)}
$$

这三个量分别在干什么：

1. $B(x)$ 只统计负的 `delta_potential`，也就是“本来在往 teacher 靠，后来又退回去”的部分。
2. $P_{\mathrm{mono}}(x)$ 把这种回撤变成一个 $(0,1]$ 的惩罚，回撤越多，分越低。
3. $C_{\mathrm{final}}(x)$ 只看最后一个 chunk 的终点是否像 teacher。
4. $T(x)$ 把“终点对不对”和“过程稳不稳”合在一起。

参数说明：

1. $x$ 是一条完整候选序列。
2. $K$ 是 chunk 数。
3. $\Delta_k(x)$ 是序列在第 $k$ 个 chunk 的净势能提升。
4. $B(x)$ 是 backward penalty，表示整条路径有多频繁地往回退。
5. $P_{\mathrm{mono}}(x)$ 是路径单调性奖励，范围在 $(0,1]$。
6. $C_{\mathrm{final}}(x)$ 是最终 chunk 的 core match，表示终点有多接近 teacher 轨迹。
7. $\varepsilon$ 是数值稳定项，防止分数下溢到 0。

物理 / 几何意义：

1. $B(x)$ 可以看成“回撤面积”；越大说明路径更不稳。
2. $P_{\mathrm{mono}}(x)$ 用指数把回撤变成惩罚，所以一路平稳前进的样本会明显占优。
3. $T(x)$ 把“终点对不对”和“中途稳不稳”绑在一起，要求轨迹像一条平稳靠岸的路径，而不是最后一刻硬拐回来。

直白理解：

1. 最后终点得接近 teacher。
2. 中间不能老是倒退。

这一部分在代码里的落点非常集中：

1. `negative_deltas` 和 `backward_penalty`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L129-L171)
2. `path_monotonicity`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L134-L171)
3. `trajectory_score`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L193-L201)

#### 3.2 终局分数 rerank score

这一步是整个 hybrid 真正新增的核心。

只看路径还不够，因为有些序列虽然一路没跑偏，但最终成品可能仍然很怪。研究里明确把这种问题叫成：

1. 路径像对了。
2. 但最后落点不一定是一个高质量 calibration text。

所以这里又新增了一整套“终局质量”指标。它们不再问“像不像 teacher trajectory”，而是问：

> 在这 192 条候选里面，这条最终成品是不是位于主流高质量区域，而不是一个边缘离群点？

先对整个候选池求一个“中心”：

$$
c_{\mathrm{pool}}=
\frac{\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P}\tilde z(x)}{\left\|\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P}\tilde z(x)\right\|_2}
$$

再定义：

$$
\mathrm{pool\_center\_score}(x)
=
\cos(\tilde z(x),c_{\mathrm{pool}})
\cdot
\exp\left(-|\log S(x)-\mu_{\mathrm{pool}}|\right)
$$

把序列平均 logprob 在池内做 z-score，再过 sigmoid：

$$
z_{\log p}(x)=\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}
$$

$$
\mathrm{logit\_term}(x)=\sigma(z_{\log p}(x))
$$

于是 rerank score：

$$
R(x)=\sqrt{\max(\mathrm{pool\_center\_score}(x)\cdot\mathrm{logit\_term}(x),\varepsilon)}
$$

这里新增的 metric 最好分成 4 个小量来理解。

1. `centroid_cosine`

$$
\mathrm{centroid\_cosine}(x)=\cos(\tilde z(x),c_{\mathrm{pool}})
$$

它只看角度，问的是：这条成品的几何方向，是不是靠近候选池中心方向。

2. `strength_match_to_pool`

$$
\mathrm{strength\_match}_{\mathrm{pool}}(x)=\exp\left(-|\log S(x)-\mu_{\mathrm{pool}}|\right)
$$

它只看总强度，问的是：这条成品的整体能量尺度，是不是也接近候选池里的主流水平。

3. `pool_center_score`

$$
\mathrm{pool\_center\_score}(x)
=
\mathrm{centroid\_cosine}(x)\cdot\mathrm{strength\_match}_{\mathrm{pool}}(x)
$$

它把上面两者乘起来，意思是：不仅方向要在中心附近，强度半径也要在中心附近。

4. `logit_term`

$$
\mathrm{logit\_term}(x)=\sigma\left(\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}\right)
$$

它不是看几何，而是在问：这条成品的平均 logprob 在候选池里算不算太差。

为什么这一项必须新加？因为只看几何的话，可能会留下那种“内部响应形状看着像，但文本本身很不自然”的样本。`logit_term` 就是专门防这种几何假阳性的。

参数说明：

1. $\mathcal P$ 是完整候选池，这里大小为 `192`。
2. $\tilde z(x)$ 是完整序列的形状向量。
3. $c_{\mathrm{pool}}$ 是候选池整体形状中心。
4. $S(x)$ 是完整序列的总响应强度，$\mu_{\mathrm{pool}}$ 是池内对数强度的典型位置。
5. $\bar \ell(x)$ 是序列平均 logprob，$\mu_{\log p}, \sigma_{\log p}$ 是候选池内该量的均值和标准差。
6. $z_{\log p}(x)$ 是 logprob 的池内标准分。
7. $\mathrm{logit\_term}(x)$ 是把这个标准分压到 $(0,1)$ 后得到的自然度得分。

物理 / 几何意义：

1. $\mathrm{pool\_center\_score}(x)$ 可以理解成“这条成品是不是落在高质量候选云团的中心附近”，既看角度，也看半径。
2. $\mathrm{logit\_term}(x)$ 是在问“这条成品是不是模型自己也愿意说的话”，防止被 guidance 硬拽出来的怪串通过。
3. $R(x)$ 是一个纯终局视角的质量分，不看你怎么走过来，只看最后成品像不像一个自然、典型、不过度离群的校准文本。

直白理解：

1. 最后成品要在候选池中心附近，不要是离群点。
2. 平均 logprob 也不能太差，不要是硬推出来的怪串。

这一部分对应的代码在：

1. 求 pooled centroid 和 pooled log-strength：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L174-L185)
2. `centroid_cosine`、`strength_match_to_pool`、`pool_center_score`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L186-L201)
3. `logit_term`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L188-L201)
4. `rerank_score`：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py#L193-L201)

#### 3.3 最终 hybrid score

最后用几何平均融合：

$$
H(x)=\sqrt{\max(T(x)R(x),\varepsilon)}
$$

为什么还要再新增一个 `hybrid_score`，而不是直接看 `trajectory_score` 或 `rerank_score` 中的一个？

因为这两个分数解决的是两种不同失败模式：

1. 只有 $T(x)$ 高，说明“这条路走得像 teacher”，但不保证最后文本自然。
2. 只有 $R(x)$ 高，说明“最后成品看着正常”，但不保证它是沿着有价值的 teacher trajectory 生成出来的。

研究里一个非常重要的观察是：trajectory score 和 rerank score 的相关性很低，只有 `0.0526`。这意味着它们几乎是两种不同信息，不能互相替代，见 [research/research-20260330/results/final_summary/summary.json](research/research-20260330/results/final_summary/summary.json#L1106)。

所以必须再引入一个总分，把这两种信号绑在一起。

参数说明：

1. $T(x)$ 是路径分数，代表生成轨迹质量。
2. $R(x)$ 是终局分数，代表完整成品质量。
3. $H(x)$ 是最终 hybrid score。

物理 / 几何意义：

1. 几何平均不是简单折中，而是一个“双门同时打开”的结构；任何一边太弱，总分都会明显掉下去。
2. 这等价于要求样本既要沿着正确的几何方向生成，又要在最终文本空间里停在高质量区域。

这就是 `hybrid_score`。

如果把第 3 步最重要的新 metric 按“新增原因”排一遍，其实就特别清楚：

1. 新增 `backward_penalty` / `path_monotonicity`：因为“最后像 teacher”不等于“整条路径稳定”。
2. 新增 `centroid_cosine` / `strength_match_to_pool` / `pool_center_score`：因为“像 teacher 轨迹”不等于“最终成品在候选池里是主流高质量样本”。
3. 新增 `logit_term`：因为“几何上像”不等于“文本自然”。
4. 新增 `hybrid_score`：因为“路径质量”和“终局质量”是两件事，必须同时满足。

几何平均在这里特别重要。因为它天然有 weak-link suppression：

1. 如果一条样本路径很稳，但成品很怪，$R(x)$ 会把总分压下去。
2. 如果一条样本成品看起来不错，但一路都在回撤，$T(x)$ 会把总分压下去。

更进一步地说，在 $T,R\in[0,1]$ 时，固定 $T+R$，乘积 $TR$ 在 $T=R$ 时最大。所以这个打分会偏好“两边都不短板”的平衡样本，而不是偏科样本。

#### 3.4 最后再去重，选 128 条

脚本不是直接取 top-128，而是：

1. 先按 `hybrid_score` 从高到低排序。
2. 再按 token 序列签名去重。
3. 最后取前 128 条唯一样本。

对应代码位置：

- 去重函数：[research/research-20260330/build_hybrid_online_rerank_set.py 第 116-128 行](research/research-20260330/build_hybrid_online_rerank_set.py#L116-L128)
- 构造单条候选特征：[research/research-20260330/build_hybrid_online_rerank_set.py 第 130-176 行](research/research-20260330/build_hybrid_online_rerank_set.py#L130-L176)
- 算 pool-center、rerank、hybrid 分数：[research/research-20260330/build_hybrid_online_rerank_set.py 第 179-217 行](research/research-20260330/build_hybrid_online_rerank_set.py#L179-L217)
- 排序：[research/research-20260330/build_hybrid_online_rerank_set.py 第 274 行](research/research-20260330/build_hybrid_online_rerank_set.py#L274)
- 写回 `strategy = hybrid_online_rerank`：[research/research-20260330/build_hybrid_online_rerank_set.py 第 282 行](research/research-20260330/build_hybrid_online_rerank_set.py#L282)
- 写最终 JSONL：[research/research-20260330/build_hybrid_online_rerank_set.py 第 284 行](research/research-20260330/build_hybrid_online_rerank_set.py#L284)
- 写 meta：[research/research-20260330/build_hybrid_online_rerank_set.py 第 290-317 行](research/research-20260330/build_hybrid_online_rerank_set.py#L290-L317)

研究时的命令在：

- [research/research-20260330/README.md 第 220-233 行](research/research-20260330/README.md#L220-L233)

元数据里能看到最终集合的关键信息：

1. 候选池大小 `192`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 6 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L6)
2. 最终目标大小 `128`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 7 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L7)
3. 选中样本的平均 `hybrid_score = 0.5586`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 45 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L45)
4. 平均 `trajectory_score = 0.5591`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 46 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L46)
5. 平均 `rerank_score = 0.5829`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 47 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L47)
6. 平均 `sequence_logprob = -1.7892`：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json 第 48 行](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl.meta.json#L48)

### 第 4 步：把这 128 条作为最终 calibration set 去量化和评测

严格来说，这一步已经超出“生成校准集本身”，但它解释了为什么研究会认定这个方法最好。

流程是：

1. 用 [research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl) 去做 AutoRound W4A16 量化。
2. 再跑 MCQ + HumanEval 评测。
3. 最后用 `summarize_hybrid_research.py` 汇总出排名和图表。

完整命令在：

- 量化：[research/research-20260330/README.md 第 236-249 行](research/research-20260330/README.md#L236-L249)
- 汇总：[research/research-20260330/README.md 第 312-339 行](research/research-20260330/README.md#L312-L339)

## 4. 为什么它从数学上比其他方法更好

这一节最重要。

### 4.1 比 `poe_full` 更好：它不再奖励“过程刷分”

`poe_full` 的问题是把每个 chunk 的绝对势函数都加起来，相当于在优化：

$$
\sum_{k=1}^{K}\Phi_k
$$

这会偏向那种“每一段都能拿一点过程分”的路径，即便最后出来的整段文本很一般。

`hybrid_online_rerank` 继承的是 `delta_traj_pool_center` 的修复：

$$
\sum_{k=1}^{K}\Delta_k = \Phi_K - \Phi_0
$$

所以它只奖励最终状态相对起点的净提升，不奖励一路刷分。这个修复写在：

- [research/research-20260330/REPORT.md 第 164-235 行](research/research-20260330/REPORT.md#L164-L235)

### 4.2 比 `delta_traj_pool_center` 更好：它同时看 path 和 final

`delta_traj_pool_center` 只解决了一半问题：

1. 它会让搜索路径不跑偏。
2. 但它并不保证最后整条文本是高质量 calibration text。

这正是 `hybrid_online_rerank` 要补上的另一半。

研究里最强的一条证据，是 trajectory score 和 rerank score 的相关性只有 `0.0526`：

- [research/research-20260330/results/final_summary/summary.json 第 1106 行](research/research-20260330/results/final_summary/summary.json#L1106)

这说明它们几乎是正交信号。也就是说：

1. “路径走得稳”这件事，和
2. “最后成品像好样本”这件事，

不是一回事。

所以必须两个都看。

另外，selected 和 rejected 的平均分差异也很明显：

- 选中样本平均 `hybrid_score = 0.5586`：[research/research-20260330/results/final_summary/summary.json 第 1112 行](research/research-20260330/results/final_summary/summary.json#L1112)
- 同时报告里也明确写了 trajectory 和 rerank 两个维度都明显拉开：[research/research-20260330/REPORT.md 第 483-503 行](research/research-20260330/REPORT.md#L483-L503)

### 4.3 比 `self_guided` 更好：它把“搜索”和“重排”都做了

`self_guided` 的优势是离线 rerank 很强，但它不控制 online search。也就是说，它只能在已有候选池里挑。

`hybrid_online_rerank` 多做了一步：先用 online guidance 把候选池往好区域推，再做终局重排。

这就是为什么最终成绩会更高：

- `hybrid_online_rerank overall mean = 0.3119`：[research/research-20260330/results/final_summary/summary.json 第 256 行](research/research-20260330/results/final_summary/summary.json#L256)
- `self_guided overall mean = 0.2911`：同文件前面的 `self_guided` 段落可查。

#### 为什么不直接用 teacher 的 128 条，而是“依照 teacher 再生成一轮”反而更好

这个问题很关键。最直白的答案是：

> 直接用 teacher 128 条，相当于把上一轮筛出来的“好样本成品”原样拿来用；而 `hybrid_online_rerank` 做的是“先把 teacher 压缩成一条更稳定的几何轨迹，再围着这条轨迹去探索新的候选，最后再挑终局质量更好的成品”。后者的搜索空间更大，目标也更贴近最终量化任务，所以有机会超过 teacher 本身。

可以把原因拆成四层。

1. teacher set 是“好成品集合”，但不是“最优搜索机制”

`self_guided` 做的是 offline sequence rerank。它的能力边界是：

1. 先生成一批候选。
2. 再在这批候选里选最好的。

这意味着如果真正更好的样本压根没出现在原始候选池里，`self_guided` 就永远选不到。

而 `hybrid_online_rerank` 不一样，它在生成阶段就开始引导路径，所以它不是只在 teacher 原来的支持集上挑，而是在 teacher trajectory 附近重新探索一批新的候选。也就是说，它有机会生成出“teacher 自己那 128 条里没有，但更适合量化”的样本。

2. teacher trajectory 是对 teacher set 的“去噪压缩”

直接用 teacher 的 128 条文本，本质上是在用 128 个离散样本。

而先提 reference 的做法，是把它们压缩成每个 chunk 位置上的：

$$
c_k,
\mu_{S,k},
\sigma_{S,k},
\mu_{\mathrm{decay},k},
\mu_{\mathrm{coverage},k},
\mu_{\mathrm{entropy},k}
$$

也就是说，保留下来的是 teacher set 共同稳定出现的几何结构，而不是某几条具体文本里的偶然细节。

这一步的好处是降噪。因为 teacher 的 128 条样本里，单条文本仍然会带有各自的 wording 偏差、topic 偏差、局部模板偏差；但把它们聚合成 trajectory reference 之后，保留下来的更像是“这类高质量样本的公共几何骨架”。

所以后续 guided generation 学的不是 teacher 的字面文本，而是 teacher 的内部响应规律。这样通常比直接复用 teacher 文本更稳。

3. 直接用 teacher 128 条，等于把“路径信息”浪费掉了

teacher 128 条只告诉你最终样本长什么样，但没有利用这些样本在 prefix 过程里的轨迹信息。

`hybrid_online_rerank` 则把每条 teacher 样本拆成 `128/256/384/512` 四个检查点，在每个位置都提取一组 prefix 几何统计，再让新样本在生成过程中逐步朝这些中间状态靠近。

这等于把 teacher 提供的信息从“终点监督”升级成了“路径监督”。

从信息量上看：

1. 直接用 teacher，只利用了最终文本本身。
2. 用 teacher trajectory，相当于把 teacher 的 prefix 演化规律也拿来当约束。

所以 guided generation 通常比直接复用原始 teacher 文本更有指导性。

4. `hybrid` 的最终目标比 teacher 当年的筛选目标更强

teacher set `self_guided_mix128` 当年优化的是 sequence-level `guided_score`，也就是“几何典型性 + 平均 logprob”的离线重排目标。

但 `hybrid_online_rerank` 优化的是两段式目标：

$$
H(x)=\sqrt{\max(T(x)R(x),\varepsilon)}
$$

其中：

1. $T(x)$ 管路径质量，要求沿着 teacher trajectory 稳定前进。
2. $R(x)$ 管最终质量，要求完整序列在候选池里也要像高质量 calibration text。

所以 `hybrid` 不只是“teacher 的仿制版”，而是在 teacher 给出的先验上，又额外补了：

1. online bounded exploration
2. path monotonicity
3. final rerank

这三个东西正是 `self_guided` 没有的。也就是说，后面这一轮不是简单重复上一轮，而是在更强目标下做了一次 teacher-informed search。

从结果上也能直接看出来：

1. 直接用 teacher set 的 `self_guided`，overall mean 是 `0.2911`。
2. 用 teacher trajectory 再生成一轮并做 hybrid rerank，overall mean 提升到 `0.3119`，见 [research/research-20260330/results/final_summary/summary.json](research/research-20260330/results/final_summary/summary.json#L256-L258)。

所以这不是“teacher 本身没用”，而是：

1. teacher 作为参考，非常有用。
2. 但 teacher 最有价值的用法，不一定是原样直接拿来量化。
3. 更强的用法是先把它提炼成稳定轨迹，再让新的候选围着这条轨迹探索，然后按更贴近最终任务的目标重新选样。

如果用一句机器学习里更熟悉的话说，这有点像：

1. 直接用 teacher 样本，是把 teacher 当训练数据本身。
2. 用 teacher trajectory 再生成，是把 teacher 当先验或蒸馏信号。

后一种往往更容易超过 teacher 原始样本，因为它学的是 teacher 的共性结构，而不是 teacher 那批具体文本的表面实现。

### 4.4 比单任务数据集更好：它更平衡，不容易偏科

比如 `humaneval` 校准集在代码任务上分很高，但 overall 很差；它明显偏科。

`hybrid_online_rerank` 的优势不是某一个单点极限最好，而是整体更稳、更平衡：

1. MCQ 不差。
2. HumanEval 也没有崩。
3. 所以总分最好。

这也是研究报告最后强调它是“最稳的非 FP 方法”的原因：

- [research/research-20260330/REPORT.md 第 444-446 行](research/research-20260330/REPORT.md#L444-L446)
- [research/research-20260330/REPORT.md 第 582 行](research/research-20260330/REPORT.md#L582)

### 4.5 为什么单纯 self-generation / teacher-free 更容易跑偏

这一点其实是理解 `hybrid_online_rerank` 为什么强的关键。

如果把校准集看成是在估计某个“量化真正关心的统计量” $G(x)$ 的期望，那么理想目标其实是：

$$
\mathbb E_{x\sim p^\star}[G(x)]
$$

而我们手里的有限校准集，本质上是在做经验近似：

$$
\frac{1}{|S|}\sum_{x\in S} G(x)
\approx
\mathbb E_{x\sim q_{\mathrm{calib}}}[G(x)]
$$

参数说明：

1. $p^\star$ 是我们真正想逼近的理想任务分布，虽然看不见，但它代表“量化后真正要泛化到的样本世界”。
2. $S$ 是最后选出来的校准集。
3. $q_{\mathrm{calib}}$ 是这个校准集诱导出来的经验分布。
4. $G(x)$ 可以理解成量化相关的统计贡献，比如 Hessian / Fisher 的局部方向、梯度响应几何，或者它们的代理量。

物理 / 几何意义：

1. 校准集好不好，本质不在于句子漂不漂亮，而在于 $q_{\mathrm{calib}}$ 在量化相关方向上是不是接近 $p^\star$。
2. 如果校准集只覆盖了一小块很窄的高密度区域，那么经验平均学到的只是“那一小块”的曲率，而不是整个任务分布的主要方向。

纯 self-generation 容易出问题，是因为它最后近似到的往往不是 $p^\star$，而更像是一个被搜索策略压窄了的模型自分布：

$$
q_{\mathrm{self}}(x)
\propto
p_\theta(x)\exp\left(\lambda b(x)\right)
$$

参数说明：

1. $p_\theta(x)$ 是模型本身的生成分布。
2. $b(x)$ 是搜索时额外奖励的 bonus，可以来自自举 reference、pool-center、prefix guidance 等各种偏好项。
3. $\lambda$ 是 bonus 的权重。

物理 / 几何意义：

1. 这条式子说明：一旦 bonus 本身来自模型自己采出来的 reference，那么搜索就会优先把概率质量压到“模型本来就爱说、而且 bonus 也喜欢”的那一小块区域。
2. 如果那块区域刚好是高置信、低熵、模板化的安全回答区，样本就会越来越像，最后变成模式塌缩。

更具体一点，自举 reference 本身往往是这样估出来的：

$$
\hat c
=
\frac{\sum_{i=1}^{m}\tilde z(x_i)}{\left\|\sum_{i=1}^{m}\tilde z(x_i)\right\|_2},
\qquad x_i\sim q_{\mathrm{warmup}}
$$

参数说明：

1. $x_i$ 是 warmup 阶段自采样得到的候选。
2. $m$ 是 warmup 样本数。
3. $q_{\mathrm{warmup}}$ 是 warmup 候选池对应的分布。
4. $\hat c$ 是从这些 warmup 候选聚合得到的形状中心。

物理 / 几何意义：

1. 如果 warmup 候选本身已经挤在几个重复模板附近，那么 $\hat c$ 就会天然偏向这些模板的几何中心。
2. 后面的 guidance 再去追这个中心，就等于把早期偏差当成了“标准答案”，这就是自举误差放大的根源。

再加上如果搜索本身接近 MAP 形式：

$$
x^\star = \arg\max_x \left\{\log p_\theta(x) + \lambda b(x)\right\}
$$

参数说明：

1. $x^\star$ 是搜索选出来的最优候选。
2. 第一项 $\log p_\theta(x)$ 偏好模型最熟悉、最有把握的文本。
3. 第二项 $\lambda b(x)$ 偏好 reference 奖励高的文本。

物理 / 几何意义：

1. 当两项都在奖励“安全模板”时，搜索会迅速把概率质量压到重复、低熵、形式很像的候选上。
2. 这就是 20260331 报告里说的“无条件自举锚点 + MAP 型搜索”容易把 teacher-free 目标重新拖回 collapse 区域，见 [research/research-20260331/REPORT.md 第 556 行](research/research-20260331/REPORT.md#L556)。

所以 20260331 才会专门在 token 级别加入 typicality 修正。它在实现里对应的是：

$$
\operatorname{score}_{\mathrm{token}}(y_i)
=
\log p_\theta(y_i\mid y_{<i})
-
\alpha_{\mathrm{typ}}
\left|-
\log p_\theta(y_i\mid y_{<i})
-
H_t\right|
$$

参数说明：

1. $y_i$ 是当前位置的候选 token。
2. $H_t$ 是当前步 next-token 分布的熵。
3. $\alpha_{\mathrm{typ}}$ 是 token typicality penalty 的权重。

物理 / 几何意义：

1. $-\log p_\theta(y_i\mid y_{<i})$ 是这个 token 的 surprisal。
2. $| -\log p - H_t |$ 衡量它离“典型集”有多远；太确定和太离谱都要罚。
3. 这相当于把搜索拉回模型真正的高测度区域，而不是只盯着最高概率 token。

对应报告和实现证据在：

- collapse 和 typicality 解释：[research/research-20260331/REPORT.md 第 376-380 行](research/research-20260331/REPORT.md#L376-L380)
- token 级惩罚实现：[research/research-20260331/guided_decoding_intrinsic_equilibrium.py 第 232-235 行](research/research-20260331/guided_decoding_intrinsic_equilibrium.py#L232-L235)

但即便这样，teacher-free 还是可能输在集合层面的 coverage mismatch。它想优化的是：

$$
A_S = \eta I + \sum_{x\in S}\phi(x)\phi(x)^\top
$$

参数说明：

1. $S$ 是最终选中的样本集合。
2. $\phi(x)$ 是用 intrinsic 几何特征拼出来的向量表示。
3. $\eta I$ 是防止矩阵退化的正则项。

物理 / 几何意义：

1. 这类 set-level 目标想做的是“让集合覆盖更多彼此不同的方向”。
2. 但如果 $\phi(x)$ 只看到了局部几何典型性，而没有真正编码任务知识面，那么就算矩阵看起来覆盖得更散，也不等于覆盖到了 benchmark 真正在乎的方向。
3. 这就是 20260331 最后总结的核心：局部不塌缩了，不代表 full-scale 的 task coverage 已经够了，见 [research/research-20260331/REPORT.md 第 601-609 行](research/research-20260331/REPORT.md#L601-L609) 和 [research/research-20260331/METHOD_COMPARISON.md 第 296 行](research/research-20260331/METHOD_COMPARISON.md#L296)。

所以用最直白的话总结就是：

1. `hybrid_online_rerank` 更稳，是因为它用一个已经筛过的强 teacher reference 先把方向定住，再用 final rerank 把终局质量卡住。
2. 纯 self-generation 更容易跑偏，是因为它一边拿自己的样本当老师，一边又偏向高置信搜索，最后很容易把“模型最顺手的一小块区域”误当成“最适合量化的代表性分布”。

## 5. 图表怎么画，以及该怎么读

下面我挑最有用的几张图来讲。

### 5.1 总排名柱状图

![](research/research-20260330/results/final_summary/overall_mean_score_comparison.png)

这张图怎么画：

1. 把所有方法按 `overall_mean` 从高到低排序。
2. 横轴是方法名，纵轴是 overall mean。
3. `fp` 用蓝色，`hybrid_online_rerank` 用橙色，其他方法用灰色。
4. 每个柱子上方写具体数值。

代码在：

- [research/research-20260330/summarize_hybrid_research.py 第 211-235 行](research/research-20260330/summarize_hybrid_research.py#L211-L235)

这张图说明什么：

1. `fp` 当然仍然最高。
2. `hybrid_online_rerank` 是所有非 FP 方法里最高的。
3. 它明显高于 `delta_traj_pool_center`，说明“只修 online objective”不够，还得补终局 rerank。

### 5.2 相对 FP 的任务热力图

![](research/research-20260330/results/final_summary/task_gap_heatmap.png)

这张图怎么画：

1. 行是模型，按 overall 排名排序。
2. 列是 6 个任务。
3. 每个格子的值是 `task_score - fp_score`。
4. 用 `coolwarm` 配色，红色代表高于 FP，蓝色代表低于 FP。
5. 每个格子中间直接打印具体数值。

代码在：

- [research/research-20260330/summarize_hybrid_research.py 第 238-260 行](research/research-20260330/summarize_hybrid_research.py#L238-L260)

这张图说明什么：

1. `hybrid_online_rerank` 在 `ceval_college_physics` 上是正增益，说明它不是只会“保守接近 FP”。
2. 在 `arc_challenge` 上只比 FP 低 `0.010` 左右，说明它整体很稳。
3. `delta_traj_pool_center` 虽然在 `arc_challenge` 上也不差，但在其他任务上掉得更多，说明只看路径还不够。

### 5.3 MCQ 和 HumanEval 的 trade-off 图

![](research/research-20260330/results/final_summary/mcq_vs_humaneval_tradeoff.png)

这张图怎么画：

1. 横轴是 `mcq_mean`。
2. 纵轴是 `humaneval_score`。
3. 每个点代表一个方法。
4. `fp` 用蓝色，`hybrid_online_rerank` 用橙色，其他用灰色。

代码在：

- [research/research-20260330/summarize_hybrid_research.py 第 263-292 行](research/research-20260330/summarize_hybrid_research.py#L263-L292)

这张图说明什么：

1. `humaneval` 校准集在纵轴很高，但横轴太靠左，说明偏科严重。
2. `hybrid_online_rerank` 不一定是每一个坐标单点最优，但它位于更合理的平衡位置。
3. 这也解释了为什么它 overall 排名最高，而不是 `humaneval` 那种单任务强的集合。

### 5.4 hybrid score 分解散点图

![](research/research-20260330/results/final_summary/hybrid_score_scatter.png)

这张图怎么画：

1. 横轴是 trajectory score，也就是 $T(x)$。
2. 纵轴是 rerank score，也就是 $R(x)$。
3. 点的颜色是 hybrid score，也就是 $H(x)$。
4. 被最终选中的样本，用橙色空心圆圈出来。
5. 灰色虚线是固定 $H$ 的等高线。因为

$$
H(x)=\sqrt{T(x)R(x)}
$$

所以固定 $H$ 时有：

$$
R(x)=\frac{H(x)^2}{T(x)}
$$

这就是图中虚线的画法。

代码在：

- [research/research-20260330/summarize_hybrid_research.py 第 295-337 行](research/research-20260330/summarize_hybrid_research.py#L295-L337)

这张图是最能说明 hybrid 设计价值的一张图：

1. 最终选中的点，明显集中在右上区域，也就是两种分数都不低。
2. 它不是简单选 trajectory 最高，也不是简单选 rerank 最高。
3. 它选的是两边都不短板的点。

### 5.5 teacher trajectory 图

![](research/research-20260330/results/final_summary/reference_trajectory.png)

这张图怎么画：

1. 左图横轴是 prefix length，纵轴画 `log_strength_mean` 和 `decay_mean` 两条线。
2. 右图横轴也是 prefix length，纵轴画 `entropy_ratio_mean`。

代码在：

- [research/research-20260330/summarize_hybrid_research.py 第 361-380 行](research/research-20260330/summarize_hybrid_research.py#L361-L380)

这张图说明什么：

1. teacher 的总体强度会随着 prefix 变长而下降。
2. 但衰减率 `decay_mean` 很稳定，大约一直在 `0.32` 左右。
3. 这给 online guidance 提供了很具体的“该往哪里靠”的目标，而不是一个模糊的高分方向。

## 6. 一组最值得背下来的公式

如果只想抓住最关键的公式，背下面这 8 个就够了。这里是速查表，参数说明和物理 / 几何意义以上文对应小节为准。

| 名称 | 公式 | 作用 |
| --- | --- | --- |
| prefix loss | $\ell_{\mathrm{prefix}}(y_{1:t})=-\frac{1}{t-1}\sum_{i=2}^{t}\log p_\theta(y_i\mid y_{<i})$ | 给 block response 提供梯度目标 |
| block response | $r_l(y_{1:t})=\left\|\frac{\partial \ell_{\mathrm{prefix}}}{\partial h_l}\right\|_2^2$ | 看每层响应强度 |
| shape vector | $\tilde z_t=\frac{z_t-\bar z_t\mathbf 1}{\|z_t-\bar z_t\mathbf 1\|_2}$ | 看 28 层相对形状 |
| core match | $C_k=\sqrt{M_k^{\mathrm{shape}}M_k^{\mathrm{strength}}}$ | 看 prefix 是否像 teacher |
| delta potential | $\Delta_k=\Phi_k-\Phi_{k-1}$ | 只奖励净提升 |
| path monotonicity | $P_{\mathrm{mono}}(x)=\exp(-\frac{1}{K}\sum_k\max(0,-\Delta_k(x)))$ | 惩罚中途回撤 |
| rerank score | $R(x)=\sqrt{\max(\mathrm{pool\_center\_score}(x)\cdot\mathrm{logit\_term}(x),\varepsilon)}$ | 看最终成品是否像高质量候选 |
| hybrid score | $H(x)=\sqrt{\max(T(x)R(x),\varepsilon)}$ | 同时保留路径质量和终局质量 |

## 7. 最后用最直白的话总结

`hybrid_online_rerank` 其实就是两句话：

1. 在线生成时，不要让模型瞎写，要让每 128 个 token 的 prefix 朝“强 teacher 的典型轨迹”稳步靠近。
2. 但只靠在线分数还不够，最后必须再看完整序列本身是不是处在高质量候选池中心，不能只是一路被 guidance 硬推出来的偏门样本。

所以它比前面的办法强，不是因为它多了一个小技巧，而是因为它第一次把两件本来就不同的事分开做了：

1. search 阶段负责“别走偏”；
2. rerank 阶段负责“最后留下来的整段文本真的好”。

从 research 的结果看，这正是它能成为当前最优非 FP 方法的根本原因。

## 8. 最常用的查阅入口

- 正式研究报告：[research/research-20260330/REPORT.md](research/research-20260330/REPORT.md)
- 复现实验命令：[research/research-20260330/README.md](research/research-20260330/README.md)
- 方法横向对比：[research/research-20260330/METHOD_COMPARISON.md](research/research-20260330/METHOD_COMPARISON.md)
- teacher trajectory 实现：[research/research-20260330/compute_reference_trajectory.py](research/research-20260330/compute_reference_trajectory.py)
- online candidate 生成实现：[research/research-20260330/guided_decoding_delta_trajectory.py](research/research-20260330/guided_decoding_delta_trajectory.py)
- hybrid rerank 实现：[research/research-20260330/build_hybrid_online_rerank_set.py](research/research-20260330/build_hybrid_online_rerank_set.py)
- 公共指标实现：[research/research-20260330/online_metric_utils.py](research/research-20260330/online_metric_utils.py)
- 最终总结脚本：[research/research-20260330/summarize_hybrid_research.py](research/research-20260330/summarize_hybrid_research.py)
- 最终校准集：[research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl](research/research-20260330/data/qwen3_06b_hybrid_online_rerank_128x512.jsonl)
- 最终结果汇总：[research/research-20260330/results/final_summary/summary.json](research/research-20260330/results/final_summary/summary.json)