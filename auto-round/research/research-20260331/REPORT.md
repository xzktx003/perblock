# 2026-03-31 Teacher-Free Intrinsic Equilibrium Research Report

本报告对应 `research/research-20260331`，目标是在不依赖任何现有校准集 teacher 的前提下，只利用模型 `Qwen3-0.6B` 自身的分布与响应几何，在线生成校准集并完成量化评测闭环。

本轮研究严格满足以下约束：

1. 模型固定为 `/data01/home/chenzx/project/auto-round/Qwen3-0.6B`。
2. 测试集与 `research/research-20260330` 保持一致，即 `arc_challenge`、`ceval_college_physics`、`ceval_computer_network`、`cmmlu_astronomy`、`cmmlu_machine_learning` 和 `humaneval`。
3. 运行环境固定为 `calib_bench`。
4. 新的脚本、数据、日志、量化模型、汇总图表与报告全部保存在 `research/research-20260331`。
5. 历史基线结果优先复用 `research/research-20260330` 已有产物，不重复跑无必要实验。

当前方法名定为：

$$
\text{intrinsic\_equilibrium\_dopt}
$$

当前正式采用的实现版本记为 `v4`，它由四部分组成：

1. collapse-filtered self-bootstrap anchors
2. self-bootstrap equilibrium reference
3. stochastic online intrinsic delta guidance
4. sequence-level D-opt rerank

换句话说，这一轮不是再去构造一个外部 teacher，而是把模型自己的自回归分布视为基准测度，把“塌缩感知锚点 + 典型性 + 响应几何 + 子空间覆盖”统一成一个完全 data-free 的 calibration set objective。

## 1. Historical Context

`research/research-20260330` 的最终结论已经说明：

1. `self_guided` 证明了“完整序列级别的几何典型性筛选”是有效的。
2. `poe_full` 证明了在线阶段尽早注入几何信息是对的方向。
3. `delta_traj_pool_center` 修复了 `poe_full` 把绝对 prefix 势函数重复累计导致的目标错位。
4. `hybrid_online_rerank` 进一步说明，单靠 path-level objective 不足以决定最终校准集质量，必须有终局 rerank。

但是 20260330 仍然存在一个当前任务不允许的前提：

> online trajectory 的参考统计量，仍然来自已经存在的强 calibration set，也就是 `self_guided` 128x512。

这意味着 20260330 的最优方法虽然强，但还不是完全 teacher-free。它回答了“如何跟随一个好 teacher”，却没有回答“如果没有 teacher，模型能不能仅凭自身分布在线构造出有效校准集”。

因此 20260331 的任务不是继续堆叠一个更复杂的 hybrid，而是把 teacher 本身去掉，并把目标函数重新建立在模型自分布的内生几何之上。

## 2. Problem Formulation

设浮点模型参数为 $\theta$，量化后的参数为 $\theta + \Delta \theta$。对任一序列 $x$，其自回归损失记为：

$$
\ell(x; \theta) = -\sum_{t=2}^{T} \log p_\theta(x_t \mid x_{<t})
$$

若量化扰动足够小，则对目标分布 $p_\star(x)$ 上的期望损失增量，可以写成二阶近似：

$$
\mathbb E_{x \sim p_\star} [\ell(x; \theta + \Delta \theta) - \ell(x; \theta)]
\approx
\frac{1}{2}
\Delta \theta^\top
\mathbb E_{x \sim p_\star}[H(x)]
\Delta \theta
$$

其中 $H(x)$ 是关于参数的 Hessian，实践里通常用 Fisher 或 Hessian 的可观测 proxy 来近似。

在 data-free 场景中，真正缺失的是 $p_\star$。20260331 的核心假设是：

> 当外部使用分布未知时，最可辩护的内生 surrogate 不是某个现成数据集，而是模型自分布 $p_\theta(x)$ 本身。

因此我们把 calibration 问题改写为：

$$
\text{choose } \mathcal D \subset \text{supp}(p_\theta)
\text{ such that }
\mathcal D
\text{ both stays on the high-measure manifold of } p_\theta
\text{ and covers the dominant Fisher directions.}
$$

这立刻带来两个子目标：

1. 单条样本必须足够“像模型自己会写出来的话”，否则只是离群点。
2. 整个集合必须覆盖足够多的响应方向，否则只是高密度但低覆盖的模式塌缩集合。

前者对应 `intrinsic equilibrium`，后者对应 `D-opt rerank`。

## 3. Prefix Response Geometry

对任一 prefix $y_{1:t}$，定义 prefix 平均负对数似然：

$$
\ell_{\mathrm{prefix}}(y_{1:t})
=
-\frac{1}{t-1} \sum_{i=2}^{t} \log p_\theta(y_i \mid y_{<i})
$$

记第 $l$ 个 transformer block 输入处的梯度强度为：

$$
r_l(y_{1:t})
=
\left\|\frac{\partial \ell_{\mathrm{prefix}}(y_{1:t})}{\partial h_l(y_{1:t})}\right\|_2^2
$$

于是 all-block response 向量为：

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

去均值后单位化的形状向量：

$$
\tilde z_t = \frac{z_t - \bar z_t \mathbf 1}{\|z_t - \bar z_t \mathbf 1\|_2}
$$

额外还记录三个诊断量：

1. `decay_rate`：log-response 随层号的线性衰减斜率
2. `effective_blocks_ratio`：响应在层维度上的有效覆盖率
3. `entropy_ratio`：归一化后的层响应熵

这些量一起近似描述了“该 prefix 在模型内部激活了哪些层、激活是否足够广、是否过度塌缩到某几个 block”。

## 4. Self-Bootstrap Equilibrium Reference

令 warmup pool 为：

$$
\mathcal W = \{x^{(1)}, \dots, x^{(N)}\}, \qquad x^{(i)} \sim p_\theta
$$

这里的 $\mathcal W$ 不是外部数据集，而是模型自采样得到的 Monte Carlo 样本。

对每个 chunk 边界 $t_k = km$，在 $\mathcal W$ 上估计以下 equilibrium moments：

$$
c_k = \frac{\frac{1}{|\mathcal W|}\sum_{x \in \mathcal W} \tilde z_k(x)}{\left\|\frac{1}{|\mathcal W|}\sum_{x \in \mathcal W} \tilde z_k(x)\right\|_2}
$$

$$
\mu_{S,k} = \mathbb E_{x \sim \mathcal W}[\log S_k(x)], \qquad
\sigma_{S,k} = \max(\operatorname{Std}_{x \sim \mathcal W}[\log S_k(x)], \sigma_{S,\min})
$$

$$
\mu_{d,k}, \sigma_{d,k}
\quad \text{for decay_rate}
$$

$$
\mu_{c,k}, \sigma_{c,k}
\quad \text{for effective_blocks_ratio}
$$

$$
\mu_{e,k}, \sigma_{e,k}
\quad \text{for entropy_ratio}
$$

还需要一个纯粹来自模型输出分布的典型性量。对每个位置 $t$，定义 token surprisal 与 predictive entropy：

$$
s_t = -\log p_\theta(y_t \mid y_{<t})
$$

$$
H_t = -\sum_v p_\theta(v \mid y_{<t}) \log p_\theta(v \mid y_{<t})
$$

在模型自分布下有经典 typicality 关系：

$$
\mathbb E_{y_t \sim p_\theta(\cdot \mid y_{<t})}[s_t] = H_t
$$

因此 prefix 的平均 typicality gap 定义为：

$$
T_k = \frac{1}{t_k - 1} \sum_{i=2}^{t_k} |s_i - H_i|
$$

并在 warmup pool 上估计：

$$
\mu_{T,k} = \mathbb E_{x \sim \mathcal W}[T_k(x)], \qquad
\sigma_{T,k} = \max(\operatorname{Std}_{x \sim \mathcal W}[T_k(x)], \sigma_{T,\min})
$$

注意这里的 reference 不是 teacher preference，而是对 $p_\theta$ 下内生 equilibrium moments 的 Monte Carlo 估计。因此它提供的是“模型自己的高测度基准形状”，而不是“某个现有校准集规定你必须模仿的轨迹”。

## 5. Anchor Filtering and Prefix Reservoir

实践里我们发现，直接从无条件 self-sampling 得到的 warmup pool 会混入不少格式塌缩样本。它们虽然仍然来自 $p_\theta$，但会把后续 reference 与 prefix reservoir 拉向低价值模板。因此 `v4` 在 warmup pool 上增加一个完全 teacher-free 的 collapse filter。

对任一样本 $x$，定义：

$$
\rho(x) = 1 - \frac{|\operatorname{uniq}(\tau(x))|}{|\tau(x)|}
$$

其中 $\tau(x)$ 是序列 tokenization 后的 token 多重集；$\rho(x)$ 越大，表示自重复越强。

二元 lexical coverage 定义为：

$$
D_2(x) = \frac{|\operatorname{uniq}(\mathcal G_2(x))|}{|\mathcal G_2(x)|}
$$

标点比例：

$$
\pi(x) = \frac{\#\{\text{punctuation token in } x\}}{|\tau(x)|}
$$

最大连续 run 长度记为 $m(x)$。于是 anchor quality score 取为：

$$
A(x) = D_2(x) - \lambda_r \rho(x) - \lambda_p \pi(x) - \lambda_m \log(1 + m(x))
$$

在实现里，`v4` 从 self-bootstrap warmup pool 中保留 $A(x)$ 最高的一小部分样本，构成 filtered anchor reservoir：

$$
\mathcal W_{\mathrm{anchor}} \subset \mathcal W
$$

随后两件事都改由 $\mathcal W_{\mathrm{anchor}}$ 完成：

1. equilibrium reference 的 Monte Carlo 估计
2. online decoding 的 prefix reservoir

这样做的意义不是引入外部偏置，而是在模型自分布内部排除明显的自采样 collapse anchors。它仍然是完全 teacher-free，只是把“所有自采样都等价”这一错误假设去掉了。

## 6. Online Intrinsic Delta Guidance

在第 $k$ 个 chunk 边界，对当前 prefix 定义六个匹配项：

$$
M_k^{\mathrm{shape}} = \frac{1 + \cos(\tilde z_k, c_k)}{2}
$$

$$
M_k^{\mathrm{strength}} = \exp\left(-\frac{|\log S_k - \mu_{S,k}|}{\sigma_{S,k}}\right)
$$

$$
M_k^{\mathrm{decay}} = \exp\left(-\frac{|d_k - \mu_{d,k}|}{\sigma_{d,k}}\right)
$$

$$
M_k^{\mathrm{cover}} = \exp\left(-\frac{|c_k^{\mathrm{eff}} - \mu_{c,k}|}{\sigma_{c,k}}\right)
$$

$$
M_k^{\mathrm{entropy}} = \exp\left(-\frac{|e_k - \mu_{e,k}|}{\sigma_{e,k}}\right)
$$

$$
M_k^{\mathrm{typ}} = \exp\left(-\frac{|T_k - \mu_{T,k}|}{\sigma_{T,k}}\right)
$$

为了避免一味偏向过高 logprob 的 mode-seeking 序列，`v4` 额外匹配 prefix 级的 entropy-rate support：

$$
\bar \ell_k = -\frac{1}{t_k - 1} \sum_{i=2}^{t_k} \log p_\theta(y_i \mid y_{<i})
$$

$$
\bar H_k = \frac{1}{t_k - 1} \sum_{i=2}^{t_k} H_i
$$

$$
M_k^{\mathrm{logp}} = \exp\left(-\frac{|\bar \ell_k - \mu_{\ell,k}|}{\sigma_{\ell,k}}\right)
$$

$$
M_k^{\mathrm{predent}} = \exp\left(-\frac{|\bar H_k - \mu_{H,k}|}{\sigma_{H,k}}\right)
$$

其中 $d_k$ 是 `decay_rate`，$c_k^{\mathrm{eff}}$ 是 `effective_blocks_ratio`，$e_k$ 是 `entropy_ratio`。

定义 intrinsic core 为几何平均：

$$
C_k^{\mathrm{intr}}
=
\Bigl(
M_k^{\mathrm{shape}}
M_k^{\mathrm{strength}}
M_k^{\mathrm{decay}}
M_k^{\mathrm{cover}}
M_k^{\mathrm{entropy}}
M_k^{\mathrm{typ}}
M_k^{\mathrm{logp}}
M_k^{\mathrm{predent}}
\Bigr)^{1/8}
$$

前缀势函数：

$$
\Phi_k = 2 C_k^{\mathrm{intr}} - 1
$$

于是：

$$
\Phi_k \in [-1, 1]
$$

在线阶段实际累加的仍然是差分势函数：

$$
\Delta_k = \Phi_k - \Phi_{k-1}
$$

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\sum_{t=1}^{T} s_t^{\mathrm{tok}} + \lambda \sum_{k=1}^{K} \Delta_k
$$

其中 token-level increment 不再是纯粹的 $\log p_\theta$，而是：

$$
s_t^{\mathrm{tok}}
=
\log p_\theta(y_t \mid y_{<t}) - \beta \left| -\log p_\theta(y_t \mid y_{<t}) - H_t \right|
$$

这一步对应 `v4` 的 stochastic typicality search。它直接修复了早期版本的核心问题：如果 token-level search 仍近似 MAP，那么即使 chunk-level delta guidance 正确，生成过程也会持续向高置信度重复模板塌缩。

因此 `v4` 用 sampled branching 取代 deterministic top-k beam，把 online search 从“找最大后验路径”改成“在 reweighted self-distribution 上做受控粒子搜索”。

### Proposition 1: Telescoping Consistency

由定义立刻得到：

$$
\sum_{k=1}^{K} \Delta_k = \Phi_K - \Phi_0
$$

因此 online guidance 并不是在每个 chunk 上重复奖励绝对高分，而只是在奖励“最终 prefix 相比起点有多少净提升”。这继承了 20260330 中 delta potential 的优点，同时把目标从 teacher trajectory 改成了 intrinsic equilibrium。

### Proposition 2: Bounded Intervention

由于每个 $\Phi_k \in [-1, 1]$，所以有：

$$
\left|\sum_{k=1}^{K} \Delta_k\right| \le 2
$$

从而：

$$
\left|\lambda \sum_{k=1}^{K} \Delta_k\right| \le 2\lambda
$$

也就是说，几何引导项不会随着 chunk 数增长而失控。这是相对 `poe_full` 的直接修复。

### 为什么必须把典型性项放进 online score

如果只用 warmup 估计的 response moments 去引导，模型自采样仍然可能塌缩到“内部响应看起来典型，但 token-level 输出已经偏离典型集”的模板文本。`typicality_gap` 项的作用正是把 prefix 拉回模型真正的高测度区域，而不是只在 block-response 空间里做表面匹配。

## 7. Sequence-Level D-opt Rerank

teacher-free 场景的另一大风险是 mode collapse。即便在线阶段已经尽量保持 on-manifold，如果最终候选池都挤在同一类通用 instruction 模板附近，量化时看到的 Fisher 方向仍然不够丰富。

因此最终选择阶段不再使用 pool-center score，而是使用 D-optimal design。

对完整候选 $x$，定义 feature 向量：

$$
\phi(x) = \operatorname{normalize}\bigl([\tilde z(x); \alpha_s u(x)]\bigr)
$$

其中 $u(x)$ 是由 `log_strength`、`decay_rate`、`effective_blocks_ratio`、`entropy_ratio`、`mean_typicality_gap` 和 `sequence_logprob_mean` 标准化后拼接的标量特征，$\alpha_s$ 是缩放系数。

若已选集合的 Gram 矩阵为：

$$
A_S = \eta I + \sum_{x \in S} \phi(x) \phi(x)^\top
$$

则把新样本 $x$ 加入后的 D-opt marginal gain 为：

$$
g(x \mid S) = \log \det(A_{S \cup \{x\}}) - \log \det(A_S)
=
\log\left(1 + \phi(x)^\top A_S^{-1} \phi(x)\right)
$$

这个量越大，说明 $x$ 为当前集合带来的新方向越多。

单样本质量项定义为：

$$
T(x) = \sqrt{C_{\mathrm{final}}^{\mathrm{intr}}(x) \cdot P_{\mathrm{mono}}(x)}
$$

其中：

$$
P_{\mathrm{mono}}(x) = \exp\left(-\frac{1}{K}\sum_{k=1}^{K} \max(0, -\Delta_k(x))\right)
$$

在 `v4` 中，one-sided logprob promotion 被完全去掉，因为 teacher-free 场景下它会系统性偏向低熵重复串。于是单样本质量直接取：

$$
Q(x) = T(x)
$$

D-opt bounded term：

$$
D(x \mid S) = 1 - \exp(-g(x \mid S))
$$

最终 greedy selection score：

$$
S_{\mathrm{sel}}(x \mid S) = \sqrt{Q(x) D(x \mid S)}
$$

这个乘法结构的含义非常直接：

1. 如果一个样本离开 intrinsic equilibrium 太远，即使它能提供新方向，也不会被选中。
2. 如果一个样本只是高质量重复项，即使单条质量高，D-opt 增益也会迅速衰减。

这正是 teacher-free 场景下最需要的 set-level regularizer。

## 8. Relationship to Previous Methods

### 相对 self_guided

`self_guided` 只做 offline sequence rerank，本质上解决的是“已有候选里哪一条更典型”。它不改变搜索路径，因此候选池的覆盖度是上限。

`intrinsic_equilibrium_dopt` 则在 online 阶段就开始纠偏，并且最终不是只找中心样本，而是用 D-opt 强制保留不同方向的有效样本。

### 相对 poe_full

`poe_full` 的核心问题是把绝对 prefix 势函数重复累计，等价于在优化：

$$
\sum_{k=1}^{K} \Phi_k
$$

这会系统性偏向“每一步看起来都不差”的路径，而不是最终 end-state 最优。

`intrinsic_equilibrium_dopt` 保留 delta 形式，因此仍满足 telescoping 与 boundedness，不会因为 chunk 数增加而被几何项绑架。

### 相对 delta_traj_pool_center

`delta_traj_pool_center` 虽然修复了绝对势函数累计，但仍然依赖一个外部强 calibration set 作为 teacher trajectory。它回答的是“如何靠近 teacher”，而不是“没有 teacher 时模型自己该靠近哪里”。

20260331 的回答是：

> 应该靠近模型自分布下的 equilibrium manifold，而不是某个外部 teacher 样本集的轨迹。

### 相对 hybrid_online_rerank

`hybrid_online_rerank` 的优势在于 path quality 与 final quality 的分拆，但它的 path reference 和 final rerank 中心都仍然依赖已有强 calibration set 或其衍生统计。

`intrinsic_equilibrium_dopt` 的区别有两点：

1. reference 由 self-bootstrap Monte Carlo 估计得到，不含任何先验数据。
2. final rerank 不再以“中心相似”作为主导，而改用 D-opt 去对抗 self-sampling 的模式塌缩。

因此它在理论上更贴近当前任务要求：完全 teacher-free，同时保留 online guidance 与 final rerank 两个必要部件。

## 9. Experimental Setup

### 8.1 Model and Environment

- model: `/data01/home/chenzx/project/auto-round/Qwen3-0.6B`
- environment: `calib_bench`
- quantization scheme: `W4A16`
- calibration length: `512`
- calibration size: `128`

### 9.2 Warmup and Candidate Generation

- self-bootstrap warmup pool: `64 x 512`
- filtered anchor reservoir: `top-4` for the current `v4` pilot and full run
- online candidate pool: `192 x 512`
- chunk size: `128`
- beam width: `2`
- sampled branch factor: `4`
- guidance scale: `1.0`
- token typicality scale: `0.5`
- repetition penalty: `1.2`
- no-repeat ngram size: `12`

### 9.3 Evaluation Tasks

- `arc_challenge`
- `ceval_college_physics`
- `ceval_computer_network`
- `cmmlu_astronomy`
- `cmmlu_machine_learning`
- `humaneval`

## 10. Results

### 10.1 Validated Pilot Result

在方法修正前，原始 teacher-free pilot 在 `arc_challenge + ceval_computer_network` 两任务上的均值只有：

$$
0.1981
$$

相对 FP 的差值为：

$$
-0.1667
$$

在引入 `v4` 的四项修正后：

1. collapse-filtered anchor reservoir
2. entropy-rate support matching
3. stochastic branching search
4. token typicality penalty

mini-v4 pilot 在同样两任务上的均值提升到：

$$
0.3498
$$

相对 FP 的差值缩小到：

$$
-0.0151
$$

对应单任务分数为：

1. `arc_challenge = 0.3311`
2. `ceval_computer_network = 0.3684`

这个 pilot 结果并不是最终结论，但它已经证明：此前 teacher-free 失败的根因并不是“完全 data-free 不可行”，而是“无条件自举锚点 + MAP 型搜索”会把 online 目标重新拖回 collapse 区域。`v4` 至少修复了局部塌缩问题，不过后续 full-scale 结果表明，局部不塌缩并不等价于 128-sample 规模上已经具备足够强的任务覆盖能力。

### 10.2 Final Results

正式汇总结果来自 `research/research-20260331/results/final_summary/summary.json`。对最终 128 x 512 选集和量化模型，`intrinsic_equilibrium_dopt v4` 的结果为：

| metric | value |
| --- | --- |
| overall mean | 0.2533 |
| MCQ mean | 0.2686 |
| HumanEval pass@1 | 0.1768 |
| mean gap vs FP | -0.0867 |
| ranking position | 11 / 11 |

对应逐任务分数为：

1. `arc_challenge = 0.2776`
2. `ceval_college_physics = 0.2632`
3. `ceval_computer_network = 0.2632`
4. `cmmlu_astronomy = 0.2606`
5. `cmmlu_machine_learning = 0.2787`
6. `humaneval = 0.1768`

与主要历史基线的 overall mean 对比如下：

| baseline | overall mean | new - baseline |
| --- | --- | --- |
| `wikitext2` | 0.2901 | -0.0367 |
| `mmlu` | 0.3010 | -0.0476 |
| `humaneval` | 0.2569 | -0.0035 |
| `gsm8k` | 0.2853 | -0.0320 |
| `gpqa` | 0.2762 | -0.0228 |
| `self_guided` | 0.2911 | -0.0378 |
| `poe_full` | 0.2999 | -0.0466 |
| `delta_traj_pool_center` | 0.2591 | -0.0057 |
| `hybrid_online_rerank` | 0.3119 | -0.0586 |

这说明最终 full-scale teacher-free 方法没有超过任何一个指定基线。最接近的是 `humaneval` 基线和 `delta_traj_pool_center`，但仍分别落后 `0.0035` 和 `0.0057`；距离历史最强非 FP 方法 `hybrid_online_rerank` 仍有 `0.0586` 的 overall gap。

值得注意的是，选集在文本内生指标上并非继续恶化，反而相对候选池略有改善：

1. `distinct2` 从 `0.3030` 提升到 `0.3286`
2. `mean_typicality_gap` 从 `1.7285` 降到 `1.5894`
3. `mean_sequence_logprob` 从 `-2.5004` 微升到 `-2.4955`

因此失败模式已经不是早期那种显著的 lexical collapse，而是更隐蔽的 coverage mismatch：样本文本看起来更正常、更典型，但它们覆盖到的有效量化方向仍不足以支撑最终 benchmark。

## 11. Postmortem

最终结果表明，`intrinsic_equilibrium_dopt v4` 的四项修正确实解决了局部问题，但没有把 full-scale 结果推过已有强基线。更准确地说，本轮研究得到的是下面四条经验结论。

1. 局部塌缩已经被显著缓解。mini-v4 的两任务 pilot 从 `0.1981` 提升到 `0.3498`，说明 filtered anchors + stochastic typicality search 的方向是对的。
2. 但从 `6` 或 `16` 样本 pilot 扩展到 `128` 样本 full run 后，优势没有保留下来。真正卡住的环节不再是“句子是否崩坏”，而是“集合是否真的覆盖到有用的量化方向”。
3. 当前 D-opt 特征仍然主要由 response shape 和少量标量统计驱动，它能抑制重复，却不能保证任务相关知识面足够广。换言之，Fisher-style subspace coverage 还不是当前 benchmark 上足够强的 task coverage proxy。
4. `humaneval = 0.1768` 与 `hybrid_online_rerank`、`mmlu`、`poe_full`、`gpqa` 持平，说明方法并非全面退化；真正的主损失来自 MCQ 五任务整体掉到了 `0.2686`，尤其是 `ceval_college_physics`、`ceval_computer_network` 与 `cmmlu_machine_learning` 没能守住。

因此，这一轮更合理的研究结论不是“teacher-free 已经赢了”，而是：

1. 完全 teacher-free pipeline 已经可以稳定跑通，并避免早期那种灾难性 collapse。
2. 但是 current `intrinsic equilibrium + D-opt` surrogate 还不足以在 `Qwen3-0.6B`、`128 x 512`、当前六任务基准上替代历史强基线。
3. 下一步应该把研究重点从“继续压缩 lexical collapse”转向“如何让 teacher-free 参考和 set-level 选择真正对齐 task-relevant coverage”。

## 12. Conclusion

本轮方法的根本变化不在于换一个 teacher，而在于彻底放弃 teacher，把 calibration 问题重写成四个同时出现的部件：

1. collapse-filtered self-bootstrap anchors
2. on-manifold intrinsic equilibrium
3. stochastic bounded online improvement
4. set-level Fisher coverage

20260331 的最终实验并没有支持“当前版本 teacher-free 方法已经足够强”这一更激进的推断。更准确的最终结论应当是：

> 在没有任何先验校准集的前提下，仅凭模型自分布与自身响应几何，已经可以构造出一个完整、稳定、不过早塌缩的 teacher-free calibration pipeline；但对 `Qwen3-0.6B` 的 `128 x 512` 校准任务而言，当前 `intrinsic_equilibrium_dopt v4` 仍不足以击败已有 dataset-based 或 teacher-informed 基线。

本轮最重要的实证发现有两条：

1. 无条件 self-bootstrap anchors 与 MAP 型搜索的组合，确实是 teacher-free 失败的首要根因。
2. 即使用 filtered anchors、token typicality、bounded delta guidance 和 D-opt selection 修复了局部塌缩，仍然需要更强的 task-aware coverage surrogate，才能把小规模 pilot 的成功真正扩展到 full-scale 校准集。

因此，20260331 的贡献更接近一次严格的 negative-but-informative result：它证明了“纯 teacher-free”并非不可运行，但也明确说明了当前 intrinsic surrogate 的瓶颈已经从文本形态问题，转移到了可扩展的覆盖建模问题。