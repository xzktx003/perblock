# Teacher-Free Method Comparison

本文把 20260331 的新方法 `intrinsic_equilibrium_dopt` 与此前几个关键方法统一到同一条谱系中比较：

- self_guided
- poe_full
- delta_traj_pool_center
- hybrid_online_rerank
- intrinsic_equilibrium_dopt

重点不是只看最后分数，而是回答三个问题：

1. 每个方法到底优化什么数学对象。
2. 它是否依赖已有校准集 teacher。
3. 它在 teacher-free 场景下是否会出现结构性短板。

## 1. 统一记号

对任一完整序列或 prefix，记 all-block response 为：

$$
r = (r_1, \dots, r_L)
$$

总强度：

$$
S = \sum_{l=1}^{L} r_l
$$

对数响应向量：

$$
z = \log(r + \varepsilon)
$$

去均值后单位化形状向量：

$$
\tilde z = \frac{z - \bar z \mathbf 1}{\|z - \bar z \mathbf 1\|_2}
$$

平均序列 logprob：

$$
\bar \ell(x) = \frac{1}{T-1} \sum_{t=2}^{T} \log p_\theta(x_t \mid x_{<t})
$$

token-level typicality gap：

$$
T(x) = \frac{1}{T-1} \sum_{t=2}^{T} | -\log p_\theta(x_t \mid x_{<t}) - H_t |
$$

## 2. 方法逐个对比

### 2.1 self_guided

`self_guided` 的 sequence-level rerank 可以写成：

$$
\mathrm{score}_{\mathrm{guided}}(x)
=
\sqrt{\mathrm{score}_{\mathrm{pool}}(x) \cdot u(x)}
$$

它的优点是：

1. 只在完整序列层面决策，避免 prefix reward hacking。
2. 能够把几何典型性和 logprob 结合起来。

但它的结构性短板也很清楚：

1. 不控制 online search。
2. 依赖已有候选池覆盖到足够好的区域。
3. 在 teacher-free 条件下，自采样候选池容易塌缩到单一模式，而 `self_guided` 没有集合级覆盖约束。

### 2.2 poe_full

`poe_full` 的 prefix posterior 形式是：

$$
q_{\mathrm{poe}}(y_{1:t})
\propto
q_{\mathrm{lm}}(y_{1:t})
q_{\mathrm{shape}}(y_{1:t})^{\alpha}
q_{\mathrm{strength}}(y_{1:t})^{\beta}
q_{\mathrm{decay}}(y_{1:t})^{\gamma}
$$

它首次把几何信号前移到了 online decoding，但本质上优化的是：

$$
\sum_{k=1}^{K} \Phi_k
$$

因此会偏向“每一步都刷一点过程分”的路径，而不是最终终点真正最优的路径。它既不是 teacher-free，也不满足 bounded intervention。

### 2.3 delta_traj_pool_center

`delta_traj_pool_center` 的核心修复是：

$$
\Delta_k = \Phi_k - \Phi_{k-1}
$$

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\log p_\theta(y) + \lambda \sum_{k=1}^{K} \Delta_k
$$

这使得 online objective 满足：

$$
\sum_{k=1}^{K} \Delta_k = \Phi_K - \Phi_0
$$

也就是只看净提升，不再按 chunk 数累计绝对 prefix 奖励。

但它仍然依赖已有强 calibration set 的 prefix trajectory 作为 teacher。换言之，它只是把“如何跟 teacher 走得更稳”这个问题解决得更好了，而没有把 teacher 本身去掉。

### 2.4 hybrid_online_rerank

`hybrid_online_rerank` 的最终分数是：

$$
H(x) = \sqrt{T(x)R(x)}
$$

其中 trajectory score：

$$
T(x) = \sqrt{C_{\mathrm{final}}(x) P_{\mathrm{mono}}(x)}
$$

rerank score：

$$
R(x) = \sqrt{\mathrm{pool\_center\_score}(x) \cdot \mathrm{logit\_term}(x)}
$$

它的优势是把 path quality 与 final quality 分拆开了，所以相对 delta-only 更完整。

但它的问题仍在于：

1. path quality 依赖 teacher trajectory
2. final sequence quality 依赖 pool-center statistics
3. 这两个统计都来自已有强 calibration set 或其衍生候选

所以它虽然是 20260330 的最强方法，但并不满足当前 20260331 的核心约束：完全 teacher-free。

### 2.5 intrinsic_equilibrium_dopt

20260331 的最终 `v4` 方法把目标函数拆成了三个全新的 teacher-free 对象。

首先，不再把全部 self-bootstrap 样本等价看待，而是先做 collapse-aware anchor filtering：

$$
A(x) = D_2(x) - \lambda_r \rho(x) - \lambda_p \pi(x) - \lambda_m \log(1 + m(x))
$$

只保留高 $A(x)$ 的 warmup anchors 来构造 reference 与 prefix reservoir。

首先，用模型自采样 warmup pool 估计 intrinsic equilibrium moments：

$$
\{c_k, \mu_{S,k}, \mu_{d,k}, \mu_{c,k}, \mu_{e,k}, \mu_{T,k}, \mu_{\ell,k}, \mu_{H,k}\}
$$

然后定义前缀 intrinsic core：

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

token-level search 也不再是 MAP 型 beam，而是：

$$
s_t^{\mathrm{tok}} = \log p_\theta(y_t \mid y_{<t}) - \beta | -\log p_\theta(y_t \mid y_{<t}) - H_t |
$$

然后在 chunk 边界只加入 bounded delta：

$$
\Phi_k = 2 C_k^{\mathrm{intr}} - 1
$$

online objective 仍然是 bounded delta 形式：

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\sum_{t=1}^{T} s_t^{\mathrm{tok}} + \lambda \sum_{k=1}^{K} (\Phi_k - \Phi_{k-1})
$$

最终 set-level 选择不再做 pool-center，而做 D-opt：

$$
g(x \mid S) = \log\left(1 + \phi(x)^\top A_S^{-1} \phi(x)\right)
$$

$$
S_{\mathrm{sel}}(x \mid S) = \sqrt{Q(x) D(x \mid S)}
$$

其中 trajectory quality 为：

$$
T(x) = \sqrt{C_{\mathrm{final}}^{\mathrm{intr}}(x) P_{\mathrm{mono}}(x)}
$$

同时增加 lexical anti-collapse 项：

$$
L(x) = \sqrt{D_2(x)} \exp\left(-\rho(x) - 0.5\pi(x) - 0.05\log(1 + m(x))\right)
$$

在 `v4` 中，one-sided logprob promotion 被完全去掉，因为 teacher-free 场景下它会系统性偏向低熵重复串。最终单样本质量取为：

$$
Q(x) = \sqrt{T(x) L(x)}
$$

$$
D(x \mid S) = 1 - \exp(-g(x \mid S))
$$

这意味着它同时回答了两个 teacher-free 关键问题：

1. 没有 teacher 时，prefix 应该向哪里走？

答案：先从 collapse-filtered self-bootstrap anchors 出发，再向模型自分布下的 equilibrium manifold 走，并用 token-level typicality 把 prefix 保持在模型自己的高测度区域。

2. 没有 teacher 时，最终集合怎么避免塌缩？

答案：不再只找中心样本，而是显式最大化 Fisher/response 子空间覆盖的 D-opt 增益。

## 3. 统一总结表

| method | online? | final rerank? | teacher required? | 优化对象 | 主要短板 |
| --- | --- | --- | --- | --- | --- |
| self_guided | no | yes | no | 完整序列静态质量 | 不控制生成路径，集合覆盖弱 |
| poe_full | yes | no | yes | 局部 prefix posterior | 绝对势函数累计，易 reward hacking |
| delta_traj_pool_center | yes | no | yes | 最终 prefix potential 净提升 | 仍然依赖 teacher，且不做终局覆盖选择 |
| hybrid_online_rerank | yes | yes | yes | trajectory quality + final quality | 最强但不 teacher-free |
| intrinsic_equilibrium_dopt v4 | yes | yes | no | filtered self-bootstrap + intrinsic equilibrium + Fisher coverage | full-scale 时 coverage proxy 仍偏弱，128-sample 结果未超过历史基线 |

## 4. 正式结果

`research/research-20260331/results/final_summary/summary.json` 给出的最终 overall ranking 为：

| rank | method | overall mean | MCQ mean | HumanEval |
| --- | --- | --- | --- | --- |
| 1 | `fp` | 0.3431 | 0.3714 | 0.2012 |
| 2 | `hybrid_online_rerank` | 0.3119 | 0.3389 | 0.1768 |
| 3 | `mmlu` | 0.3010 | 0.3258 | 0.1768 |
| 4 | `poe_full` | 0.2999 | 0.3245 | 0.1768 |
| 5 | `self_guided` | 0.2911 | 0.3164 | 0.1646 |
| 6 | `wikitext2` | 0.2901 | 0.3115 | 0.1829 |
| 7 | `gsm8k` | 0.2853 | 0.3095 | 0.1646 |
| 8 | `gpqa` | 0.2762 | 0.2960 | 0.1768 |
| 9 | `delta_traj_pool_center` | 0.2591 | 0.2768 | 0.1707 |
| 10 | `humaneval` | 0.2569 | 0.2656 | 0.2134 |
| 11 | `intrinsic_equilibrium_dopt` | 0.2533 | 0.2686 | 0.1768 |

因此，`intrinsic_equilibrium_dopt v4` 在最终 full-scale 评测中没有超过任何一个指定历史基线。它和最接近的两个 baseline 的差距分别是：

1. 相对 `humaneval` baseline：`-0.0035` overall
2. 相对 `delta_traj_pool_center`：`-0.0057` overall
3. 相对 `hybrid_online_rerank`：`-0.0586` overall

一个值得区分的现象是，`intrinsic_equilibrium_dopt` 的 `HumanEval = 0.1768` 与 `hybrid_online_rerank`、`mmlu`、`poe_full` 和 `gpqa` 持平，说明它并没有出现全面退化；真正的问题主要集中在五个 MCQ 任务上，导致 `MCQ mean` 只有 `0.2686`。

## 5. 结论性比较

从方法设计角度看，`intrinsic_equilibrium_dopt v4` 仍然是这条谱系里第一个同时满足下面三个条件的方法：

1. online guidance
2. final rerank
3. fully teacher-free reference

但从实证结果看，它目前也最清楚地暴露了 teacher-free 路线的真正瓶颈：

1. 局部典型性和 response-shape 匹配可以明显减少 collapse，但不等价于高质量 task coverage。
2. D-opt 在当前特征空间里更像是“去重复”和“保子空间新方向”，而不是对 benchmark 所需知识面的直接约束。
3. 因此 20260331 的主要贡献不是拿到新的 SOTA，而是把问题从“teacher-free 会不会立即崩坏”推进到了“teacher-free 如何做可扩展 coverage 建模”这一更具体、更可研究的层面。

后续若继续推进这条路线，优先级应该放在更强的 anchor diversity、conditional self-bootstrap，以及比纯 response-geometry 更接近任务覆盖的 set-level surrogate 上。