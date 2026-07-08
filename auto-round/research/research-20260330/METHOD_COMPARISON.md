# Derived Method Comparison

本文对 [REPORT.md](./REPORT.md) 第 6.1 节中出现的四个衍生方法做一个统一比较：

- self_guided
- poe_full
- delta_traj_pool_center
- hybrid_online_rerank

重点不是重新罗列实验现象，而是回答下面三个问题：

1. 每个方法到底在优化什么数学对象。
2. 这个对象是如何进入搜索或筛选流程的。
3. 它从理论上修复了上一代方法的什么问题，又还剩下什么缺口。

## 1. Section 6.1 的结果定位

第 6.1 节的最终全基准结果如下：

| method | overall | mcq | humaneval | gap_to_fp |
| --- | ---: | ---: | ---: | ---: |
| hybrid_online_rerank | 0.3119 | 0.3389 | 0.1768 | -0.0312 |
| poe_full | 0.2999 | 0.3245 | 0.1768 | -0.0432 |
| self_guided | 0.2911 | 0.3164 | 0.1646 | -0.0519 |
| delta_traj_pool_center | 0.2591 | 0.2768 | 0.1707 | -0.0840 |

从方法谱系看，这四个方法并不是并列独立的，而是一条逐步修正目标函数的链：

$$
\text{self_guided}
\rightarrow
\text{poe_full}
\rightarrow
\text{delta_traj_pool_center}
\rightarrow
\text{hybrid_online_rerank}
$$

也就是说，后一个方法通常是在前一个方法暴露出的理论缺陷上继续修补，而不是完全另起炉灶。

## 2. 统一记号

为了横向比较，先把四个方法中反复出现的量统一起来。

对完整序列或 prefix，记第 $l$ 个 block 的梯度响应强度为：

$$
r_l = \left\|\frac{\partial \ell}{\partial h_l}\right\|_2^2
$$

all-block response 向量：

$$
r = (r_1,\dots,r_L)
$$

总强度：

$$
S = \sum_{l=1}^{L} r_l
$$

对数响应向量：

$$
z = \log(r + \varepsilon)
$$

去均值后单位化的形状向量：

$$
\tilde z = \frac{z - \bar z \mathbf 1}{\|z - \bar z \mathbf 1\|_2}
$$

对完整序列 $x$，其平均自回归 log-prob 记为：

$$
\bar \ell(x) = \frac{1}{T-1}\sum_{t=2}^{T}\log p_\theta(x_t \mid x_{<t})
$$

说明：在 self_guided 的历史报告里，这个量写作 $q(x)$；本文统一写成 $\bar \ell(x)$，避免同一个对象出现两套记号。

## 3. 四个方法的公式与理论差异

### 3.1 self_guided

#### 核心公式

self_guided 是纯 sequence-level 的候选池重排。它先让模型自生成一批完整序列，再在 generated pool 内定义“几何典型性”和“语言模型流形内程度”。

几何项：

$$
\mathrm{score}_{\mathrm{pool}}(x)
=
\cos(\tilde z(x), c)
\cdot
\exp\left(-\lvert \log S(x)-\mu_{\log S} \rvert\right)
$$

其中 $c$ 是 generated pool 的 all-block 形状中心。

logprob 项：

$$
u(x)=\sigma\left(\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}\right)
$$

最终分数：

$$
\mathrm{score}_{\mathrm{guided}}(x)
=
\sqrt{\mathrm{score}_{\mathrm{pool}}(x) \cdot u(x)}
$$

#### 数学对象是什么

self_guided 直接优化的是完整序列 $x$ 的静态质量，而不是 prefix path 的动态质量。它把“好校准样本”定义成两件事同时成立：

1. all-block 几何形状接近候选池中心。
2. 序列本身仍然位于模型自分布的高密度区域。

#### 理论上的关键假设

它的理论核心是：

> 真正有用的 calibration text，不应该只是梯度强，而应该是在模型自己能自然生成的支撑集上，几何形状又足够典型的序列。

所以 self_guided 本质上是一个“流形内典型性”筛选器。

#### 它修复了什么，没修复什么

它修复了早期只看梯度强度时容易选到异常文本的问题，但它没有处理 online search。也就是说，如果候选池本身没有覆盖到足够好的区域，self_guided 只能在已有候选里挑最好的，不能在生成过程中主动把搜索轨迹推向更优区域。

#### 通俗一句话

一句通俗的话解释：self_guided 就是“先让模型自己写很多段，再挑那些既像正常文本、又像典型校准样本的整段文本”。

### 3.2 poe_full

#### 核心公式

poe_full 第一次把“几何典型性”直接塞进 online decoding。它不是在完整序列生成之后再重排，而是在每个 prefix 上构造一个 product-of-experts posterior：

$$
q_{\mathrm{poe}}(y_{1:t})
\propto
q_{\mathrm{lm}}(y_{1:t})
\cdot
q_{\mathrm{shape}}(y_{1:t})^{\alpha}
\cdot
q_{\mathrm{strength}}(y_{1:t})^{\beta}
\cdot
q_{\mathrm{decay}}(y_{1:t})^{\gamma}
$$

其中：

$$
q_{\mathrm{lm}}(y_{1:t}) \propto p_\theta(y_{1:t})^{1/\tau}
$$

$$
\log q_{\mathrm{shape}}(y_{1:t}) \propto \kappa \cos(\tilde z(y_{1:t}), c)
$$

$$
\log q_{\mathrm{strength}}(y_{1:t})
=
\log \mathcal N(\log S(y_{1:t}); \mu_S, \sigma_S^2)
$$

$$
\log q_{\mathrm{decay}}(y_{1:t})
=
\log \mathcal N(r_{\mathrm{decay}}(y_{1:t}); \mu_r, \sigma_r^2)
$$

所以 beam 重排分数可以写成：

$$
\log q_{\mathrm{poe}}(y_{1:t})
=
\frac{1}{\tau}\log p_\theta(y_{1:t})
+ \alpha \kappa \cos(\tilde z(y_{1:t}), c)
+ \beta \log \mathcal N(\log S(y_{1:t}); \mu_S, \sigma_S^2)
+ \gamma \log \mathcal N(r_{\mathrm{decay}}(y_{1:t}); \mu_r, \sigma_r^2)
+ C
$$

#### 数学对象是什么

poe_full 试图在每一个 prefix 上近似“语言模型 posterior × 量化友好几何 posterior”。因此它优化的是 prefix 层面的局部后验，而不是完整序列层面的最终质量函数。

#### 理论上的关键假设

它的核心思想是：

> 如果一个 prefix 在当前时刻就已经更像量化友好的几何形状，那么应该尽早在 beam search 中给它更高后验。

这是第一代真正意义上的 online guidance。

#### 它修复了什么，没修复什么

它修复了 self_guided 无法在生成过程中干预搜索的问题，但它把“prefix 绝对好不好”直接重复注入到了每个 chunk 的累积打分里。于是它优化的实际上更接近：

$$
\sum_{k=1}^{K} \Phi_k
$$

而不是最终 end-state quality。这样会系统性偏好“每一段都还不错”的路径，哪怕这条路径最后只是模板化、低信息密度、靠局部奖励堆起来的文本。换句话说，poe_full 的信息是有用的，但它把目标函数放错了位置。

#### 通俗一句话

一句通俗的话解释：poe_full 就是“边写边纠偏”，但它容易把“每一步都看起来还行”误当成“最后整段真的好”。

### 3.3 delta_traj_pool_center

#### 核心公式

delta_traj_pool_center 对 poe_full 的核心修复是：不再累计绝对 prefix 势函数，而是累计差分势函数。

先用 self_guided 128x512 作为 teacher trajectory，在每个 chunk 边界 $t_k$ 上统计参考中心 $c_k$、强度均值 $\mu_{S,k}$ 和强度标准差 $\sigma_{S,k}$。

定义：

$$
M_k^{\mathrm{shape}} = \frac{1 + \cos(\tilde z_k, c_k)}{2}
$$

$$
M_k^{\mathrm{strength}} = \exp\left(-\frac{\lvert \log S_k - \mu_{S,k} \rvert}{\sigma_{S,k}}\right)
$$

$$
C_k = \sqrt{M_k^{\mathrm{shape}} M_k^{\mathrm{strength}}}
$$

$$
\Phi_k = 2C_k - 1
$$

$$
\Delta_k = \Phi_k - \Phi_{k-1}
$$

于是 online beam score 为：

$$
\operatorname{Score}_{\mathrm{online}}(y)
=
\log p_\theta(y) + \lambda \sum_{k=1}^{K} \Delta_k
$$

由 telescoping 立刻得到：

$$
\sum_{k=1}^{K} \Delta_k = \Phi_K - \Phi_0
$$

因此 guidance 实际上等价于只奖励最终 prefix potential 的净提升，而不再奖励中间每一步的绝对高分。

#### 数学对象是什么

delta_traj_pool_center 优化的是“prefix 终点相对起点的 trajectory improvement”。它已经不是 PoE 那种局部后验叠加，而是一个 bounded end-state correction。

#### 理论上的关键假设

它的理论关键点有两个：

1. 好的 online guidance 应该与最终 end-state reward 一致。
2. 几何 bonus 的总量级不应随着 chunk 数线性增长。

因此它通过差分势函数拿到了两个性质：

$$
\sum_k \Delta_k = \Phi_K - \Phi_0
$$

以及

$$
\left|\lambda \sum_k \Delta_k\right| \le 2\lambda
$$

也就是 telescoping equivalence 和 bounded intervention。

#### 它修复了什么，没修复什么

它修复了 poe_full 的“绝对势函数累计”问题，让 online guidance 不再靠路径长度偷分；但它仍然只回答“路径是否朝 teacher trajectory 靠近”，没有回答“最终完整序列是否位于候选池中心、是否足够自然、是否只是被 guidance 硬推出来”。

所以 delta_traj_pool_center 修好了搜索目标的错位，却还没有补上 final sequence selection 这半边。

#### 通俗一句话

一句通俗的话解释：delta_traj_pool_center 就是“只奖励最后比起点进步了多少，不再奖励一路上刷出来的过程分”。

### 3.4 hybrid_online_rerank

#### 核心公式

hybrid_online_rerank 的出发点是：delta-only 只解决了 path 不要跑偏，但还没有解决 final candidate 到底是不是高质量 calibration text。

它把问题拆成两个正交子问题。

第一部分是 trajectory score。设 online chunk 记录为 $\{\Delta_1(x),\dots,\Delta_K(x)\}$，定义 backward penalty：

$$
B(x)=\frac{1}{K}\sum_{k=1}^{K}\max(0,-\Delta_k(x))
$$

路径单调性：

$$
P_{\mathrm{mono}}(x)=\exp(-B(x))
$$

最终 prefix 的 core match：

$$
C_{\mathrm{final}}(x)
=
\sqrt{M_{\mathrm{final}}^{\mathrm{shape}}(x) M_{\mathrm{final}}^{\mathrm{strength}}(x)}
$$

trajectory score：

$$
T(x)=\sqrt{\max\left(C_{\mathrm{final}}(x) P_{\mathrm{mono}}(x), \varepsilon\right)}
$$

第二部分是 sequence-level rerank score。对 online candidate pool $\mathcal P$，定义 pooled centroid：

$$
c_{\mathrm{pool}}
=
\frac{\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P}\tilde z(x)}{\left\|\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P}\tilde z(x)\right\|_2}
$$

以及：

$$
\mathrm{pool\_center\_score}(x)
=
\cos(\tilde z(x), c_{\mathrm{pool}})
\cdot
\exp\left(-\lvert \log S(x)-\mu_{\mathrm{pool}} \rvert\right)
$$

$$
z_{\log p}(x)=\frac{\bar \ell(x)-\mu_{\log p}}{\sigma_{\log p}}
$$

$$
\mathrm{logit\_term}(x)=\sigma(z_{\log p}(x))
$$

$$
R(x)=\sqrt{\max\left(\mathrm{pool\_center\_score}(x)\cdot \mathrm{logit\_term}(x), \varepsilon\right)}
$$

最后融合为：

$$
H(x)=\sqrt{\max\left(T(x)R(x), \varepsilon\right)}
$$

等价地，它近似于四个子信号的乘法平均：

$$
H(x)
\propto
\Bigl(
C_{\mathrm{final}}(x)
\cdot
P_{\mathrm{mono}}(x)
\cdot
\mathrm{pool\_center\_score}(x)
\cdot
\mathrm{logit\_term}(x)
\Bigr)^{1/4}
$$

#### 数学对象是什么

hybrid_online_rerank 明确把目标拆成了两个对象：

1. trajectory quality，也就是“它是否沿着 teacher trajectory 稳定前进”。
2. final sequence quality，也就是“它最后落下来的完整序列是否像高质量 calibration text”。

#### 理论上的关键假设

它背后的理论判断是：

> online search 和 final rerank 解决的是两个不同问题，不能再指望单一势函数同时把路径和终局都处理干净。

因此 hybrid 用乘法融合获得了 weak-link suppression：只要路径质量或终局质量有一边明显短板，最终分数都会被压低。这正是当前报告里 trajectory score 与 rerank score 低相关性的理论解释。

#### 它修复了什么，没修复什么

它修复了 delta-only 只看 path 不看终局的问题，也避免回到 poe_full 那种在 online 阶段把所有信息都硬塞进一个 prefix 势函数里。它的代价是流程更复杂，而且它依赖 online candidate pool 至少要有足够多样性，否则 rerank 阶段再聪明也只能在一个太窄的支持集上做选择。

#### 通俗一句话

一句通俗的话解释：hybrid_online_rerank 就是“在线阶段负责别走偏，离线重排阶段负责最后挑出来的整段文本真的好”。

## 4. 横向总结表

| method | 作用阶段 | 直接优化对象 | 数学结构 | 主要解决的问题 | 结构性短板 |
| --- | --- | --- | --- | --- | --- |
| self_guided | offline sequence rerank | 完整序列 $x$ 的静态质量 | 几何典型性与 logprob 的乘法融合 | 修复“只看梯度会选异常文本” | 不控制生成路径，依赖候选池覆盖度 |
| poe_full | online prefix rerank | prefix posterior $q_{\mathrm{poe}}(y_{1:t})$ | 语言模型后验与几何后验的 PoE 融合 | 首次把几何信息真正用于在线搜索 | 把绝对 prefix 奖励重复累计，易 reward hacking |
| delta_traj_pool_center | online prefix rerank | 最终 prefix potential 的净提升 | 差分势函数，满足 telescoping 与 boundedness | 修复绝对势函数累计错位 | 只管 path，不管 final sequence 是否典型 |
| hybrid_online_rerank | online + offline | trajectory quality 与 final sequence quality 的联合目标 | 轨迹分数与终局分数的乘法融合 | 同时约束路径稳定性和终局典型性 | 流程更复杂，依赖足够好的候选池 |

## 5. 为什么最终排名是这个顺序

从理论上看，第 6.1 节的排名顺序基本符合每一代方法修复问题的完整程度。

### 5.1 hybrid_online_rerank 为什么最好

因为它是四个方法里唯一一个明确承认“路径质量”和“终局质量”是两个不同目标的方案。它不再试图用单一 prefix 势函数包打天下，所以目标函数最贴近最终量化任务。

### 5.2 poe_full 为什么强于 self_guided

因为几何信息确实应该尽早进入搜索，否则很多好区域根本不会被生成到。poe_full 虽然目标放置有偏差，但它至少做到了“在线干预搜索方向”，所以通常会比纯 offline rerank 更强。

### 5.3 self_guided 为什么又强于 delta_traj_pool_center

因为 self_guided 虽然没有 online exploration，但它直接盯住了完整序列本身，至少把最终样本质量这件事抓住了。delta_traj_pool_center 虽然修正了 online 目标，却没有补上 sequence-level final selection，因此只做对了一半。

### 5.4 delta_traj_pool_center 为什么仍然重要

它不是终点，但它给出了关键的理论修复：online guidance 必须从“绝对奖励累计”改成“终点相对起点的净提升”。没有这一步，hybrid 也站不住。

## 6. 一句话总括

- self_guided：先找“像好样本的完整文本”。
- poe_full：边生成边把 prefix 拉向几何先验。
- delta_traj_pool_center：只奖励真正的终点改进，不奖励过程刷分。
- hybrid_online_rerank：路径要稳，落点也要好，这两件事同时成立才算高质量 calibration text。