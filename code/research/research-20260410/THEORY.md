# PWRGC：参数加权响应梯度覆盖的理论推导

## 1. 研究目标

我们希望在以下约束下构造校准集：

1. 只允许使用当前浮点模型自身，不使用任何外部校准集。
2. 候选样本必须由模型自生成。
3. 校准集的选择准则必须只依赖两类信息：
   - 浮点参数分布；
   - 当前模型对候选样本的响应梯度分布。
4. 最终目标不是“生成看起来合理的文本”，而是最小化量化后模型在标准 AutoRound 流水线下的任务损失。

记浮点模型为 $M$，decoder 层数为 $L$，第 $l$ 层 residual stream 维度为 $d_l$。我们只讨论当前实验实际量化中最关键的 residual-output 线性层，也就是每层里把激活重新写回 residual stream 的线性模块，例如 `self_attn.o_proj` 与 `mlp.down_proj`。

我们要从自生成候选池 $\Omega=\{x_1,\dots,x_n\}$ 中选出大小为 $K$ 的集合 $S$，这里实验中 $K=128$。

---

## 2. 从量化误差到参数先验

### 2.1 单层线性量化误差

对某一层某个 residual-output 线性模块，设

$$
y = W z,
$$

量化后

$$
\hat W = W + \Delta W,
$$

于是输出扰动为

$$
\delta y = \hat y - y = \Delta W z.
$$

对对称均匀量化，若某一 group 的步长为 $\Delta_g$，则经典舍入噪声近似给出

$$
\varepsilon \sim \mathrm{Unif}\left[-\frac{\Delta_g}{2},\frac{\Delta_g}{2}\right],
\qquad
\mathbb E[\varepsilon]=0,
\qquad
\mathrm{Var}(\varepsilon)=\frac{\Delta_g^2}{12}.
$$

对 W4G128 对称量化，令

$$
\nu_b = 2^{b-1}-1,
\qquad b=4,
$$

则 group 内第 $j$ 个输出通道的量化步长可近似写成

$$
\Delta_{l,j,g} = \frac{\max_{i \in g}|W_{l,j,i}|}{\nu_b}.
$$

于是该 group 对输出通道 $j$ 的噪声方差贡献为

$$
\sigma^2_{l,j,g} \approx \frac{\Delta_{l,j,g}^2}{12}.
$$

把所有 input groups 加总，并用 group 宽度占比归一化，得到只由浮点参数决定的输出通道风险先验：

$$
q_{l,j}
=
\sum_g \frac{|g|}{d_{l,\mathrm{in}}}\,\frac{\Delta_{l,j,g}^2}{12}.
$$

这就是脚本里 `estimate_row_quant_noise` 近似计算的量。

### 2.2 为什么只保留层内通道形状

把每层先验写成

$$
q_l = \mu_l \tilde q_l,
\qquad
\mu_l = \frac{1}{d_l}\sum_{j=1}^{d_l} q_{l,j},
\qquad
\frac{1}{d_l}\sum_j \tilde q_{l,j}=1.
$$

这里：

1. $\mu_l$ 是该层总体量化噪声尺度；
2. $\tilde q_l$ 是层内不同输出通道的相对风险形状。

如果在样本选择时直接把 $\mu_l$ 与梯度范数再次相乘，那么某一层会同时被两种量放大：

1. 样本本身在该层的响应梯度强；
2. 参数先验静态地认为该层整体风险高。

这会把“当前样本对该层是否重要”和“该层本来是否晚层/大层/大方差”混在一起，容易出现跨层重复放大。为了让参数分布只提供**层内各通道的异方差结构**，而让层间重要性继续由样本自己的响应梯度决定，我们使用归一化后的形状先验：

$$
\bar q_{l,j} = \tilde q_{l,j} = \frac{q_{l,j}}{\mu_l},
\qquad
D_l = \mathrm{diag}(\bar q_l).
$$

因此 $D_l$ 仍然完全由当前浮点参数导出，但它只编码“本层哪些通道更容易被量化破坏”，不再把整层平均噪声重复计入样本强度。

这正是当前实现里 `prior_shape = prior / prior_mass` 的含义。

---

## 3. 从参数先验到响应梯度风险

### 3.1 一阶损失扰动

对样本 $x$，记第 $l$ 层第 $t$ 个 token 的 residual 输出为 $h_{l,t}(x)$，损失为 $\mathcal L(x)$。定义响应梯度

$$
g_{l,t}(x) = \frac{\partial \mathcal L(x)}{\partial h_{l,t}(x)} \in \mathbb R^{d_l}.
$$

若量化导致该位置 residual 输出扰动为 $\delta h_{l,t}$，则一阶泰勒展开给出

$$
\delta \mathcal L(x)
\approx
\sum_{l=1}^L \sum_{t=1}^{T_x}
g_{l,t}(x)^\top \delta h_{l,t}.
$$

在零均值独立噪声近似下，条件二阶矩为

$$
\mathbb E\big[(\delta \mathcal L(x))^2 \mid x\big]
\approx
\sum_{l=1}^L\sum_{t=1}^{T_x}
g_{l,t}(x)^\top \Sigma_l g_{l,t}(x),
$$

其中 $\Sigma_l$ 是该层 residual-output 通道上的量化噪声协方差。

由于我们只能从浮点参数可靠估计每个通道的相对噪声大小，而不能精确恢复量化后所有相关项，最稳妥的近似就是取对角协方差

$$
\Sigma_l \approx D_l = \mathrm{diag}(\bar q_l).
$$

于是得到单样本的参数加权响应风险：

$$
\rho(x)
=
\sum_{l=1}^L\sum_{t=1}^{T_x}
g_{l,t}(x)^\top D_l g_{l,t}(x)
=
\sum_{l=1}^L\sum_{t=1}^{T_x}
\left\|D_l^{1/2} g_{l,t}(x)\right\|_2^2.
$$

定义每层风险强度

$$
\rho_l(x)=\sum_{t=1}^{T_x}\left\|D_l^{1/2} g_{l,t}(x)\right\|_2^2,
$$

则

$$
\rho(x)=\sum_{l=1}^L \rho_l(x).
$$

### 3.2 这一公式的意义

如果某个输出通道在浮点权重里本身更接近大步长量化边界，那么它的 $\bar q_{l,j}$ 更大；如果某个样本恰好在这个通道上产生更大的 loss gradient，那么该样本在量化下更脆弱，也更值得进入校准集。

因此 $\rho(x)$ 直接建立了：

1. **参数分布** $\to$ 通道噪声先验 $D_l$；
2. **响应梯度** $\to$ 样本对这些噪声方向的敏感度；
3. **校准价值** $\to$ 哪些样本能暴露最关键的量化脆弱方向。

这正是用户要求的“完全依赖当前浮点模型的参数分布来找到稳健校准集和当前模型梯度分布的联系”。

---

## 4. 为什么还需要层熵、位置熵和长度约束

仅最大化 $\rho(x)$ 仍然不够。原因很简单：

1. 一个样本可能只在极少数层上产生极大响应；
2. 也可能只在几个局部 token 上产生极端响应；
3. 还可能 decode 后很长，但重新 tokenize 之后不足 512 token，导致标准流水线有效样本数下降。

### 4.1 层覆盖熵

定义层归一化分布

$$
p_l(x)=\frac{\rho_l(x)}{\rho(x)},
$$

以及归一化层熵

$$
H_{\mathrm{layer}}(x)
=
\frac{-\sum_{l=1}^L p_l(x)\log p_l(x)}{\log L}.
$$

若某样本只激活一两层，则 $H_{\mathrm{layer}}(x)$ 很低；若它把参数加权风险比较均匀地展开到多层，则该熵较高。

### 4.2 token 位置熵

对第 1 层，定义加权 token 风险 profile

$$
u_t(x)=\left\|D_1^{1/2} g_{1,t}(x)\right\|_2,
$$

再定义归一化位置熵

$$
H_{\mathrm{token}}(x)
=
\frac{-\sum_t \pi_t(x)\log \pi_t(x)}{\log T_x},
\qquad
\pi_t(x)=\frac{u_t(x)}{\sum_s u_s(x)}.
$$

它衡量量化风险是否只集中在极少数 token 局部。若一个样本只有几个尖峰位置，其信息对长序列校准并不稳健。

### 4.3 长度可用率

定义

$$
R_{\mathrm{len}}(x)=\min\left(\frac{T_x}{T_0},1\right),
\qquad T_0=512.
$$

但在最终实验中，我们进一步把它升级为硬约束：

$$
T_x \ge 511.
$$

原因不是数学上更优，而是标准 AutoRound 数据管线是离散的：只要少几个 token，就可能损失一个完整窗口。因此这里必须把“软偏好”升级为“可行性条件”。

### 4.4 单样本质量项

综合起来，定义

$$
Q(x)
=
\log(1+\rho(x))
\cdot
H_{\mathrm{layer}}(x)
\cdot
\sqrt{H_{\mathrm{token}}(x)\,R_{\mathrm{len}}(x)}.
$$

其中：

1. $\log(1+\rho(x))$ 保证样本的参数加权响应足够强；
2. $H_{\mathrm{layer}}(x)$ 惩罚只覆盖单层的样本；
3. $H_{\mathrm{token}}(x)$ 惩罚只覆盖极少 token 的样本；
4. $R_{\mathrm{len}}(x)$ 保证样本在标准流水线里可用。

这正对应当前脚本里的 `quality_score`。

---

## 5. 为什么目标必须是集合级，而不是样本级

20260406 已经暴露了根本问题：即使每条样本单独都很好，128 条样本也可能高度共线，只是在重复同一类梯度方向。

因此真正要优化的是集合的覆盖矩阵，而不是单条样本分数。

### 5.1 参数加权响应特征

对样本 $x$，我们构造四类特征：

1. 层风险轮廓 $u(x)$：

$$
u(x)=\mathrm{norm}\Big(\log(1+\rho_1(x)),\dots,\log(1+\rho_L(x))\Big);
$$

2. 隐空间响应方向 $r(x)$：

$$
\bar g_l(x)=\frac{1}{T_x}\sum_{t=1}^{T_x} D_l^{1/2}g_{l,t}(x),
$$

再通过固定随机投影 $R_l$ 压缩到低维，得到

$$
r_l(x)=\mathrm{norm}(\bar g_l(x)^\top R_l),
$$

最后拼接所有层：

$$
r(x)=[\sqrt{\omega_1(x)}r_1(x);\dots;\sqrt{\omega_L(x)}r_L(x)],
\qquad
\omega_l(x)=\frac{\rho_l(x)}{\rho(x)};
$$

3. 位置 profile $w(x)$：把 $u_t(x)$ 分桶、取对数、归一化；
4. 标量统计 $c(x)$：包括 $\log(1+\rho)$、层熵、位置熵、长度利用率、均值 logprob、质量项等。

于是最终特征向量为

$$
\phi(x)=\mathrm{norm}\Big([\alpha u(x);\beta r(x);\gamma w(x);\delta c(x)]\Big).
$$

当前实现中 $(\alpha,\beta,\gamma,\delta)=(1.0,1.35,0.75,0.35)$。

### 5.2 集合覆盖矩阵

对已选集合 $S$，定义

$$
A_S = \tau I + \sum_{x\in S} \phi(x)\phi(x)^\top,
\qquad \tau>0.
$$

其中 $\tau I$ 是对角先验，避免早期矩阵奇异。

---

## 6. 集合目标的完整推导

### 6.1 Bayesian D-optimal 解释

把未知“真正影响量化误差的局部敏感方向”记作参数向量 $\theta$，并假设它在特征空间中服从各向同性先验：

$$
\theta \sim \mathcal N(0,\tau^{-1}I).
$$

对样本 $x$，其对局部量化风险的观测贡献可写成线性 surrogate：

$$
z(x)=\phi(x)^\top\theta + \epsilon,
\qquad
\epsilon \sim \mathcal N(0,1).
$$

当我们观测集合 $S$ 后，后验精度矩阵恰好是

$$
\Lambda_S = \tau I + \sum_{x\in S}\phi(x)\phi(x)^\top = A_S.
$$

后验协方差为 $A_S^{-1}$。因此后验不确定性的体积正比于

$$
\det(A_S^{-1}) = \det(A_S)^{-1}.
$$

于是要最小化后验不确定性体积，就等价于最大化

$$
F(S)=\log\det(A_S).
$$

这说明：如果我们承认“真正有用的是参数加权响应梯度空间中的覆盖体积”，那么正确目标天然就是 logdet。

### 6.2 与最坏方向风险的关系

对任意单位方向 $v$，其后验方差为

$$
\mathrm{Var}(v^\top\theta\mid S)=v^\top A_S^{-1} v.
$$

因此若某些方向没有被样本覆盖，$A_S^{-1}$ 在这些方向上的值会很大，量化后风险也会在这些方向上失控。虽然严格 minimax 目标是最小化

$$
\lambda_{\max}(A_S^{-1}),
$$

但 D-optimal 的 $\log\det(A_S)$ 最大化会同时压缩后验椭球体体积，从而在没有额外偏好时提供最稳健的整体覆盖。也就是说：

1. 样本强度决定“有没有信号”；
2. logdet 决定“这些信号是否在不同方向上独立”；
3. 两者同时成立时，校准集才真正稳健。

---

## 7. 贪心选择与近似保证

函数

$$
F(S)=\log\det\left(\tau I+\sum_{x\in S}\phi(x)\phi(x)^\top\right)
$$

是经典的单调子模函数。于是标准结论成立：若

$$
S^\star = \arg\max_{|S|=K} F(S),
$$

而 $S_{\mathrm{greedy}}$ 是每一步选取最大边际增益的贪心解，则

$$
F(S_{\mathrm{greedy}})
\ge
\left(1-\frac{1}{e}\right)F(S^\star).
$$

边际增益可显式写成

$$
\Delta_F(x\mid S)
=
\log\det(A_{S\cup\{x\}})-\log\det(A_S)
=
\log\left(1+\phi(x)^\top A_S^{-1}\phi(x)\right).
$$

记

$$
\kappa(x\mid S)=\phi(x)^\top A_S^{-1}\phi(x),
$$

则 bounded novelty 为

$$
D(x\mid S)=1-e^{-\Delta_F(x\mid S)}
=
1-\frac{1}{1+\kappa(x\mid S)}
=
\frac{\kappa(x\mid S)}{1+\kappa(x\mid S)}.
$$

它把纯 logdet 增益压到 $(0,1)$ 区间，避免早期个别超高增益样本完全吞噬质量项。

因此我们的实际打分为

$$
S_{\mathrm{PWRGC}}(x\mid S)
=
\sqrt{Q(x)D(x\mid S)}.
$$

它不是对严格加权 logdet 的唯一实现，而是一个数值更稳的 greedy surrogate：

1. $Q(x)$ 保证样本本身值得选；
2. $D(x\mid S)$ 保证它不是已有集合的重复方向；
3. 平方根把两部分保持在相近尺度，避免一边完全主导另一边。

---

## 8. 纯自生成候选池为什么是合理的

用户要求不能借助现有校准集，也不能借助先验知识，因此候选池必须来自模型自身分布。记模型自回归分布为

$$
x \sim p_M(x).
$$

用 top-k/top-p 采样生成的候选池 $\Omega_n=\{x_1,\dots,x_n\}$ 可以看成目标分布 $p_M$ 的 Monte Carlo 近似。于是我们不是在一个外部混合数据分布上做设计，而是在模型自身激活流形上做设计：

$$
\max_{S\subset \Omega_n, |S|=K} F(S).
$$

只要候选池足够大，这就逼近连续设计问题：

$$
\max_{\xi:\,|\xi|=K} \log\det\left(\tau I + \int \phi(x)\phi(x)^\top \, d\xi(x)\right),
$$

其中 $\xi$ 的支持完全落在模型自己的生成分布上。

因此，PWRGC 的逻辑是完全自洽的：

1. 候选文本来自模型自己的分布；
2. 风险先验来自模型自己的浮点参数；
3. 选择信号来自模型自己对这些文本的响应梯度。

整个过程不需要任何外部校准知识。

---

## 9. 与当前实现的一一对应

脚本实现与理论对象的对应关系如下：

1. 参数先验 $q_{l,j}$：
   - 代码位置：`pwrgc_utils.py / estimate_row_quant_noise`。
2. 归一化通道形状先验 $D_l$：
   - 代码位置：`pwrgc_utils.py / build_layer_channel_priors` 与 `ResponseGradientCapture`。
3. 参数加权响应风险 $\rho_l(x)$、$\rho(x)$：
   - 代码位置：`ResponseGradientCapture._make_hook` 中的 `weighted` 与 `layer_strengths`。
4. 单样本质量项 $Q(x)$：
   - 代码位置：`compute_sample_features` 中的 `quality_score`。
5. 集合覆盖目标 $\log\det(A_S)$：
   - 代码位置：`greedy_logdet_select`。
6. 硬长度约束 $T_x\ge 511$：
   - 代码位置：`build_pwrgc_set.py --min-token-count`。
7. 重新打包时插入 EOS：
   - 代码位置：`pack_selected_set.py --insert-eos-between-texts`。

---

## 10. 这套理论真正解决了什么

相较于 20260406 和 20260407，这套 20260410 公式解决的是更强的约束版本：

1. **不再依赖外部 reservoir**：候选池完全由模型自生成。
2. **不再只看梯度强度或梯度方向本身**：先用浮点权重分布构造量化噪声先验，再把梯度投影到这个先验下。
3. **不再把层间绝对静态风险重复放大**：只保留层内通道异方差结构，让层间重要性由样本响应决定。
4. **不再把长度当软偏好**：在标准流水线里把它提升成可行性约束。

因此，本轮方法的核心命题是：

$$
\boxed{
\text{稳健校准集应当最大化“参数诱导的量化脆弱方向”在响应梯度空间中的集合覆盖。}
}
$$

这不是 sample-level 的“哪条文本更激烈”，而是 set-level 的“哪 128 条文本能最充分地覆盖由当前浮点参数决定的量化脆弱方向”。

---

## 11. 可检验结论

从上面的推导，可以得到三条直接可检验的实验预期：

1. 若旧方法失败的主因是外部 reservoir 缺失或长度缩水，那么扩大纯自生成 pool 并加硬长度约束后，应首先修复 0.6B 的有效窗口数问题。
2. 若旧方法失败的主因是“参数先验没有进入梯度空间”，则参数加权后的 $Q(x)$ 应明显区别于未加权版本，而不再退化到近乎纯 novelty 选择。
3. 若模型规模越大，梯度信号信噪比越高，则同一公式应当首先在 9B 上最稳定受益，并逐步向 8B/4B 迁移；如果 0.6B 仍明显失败，则说明还需要继续回到候选池生成或特征定义本身。

这三条恰好对应当前 20260410 的实验顺序：

1. 先修公式；
2. 再修 pool 容量与长度约束；
3. 最后再做四模型标准 AutoRound 对比。
