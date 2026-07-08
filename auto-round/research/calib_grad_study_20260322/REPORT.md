# Calibration Gradient Study Report

## 1. 研究目标

这次研究关注的问题是：不同校准集为什么会导致不同的量化结果，以及能否构造一个对“跨域量化鲁棒性”有预测力的 metric。

更具体地说，我们要避免只在某一个测试域上做过拟合，而是希望找到能筛选出“整体更稳”的 calibration data 的准则。

用户给出的起始方向是：先分析整网情况下，loss 反向传播到第一个 block 时的梯度响应分布，再和之前 blockwise reconstruction 过程中记录到的梯度均值做比较。

## 2. 研究对象与实验设置

- 模型：Qwen3-0.6B
- 量化方式：AutoRound, W4A16
- 环境：calib_bench
- 设备：cuda:0
- 校准长度：128 samples x 512 tokens
- 数据域：wiki, gsm8k, mmlu, humaneval, gpqa

单域量化模型直接复用了仓库中已有的五个 0.6B 量化结果，mixed 模型由本次研究重新量化得到。

## 3. 研究流程与每一步结论

### 第一步：梳理已有 blockwise 梯度分析

先检查已有产物和代码改动，确认此前的梯度热力图来自 blockwise reconstruction 阶段对 block0 各线性层参数梯度均值的统计。

得到的结论：此前可视化的是“blockwise tuning 过程中的局部参数梯度信号”，不一定等价于“整网 loss 对 first block 的真实敏感性”。

### 第二步：统一五个校准域的数据规格

已有四个本地校准集已经是 128 x 512 规格，wiki 没有对应本地版本。因此先用 tokenizer 把 wikitext2 train 切成 128 个 512-token chunk，得到：

- data/wikitext2_train_calib_128_512.jsonl

得到的结论：后续所有域都可以在完全统一的样本数和长度下比较。

### 第三步：计算 whole-model first-block 梯度响应

对每个数据域，执行完整前向和 loss backward，在第一个 decoder block 的输入位置截取 hidden state 梯度，并同时记录 first block 内各线性层的参数梯度均值。

这一阶段保存了三类核心量：

1. 每个样本的 first-block 输入梯度 profile。
2. 每个数据域聚合后的 whole-model first-block 参数梯度均值。
3. 若干强度、熵和有效秩类 summary。

得到的关键结论：

1. first-block 输入梯度 profile 的跨域 cosine 几乎恒等。
2. 这说明在“整网 loss 反传到第一层”的视角下，方向分布本身并没有明显域差异。

### 第四步：和已有 blockwise gradmean 对比

把 whole-model 梯度向量和仓库里已有的 blockwise gradmean 向量做同域 cosine 对比。

结果是：

- wiki: -0.0029
- gsm8k: -0.0024
- mmlu: -0.0151
- humaneval: 0.0037
- gpqa: -0.0021

这些值几乎都在 0 附近，说明 whole-model 信号和 blockwise reconstruction 信号基本正交。

得到的核心结论：此前 blockwise 热力图中观察到的差异，不能直接拿来解释整网鲁棒性。

### 第五步：用跨域 CE gap 定义“量化是否稳健”

为了验证哪个 calibration set 更稳，使用五个单域量化模型，在五个数据域上统一评估 average CE 和 PPL，并用相对于 FP 模型的平均 CE gap 作为退化指标：

$$
\Delta_{\mathrm{CE}}(Q) = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} \left( \mathrm{CE}(Q, d) - \mathrm{CE}(\mathrm{FP}, d) \right)
$$

其中 $Q$ 是某个量化模型，$\mathcal{D}$ 是五个评估域。

单域模型的结果是：

- wiki: 0.04798
- mmlu: 0.04810
- gpqa: 0.05533
- gsm8k: 0.05796
- humaneval: 0.07186

这给出了一个可被解释和预测的目标变量。

### 第六步：测试候选 metric 与跨域退化的相关性

在 five-domain setting 下，测试了若干候选量：

1. raw strength
2. effective-rank-like 指标
3. centroid cosine
4. strength match to pool
5. pool-matched robustness

结果显示：

- strength vs mean CE gap: Pearson = -0.5108, Spearman = -0.10
- centroid cosine vs mean CE gap: Pearson = -0.8151, Spearman = -0.60
- strength match to pool vs mean CE gap: Pearson = -0.8448, Spearman = -0.90
- pool matched robustness vs mean CE gap: Pearson = -0.8379, Spearman = -0.70

得到的结论：

1. 单看梯度强度不够。
2. “接近候选池中心”与“接近候选池典型强度”这两个条件同时满足时，更可能得到跨域稳健的校准集。

### 第七步：构造 mixed calibration set 并做闭环验证

根据上一步的 metric，从五个域的样本池中挑选 128 条样本，限制每个域最多 40 条，得到：

- results/poolmatch_mix128.jsonl

其来源分布为：

- wiki: 39
- gsm8k: 30
- mmlu: 25
- humaneval: 5
- gpqa: 29

随后用它重新量化 Qwen3-0.6B，得到：

- results/qmodel_qwen3_06b_poolmatch/

再把这个 mixed 模型加入统一跨域评估，得到：

- poolmatch mean CE gap vs FP = 0.02940

对比最好单域模型 wiki 的 0.04798，绝对下降 0.01858，相对下降约 38.7%。

得到最终结论：这个基于 whole-model first-block 梯度池匹配的 metric 不是只相关，而且在闭环上成功指导了更优校准集的生成。

## 4. 数学定义与推导

### 4.1 单样本 first-block 输入梯度

设模型参数为 $\theta$，输入样本为 $x$，语言模型损失为：

$$
\ell(x; \theta)
$$

记第一个 decoder block 的输入 hidden state 为：

$$
h_0(x) \in \mathbb{R}^{T \times H}
$$

其中 $T$ 是 token 长度，$H$ 是 hidden size。

对应的输入梯度为：

$$
G(x) = \nabla_{h_0} \ell(x; \theta) \in \mathbb{R}^{T \times H}
$$

我们把 token 维度做绝对值平均，得到该样本的 hidden-dimension profile：

$$
p(x)_j = \frac{1}{T} \sum_{t=1}^{T} |G(x)_{t,j}|, \quad j = 1, \dots, H
$$

再做归一化：

$$
\tilde{p}(x) = \frac{p(x)}{\|p(x)\|_2}
$$

### 4.2 单样本梯度强度

样本级强度定义为输入梯度的平方范数：

$$
s(x) = \|G(x)\|_F^2
$$

之所以使用平方范数而不是简单均值，有两个原因：

1. 它直接对应二阶误差近似中的局部敏感性尺度。
2. 它对多个 token 和 hidden 维度上的能量聚合更自然。

### 4.3 候选池中心

给定候选样本池 $\mathcal{P}$，先构造 profile 中心：

$$
c = \frac{1}{|\mathcal{P}|} \sum_{x \in \mathcal{P}} \tilde{p}(x),
\qquad
\hat{c} = \frac{c}{\|c\|_2}
$$

它表示“整个候选池平均 first-block 响应方向”。

### 4.4 方向匹配项

定义样本与候选池中心的方向匹配为余弦相似度：

$$
\mathrm{dir}(x) = \cos(\tilde{p}(x), \hat{c})
$$

这个量越大，说明该样本的梯度 profile 越接近候选池中最典型的方向。

### 4.5 强度匹配项

记候选池上 log-strength 的均值为：

$$
\mu_s = \frac{1}{|\mathcal{P}|} \sum_{x \in \mathcal{P}} \log s(x)
$$

则样本的强度匹配定义为：

$$
\mathrm{mag}(x) = \exp\left(- \left|\log s(x) - \mu_s\right|\right)
$$

这样定义有三个性质：

1. 以乘法尺度为自然变量。若强度整体乘上常数，log 域中的偏差结构更稳定。
2. 对“过弱”和“过强”做对称惩罚。因为两者都可能导致校准偏向非典型区域。
3. 取值范围在 $(0, 1]$，便于和方向项组合。

### 4.6 pool-matched 样本分数

最终样本分数定义为：

$$
\mathrm{score}(x) = \mathrm{dir}(x) \cdot \mathrm{mag}(x)
$$

这个乘法形式不是拍脑袋，而是为了表达一个严格条件：

1. 如果方向对，但强度严重失真，那么该样本仍不是好校准样本。
2. 如果强度合适，但方向偏离候选池中心很多，也不是好样本。
3. 因此只有两者同时成立，分数才高。

### 4.7 数据集级 metric

在数据集级别，把每个域聚合后的 whole-model first-block 梯度均值记为 $g_D$，归一化后：

$$
\hat{g}_D = \frac{g_D}{\|g_D\|_2}
$$

定义域级中心：

$$
C = \frac{1}{|\mathcal{D}|} \sum_{D \in \mathcal{D}} \hat{g}_D,
\qquad
\hat{C} = \frac{C}{\|C\|_2}
$$

域级强度为：

$$
S_D = \mathbb{E}_{x \sim D} \|G(x)\|_F^2
$$

log-strength 中心为：

$$
\mu_D = \frac{1}{|\mathcal{D}|} \sum_{D \in \mathcal{D}} \log S_D
$$

则域级强度匹配：

$$
M_D = \exp\left(- \left|\log S_D - \mu_D\right|\right)
$$

最终域级鲁棒性分数：

$$
R_D = \cos(\hat{g}_D, \hat{C}) \cdot M_D
$$

这就是 summary 中的 pool_matched_grad_robustness。

## 5. 为什么这个 metric 合理

### 5.1 为什么 first-block 输入梯度值得看

量化误差对整网 loss 的影响，本质上要经过整网链式法则传回早期层。第一个 block 是所有后续层的共同入口，因此它对 loss 的输入敏感性可以看成一种“全局需求投影”。

如果一个校准样本在这个入口上激活了极端而非典型的敏感模式，那么它诱导出的量化更新就更可能偏向某个狭窄子域。

### 5.2 为什么 whole-model 信号和 blockwise 信号不同

blockwise reconstruction 里的梯度来自局部重建目标，不是最终语言模型 loss。

因此它回答的问题更接近：

- 当前 block 在局部重建时该怎么调参数。

而 whole-model first-block 梯度回答的是：

- 为了降低整网语言模型 loss，第一层入口希望收到什么样的响应。

两者目标不同，因此在向量空间里近乎正交并不奇怪。

### 5.3 为什么不能只看强度

如果只看强度，那么特别难、特别尖锐或特别异常的样本可能会被高估。

这些样本确实会产生大梯度，但它们不代表“典型工作点”。如果量化过程被这类样本主导，就会牺牲跨域稳健性。

### 5.4 为什么 log-strength 更自然

梯度强度往往跨多个数量级变化。若直接在线性尺度上比较，则强样本会主导距离度量。转到 log 域后，比较的不是绝对差，而是相对倍率偏差，更符合量化 sensitivity 的实际尺度结构。

## 6. 最终结论

### 结论一

整网 first-block 输入梯度 profile 在五个域上几乎一致，因此“响应形状差异”不是主要矛盾。

### 结论二

blockwise reconstruction 阶段看到的梯度差异，与整网鲁棒性相关的梯度信号几乎正交，不能直接拿来当校准集优劣指标。

### 结论三

更有效的判别准则是：校准样本是否同时满足

1. 接近候选池的典型响应方向
2. 接近候选池的典型梯度强度

### 结论四

基于这个准则构造的 mixed calibration set 在真实量化闭环中取得最好的跨域平均 CE gap，说明 metric 不只是解释已有现象，而且能指导更优数据选择。

## 7. 最终产物索引

- mixed 校准集：results/poolmatch_mix128.jsonl
- mixed 校准集元数据：results/poolmatch_mix128.jsonl.meta.json
- mixed 量化模型：results/qmodel_qwen3_06b_poolmatch/
- 闭环评估：results/cross_domain_eval_with_poolmatch/cross_domain_eval.json
- 最终 summary：results/summary_with_poolmatch/summary_metrics.json
- 模型对比图：results/summary_with_poolmatch/quant_model_mean_ce_gap.png
