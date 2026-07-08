# 数据自由自生成校准集研究报告

## 1. 研究目标

本轮研究的目标是把 20260322 与 20260323 的梯度校准线索，推进到真正的数据受限或 data-free 场景。

理论线分三步：

1. 20260322: first-block 梯度告诉我们，校准集的“梯度典型性”与跨域鲁棒量化有关。
2. 20260323: 整网 all-block 输入梯度告诉我们，真正有信息的不是单层强度，而是整网层间衰减形状。
3. 20260323-v2: 既然 all-block 梯度形状可以刻画“什么样的样本更适合量化”，那么即使没有外部校准集，我们也应该可以先用模型自生成候选池，再用梯度响应去筛出更适合当前浮点模型的 calibration data。

这次研究专注于 Qwen3-0.6B，不扩展到其他尺度，只给出第一轮初步结论。

## 2. 本轮方法选择

用户给出的思路包括两类：

1. 在线生成时，把 logits 与梯度 metric 融合，直接做 guided decoding。
2. 为了更快，先自生成一批候选句子，再用梯度 metric 做筛选。

本轮选择第 2 类作为主实验方案，原因是它更适合先建立闭环：

1. 在线 token-level guidance 如果要在每个 step 上评估 all-block 输入梯度，需要在 beam search 或多路径搜索里引入频繁 backward，计算量接近 $O(BTL)$ 次序列级梯度评估，其中 $B$ 是 beam 宽度，$T$ 是生成长度，$L$ 是 block 数。对 0.6B 模型也过重。
2. 候选池 + 重排序可以把梯度分析集中在 sequence level，只需对有限条完整序列做 backward，就能先验证“自生成 + 梯度筛样”是否值得继续推进。

所以本轮的研究定位是：

> 用 sequence-level 的 logits-geometry fusion 先建立 data-free calibration 的第一版可行闭环。

## 3. 自生成候选池构造

自生成候选池完全不使用现有校准集文本。生成方式如下：

1. 以模型 special start token 作为内部起点，但不保留到最终文本。
2. 先按 top-k/top-p 随机采样 4 到 8 个前缀 token，作为多样性来源。
3. 再用 greedy 续写到精确 512 token。
4. 屏蔽 special tokens，保证 decode / re-tokenize 后仍然是精确 512 token。

最终得到：

- 候选池大小：160 条
- 每条长度：512 token
- 最终三个校准集：128 条 x 512 token，长度完全对齐

这一步相比 20260323 的一个重要改进是：

> 本轮所有自生成 calibration set 都是真正意义上的 128x512，没有 token budget mismatch。

## 4. 从 first-block 到 all-block，再到 data-free 的数学线索

### 4.1 20260322 的线索

20260322 的 first-block 研究发现，某个样本如果在 first-block 输入梯度方向与候选池中心更接近，同时强度也更接近典型值，则它更可能帮助量化后模型获得更好的跨域泛化。

但 first-block 只给出局部视角，无法区分“前层极强但后层几乎不传播”和“整体形状更均匀”的样本。

### 4.2 20260323 的线索

20260323 把单层视角扩展为整网视角，定义了每个 block 输入梯度强度：

$$
s_l(x)=\left\|\frac{\partial \mathcal{L}(x)}{\partial h_l(x)}\right\|_2^2
$$

总强度：

$$
S(x)=\sum_{l=0}^{L-1}s_l(x)
$$

归一化层响应：

$$
p_l(x)=\frac{s_l(x)}{S(x)}
$$

再进一步用熵、有效覆盖率和平滑度刻画层间衰减趋势：

$$
H_{\mathrm{ratio}}(x)=\frac{-\sum_l p_l(x)\log p_l(x)}{\log L}
$$

$$
B_{\mathrm{eff}}(x)=\frac{\exp\left(-\sum_l p_l(x)\log p_l(x)\right)}{L}
$$

$$
R_{\mathrm{smooth}}(x)=\exp\left(-\frac{1}{L-2}\sum_{l=0}^{L-3}|\Delta^2 z_l(x)|\right),\quad z_l(x)=\log(s_l(x)+\varepsilon)
$$

这些量说明，“什么是好校准样本”不只是看强度大不大，还要看层间响应是不是更典型、更可传播、更稳定。

### 4.3 v2 的 data-free 推进

在没有外部数据时，我们不能再用真实校准域去构造候选池中心，但可以先让模型自己生成一批候选序列，然后在这个 generated pool 内重新定义“典型性”。

也就是说，v2 把监督式 mixed calibration 的问题改写为：

> 在模型自身可生成的分布支持上，哪些序列最值得拿来做量化校准？

## 5. 本轮核心 metric：logits-geometry fusion

如果只用梯度 metric，可能会偏向一些梯度很强但文本极不自然的异常序列。

如果只用生成 log-prob，又容易选到“高似然但对量化不够敏感”的保守序列。

因此，本轮定义一个简单的 sequence-level 融合分数。

### 5.1 生成似然项

对自生成序列 $x=(x_1,\ldots,x_T)$，定义其平均自回归 log-prob：

$$
q(x)=\frac{1}{T-1}\sum_{t=2}^{T}\log p_\theta(x_t\mid x_{<t})
$$

再做池内标准化与 sigmoid 压缩：

$$
u(x)=\sigma\left(\frac{q(x)-\mu_q}{\sigma_q}\right)
$$

它衡量该序列在模型自身分布上是否更“在流形内”。

### 5.2 几何典型性项

延续 20260323 的 pool-center 定义，先取对数响应向量去均值并单位化：

$$
\tilde z(x)=\frac{z(x)-\bar z(x)\mathbf 1}{\|z(x)-\bar z(x)\mathbf 1\|_2}
$$

再用 generated pool 的 all-block 形状中心 $c$ 定义：

$$
\mathrm{score}_{\mathrm{pool}}(x)=\cos(\tilde z(x),c)\cdot \exp\left(-|\log S(x)-\mu_{\log S}|\right)
$$

### 5.3 融合分数

最终 guided score 定义为：

$$
\mathrm{score}_{\mathrm{guided}}(x)=\sqrt{\mathrm{score}_{\mathrm{pool}}(x)\cdot u(x)}
$$

这里的含义是：

1. $\mathrm{score}_{\mathrm{pool}}$ 负责约束梯度响应形状和强度典型性。
2. $u(x)$ 负责过滤掉离模型自身生成流形太远的异常候选。
3. 几何平均而不是简单加和，是为了避免某一项单独极强时完全淹没另一项。

同时保留一个 purely gradient 的 data-free prior-free 基线：

$$
\mathrm{score}_{\mathrm{self-prior-free}}(x)=\frac{S(x)}{1+S(x)}\cdot B_{\mathrm{eff}}(x)\cdot R_{\mathrm{smooth}}(x)
$$

以及一个 self-random 基线，用来验证“自生成本身”与“自生成后再筛样”之间的差异。

## 6. 自生成池的整网梯度统计

生成池整体统计如下：

- mean total strength: 1.6146
- mean entropy ratio: 0.0920
- mean effective-block ratio: 0.0490
- block0 share: 0.9640
- tail 20-27 share: 8.55e-05

这说明自生成池仍然保留了与 20260323 类似的前层主导结构，但比真实监督校准域更弱、更尖。

换句话说：

1. 自生成候选序列的总梯度能量更低。
2. 但它们的 all-block 衰减形状并没有完全失真，仍然存在可筛选的“几何典型性”。

这正是 data-free 方案成立的前提。

## 7. 三种自生成校准集的行为差异

三种筛样策略的样本均值如下：

| 策略 | mean strength | mean entropy | mean effective-block ratio | mean sequence logprob |
| --- | ---: | ---: | ---: | ---: |
| self_guided | 0.8990 | 0.0922 | 0.0490 | -0.2820 |
| self_prior_free | 1.9457 | 0.0852 | 0.0478 | -0.3495 |
| self_random | 1.7719 | 0.0895 | 0.0486 | -0.3162 |

这三个结果很有代表性：

1. self_guided 不是去选 strongest samples，而是去选“梯度更典型、生成似然更高”的序列，因此它的平均强度反而最低，但 log-prob 最高。
2. self_prior_free 会偏向更强梯度样本，因此强度最高，但似然最差。
3. self_random 介于两者之间，没有明确偏向。

这说明 logits 融合确实改变了筛样方向：

> 它把选择重心从“强梯度异常序列”重新拉回到“在模型流形内、但梯度仍有代表性”的序列。

## 8. 外部鲁棒评测结果

评测文件：./results/external_eval/external_eval_full_limit20.json

8 个外部任务 sampled 评测的平均分如下：

| 模型 | mean score | mean gap vs FP |
| --- | ---: | ---: |
| fp | 0.4299 | 0.0000 |
| self_guided | 0.4289 | -0.0010 |
| self_prior_free | 0.3974 | -0.0326 |
| self_random | 0.3924 | -0.0375 |
| pool_center | 0.3730 | -0.0569 |
| gsm8k | 0.3530 | -0.0770 |
| mmlu | 0.3296 | -0.1003 |
| prior_free | 0.3158 | -0.1141 |
| wiki | 0.2977 | -0.1322 |

核心结论非常直接：

1. self_guided 的 mean score = 0.4289，几乎追平 FP 的 0.4299。
2. self_guided 比上一轮最强 supervised mixed baseline pool_center 高 0.0559。
3. self_guided 比最强单域基线 gsm8k 高 0.0760。
4. self_prior_free 和 self_random 也都明显优于上一轮的 supervised pool_center。

### 8.1 相对单域的结果

对五个单域量化模型取平均后：

- self_guided 比平均单域高 0.1178
- self_prior_free 比平均单域高 0.0863
- self_random 比平均单域高 0.0813

也就是说，哪怕只是 random self-generation，本轮 data-free 方案也已经超过平均单域校准；而 guided 筛样进一步把表现继续往上推。

### 8.2 每任务亮点

对“难泛化”任务更值得看 task-level 改善：

- arc_easy: self_guided 比最强单域高 0.25，比 pool_center 高 0.30
- arc_challenge: self_guided 比最强单域高 0.05，比 pool_center 高 0.15
- medqa: self_guided 比最强单域高 0.10，比 pool_center 高 0.15
- cmmlu_machine_learning: self_prior_free 比最强单域高 0.10，比 pool_center 高 0.20
- pubmedqa: self_prior_free 达到 1.00，比最强单域高 0.05

这说明两种 data-free 梯度筛样各有偏向：

1. self_guided 更擅长把模型自身流形内的高质量、典型序列用于稳住通用任务。
2. self_prior_free 更容易在少数长尾任务上取得更极端的增益。

### 8.3 与 self-random 的比较

自生成本身已经有效，但 metric 仍然有增益：

- self_guided mean score 比 self_random 高 0.0365
- self_guided 在 arc_easy、arc_challenge、medqa 上分别比 self_random 高 0.20、0.10、0.10
- self_prior_free 在 cmmlu_machine_learning 上比 self_random 高 0.15

所以不能把结果解释为“只要自生成就行”，更准确的表述应该是：

> 自生成给出了可用候选池，而梯度 metric 决定了如何把这个候选池转化为更强的量化校准集。

## 9. 机制解释

为什么 self_guided 反而比 supervised pool_center 更强？

本轮一个可能的解释是：

1. supervised pool-center 会逼近“跨真实校准域平均梯度传播形状”。
2. self_guided 会逼近“模型自身生成流形上的典型响应形状”，同时用 log-prob 把不自然序列压下去。

对于 AutoRound 这类依赖校准数据近似量化误差敏感性的算法来说，后者也许更直接匹配模型当前参数分布附近的实际 activation manifold。

从这个角度看，self_guided 有点像在做一种 data-free, model-matched calibration：

1. logits 负责贴近模型自身高概率区域；
2. all-block 梯度形状负责贴近模型自身的代表性敏感方向。

这两个条件联合起来，比“只从外部监督域里挑典型样本”更能对齐当前浮点模型的局部几何结构。

## 10. 局限性

虽然结果很强，但这一轮必须保持结论边界清楚：

1. 外部评测仍然是 sampled 版本，每个任务 20 条样本，适合做初步结论，不足以下最终定论。
2. 自生成候选文本有明显的模板化、重复化现象，尤其在阿拉伯语问答和 Question 重复模式上很突出。
3. self_guided 接近 FP 的结果很可能同时受益于 sampled evaluation 的方差，需要更大评测预算复核。
4. 本轮只做了 sequence-level reranking，没有真正做 token-level online gradient guidance。

因此更稳妥的结论不是“data-free 已经完全超过 supervised calibration”，而是：

> 在 Qwen3-0.6B 上，基于模型自生成候选池再用 all-block 梯度 metric 做筛样，已经表现出非常强的可行性，并在当前 sampled 评测中显著超过现有单域和 supervised mixed 基线。

## 11. 下一步

如果继续推进，最值得做的两件事是：

1. 把当前 sequence-level logits-geometry fusion 推进到 token-level guided decoding。
   做法可以是每生成一段固定长度的 chunk 后，估计局部 all-block 响应，再对 beam 做重排序。

2. 用更大评测预算复核这轮结论。
   特别是 arc_easy、arc_challenge、medqa、cmmlu_machine_learning，这些任务上已经出现了非常明显的正向增益，值得优先扩大样本数验证。

## 12. 图表索引

- 自生成池 block profile: ./results/summary/self_gen_block_profile.png
- pool-center vs logprob: ./results/summary/pool_center_vs_logprob.png
- guided vs prior-free: ./results/summary/guided_vs_priorfree_scatter.png
- data-free relative gap heatmap: ./results/summary/datafree_relative_gap_heatmap.png
- 外部平均分比较: ./results/summary/external_mean_score_comparison.png
- 相对 pool_center 的任务收益: ./results/summary/task_gain_vs_poolcenter_heatmap.png
- 汇总 json: ./results/summary/summary_metrics.json

## 13. 初步结论

本轮可以给出一个明确的初步判断：

1. 能，利用自生成方式结合梯度强度响应，确实可以生成适合当前浮点模型量化的校准集。
2. 关键不只是“自生成”，而是“自生成候选池 + all-block 梯度筛样 + 生成似然约束”的组合。
3. 在当前 sampled 8-task 评测上，self_guided 已经展现出非常强的鲁棒泛化性，甚至几乎追平 FP，并明显优于已有单域校准集和上一轮 supervised pool_center mixed 校准集。

所以，这条从单层 block，到全层 block，再到无数据 self-generated calibration 的理论线，至少在 Qwen3-0.6B 上已经被实验初步打通了。