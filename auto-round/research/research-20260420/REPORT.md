# GSM8K 相关性分桶量化评估报告

## 1. 实验目标
- 基于 20260416 的 WikiText2 通道锚点排序结果，从 GSM8K 中抽取与 WikiText2 相关性低、中、高的三组 128 样本校准集。
- 使用同一个 Qwen3-8B 基座模型，在 calib_bench 环境中做 AutoRound W4A16 量化，并与原始 WikiText2 校准集对照。
- 在本地 benchmark suite v2 与外部扩展任务上记录每一个测试集的结果，而不是只看最终均值。

## 2. 实验设置
- 模型：/data01/home/chenzx/model/Qwen3-8B
- 量化：AutoRound W4A16, seqlen=512, nsamples=128, iters=200, batch_size=8, concat=true
- 环境：calib_bench
- GPU：量化与本地评测复用已完成产物；外部评测补跑仅使用 1、2 号卡
- 本地任务：arc_challenge, gpqa_diamond_0_shot, mathqa, mmlu, piqa, hellaswag, medmcqa
- 外部任务：arc_easy, pubmedqa, medqa, ceval_computer_network, ceval_college_physics, cmmlu_astronomy, cmmlu_machine_learning, humaneval

## 3. 校准集统计
| Subset | Samples | Corr Mean | Corr Range | Mean Words | Mean Eq Markers |
| --- | --- | --- | --- | --- | --- |
| WikiText2 | 128 | - | - | 366.8906 | 0.0000 |
| GSM8K-High | 128 | 0.4433 | 0.4247 - 0.5013 | 153.8750 | 4.4297 |
| GSM8K-Mid | 128 | 0.2987 | 0.2975 - 0.3000 | 102.8750 | 3.2656 |
| GSM8K-Low | 128 | 0.1608 | 0.1095 - 0.1782 | 84.7734 | 2.7578 |

## 4. 本地 Benchmark Suite 逐任务结果
| Task | FP | WikiText2 | GSM8K-Low | GSM8K-Mid | GSM8K-High | Best Quant |
| --- | --- | --- | --- | --- | --- | --- |
| arc_challenge | 0.8800 | 0.9000 | 0.8750 | 0.8900 | 0.8850 | WikiText2 (0.9000) |
| gpqa_diamond_0_shot | 0.2677 | 0.2626 | 0.3131 | 0.3081 | 0.3586 | GSM8K-High (0.3586) |
| mathqa | 0.4450 | 0.4300 | 0.3900 | 0.4150 | 0.4250 | WikiText2 (0.4300) |
| mmlu | 0.7450 | 0.7050 | 0.6950 | 0.7100 | 0.7200 | GSM8K-High (0.7200) |
| piqa | 0.8650 | 0.8650 | 0.8700 | 0.8850 | 0.8650 | GSM8K-Mid (0.8850) |
| hellaswag | 0.6450 | 0.5950 | 0.5850 | 0.6300 | 0.6200 | GSM8K-Mid (0.6300) |
| medmcqa | 0.5850 | 0.5650 | 0.5550 | 0.5800 | 0.5750 | GSM8K-Mid (0.5800) |
| overall_mean | 0.6332 | 0.6175 | 0.6119 | 0.6312 | 0.6355 | GSM8K-High (0.6355) |

## 5. 外部扩展任务逐任务结果
| Task | FP | WikiText2 | GSM8K-Low | GSM8K-Mid | GSM8K-High | Best Quant |
| --- | --- | --- | --- | --- | --- | --- |
| arc_easy | 0.9719 | 0.9649 | 0.9614 | 0.9614 | 0.9509 | WikiText2 (0.9649) |
| pubmedqa | 0.6560 | 0.6540 | 0.5360 | 0.5540 | 0.5500 | WikiText2 (0.6540) |
| medqa | 0.6449 | 0.6371 | 0.6253 | 0.6135 | 0.6386 | GSM8K-High (0.6386) |
| ceval_computer_network | 0.6842 | 0.7368 | 0.7368 | 0.6842 | 0.6842 | WikiText2 (0.7368) |
| ceval_college_physics | 0.7368 | 0.6842 | 0.6842 | 0.7368 | 0.6842 | GSM8K-Mid (0.7368) |
| cmmlu_astronomy | 0.5212 | 0.5152 | 0.5030 | 0.4909 | 0.4909 | WikiText2 (0.5152) |
| cmmlu_machine_learning | 0.7131 | 0.6885 | 0.6967 | 0.7049 | 0.7213 | GSM8K-High (0.7213) |
| humaneval | 0.6341 | 0.6159 | 0.6037 | 0.6341 | 0.5976 | GSM8K-Mid (0.6341) |
| overall_mean | 0.6953 | 0.6871 | 0.6684 | 0.6725 | 0.6647 | WikiText2 (0.6871) |

## 6. 全部任务综合均值
| Model | Tasks | Combined Mean | Delta vs WikiText2 |
| --- | --- | --- | --- |
| FP | 15 | 0.6663 | 0.0117 |
| WikiText2 | 15 | 0.6546 | 0.0000 |
| GSM8K-Low | 15 | 0.6420 | -0.0126 |
| GSM8K-Mid | 15 | 0.6532 | -0.0014 |
| GSM8K-High | 15 | 0.6511 | -0.0035 |

## 7. 与 WikiText2 的关系分析

### 7.1 指标定义与解释
这一节把每个数据子集 $S$ 看成 128 个样本组成的集合，并把样本级指标取平均：

$$
\bar{m}(S) = \frac{1}{|S|}\sum_{x \in S} m(x)
$$

这里使用的几个核心指标如下。

$$
L_{\text{sent}}(x) = \frac{N_{\text{word}}(x)}{\max(N_{\text{sent}}(x), 1)}
$$

- $L_{\text{sent}}$ 表示平均句长，越大说明单句里承载的上下文更长，通常对应更强的叙事展开或解释链条。

$$
R_{\text{lex}}(x) = \frac{|V(x)|}{N_{\text{word}}(x)}
$$

- $R_{\text{lex}}$ 是词汇多样性，$V(x)$ 是样本中不重复 token 的集合。它衡量“词面变化”而不是“知识广度”本身，因此短文本往往天然更高，长文本如果重复核心实体、数字和变量，反而会拉低这个值。

$$
D_{\text{logic}}(x) = 100 \cdot \frac{C_{\text{logic}}(x)}{N_{\text{word}}(x)}, \quad
D_{k}(x) = 100 \cdot \frac{C_{k}(x)}{N_{\text{word}}(x)}
$$

- $D_{\text{logic}}$ 是逻辑连接词密度，统计 if、then、after、before、each、per、times、total、more、less 等词在每 100 词中的出现量。
- $D_k$ 是主题探针密度。这里报告了 finance 或消费词、daily-life 场景词、science 或 STEM 词的每 100 词频率。它们是软探针，不是严格学科标签，作用是观察文本更偏“通用叙事”“消费场景”还是“学科术语”。

为了衡量和 WikiText2 的整体词分布距离，还保留了 Jensen-Shannon divergence：

$$
\mathrm{JSD}(P_S \parallel P_W) = \frac{1}{2}\mathrm{KL}(P_S \parallel M) + \frac{1}{2}\mathrm{KL}(P_W \parallel M), \quad M = \frac{P_S + P_W}{2}
$$

- JSD 越小，说明该子集的词汇分布越接近 WikiText2。

从量化角度，这些统计不是为了“描述文本好不好看”，而是为了近似解释校准集诱导的激活分布是否能更好覆盖量化敏感方向。可以把层内量化误差写成：

$$
\Delta L_l \approx \mathrm{tr}\left((\hat{W}_l - W_l)^\top H_l (\hat{W}_l - W_l)\right), \quad
H_l \approx \frac{1}{N}\sum_{x \in S} a_l(x)a_l(x)^\top
$$

- 如果校准集只覆盖很窄、很模板化的一类激活模式，那么 $H_l$ 的估计会偏；如果文本在叙事、逻辑和语义上更丰富，通常能带来更稳的量化校准。

### 7.2 基础相似度
| Subset | Mean Words | Mean Sentences | Eq Markers | Capitalized Words | JSD to WikiText2 |
| --- | --- | --- | --- | --- | --- |
| WikiText2 | 366.8906 | 17.4453 | 0.0000 | 59.2656 | 0.0000 |
| GSM8K-High | 153.8750 | 10.8828 | 4.4297 | 11.0547 | 0.7290 |
| GSM8K-Mid | 102.8750 | 6.5391 | 3.2656 | 6.9766 | 0.7543 |
| GSM8K-Low | 84.7734 | 5.5391 | 2.7578 | 6.0391 | 0.7801 |

这一张表给出最直观的结论：三个 GSM8K 子集的题材来源其实相同，差别主要来自同域内部的表达形式。相关性从高到低时，样本会逐步变短、实体更少、和 WikiText2 的词分布更远。

### 7.3 句长、语义信息与表面结构
| Subset | Words per Sentence | Lexical Richness | Entity Density / 100w | Digit Density / 100w | Question Marks |
| --- | --- | --- | --- | --- | --- |
| WikiText2 | 20.4197 | 0.6061 | 16.2241 | 9.7376 | 0.0078 |
| GSM8K-High | 17.9764 | 0.3842 | 7.3178 | 54.8127 | 0.9844 |
| GSM8K-Mid | 15.8597 | 0.4293 | 7.1606 | 53.1760 | 0.9453 |
| GSM8K-Low | 13.8529 | 0.4420 | 7.6332 | 51.5675 | 0.9609 |

- 三个 GSM8K 子集的共性非常强：问号数几乎都是 1，数字密度都在 51 到 55 每 100 词之间，而 WikiText2 只有 9.7376。这说明三者本质上都是“问题驱动 + 数值推理驱动”的校准文本，而不是开放式叙事语料。
- WikiText2 的词汇多样性 0.6061 远高于三组 GSM8K 的 0.3842 到 0.4420，说明它在开放域语义覆盖上明显更广。这也是它在外部任务均值上仍然最稳的直接原因。
- 在 GSM8K 内部，高相关组的平均句长最高，为 17.9764，明显高于中相关的 15.8597 和低相关的 13.8529。也就是说，高相关组更像“叙事包裹下的多步算术题”，不是纯粹的短模板问答。
- 需要特别说明的是，高相关组的 $R_{\text{lex}}$ 反而最低，并不代表语义最弱。原因是高相关组文本更长，核心实体、数量、单位和中间变量会反复出现，这种重复是连贯推理链的一部分，而不是信息贫乏。
- 实体密度上，三组 GSM8K 都显著低于 WikiText2。换句话说，即便高相关 GSM8K 更像自然语言叙事，它依然缺少 WikiText2 那种大规模开放域实体和知识背景。

### 7.4 学科、场景与逻辑性探针
| Subset | Logic Density / 100w | Money Density / 100w | Daily Density / 100w | Science Density / 100w |
| --- | --- | --- | --- | --- |
| WikiText2 | 2.0651 | 0.2123 | 0.9061 | 0.2158 |
| GSM8K-High | 4.6077 | 5.5456 | 2.1759 | 0.1892 |
| GSM8K-Mid | 5.4414 | 4.8718 | 2.4532 | 0.1550 |
| GSM8K-Low | 5.1120 | 2.7834 | 1.3743 | 0.1951 |

- 逻辑连接词密度上，三组 GSM8K 都显著高于 WikiText2。这说明三组样本共享的核心属性不是“学科知识广度”，而是“显式步骤化推理”。
- Mid 的逻辑密度最高，达到 5.4414/100w，说明它在三组里最像标准化、多步、显式连接的推理题。这也解释了它为什么是最稳妥的 GSM8K 替代：逻辑信号强，但又没有 High 那么偏向长叙事分布。
- Money 和 daily-life 探针显示，高相关和中相关都更偏“生活场景 + 消费/计价/时间安排”的文字题；低相关则明显更像物品计数、容器装载、基础 worksheet 式题目。这个差异不是学科从数学切到物理或医学，而是场景组织方式从“叙事问题”退化成“模板问题”。
- Science 密度三组都很低，而且彼此非常接近。这一点很重要：高、中、低的差别并不是由学科大类变化造成的，而是由叙事长度、语义包装方式、逻辑组织粒度造成的。

从和 WikiText2 的共享词与差异词看，这个结论也成立。

- High 与 WikiText2 共享较多的词有 time、three、year、game、years、second、number、city，说明它保留了更多时间、事件、对象、城市这类通用叙事骨架。
- Mid 共享词更偏 time、year、both、work 这类过程和关系词，说明它仍有一定叙事支架，但更偏功能性推理描述。
- Low 的差异词主要是 crayons、balls、cards、seeds、sandwiches、wheels、tubs 这类具体小物件，显示它更像窄场景、强模板的基础应用题。

### 7.5 这些共性为什么会导致量化精度差异
- 三组 GSM8K 的共同点是：数字密度高、问句形态固定、逻辑连接词密度高。这让它们都比 WikiText2 更偏“推理模板分布”，所以三者在广泛外部任务上的平均表现都没有超过 WikiText2。对应到结果上，外部任务均值分别是 WikiText2 0.6871、Mid 0.6725、Low 0.6684、High 0.6647。
- High 的共同特征是“更长的句子 + 更长的上下文 + 更接近 WikiText2 的词分布 + 更强的消费/生活叙事场景”。这会给校准过程带来更宽的自然语言上下文覆盖，同时保留 GSM8K 的多步推理特征，因此它在本地 suite 上最好，均值达到 0.6355，尤其在 gpqa_diamond_0_shot 和 mmlu 这类更吃推理链的任务上更占优。
- Mid 的共同特征是“逻辑密度最高 + 句长适中 + 和 WikiText2 的距离仍然不算太远”。它不像 Low 那样模板化，也不像 High 那样进一步偏向长叙事生活题，因此在全部 15 个任务上的综合均值最接近 WikiText2：Mid 为 0.6532，WikiText2 为 0.6546。这使它成为最稳妥的 GSM8K 替代方案。
- Low 的共同特征是“最短、最模板化、最窄场景、离 WikiText2 最远”。它虽然仍然保留强逻辑词密度，但这些逻辑信号主要是机械化的算式组织，而不是丰富上下文中的逻辑展开。因此它对量化校准提供的激活覆盖最窄，最终综合均值最低，仅为 0.6420。
- 从量化视角看，真正有用的不是单纯“更像数学题”或“更像 WikiText2”，而是校准集能否同时提供足够的推理结构和足够广的自然语言激活覆盖。High 更接近“推理增强型校准集”，Mid 更接近“平衡型校准集”，Low 则是“过度模板化校准集”，而 WikiText2 仍然是“开放域语义覆盖最强的校准集”。

### 7.6 梯度响应分布与强通道变化
为了把前面的文本统计结论进一步落到模型内部响应上，我沿用 20260416 的通道梯度定义，在同一个 Qwen3-8B 上重新对 GSM8K-High、Mid、Low 三组 128 样本做逐样本捕获，并与已有的 WikiText2 平均通道锚点逐层对比。这里记第 $l$ 层第 $c$ 个通道在子集 $S$ 上的平均响应为：

$$
r_{S,l,c} = \frac{1}{|S|}\sum_{x \in S} g_{l,c}(x)
$$

其中 $g_{l,c}(x)$ 是 20260416 脚本里使用的 mean-square 梯度响应。进一步定义每层承载的总响应质量占比：

$$
q_{S,l} = \frac{\sum_c r_{S,l,c}}{\sum_j \sum_c r_{S,j,c}}
$$

如果只关心每层最强的一批通道，则用 WikiText2 作为锚点，定义 Top-$k$ 强通道重叠率：

$$
O_{S,l}^{(k)} = \frac{|\operatorname{TopK}(r_{S,l}) \cap \operatorname{TopK}(r_{W,l})|}{k}
$$

并再用 WikiText2 的层质量 $q_{W,l}$ 做加权平均：

$$
\widetilde{O}_S^{(k)} = \sum_l q_{W,l} O_{S,l}^{(k)}
$$

这样可以避免被后面那些本来质量就很小的深层“虚高一致性”误导。

![逐层层质量分布对比](figures/channel_response_layer_mass_compare.png)

![逐层 Top-32 强通道重叠](figures/channel_response_top32_overlap.png)

| Subset | Layer Mass Corr | Mean Cosine | Top-32 Mean | Weighted Top-32 | Top-1 Same Layers |
| --- | --- | --- | --- | --- | --- |
| GSM8K-High | 0.9725 | 0.4609 | 0.6806 | 0.6114 | 9 / 36 |
| GSM8K-Mid | 0.9506 | 0.4859 | 0.6675 | 0.6387 | 19 / 36 |
| GSM8K-Low | 0.9503 | 0.5077 | 0.5582 | 0.4862 | 19 / 36 |

| Subset | Front-12 Top-32 | Mid-12 Top-32 | Tail-12 Top-32 |
| --- | --- | --- | --- |
| GSM8K-High | 0.6302 | 0.6016 | 0.8099 |
| GSM8K-Mid | 0.6068 | 0.5703 | 0.8255 |
| GSM8K-Low | 0.3932 | 0.4844 | 0.7969 |

- 第一张图说明，WikiText2 的平均响应更强地压在前几层，尤其是 0 到 2 层。它在前 3 层就集中了 0.5950 的总质量，而三组 GSM8K 分别只有 High 0.4212、Mid 0.3797、Low 0.4091。相反，WikiText2 在 7 到 12 层只占 0.1029，而三组 GSM8K 分别抬升到 0.1873、0.1936、0.1697。也就是说，三个 GSM8K 子集都会把一部分本该在前层释放的响应，往中层平移。
- 但这三个子集平移后的“像不像 WikiText2”并不一样。High 的层质量相关系数最高，达到 0.9725，说明它在“哪些层更重要”这个粗粒度结构上最接近 WikiText2；Mid 和 Low 都在 0.95 左右，说明它们的层级分布也仍有明显相似性，但已经不如 High 稳。
- 第二张图真正回答了“强响应通道是否变化”。答案是会，而且主要变化集中在前层和中层，而不是尾部层。以 High 为例，WikiText2 在第 0、1、2 层的 top-1 通道都是 994，但 High 分别切换成了 270、270、2276；这三层的 Top-32 overlap 分别只有 0.5313、0.4688、0.7813。也就是说，即便 High 在层质量上最像 WikiText2，前层最强通道本身仍然发生了明确迁移。
- 中层也存在相同现象。例如 High 的第 10 层和第 12 层 top-1 通道虽然仍然是 3828，但 Top-32 overlap 只有 0.4375 和 0.2813；Low 在第 7、10、12 层虽然也保留了同一个 top-1 通道 3828，但对应的 Top-32 overlap 进一步降到 0.2500、0.2500、0.1250。这说明“单个最强通道不变”并不等价于“强通道集合不变”，真正有用的是整组高响应通道是否还留在原来的子空间里。
- 这也是为什么不能只看 Top-1 Same Layers。Mid 和 Low 都有 19 / 36 层保持了相同的 top-1 通道，看起来比 High 的 9 / 36 还稳定，但它们很多一致性来自后 12 层这类本来层质量就很小的位置。用 WikiText2 层质量加权以后，Mid 的 Weighted Top-32 最高，为 0.6387；High 为 0.6114；Low 则掉到 0.4862。换句话说，Mid 在真正重要的前层和中层上，保留了最多的强通道集合；Low 的原始 top-1 计数并没有反映出它在关键层的明显偏移。
- Low 的现象尤其值得注意。它的 Mean Cosine 反而最高，为 0.5077，但 Weighted Top-32 却最低，前 12 层 overlap 只有 0.3932。这说明 Low 的平均响应向量更像一种“平滑但不尖锐”的方向一致，而不是保留了 WikiText2 的主导通道结构。对量化来说，这类响应会让层平均统计看上去还可以，但真正决定量化敏感方向的强响应通道已经换了，因此最终综合精度最差。
- 把这组结果和量化表现放在一起看，可以得到一个更细的解释。High 最像 WikiText2 的地方是层级质量分配，所以它更像是在保留“哪些层需要被校准”；Mid 最像 WikiText2 的地方是高质量层上的强通道集合，所以它更像是在保留“这些层里哪些通道最值得校准”；Low 两边都丢得更多，尤其是前层和中层的强通道集合偏移最明显，因此综合均值最低。也就是说，文本层面的“更长、更叙事、更不模板化”最终对应到模型内部，就是前中层响应结构和强通道子空间保留得更好。

### 7.7 强度排序差异的可视化
上面的 overlap 指标回答的是“强通道集合总共重叠了多少”，但如果真正想看“某一层里，每个数据集按平均梯度强度排序后的前十名 channel 到底是谁”，那么下面这张关系图更直接。每个子图对应一层；每一列对应一个数据集；左侧的 #1 到 #10 就是该层按平均梯度强度从强到弱的排名；框里的数字就是 channel id。相同填充色并且有连线，表示同一个 channel 同时出现在多个数据集的 Top-10 里；连线越陡，说明该 channel 在不同数据集里的名次变化越大；没有连线则表示它只在某一个数据集的 Top-10 中出现。

![关键层 Top-10 channel 关系图](figures/channel_rank_top10_relations.png)

![前 12 层 Top-10 channel 频次](figures/channel_rank_front12_frequency.png)

- 第一张图选了 0、1、2、10、11、12 层，覆盖 WikiText2 质量最重的前三层，以及前面已经看到明显偏移的中层。它不是在展示“某个 channel 的总体频次”，而是在展示“这一层、这个数据集里，Top-10 的具体排序”。所以读图时只要顺着一列往下看，就能直接得到你最初想要的那种描述，例如 Layer 0 中，WikiText2 的前十名就是 994、270、2276、502、1114、313、1748、2613、3611、3450；GSM8K-High 对应变成 270、994、2276、3828、1570、2624、2136、2817、822、1984；GSM8K-Mid 变成 2276、270、994、3828、822、3010、2275、577、2624、2192；GSM8K-Low 则是 2276、3010、822、994、3828、270、1214、2275、2572、2624。
- 这样读 Layer 0 会非常直观：四个数据集共同保留下来的前层骨架其实只有 994、270、2276 这三个通道，所以图标题里写的 Top-10 overlap vs WikiText2 = 3/3/3。High 主要是在这三个核心通道上做重排，Mid 开始把 3010、2275 推进前十，Low 则更进一步，把 3010、822、1214、2572 都稳定拉进前十。这比单纯说“overlap 下降了”更具体，因为它直接指出了被替换进来的通道是谁。
- Layer 1 的关系图说明，浅层并不是完全脱离 WikiText2，而是“共享少量骨架 + 引入一批新通道”。这一层中，WikiText2 的前十名是 994、270、3611、1210、2632、2988、2276、726、1343、3598；High 是 270、994、1570、3828、2276、2136、496、2817、2632、2001；Mid 是 2632、270、3828、3010、2275、726、994、577、822、1214；Low 是 3010、726、2632、2275、3993、1214、270、3828、822、1210。这里 High、Mid、Low 与 WikiText2 都只有 4 个 Top-10 通道重合，但重合的对象已经不一样了，说明从第 1 层开始，GSM8K 的推理分布就会把一部分更偏算术模板的通道提前。
- 真正的“换轨”出现在中层。Layer 11 中，WikiText2 的前十名还是 270、3828、994、368、923、3360、506、839、2421、2589，而 High 变成 3828、270、368、994、445、923、233、2613、339、3270，Mid 变成 3828、270、368、923、994、233、1924、445、334、3913，Low 则变成 3828、233、2704、368、1434、270、3126、1924、73、3220。这里 High 和 Mid 与 WikiText2 还能保住 5 个共同 Top-10 通道，但 Low 只剩 3 个，说明 Low 到了中层已经不只是重排，而是切换到另一组主导通道。
- Layer 12 更明显。WikiText2 的前十名是 3828、270、368、994、2581、3360、872、923、650、3468；High 是 3828、368、270、994、1773、233、4017、445、923、3270；Mid 是 3828、270、233、994、1924、923、368、445、2704、2652；Low 是 3828、233、2704、495、1296、681、1087、270、2590、1924。也就是说，到了 Layer 12，Low 与 WikiText2 的共同 Top-10 已经只剩 3828 和 270 两个主通道，而 Mid 还能保住 3828、270、994、923、368 这五个。这也是为什么 Mid 在加权 overlap 上明显好于 Low。
- 第二张图给的是一个更稳定的压缩视角：它不关心“某一层排第几”，而关心“前 12 层里这个 channel 一共多少次进入 Top-10”。这里最值得注意的有两点。第一，270 和 994 是 WikiText2 最稳定的前层主骨架，二者都在 12 层里进入 Top-10。第二，3828 在 WikiText2 中只出现 8 次，但在 High、Mid、Low 中都升到 12 次，说明三组 GSM8K 都会把 3828 变成更稳定的前层主导通道。
- 频次图还能帮助理解新通道究竟是哪一类。High 仍然比较接近 WikiText2，它同时保住了 994、270、445、368、729、2613 这组更像开放域语义骨架的通道；Mid 和 Low 则把 3010、1924、1214、233 这类更偏 GSM8K 推理模板的通道推得更高。特别是 233 在 WikiText2 的前 12 层里完全不进 Top-10，但在 Mid 和 Low 中分别出现 5 次和 6 次；1924 在 WikiText2 只出现 2 次，在 Mid 升到 7 次，在 Low 升到 8 次。这说明 Low 的问题不是“所有通道都变弱了”，而是前中层的主导通道集合被换成了另一套更窄的推理模板骨架。
- 所以，如果按照你最初的阅读目标来总结，第一张图就是“逐层逐数据集的 Top-10 通道清单 + 对应关系图”，第二张图则是“把前 12 层的 Top-10 清单再压缩成一个全局频次统计”。前者更适合回答“这一层具体换了哪些 channel”，后者更适合回答“哪些 channel 在整段前层中反复主导”。把它们和量化结果一起看，可以更清楚地区分 High 的“保骨架重排”、Mid 的“保关键通道但局部换轨”，以及 Low 的“前中层主导通道整体替换”。

## 8. 代表样例
### GSM8K-High 示例
- raw_index=3628，score=0.5013：Edmund is buying a new computer and needs to save up $75 before he has enough. He convinces his parents to pay him for extra chores. He normally has to do 12 chores a week. His parents agree to pay him $2 for every ex...
- raw_index=1590，score=0.4386：John used to buy 4 coffees a day for $2 each.  They raised the price by 50% so he cut the number of coffees he drinks in half.  How much money does he save per day compared to what he used to spend?He now buys 4/2=<<4...
- raw_index=1009，score=0.4247：Lagoon island is populated by alligators. Half the alligators are male. The rest are female. Among the females, 40% are juveniles. There are 15 adult females. How many male alligators are there?60% of female alligator...

### GSM8K-Mid 示例
- raw_index=1542，score=0.3000：Janet has a business selling custom collars for dogs and cats. If it takes 18 inches of nylon to make a dog collar and 10 inches to make a cat collar, how much nylon does she need to make 9 dog collars and 3 cat colla...
- raw_index=6489，score=0.2987：A squirrel had stashed 210 acorns to last him the three winter months. It divided the pile into thirds, one for each month, and then took some from each third, leaving 60 acorns for each winter month. The squirrel com...
- raw_index=6908，score=0.2975：Before James starts the strength phase training of his cycle he has a powerlifting total of 2200 pounds at a bodyweight of 245 pounds.  He manages to gain 15% on his total and 8 pounds of body weight.  What is the rat...

### GSM8K-Low 示例
- raw_index=4920，score=0.1782：Erin is sorting through the library books to decide which ones to replace. She finds 8 less than 6 times as many obsolete books as damaged books. If she removes 69 books total, how many books were damaged?Let o be the...
- raw_index=2013，score=0.1643：There are 120 crayons in a box.  One third of the crayons are new, 20% are broken, and the rest are slightly used.  How many are slightly used?New:120/3=<<120/3=40>>40 crayons Broken:120(.20)=24 crayons Slightly Used:...
- raw_index=2906，score=0.1095：There are 20 bicycles, 10 cars and 5 motorcycles in the garage at Connor's house. How many wheels are there in the garage?The number of bicycle wheels is 2 × 20 = <<2*20=40>>40. The number of car wheels is 4 × 10 = <<...
