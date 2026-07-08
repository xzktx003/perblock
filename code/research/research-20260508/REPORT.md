# 20260508 相似度高低桶的梯度与文本属性复盘

## 1. 目标
- 基于 20260424 已经完成的 bucket 划分与量化结果，追问两个问题：
- 相似度高/低的数据，其梯度强度与分布形态到底差在哪，能否解释最终校准质量。
- 相似度高/低的数据在语义、文本丰富度、子词层 token 差异上分别是什么风格。

## 2. 核心结论
- WebFine-Edu 里，高相似桶的优势首先来自参考对齐，而不是绝对强度：虽然 Low 桶的 mean total strength 更大 (1.9716 vs 0.7857)，但 High 桶的 sample-level block entropy 更高 (0.9895 -> 0.9914)，block profile cosine 也明显更接近 WikiText2 (0.9683 -> 0.9918)，最终 Combined Mean 从 0.6409 提升到 0.6526。
- GSM8K 里，低相似桶虽然 weighted cosine 更低 (0.9244 vs 0.9664)，但 Combined Mean 反而更高 (0.6419 vs 0.6396)。它的 mean total strength 从 2.9161 抬到 6.2890，set entropy 也略高 (0.9863 -> 0.9871)，说明这里存在一种“低对齐但高刺激”的补偿路径。
- 在 6 个量化桶上，没有任何单一标量能稳定解释质量。被测试的单项里，set block entropy 的秩相关最高 (0.435)，similarity 反而只有 -0.116，semantic similarity 也只有 0.087。更合理的做法是分源域同时看参考对齐和梯度强度。
- 文本层面，WebFine-Edu-High 在语义上最接近 WikiText2，semantic centroid cosine 为 0.6198；GSM8K-Low 则保持了极高的 math ratio (1.0000) 和更高的子词碎片率，说明它并不更像参考域，但更容易形成高能量、公式化的梯度刺激。

## 3. 梯度分布指标
| Subset | Combined Mean | Mean Cosine | Mean Total Strength | Sample Entropy | Set Entropy | Set Top5 Mass | Block Profile Cos | Attn Share | MLP Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K-High | 0.6396 | 0.9664 | 2.9161 | 0.9852 | 0.9863 | 0.1971 | 0.9940 | 0.6544 | 0.3456 |
| GSM8K-Mid | 0.6406 | 0.9499 | 4.9317 | 0.9850 | 0.9862 | 0.1966 | 0.9884 | 0.6357 | 0.3643 |
| GSM8K-Low | 0.6419 | 0.9244 | 6.2890 | 0.9847 | 0.9871 | 0.1967 | 0.9842 | 0.6080 | 0.3920 |
| WebFine-Edu-High | 0.6526 | 0.9816 | 0.7857 | 0.9914 | 0.9925 | 0.1898 | 0.9918 | 0.6434 | 0.3566 |
| WebFine-Edu-Mid | 0.6396 | 0.9719 | 0.7165 | 0.9891 | 0.9915 | 0.1890 | 0.9869 | 0.6470 | 0.3530 |
| WebFine-Edu-Low | 0.6409 | 0.9428 | 1.9716 | 0.9895 | 0.9936 | 0.1889 | 0.9683 | 0.6194 | 0.3806 |

![质量与梯度代理散点图](figures/quality_metric_scatter.png)

![各源域 high/low 的 block 强度曲线](figures/block_strength_profiles.png)

### GSM8K
- 高相似桶的优势是几何更接近 WikiText2：block profile cosine 更高 (0.9940 vs 0.9842)，sample 级 strength cosine 也更高 (0.9906 vs 0.9761)。
- 但低相似桶的平均总梯度强度更高 (6.2890 vs 2.9161)，而且更偏向前 12 个 block (0.3019 -> 0.3434)，attention share 下降 (0.6544 -> 0.6080)。这说明它并不是‘更像参考集’，而是走了一条更 MLP-heavy、能量更大的路径。
- 如果只看分布健康度，GSM8K-Low 的 set entropy 略高 (0.9863 -> 0.9871)，set top5 mass 基本持平 (0.1971 vs 0.1967)。因此它的优势更像是‘更强的整体激活’而不是‘显著更均匀的覆盖’。
- 但它与 WikiText2 的 mean abs gap 更大 (0.0328 vs 0.0220)，说明低相似桶更像是‘提升某些任务均值’，而不是‘复刻参考集行为’。

### WebFine-Edu
- WebFine-Edu-High 的关键不是更强，而是更贴近参考分布：它的 similarity 更高 (0.9816 vs 0.9428)，block profile cosine 也显著更好 (0.9918 vs 0.9683)。
- Low 桶虽然总梯度更强 (1.9716 vs 0.7857)，set entropy 甚至略高 (0.9936 vs 0.9925)，但这些强度没有转化成更好的校准质量，说明 strength 如果脱离参考语义与 profile 对齐，收益会被抵消。
- 从 attention/MLP 比例看，High 桶更接近参考 prose 的 attention-heavy 配比，而 Low 桶的 MLP share 更高 (0.3806 vs 0.3566)，对应到文本上就是更强的说明书 / 题单 / 条目式风格。

### 源域内部相关性
| Source | corr(sim, total_strength) | corr(sim, entropy) | corr(sim, top3_mass) | corr(sim, strength_cos) | corr(sim, loss) | corr(sim, num_tokens) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | -0.324 | -0.039 | 0.021 | 0.423 | -0.061 | 0.467 |
| WebFine-Edu | -0.202 | 0.081 | -0.019 | 0.341 | 0.304 | 0.359 |

- GSM8K 里 similarity 与 total strength / entropy 的相关性如果偏弱甚至反向，就说明这个源域内部存在‘几何上不像，但梯度刺激更好’的样本群。
- WebFine-Edu 里 similarity 与 strength cosine、entropy 更一致，说明这里 high bucket 的优势更接近一种稳定的参考域对齐。

## 4. 语义、丰富度与 token 指标
| Subset | Semantic↔Wiki | Semantic Dispersion | Content Entropy | Subword Distinct-2 | Subword/Word | Math Ratio | List Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WikiText2 | 1.0000 | 0.8039 | 0.8306 | 0.6046 | 1.4197 | 0.6094 | 0.0000 |
| GSM8K-High | 0.2077 | 0.8147 | 0.8243 | 0.2848 | 1.7404 | 1.0000 | 0.0078 |
| GSM8K-Low | 0.1898 | 0.8288 | 0.8621 | 0.3161 | 1.7434 | 1.0000 | 0.0234 |
| WebFine-Edu-High | 0.6198 | 0.8182 | 0.8102 | 0.5774 | 1.3459 | 0.1562 | 0.5312 |
| WebFine-Edu-Low | 0.3716 | 0.8410 | 0.8421 | 0.5751 | 1.3566 | 0.1484 | 0.5547 |

![文本与 token 指标热力图](figures/text_metric_heatmap.png)

### 语义风格
- GSM8K 高低桶都强烈偏向数值推理，但低相似桶更短、更密、更偏公式化；高相似桶更像‘自然语言题面 + 逐步解答’。这可以从 math ratio 与 subword/word 同时较高看出来。
- WebFine-Edu-High 更接近新闻、百科、叙述性文章语义；Low 桶则混入了更多教学活动说明、书籍介绍、题单与操作指令，semantic cosine 下降、list-like 比例上升。

### 词汇/子词丰富度
- WikiText2 与 WebFine-Edu-High 的 content entropy 与 subword distinct-2 都高于 GSM8K，说明它们提供的是更宽的叙述/主题覆盖。
- GSM8K-Low 的 subword/word 比例高，表示一个词被切成更多子词，通常对应更高的数字、符号、单位、百分号、算式片段密度。这类 token 化形态会带来更尖锐的参数更新。

### 代表性文本
- GSM8K-High: Adam owns a wood carving shop, if a block of basswood can create 3 figurines and a block of butternut wood can create 4 figurines, and a block of Aspen wood can make twice the amount of figurines compared to basswood,...
- GSM8K-Low: Teagan saved 200 pennies in her piggy bank. Rex has a mason jar filled with 100 nickels. Toni has 330 dimes stashed inside a giant mug. How much money did the three kids save altogether?Teagan saved 1 cent (.01) x 200...
- WebFine-Edu-High: Updated on Dec.28, 2011. The Imperial Museum in Petrópolis is one of the most attractive cultural points of interest near Rio de Janeiro. Located in the town's historic center, the museum was once Emperor Pedro II's f...
- WebFine-Edu-Low: Pod 1: Up to the Mark In this Nuffield Foundation activity students carry out an investigation into some sporting techniques to establish whether practice improves performance. They conduct research into the rationale...

### 区分 high/low 的代表 token
- GSM8K-High 相对 GSM8K-Low 更突出的词：price, sours, hats, hard, cases, silver, stones, sweaters
- GSM8K-Low 相对 GSM8K-High 更突出的词：books, cards, book, birds, pints, toys, brothers, cones
- WebFine-Edu-High 相对 WebFine-Edu-Low 更突出的词：jewish, jews, says, obc, loliondo, interfaith, tanzania, zionist
- WebFine-Edu-Low 相对 WebFine-Edu-High 更突出的词：desalination, java, applet, approaches, fig, processing, ocr, magnetic
- GSM8K-Low 相对 WikiText2 更突出的词：cards, seeds, pints, pine, cones, table, sandwiches, balls
- WebFine-Edu-High 相对 WikiText2 更突出的词：jews, obc, loliondo, interfaith, tanzania, zionist, zephirah, hunting

## 5. 回答原问题
- 可以，但答案不是单变量。平均相似度、总梯度强度、entropy、top-k concentration 都各自只解释一部分。
- 更准确的结论是：好校准集通常至少满足两件事之一。第一类是和参考集足够对齐，同时样本级梯度分布不坏，WebFine-Edu-High 属于这种模式。第二类是在域偏移较大的情况下，用更强的总体梯度去补偿对齐损失，GSM8K-Low 属于这种模式。
- 但第二类模式的代价是与参考集行为差得更远，所以它更像任务均值优化，而不是稳定复刻 WikiText2 校准效应。
- 因此，更合理的筛样目标不是单独最大化 cosine，也不是单独追强度，而是联合考虑 similarity、total strength、set entropy、top-k concentration，再辅以文本层面对语义和 token 结构的约束。

## 6. 局限
- 当前最终量化结果只有 6 个 bucket 点位，因此所有相关系数都只能当作探索性证据，不宜解释成严格统计定律。
- WikiText2 参考锚点只提供了 anchor 级 block profile，没有逐样本强度分布，所以和 bucket 样本级统计不是完全同构。
