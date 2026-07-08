# 20260511 基于 20260424 相似度的通道级梯度获益分析

## 1. 目标
- 以 20260424 的相似度分桶为起点，重新回答真正的问题：哪些 block-linear-hidden 通道上的梯度强弱差异，最能解释量化好坏。
- 语义丰富度、内容熵、子词碎片率等文本指标只作为补充，用来解释为什么某类生成样本更容易把这些有益通道激活出来。
- 分析对象仍然是 Qwen3-8B 在 WikiText2 参考锚点下的 6 个量化桶：GSM8K 与 WebFine-Edu 的 high/mid/low。

## 2. 方法
- 保留 20260424 的排序规则：每个样本先按 per-block 的 7-linear hidden 向量与 WikiText2 anchor 做 weighted mean cosine 打分，再切 high/mid/low。
- 对最终进入量化的 6 个 bucket 和 WikiText2 本身，重新提取 mean(abs(weight_grad)) 的 block-linear-channel 张量，得到通道级平均梯度强度。
- 以 WikiText2 通道质量分布为参考，分别计算两类得分：
- 对齐型通道：bucket 越接近 WikiText2，该通道对应的量化结果越好。
- 刺激型通道：bucket 在该通道上相对 WikiText2 更强时，量化结果反而更好。

## 3. 核心结论
- 这次的主轴不是‘语义像不像’，而是‘通道强度怎么变’。全局看，最重要的是一批对齐型通道：它们主要集中在 B01.v_proj、B01.k_proj、B04.v_proj 这些 pair 上，说明量化更依赖这些通道保持和 WikiText2 相近的梯度分配。
- WebFine-Edu-High 之所以接近 WikiText2，并不是因为总强度最高，而是它更稳地保住了这些对齐型通道。对应地，它的 Combined Mean 为 0.6526，而 WebFine-Edu-Low 退到 0.6409。
- GSM8K 内部则出现另一条路径：低相似桶 GSM8K-Low 虽然整体更偏离 anchor，但会额外抬高一批刺激型通道，主要落在 B01.v_proj、B07.v_proj、B05.v_proj。这让它的 Combined Mean 从 GSM8K-High 的 0.6396 提到 0.6419。
- 也就是说，量化并不是简单偏好‘梯度越强越好’或‘越像参考越好’。更准确的说法是：不同通道的梯度强弱有不同角色，一部分通道需要贴住参考锚点，另一部分通道在特定源域里适度增强反而有益。

## 4. Bucket 级概览
| Subset | Combined Mean | 20260424 Similarity | Channel Mass Cosine↔Wiki | Mean Total Strength | Channel Entropy | Top Alignment Pair Score | Top Boost Pair Overdrive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K-High | 0.6396 | 0.9664 | 0.9722 | 2.9162 | 0.9778 | -0.2337 | -0.1335 |
| GSM8K-Mid | 0.6406 | 0.9499 | 0.9546 | 4.9318 | 0.9796 | -0.2445 | -0.1072 |
| GSM8K-Low | 0.6419 | 0.9244 | 0.9334 | 6.2890 | 0.9790 | -0.1579 | 0.0738 |
| WebFine-Edu-High | 0.6526 | 0.9816 | 0.9849 | 0.7857 | 0.9777 | -0.1222 | -0.1058 |
| WebFine-Edu-Mid | 0.6396 | 0.9719 | 0.9746 | 0.7165 | 0.9781 | -0.2076 | -0.1687 |
| WebFine-Edu-Low | 0.6409 | 0.9428 | 0.9332 | 1.9715 | 0.9813 | -0.2119 | -0.1622 |

- Channel Mass Cosine↔Wiki 直接看 bucket 的通道质量分布和 WikiText2 的夹角，相比 20260424 的 block 级 similarity，它更接近这次要讨论的‘通道强度形状’。
- Top Alignment Pair Score 越高，说明这个 bucket 在最关键的对齐型 pair 上越接近参考。
- Top Boost Pair Overdrive 越高，说明这个 bucket 在刺激型 pair 上越愿意比参考更强。

## 5. 最有益的通道与 pair
### 5.1 全局对齐型 pair
| Pair | Benefit Score | Share Within Alignment Mass | Reference Pair Mass |
| --- | --- | --- | --- |
| B01.v_proj | 4.509716e-03 | 0.0147 | 0.0106 |
| B01.k_proj | 4.351380e-03 | 0.0141 | 0.0109 |
| B04.v_proj | 3.521857e-03 | 0.0114 | 0.0071 |
| B07.down_proj | 3.485065e-03 | 0.0113 | 0.0063 |
| B05.down_proj | 3.171052e-03 | 0.0103 | 0.0041 |
| B06.down_proj | 3.142258e-03 | 0.0102 | 0.0055 |
| B08.v_proj | 3.094719e-03 | 0.0101 | 0.0076 |
| B11.v_proj | 3.048209e-03 | 0.0099 | 0.0101 |
| B08.down_proj | 2.986978e-03 | 0.0097 | 0.0054 |
| B06.k_proj | 2.759829e-03 | 0.0090 | 0.0050 |

### 5.2 全局刺激型 pair
| Pair | Benefit Score | Share Within Boost Mass | Reference Pair Mass |
| --- | --- | --- | --- |
| B04.v_proj | 3.491564e-03 | 0.0208 | 0.0071 |
| B05.down_proj | 3.171052e-03 | 0.0189 | 0.0041 |
| B06.down_proj | 3.097135e-03 | 0.0185 | 0.0055 |
| B08.v_proj | 3.050972e-03 | 0.0182 | 0.0076 |
| B36.v_proj | 2.872183e-03 | 0.0171 | 0.0065 |
| B35.v_proj | 2.813652e-03 | 0.0168 | 0.0071 |
| B03.k_proj | 2.714903e-03 | 0.0162 | 0.0041 |
| B04.k_proj | 2.713280e-03 | 0.0162 | 0.0038 |
| B06.k_proj | 2.664938e-03 | 0.0159 | 0.0050 |
| B03.v_proj | 2.530241e-03 | 0.0151 | 0.0060 |

### 5.3 过强会伤害量化的 pair
| Pair | Benefit Score | Share Within Suppression Mass | Reference Pair Mass |
| --- | --- | --- | --- |
| B15.v_proj | 1.996840e-03 | 0.0150 | 0.0106 |
| B22.v_proj | 1.938971e-03 | 0.0145 | 0.0076 |
| B33.k_proj | 1.907249e-03 | 0.0143 | 0.0038 |
| B23.k_proj | 1.830242e-03 | 0.0137 | 0.0050 |
| B20.down_proj | 1.785429e-03 | 0.0134 | 0.0030 |
| B21.down_proj | 1.747112e-03 | 0.0131 | 0.0029 |
| B15.down_proj | 1.619858e-03 | 0.0122 | 0.0048 |
| B19.down_proj | 1.586974e-03 | 0.0119 | 0.0033 |
| B14.down_proj | 1.582003e-03 | 0.0119 | 0.0049 |
| B16.down_proj | 1.574534e-03 | 0.0118 | 0.0044 |

- 按线性层家族汇总，全局对齐型质量主要落在 v_proj (0.215)，说明这一家族里保住 anchor 通道最重要。
- 按线性层家族汇总，全局刺激型质量最偏向 v_proj (0.254)，这类通道更像‘额外驱动器’。
- 需要压制的风险通道主要落在 k_proj (0.174)，说明这些位置一旦过强，量化误差更容易被放大。

### 5.4 代表性单通道
#### 对齐型单通道
| Channel | Benefit Score | Reference Mass |
| --- | --- | --- |
| B11.v_proj[3828] | 1.597848e-04 | 2.822349e-04 |
| B02.v_proj[822] | 1.341576e-04 | 1.663291e-04 |
| B33.v_proj[2276] | 1.321897e-04 | 2.638640e-04 |
| B23.v_proj[2276] | 1.269784e-04 | 2.326019e-04 |
| B09.v_proj[2276] | 1.237664e-04 | 2.674278e-04 |
| B08.v_proj[3828] | 1.179931e-04 | 1.986054e-04 |
| B35.v_proj[2276] | 1.086267e-04 | 3.001330e-04 |
| B09.v_proj[3828] | 1.081309e-04 | 1.914709e-04 |
| B10.v_proj[3828] | 9.882723e-05 | 1.899643e-04 |
| B31.v_proj[2276] | 9.456143e-05 | 2.473526e-04 |
| B08.v_proj[2276] | 9.259472e-05 | 2.003437e-04 |
| B04.v_proj[971] | 8.988621e-05 | 1.074018e-04 |

#### 刺激型单通道
| Channel | Benefit Score | Reference Mass |
| --- | --- | --- |
| B11.v_proj[2276] | 2.842527e-04 | 3.186620e-04 |
| B09.v_proj[2276] | 2.328496e-04 | 2.674278e-04 |
| B12.v_proj[2276] | 2.218754e-04 | 2.442937e-04 |
| B10.v_proj[2276] | 2.060918e-04 | 2.398982e-04 |
| B22.v_proj[2276] | 2.015869e-04 | 2.697054e-04 |
| B08.v_proj[2276] | 1.720462e-04 | 2.003437e-04 |
| B13.v_proj[2276] | 1.712471e-04 | 2.155968e-04 |
| B25.v_proj[2276] | 1.688119e-04 | 1.727247e-04 |
| B21.v_proj[2276] | 1.656206e-04 | 2.014283e-04 |
| B20.v_proj[2276] | 1.655347e-04 | 2.023088e-04 |
| B26.v_proj[2276] | 1.620287e-04 | 1.760478e-04 |
| B23.v_proj[2276] | 1.588117e-04 | 2.326019e-04 |

### 5.5 Per-block 重要行总表
| Block | Top Alignment Row | Alignment Score | Top GSM8K Boost Row | Boost Score |
| --- | --- | --- | --- | --- |
| B01 | v_proj[1246] | 2.513133e-05 | v_proj[596] | 1.228360e-05 |
| B02 | v_proj[822] | 1.341576e-04 | v_proj[2192] | 3.871478e-05 |
| B03 | v_proj[822] | 7.090036e-05 | v_proj[994] | 4.629384e-05 |
| B04 | v_proj[971] | 8.988621e-05 | v_proj[2276] | 8.002726e-05 |
| B05 | up_proj[2275] | 8.389848e-05 | up_proj[2275] | 8.110648e-05 |
| B06 | v_proj[3828] | 7.454812e-05 | up_proj[2275] | 6.986932e-05 |
| B07 | v_proj[3828] | 8.124988e-05 | up_proj[3010] | 1.044866e-04 |
| B08 | v_proj[3828] | 1.179931e-04 | v_proj[2276] | 1.720462e-04 |
| B09 | v_proj[2276] | 1.237664e-04 | v_proj[2276] | 2.328496e-04 |
| B10 | v_proj[3828] | 9.882723e-05 | v_proj[2276] | 2.060918e-04 |
| B11 | v_proj[3828] | 1.597848e-04 | v_proj[2276] | 2.842527e-04 |
| B12 | v_proj[3828] | 7.218403e-05 | v_proj[2276] | 2.218754e-04 |
| B13 | v_proj[3828] | 6.808553e-05 | v_proj[2276] | 1.712471e-04 |
| B14 | v_proj[3828] | 3.411335e-05 | v_proj[2276] | 1.399847e-04 |
| B15 | v_proj[3828] | 7.245311e-05 | v_proj[2276] | 1.280319e-04 |
| B16 | v_proj[3828] | 7.625652e-05 | v_proj[233] | 5.806259e-05 |
| B17 | v_proj[3828] | 7.000664e-05 | v_proj[2276] | 7.271476e-05 |
| B18 | v_proj[3828] | 4.570533e-05 | v_proj[2276] | 1.213616e-04 |
| B19 | v_proj[994] | 4.579875e-05 | v_proj[2276] | 1.466971e-04 |
| B20 | v_proj[2276] | 5.310697e-05 | v_proj[2276] | 1.655347e-04 |
| B21 | k_proj[2276] | 6.644698e-05 | v_proj[2276] | 1.656206e-04 |
| B22 | v_proj[2276] | 7.689871e-05 | v_proj[2276] | 2.015869e-04 |
| B23 | v_proj[2276] | 1.269784e-04 | v_proj[2276] | 1.588117e-04 |
| B24 | k_proj[2276] | 2.608337e-05 | v_proj[2276] | 1.424747e-04 |
| B25 | v_proj[1214] | 2.259770e-05 | v_proj[2276] | 1.688119e-04 |
| B26 | v_proj[270] | 1.264423e-05 | v_proj[2276] | 1.620287e-04 |
| B27 | v_proj[270] | 1.263899e-05 | v_proj[2276] | 1.532355e-04 |
| B28 | v_proj[1214] | 2.691669e-05 | v_proj[2276] | 1.172514e-04 |
| B29 | v_proj[2276] | 2.379060e-05 | k_proj[2276] | 8.277734e-05 |
| B30 | v_proj[2276] | 4.940970e-05 | v_proj[233] | 2.179292e-05 |
| B31 | v_proj[2276] | 9.456143e-05 | k_proj[1214] | 1.681623e-05 |
| B32 | v_proj[2276] | 5.381746e-05 | k_proj[2276] | 4.359957e-05 |
| B33 | v_proj[2276] | 1.321897e-04 | o_proj[2410] | 3.228194e-06 |
| B34 | v_proj[2276] | 8.794264e-05 | gate_proj[3030] | 1.467486e-06 |
| B35 | v_proj[2276] | 1.086267e-04 | k_proj[1655] | 1.052132e-06 |
| B36 | v_proj[233] | 5.047778e-05 | gate_proj[233] | 5.265828e-06 |

## 6. 源域差异
- GSM8K 内部最重要的增益家族是 down_proj (0.239)，最活跃的 block 段是 B07 (0.077), B06 (0.065), B05 (0.052)。这说明 GSM8K-Low 的优势来自少数通道簇的额外加压，而不是全局更平均。
- WebFine-Edu 内部最重要的对齐家族是 v_proj (0.253)，关键 block 段集中在 B06 (0.046), B07 (0.045), B11 (0.041)。这和它接近 WikiText2 的 prose 风格一致。
- 因而 20260424 的 similarity 不能直接当成最终目标，但它提供了一个非常好的锚点：哪些通道应该守住参考分布，哪些通道可以在源域内有意识地增强。

## 7. 语义与丰富度只是补充解释
| Subset | Semantic↔Wiki | Content Entropy | Subword/Word | Subword Distinct-2 | Math Ratio | List Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| WikiText2 | 1.0000 | 0.8306 | 1.4197 | 0.6046 | 0.6094 | 0.0000 |
| GSM8K-High | 0.2069 | 0.8243 | 1.7404 | 0.2848 | 1.0000 | 0.0078 |
| GSM8K-Low | 0.1895 | 0.8621 | 1.7434 | 0.3161 | 1.0000 | 0.0234 |
| WebFine-Edu-High | 0.6168 | 0.8102 | 1.3459 | 0.5774 | 0.1562 | 0.5312 |
| WebFine-Edu-Low | 0.3744 | 0.8421 | 1.3566 | 0.5751 | 0.1484 | 0.5547 |

- WebFine-Edu-High 的 semantic centroid cosine 为 0.6168，明显高于 WebFine-Edu-Low 的 0.3744。这解释了它为什么更容易保住对齐型通道，而不是说明语义相似本身就是主目标。
- GSM8K-Low 的 math ratio 为 1.0000，subword/word 为 1.7434，都高于 GSM8K-High。它的作用不是变得更像参考域，而是更容易把刺激型通道打亮。
- 从代表 token 看，GSM8K-Low 相对 WikiText2 更突出 cards, seeds, pints, pine, cones, table；WebFine-Edu-High 相对 WikiText2 更突出 jews, obc, loliondo, interfaith, tanzania, zionist。前者更像密集公式和实体计数，后者更像连续叙述。

## 8. 回答原问题
- 可以用 20260424 的相似度找到‘最利于量化的通道’，但方式不是继续比较整桶的 cosine，而是把 similarity 当作参考锚点，再下钻到 block-linear-hidden 通道。
- 真正有用的结论是三层：
- 第一层，存在一批对齐型通道，它们越接近 WikiText2，量化越稳。
- 第二层，也存在一批刺激型通道，某些源域在这些位置上更强，反而能补偿整体相似度不足。
- 第三层，语义丰富度与 token 形态并不是目标函数，只是解释为什么某类生成样本会自然覆盖到这些通道。

## 9. 产物
- 图 1: pair_impact_heatmaps.png，展示全局对齐型 / 刺激型 / 抑制型 pair 的质量分布。
- 图 2: source_mode_heatmaps.png，展示 GSM8K 内部的刺激型 pair 和 WebFine-Edu 内部的对齐型 pair。
- 图 3: text_support_heatmap.png，作为文本补充解释。
- 图 4: per_block_alignment_rows_overview.png，概览 36 个 block 各自最关键的对齐型 rows。
- 图 5: per_block_gsm8k_boost_rows_overview.png，概览 36 个 block 各自最关键的刺激型 rows。
- 图 6: figures/per_block_rows/block_XX_important_rows.png，逐层展示 top rows 与各 bucket 的相对强弱。

