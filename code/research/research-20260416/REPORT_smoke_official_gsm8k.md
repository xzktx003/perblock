# Qwen3-8B 在 WikiText2 锚点上的通道梯度分析报告

## 1. 这次实验在做什么
- 先用 WikiText2 的 2 条参考样本，统计 Qwen3-8B 每一层、每一个隐藏通道的平均梯度响应。
- 然后把每一层的 4096 个通道按响应强弱从高到低排序，这个排序就当作这一层的锚点。
- 再拿 GSM8K 的 8 条样本逐条去和这个锚点对比，看看它们在每一层的通道强弱排序有多像。
- 最后把每层的相似度加权汇总，得到每条 GSM8K 样本的整网分数，用来做筛样参考。

简单理解就是：先用 WikiText2 定一个“标准梯度画像”，再看 GSM8K 里的题目有多接近这个画像。

## 2. 实验设置
- 模型：/data01/home/chenzx/model/Qwen3-8B
- 参考数据集：/data01/home/chenzx/project/auto-round/research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl
- 目标数据集：/data01/home/chenzx/project/auto-round/research/research-20260416/data/gsm8k_train_smoke.jsonl
- 这次目标侧使用的是指定的 GSM8K 样本文件。
- 通道强度统计方式：mean_square
- 最大长度：512
- 参考样本数：2
- 目标样本数：8

## 3. 指标怎么理解
- 层内通道响应：把某一层输出梯度在 batch 和 token 维度上做平均，保留通道维度不变。这里默认用平方均值，所以每层最后得到一个长度为 4096 的通道强度向量。
- 锚点：把 WikiText2 全部参考样本的层内通道向量做平均，得到这层“通常最活跃的是哪些通道”。
- 单层相关性：用 Spearman 相关系数，比较 GSM8K 某条样本在这一层的通道强弱排序，和 WikiText2 锚点排序有多一致。
- 整网分数：不是简单平均，而是按锚点在各层的能量占比加权。也就是说，锚点里更重要的层，对最后分数影响更大。

## 4. WikiText2 锚点结果
- 模型一共 36 层，每层 4096 个通道。
- 参考样本平均长度为 512.00 token，最短 512，最长 512。
- 参考集平均 loss 为 3.1309，标准差为 0.1342。
- 锚点能量非常集中在前层。第 0 层单独占 22.12%，前 5 层合计占 71.77%，前 10 层合计约占 88.31%。
- 最强层是第 0 层，最弱层是第 34 层。

这说明对这次 WikiText2 参考集来说，Qwen3-8B 的梯度通道模式主要由前面的层决定，越往后层，平均响应越弱。

![WikiText2 锚点层质量占比](figures/wikitext2_anchor_layer_mass.png)

上图展示的是每一层在整网锚点中的“重要程度”。曲线下降得很快，说明前层主导得很明显。

![WikiText2 每层 Top 通道索引](figures/wikitext2_top_channel_indices.png)

上图展示的是每层最活跃的一批通道索引。完整的每层通道 index 排序已经保存在 results 目录下的 JSON 文件里，后续如果要做筛样、重排或者更换指标，都可以直接复用。

## 5. GSM8K 整体相关性结果
- 加权 Spearman：均值 0.2774，中位数 0.2938，最高 0.3432，最低 0.1924。
- 各层 Spearman 直接平均：均值 0.2885，标准差 0.0497。
- 加权 log-Pearson：均值 0.4642。
- 加权 log-cosine：均值 0.8814。

这些数值可以这样看：
- 如果一条样本的加权 Spearman 接近 0.31 到 0.34，说明它和 WikiText2 锚点比较接近，适合优先考虑。
- 如果只有 0.19 到 0.24 左右，说明它和锚点差得比较远，通常不应排在前面。
- 因为前层权重大，所以有些样本虽然某些中后层相关性不差，但只要前几层偏得厉害，最后整网得分还是会被拉低。

![GSM8K 加权 Spearman 分布](figures/gsm8k_weighted_spearman_hist.png)

从分布图看，这次样本主要集中在 0.23 到 0.33 之间。

![GSM8K 各层 Spearman 走势](figures/gsm8k_layerwise_spearman.png)

层级走势也比较清楚：
- 最稳定、最相似的一层是第 16 层，平均 Spearman 约为 0.6572。
- 最弱的一层是第 23 层，平均 Spearman 约为 0.0554。
- 可以把它理解成：不同样本虽然都在做数学题，但并不是每一层都同样像 WikiText2 锚点，有些层更稳定，有些层更挑样本。

## 6. GSM8K 样例说明

下面给出高分、中间、低分样本各 3 个例子。这里的：
- top_layers 表示这条样本里和锚点最一致的层。
- bottom_layers 表示这条样本里相对最不一致的层。
- mean_spearman 是所有层直接平均后的相关性。
- weighted_spearman 是最终用于排序的整网分数。

### 高分样本
- rank=1，sample_index=2，weighted_spearman=0.3432
  题目片段：Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, an...
  说明：top_layers=[16, 17, 15]，bottom_layers=[23, 26, 25]，mean_spearman=0.3572，loss=1.6435
- rank=2，sample_index=6，weighted_spearman=0.3358
  题目片段：Albert is wondering how much pizza he can eat in one day. He buys 2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slic...
  说明：top_layers=[16, 17, 15]，bottom_layers=[25, 23, 26]，mean_spearman=0.3116，loss=1.6186

这批样本通常在关键层上更接近锚点，所以更适合排在前面。

### 中间样本
- rank=4，sample_index=3，weighted_spearman=0.3183
  题目片段：Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of...
  说明：top_layers=[16, 15, 17]，bottom_layers=[23, 25, 26]，mean_spearman=0.3099，loss=1.3885
- rank=5，sample_index=1，weighted_spearman=0.2694
  题目片段：Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?Weng earns 12/60 = $<<12/60=0.2>>0.2 per min...
  说明：top_layers=[16, 17, 15]，bottom_layers=[23, 26, 25]，mean_spearman=0.2547，loss=1.5791

这些样本不是差，而是“有像的地方，也有不像的地方”，通常是筛样时的边界区域。

### 低分样本
- rank=8，sample_index=0，weighted_spearman=0.1924
  题目片段：Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?Na...
  说明：top_layers=[16, 15, 17]，bottom_layers=[26, 23, 25]，mean_spearman=0.2165，loss=1.2642
- rank=7，sample_index=4，weighted_spearman=0.1984
  题目片段：James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?He writes each friend 3*2=<<3*2=6>>6 pages a week So he...
  说明：top_layers=[16, 17, 15]，bottom_layers=[26, 23, 25]，mean_spearman=0.2248，loss=1.3648

低分样本最常见的问题，是前几层和锚点偏得更远，所以整网加权后分数会明显掉下来。

## 7. 一句话结论
- 如果把 WikiText2 当作参考锚点，那么筛样重点主要还是看前层和若干稳定中层。
- GSM8K 中分数更高的样本，通常在关键层上与锚点更一致，而且不会在前几层偏得太厉害。
- 真正做筛选时，可以优先保留 weighted_spearman 更高的样本，通常先看排在前 20% 到 30% 的部分会更稳妥。

## 8. 输出文件清单
- 锚点汇总：results/wikitext2_anchor_summary.json
- 完整锚点排序：results/wikitext2_anchor_rankings.json
- 目标样本逐条打分：results/gsm8k_sample_scores.jsonl
- 目标样本排序结果：results/gsm8k_ranked_samples.json
- 数值矩阵文件：results/wikitext2_anchor_payload.npz 和 results/gsm8k_response_payload.npz（后者默认保存层相关性矩阵，只有显式打开开关时才额外保存原始 response tensor）
