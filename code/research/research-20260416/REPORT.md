# Qwen3-8B 在 WikiText2 锚点上的通道梯度分析报告

## 1. 这次实验在做什么
- 先用 WikiText2 的 128 条参考样本，统计 Qwen3-8B 每一层、每一个隐藏通道的平均梯度响应。
- 然后把每一层的 4096 个通道按响应强弱从高到低排序，这个排序就当作这一层的锚点。
- 再拿 GSM8K 的 7473 条样本逐条去和这个锚点对比，看看它们在每一层的通道强弱排序有多像。
- 最后把每层的相似度加权汇总，得到每条 GSM8K 样本的整网分数，用来做筛样参考。

简单理解就是：先用 WikiText2 定一个“标准梯度画像”，再看 GSM8K 里的题目有多接近这个画像。

## 2. 实验设置
- 模型：/data01/home/chenzx/model/Qwen3-8B
- 参考数据集：/data01/home/chenzx/project/auto-round/research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl
- 目标数据集：/data01/home/chenzx/project/auto-round/research/research-20260416/data/gsm8k_train_official.jsonl
- 这次目标侧使用的是官方 GSM8K train 全量样本，不再是 128 条校准子集。
- 通道强度统计方式：mean_square
- 最大长度：512
- 参考样本数：128
- 目标样本数：7473

## 3. 指标怎么理解
- 层内通道响应：把某一层输出梯度在 batch 和 token 维度上做平均，保留通道维度不变。这里默认用平方均值，所以每层最后得到一个长度为 4096 的通道强度向量。
- 锚点：把 WikiText2 全部参考样本的层内通道向量做平均，得到这层“通常最活跃的是哪些通道”。
- 单层相关性：用 Spearman 相关系数，比较 GSM8K 某条样本在这一层的通道强弱排序，和 WikiText2 锚点排序有多一致。
- 整网分数：不是简单平均，而是按锚点在各层的能量占比加权。也就是说，锚点里更重要的层，对最后分数影响更大。

## 4. WikiText2 锚点结果
- 模型一共 36 层，每层 4096 个通道。
- 参考样本平均长度为 512.00 token，最短 512，最长 512。
- 参考集平均 loss 为 2.9090，标准差为 0.2819。
- 锚点能量非常集中在前层。第 0 层单独占 24.50%，前 5 层合计占 76.22%，前 10 层合计约占 90.52%。
- 最强层是第 0 层，最弱层是第 34 层。

这说明对这次 WikiText2 参考集来说，Qwen3-8B 的梯度通道模式主要由前面的层决定，越往后层，平均响应越弱。

![WikiText2 锚点层质量占比](figures/wikitext2_anchor_layer_mass.png)

上图展示的是每一层在整网锚点中的“重要程度”。曲线下降得很快，说明前层主导得很明显。

![WikiText2 每层 Top 通道索引](figures/wikitext2_top_channel_indices.png)

上图展示的是每层最活跃的一批通道索引。完整的每层通道 index 排序已经保存在 results 目录下的 JSON 文件里，后续如果要做筛样、重排或者更换指标，都可以直接复用。

## 5. GSM8K 整体相关性结果
- 加权 Spearman：均值 0.2992，中位数 0.2987，最高 0.5013，最低 0.1095。
- 各层 Spearman 直接平均：均值 0.3444，标准差 0.0487。
- 加权 log-Pearson：均值 0.4496。
- 加权 log-cosine：均值 0.8630。

这些数值可以这样看：
- 如果一条样本的加权 Spearman 接近 0.47 到 0.50，说明它和 WikiText2 锚点比较接近，适合优先考虑。
- 如果只有 0.11 到 0.16 左右，说明它和锚点差得比较远，通常不应排在前面。
- 因为前层权重大，所以有些样本虽然某些中后层相关性不差，但只要前几层偏得厉害，最后整网得分还是会被拉低。

![GSM8K 加权 Spearman 分布](figures/gsm8k_weighted_spearman_hist.png)

从分布图看，这次样本主要集中在 0.26 到 0.34 之间。

![GSM8K 各层 Spearman 走势](figures/gsm8k_layerwise_spearman.png)

层级走势也比较清楚：
- 最稳定、最相似的一层是第 16 层，平均 Spearman 约为 0.7232。
- 最弱的一层是第 23 层，平均 Spearman 约为 0.1146。
- 可以把它理解成：不同样本虽然都在做数学题，但并不是每一层都同样像 WikiText2 锚点，有些层更稳定，有些层更挑样本。

## 6. GSM8K 样例说明

下面给出高分、中间、低分样本各 3 个例子。这里的：
- top_layers 表示这条样本里和锚点最一致的层。
- bottom_layers 表示这条样本里相对最不一致的层。
- mean_spearman 是所有层直接平均后的相关性。
- weighted_spearman 是最终用于排序的整网分数。

### 高分样本
- rank=1，sample_index=3628，weighted_spearman=0.5013
  题目片段：Edmund is buying a new computer and needs to save up $75 before he has enough. He convinces his parents to pay him for extra chores. He normally has to do 12...
  说明：top_layers=[16, 15, 14]，bottom_layers=[25, 23, 26]，mean_spearman=0.4535，loss=1.0165
- rank=2，sample_index=4277，weighted_spearman=0.4977
  题目片段：Jacob has been tasked with a project to write up an urban plan proposal that will be used to construct a new city. He uses Pittsburg city as a reference whic...
  说明：top_layers=[16, 15, 14]，bottom_layers=[23, 22, 26]，mean_spearman=0.4357，loss=0.9484
- rank=3，sample_index=4516，weighted_spearman=0.4950
  题目片段：Ian used a grocery delivery app to have his groceries delivered. His original order was $25 before delivery and tip. He noticed that 3 items changed on his o...
  说明：top_layers=[16, 17, 15]，bottom_layers=[5, 25, 26]，mean_spearman=0.4990，loss=1.5460

这批样本通常在关键层上更接近锚点，所以更适合排在前面。

### 中间样本
- rank=3736，sample_index=337，weighted_spearman=0.2987
  题目片段：At a gathering, it was reported that 26 people took wine, 22 people took soda, and 17 people took both drinks. If each person could have taken one or more dr...
  说明：top_layers=[16, 15, 17]，bottom_layers=[4, 5, 22]，mean_spearman=0.3733，loss=1.2645
- rank=3737，sample_index=6489，weighted_spearman=0.2987
  题目片段：A squirrel had stashed 210 acorns to last him the three winter months. It divided the pile into thirds, one for each month, and then took some from each thir...
  说明：top_layers=[16, 15, 17]，bottom_layers=[5, 4, 6]，mean_spearman=0.3869，loss=1.9036
- rank=3738，sample_index=680，weighted_spearman=0.2987
  题目片段：Cecil has $600. Catherine has $250 less than twice as much as Cecil while Carmela has $50 more than twice Cecil's money. How much money do they have altogeth...
  说明：top_layers=[16, 15, 17]，bottom_layers=[8, 7, 6]，mean_spearman=0.3088，loss=0.7990

这些样本不是差，而是“有像的地方，也有不像的地方”，通常是筛样时的边界区域。

### 低分样本
- rank=7473，sample_index=2906，weighted_spearman=0.1095
  题目片段：There are 20 bicycles, 10 cars and 5 motorcycles in the garage at Connor's house. How many wheels are there in the garage?The number of bicycle wheels is 2 ×...
  说明：top_layers=[33, 32, 16]，bottom_layers=[4, 22, 23]，mean_spearman=0.1874，loss=0.8874
- rank=7472，sample_index=4043，weighted_spearman=0.1138
  题目片段：John buys 3 puzzles. The first puzzle has 1000 pieces. The second and third puzzles have the same number of pieces and each has 50% more pieces. How many tot...
  说明：top_layers=[33, 16, 32]，bottom_layers=[3, 4, 5]，mean_spearman=0.2185，loss=1.2080
- rank=7471，sample_index=1016，weighted_spearman=0.1170
  题目片段：There are 78 pieces of fruit in a crate. One-third of the box contains kiwi. The rest are strawberries. How many strawberries are there?One-third of the frui...
  说明：top_layers=[16, 14, 32]，bottom_layers=[4, 22, 23]，mean_spearman=0.2016，loss=1.4520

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
