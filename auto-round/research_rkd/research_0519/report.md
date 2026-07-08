# 2026-05-19 输出分布重叠 + 异常波峰惩罚实验报告

## 核心结论

本轮方法把主目标固定为逐层 block 输出经最终 norm + LM head 投影后的 next-token 分布重叠面积最大化。MSE 只作为对照基线，不再作为新方法的正则项。新方法在主重叠面积上叠加两个辅助约束：head-focus 让前排高概率 token 的局部重叠更强，abnormal-peak 惩罚量化分布中相对 FP 异常抬高的波峰。

当前报告只保留 W4，并且只比较三列：FP、原始 MSE 目标、Overlap+Head+Peak 新目标。若某些实验仍在运行，对应位置保持“待补”。

## 理论定义

设第 l 层 block 的浮点输出为 h_l，量化输出为 h'_l。为了让目标函数贴近最终解码行为，先复用模型最终 RMSNorm/LayerNorm 和 LM head，把二者映射为 logits：

$$z_l = W_{head} Norm(h_l), \quad z'_l = W_{head} Norm(h'_l)$$

再用温度 tau 得到概率分布：

$$p_l = softmax(z_l / tau), \quad q_l = softmax(z'_l / tau)$$

主目标不是 hidden-state MSE，而是在 FP 排序下比较两条概率曲线的重叠面积。令 pi_l 是按 p_l 从大到小排序后的 token 索引，取前 K 个显式 rank，尾部合并成一个 bucket：

$$O_l = \sum_{i=1}^{K} min(p_{l,\pi_i}, q_{l,\pi_i}) + min(1 - \sum_{i=1}^{K} p_{l,\pi_i}, 1 - \sum_{i=1}^{K} q_{l,\pi_i})$$

主损失为：

$$L_{overlap} = 1 - mean_l(O_l)$$

这个定义保留了 0518 的核心观察：图上真正需要处理的是 FP 和量化输出分布不一致时冒出来的几个波峰，而不是长尾上大量低概率 token 的细碎差异。

## Head-Focus 项

head-focus 项只看 FP 分布最前面的 H 个 token，并使用更小的显示/训练温度 tau_h 重新归一化，让高概率区域的错位在 loss 中更明显：

$$\tilde{p}_{l,i} = \frac{p_{l,\pi_i}^{1/tau_h}}{\sum_{j=1}^{H} p_{l,\pi_j}^{1/tau_h}}, \quad \tilde{q}_{l,i} = \frac{q_{l,\pi_i}^{1/tau_h}}{\sum_{j=1}^{H} q_{l,\pi_j}^{1/tau_h}}$$

$$L_{head} = 1 - \sum_{i=1}^{H} min(\tilde{p}_{l,i}, \tilde{q}_{l,i})$$

它的作用是避免主 overlap 在尾部 bucket 较大时掩盖前排 token 的 rank/质量变化。

## 异常波峰惩罚项

0518 的图里最有信息量的不是整体曲线平移，而是量化分布在 FP 没有峰的位置突然长出局部高峰。为此，新项不再用 MSE anchor，而是直接扫描量化分布自身的 top-P token：

$$A_l = \sum_{j \in TopP(q_l)} ReLU(q_{l,j} - p_{l,j}) \cdot \frac{ReLU(q_{l,j} - p_{l,j})}{max(q_{l,j}, \epsilon)}$$

前半部分惩罚多出来的概率质量，后半部分让“相对异常”的尖峰更重；如果量化峰本身也被 FP 支持，则惩罚很小。最终新目标为：

$$L = w_l L_{overlap} + \gamma L_{head} + \eta A_l$$

其中 w_l 来自 MSE baseline 的逐层 FP-vs-quant overlap 缺口，缺口越大的层权重越高；本轮不使用 MSE regularization。

## 实验设置

- 模型：/data01/datasets/Qwen3-8B；/data01/datasets/Qwen3.5-9B
- bit：W4
- 任务：AGIEval, MMLU, GSM8K, BBH, TruthfulQA MC2, ARC Challenge
- AutoRound：group_size=128，seqlen=512，nsamples=128，iters=200，batch_size=8
- 主 overlap：temperature=0.5，topk=64，num_positions=32
- head-focus：weight=0.2，topk=100，temperature=0.35
- abnormal-peak：weight=0.2，topk=16，temperature=0.35
- GPU 策略：0 号卡优先跑 Qwen3.5-9B W4，7 号卡优先跑 Qwen3-8B W4；W2/W3 已从当前计划中移除。

## 重点图

首图把两个模型的 W4 放到同一张图里：每个柱子都是该目标函数和 FP 最终输出分布的平均 overlap，越高越好。先用它快速判断哪一类目标函数更值得继续追。

![W4 combined objective summary](figures/w4_objective_summary_combined.png)

第二张图专门看 Qwen3-8B W4 的 ablation：四格按 MSE、Overlap、Overlap+Head Focus、Overlap+Head Focus+Peak 排开；每一格都只看该方法与同一条 FP 曲线构成的重叠区域。

![Qwen3-8B W4 ablation overlap](figures/qwen3_8b/bit4_ablation/average_overlap.png)

说明：当前中间两格先使用现有 W4 ablation checkpoint 生成，用来先看增量项的形状变化；0519 同口径 ablation 补跑完成后会自动替换。

补充图再看 Qwen3.5-9B W4：四格现在也已经补齐为 MSE、Overlap、Overlap+Head Focus、Overlap+Head Focus+Peak，可直接和 8B 按同一口径对照。

![Qwen3.5-9B W4 ablation overlap](figures/qwen35_9b/bit4/average_overlap.png)

## 当前进度

lm-eval 精度分数只有在每个顶层任务完成并写入 JSON 后才填表；截至本次生成，尚未落盘的单元继续显示为“待补”。

| 模型 | Bit | FP | MSE | Overlap+Head+Peak | 表格已填 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | W4 | 6/6 | 6/6 | 6/6 | 18/18 | 六任务已完成 |
| Qwen3.5-9B | W4 | 6/6 | 4/6 | 4/6 | 14/18 | bit 评测进行中（MSE 4/6，新方法 4/6） |

## 未完成缺口

下表直接列出每个模型/bit/方法当前还缺哪些顶层任务，用于补跑和收集时快速定位剩余空格。

| 模型 | Bit | 方法 | 未完成任务 | 已完成 |
| --- | --- | --- | --- | --- |
| Qwen3-8B | W4 | FP | 全部完成 | 6/6 |
| Qwen3-8B | W4 | MSE | 全部完成 | 6/6 |
| Qwen3-8B | W4 | Overlap+Head+Peak | 全部完成 | 6/6 |
| Qwen3.5-9B | W4 | FP | 全部完成 | 6/6 |
| Qwen3.5-9B | W4 | MSE | AGIEval、BBH | 4/6 |
| Qwen3.5-9B | W4 | Overlap+Head+Peak | AGIEval、BBH | 4/6 |

## 已完成输出分布分析

下表来自每组已完成的 probe prompt 输出分布 overlap 摘要，不是六任务 lm-eval 精度。它可用于先判断新目标相对 MSE 是否改善了最终输出分布重叠。

| 模型 | Bit | MSE overlap | 新方法 overlap | Δ overlap |
| --- | --- | --- | --- | --- |
| Qwen3-8B | W4 | 0.8768 | 0.9269 | 0.0501 |
| Qwen3.5-9B | W4 | 0.8955 | 0.8954 | -0.0001 |

## 结果表格

### Qwen3-8B W4

| 数据集 | FP | MSE | Overlap+Head+Peak |
| --- | --- | --- | --- |
| AGIEval | 0.5682 | 0.5565 | 0.5506 |
| MMLU | 0.7295 | 0.7219 | 0.7104 |
| GSM8K | 0.8764 | 0.8726 | 0.8681 |
| BBH | 0.7968 | 0.7776 | 0.7268 |
| TruthfulQA MC2 | 0.5441 | 0.5412 | 0.5385 |
| ARC Challenge | 0.5640 | 0.5768 | 0.5384 |

六任务平均：FP 0.6798，MSE 0.6744，Overlap+Head+Peak 0.6554，相对 MSE -0.0190。

### Qwen3.5-9B W4

| 数据集 | FP | MSE | Overlap+Head+Peak |
| --- | --- | --- | --- |
| AGIEval | 0.4919 | 待补 | 待补 |
| MMLU | 0.7872 | 0.7507 | 0.7507 |
| GSM8K | 0.8666 | 0.7771 | 0.7726 |
| BBH | 0.7773 | 待补 | 待补 |
| TruthfulQA MC2 | 0.5367 | 0.5397 | 0.5397 |
| ARC Challenge | 0.5580 | 0.5452 | 0.5452 |

已完成 4/6 个任务平均：FP 0.6871，MSE 0.6532，Overlap+Head+Peak 0.6520，相对 MSE -0.0011。

## 实验结论

已完成 1/2 组完整评测；完成组的 Overlap+Head+Peak 相对 MSE 平均变化为 -0.0190，其中 0/1 组均值优于 MSE。
当前最明显收益出现在 Qwen3-8B W4：六任务均值相对 MSE -0.0190，任务胜负为 0 胜/6 负/0 平。
当前最弱组是 Qwen3-8B W4：六任务均值相对 MSE -0.0190。

| 模型 | Bit | MSE均值 | Overlap+Head+Peak均值 | 相对MSE | 胜/负/平 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | W4 | 0.6744 | 0.6554 | -0.0190 | 0/6/0 |

## 待观察点

1. 如果新目标在 W4 上稳定优于 MSE，说明 overlap 系目标确实能把最终输出分布优势转化成更稳定的下游收益。
2. 如果 TruthfulQA MC2 或 ARC Challenge 收益明显，说明头部分布质量和异常波峰抑制对选择题式评测更敏感。
3. 如果某个模型在 W4 上仍然不如 MSE，下一步优先检查 block weight 上限和 head-focus / peak 项的权重比例。

