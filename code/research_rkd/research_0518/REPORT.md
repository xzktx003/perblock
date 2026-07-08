# AutoRound 输出分布重叠优化报告

## 当前结论

本轮实验的核心问题是：量化误差是否主要来自输出分布头部高分 token 的错位，以及加强这部分重叠面积是否能稳定减少误差。

当前 hard-task 测试集共 6 个：AGIEval、MMLU、GSM8K、BBH、TruthfulQA MC2、ARC Challenge。后台评测仍在运行，当前尚未有 hard-task `eval.json` 正式落盘，因此下方任务表先留空，等后台实验结束后直接填充。

目前已经完成的分布层观察表明：W4 上加入 head-focus 辅助 loss 后，平均 overlap 从 0.7544 提升到 0.8581，head-focus overlap 从 0.7432 提升到 0.9382，top-1 match 从 75% 回到 100%。这说明在 W4 这一档，显式优化头部高分 token 的重叠面积是有必要继续验证的。

## 方法

原始 AutoRound 的逐 block 优化目标主要约束隐藏状态误差。我们这轮改成在每个 block 输出后接入最终 RMSNorm 和 LM head，将 block 输出投影到 next-token 分布，再比较 FP 模型和量化模型的输出分布重叠面积。

基础输出分布重叠目标为：

$$
O_K(p_b, q_b) = \sum_{i=1}^{K} \min(p_{b,(i)}, q_{b,(i)}) + \min(\tau_b^{fp}, \tau_b^q)
$$

其中 $p_b$ 是 FP block 输出经 RMSNorm + LM head 后得到的概率分布，$q_b$ 是量化 block 的对应分布，$i$ 按 FP 概率从高到低排序，$K=64$，$\tau$ 表示 top-k 外的尾部概率质量。

加权正则版本为：

$$
L_b = \alpha_b \cdot (1 - O_K(p_b, q_b)) + \lambda \cdot \operatorname{MSE}(h_b^{fp}, h_b^q)
$$

其中 $\alpha_b$ 来自前一轮 per-block 分布重叠诊断，用于放大敏感 block 的 loss；$\lambda=0.01$ 是隐藏状态 MSE anchor，用来防止只追逐输出分布头部而破坏 hidden-state 几何结构。

## 为什么需要 Head-Focus

之前的图把很多低概率 token 一起画出来，横轴很长，真正决定 next-token 误差的头部高分区域被压扁了。tail 部分虽然占了很多横向长度，但概率质量很小；如果只看原图，很容易低估头部错位带来的损失。

因此报告中加入 head-focus 视角：只取 FP 排名前 100 个 token，并使用显示温度 $\tau_{vis}=0.35$ 重新归一化，让高分区域的重叠面积变得可见：

$$
\tilde{p}_{(i)} = \frac{\mathbf{1}[i \le 100] p_{(i)}^{1/\tau_{vis}}}{\sum_{j=1}^{100} p_{(j)}^{1/\tau_{vis}}}, \qquad
\tilde{q}_{(i)} = \frac{\mathbf{1}[i \le 100] q_{(i)}^{1/\tau_{vis}}}{\sum_{j=1}^{100} q_{(j)}^{1/\tau_{vis}}}
$$

这个显示变换本身不改变主实验指标，只用于判断头部高分 token 的重叠改善是否真实存在。

在 W4 上，我进一步加了一个只用于消融的 head-focus loss：

$$
L_b^{head} = L_b + \gamma \cdot \left(1 - \widetilde{O}_{100}(\tilde{p}_b, \tilde{q}_b)\right)
$$

其中 $\gamma=0.2$，head-focus top-k 为 100，head-focus temperature 为 0.35。这个 ablation 只在 W4 上跑，用来验证“强化头部高分 token 重叠面积”是否能带来真实任务收益，而不是只让图更好看。

## 示例图

### 原始长轴重叠图

![原始输出分布重叠示例](figures/bit4/01_math_speed.png)

这张图保留旧的长 rank 视角。它能看到整体分布曲线，但头部高分 token 的重叠区域并不突出。

### Head-Focus 重叠图

![Head-Focus 输出分布重叠示例](weighted_reg_hard/figures/head_focus_demo_bit4_real/01_math_speed.png)

这张图使用相同 prompt，但把前 100 个 FP 高分 token 单独放大。以 `math_speed` 为例，plain dist_overlap 的 head-focus overlap 为 0.2340，weighted+reg 为 0.3839；加入 head-focus loss 的 W4 ablation 在完整 probe 集上进一步把 head-focus overlap 提升到 0.9382。

## 分布层重点结果

- W2：weighted+reg 相比 plain dist_overlap 只有小幅改善，mean overlap 从 0.2074 到 0.2170，top-1 match 仍为 25%。
- W3：weighted+reg 反而下降，mean overlap 从 0.7736 到 0.5840，top-1 match 从 75% 降到 50%。这说明当前权重和正则在 W3 上不稳定。
- W4：weighted+reg 有改善，mean overlap 从 0.7174 到 0.7544，head-focus overlap 从 0.6094 到 0.7432，top-1 match 从 50% 到 75%。
- W4 + head-focus ablation：mean overlap 到 0.8581，head-focus overlap 到 0.9382，top-1 match 到 100%。这是目前最强的分布层结果，等待 hard-task 分数验证。

## Hard-Task 结果

说明：每张表都包含 6 个完整测试集。当前后台评测尚未落盘，因此表格先留空。

### W2

| 数据集 | FP | W2 MSE | W2 dist_overlap | W2 weighted+reg | weighted+reg - MSE |
| --- | --- | --- | --- | --- | --- |
| AGIEval |  |  |  |  |  |
| MMLU |  |  |  |  |  |
| GSM8K |  |  |  |  |  |
| BBH |  |  |  |  |  |
| TruthfulQA MC2 |  |  |  |  |  |
| ARC Challenge |  |  |  |  |  |

### W3

| 数据集 | FP | W3 MSE | W3 dist_overlap | W3 weighted+reg | weighted+reg - MSE |
| --- | --- | --- | --- | --- | --- |
| AGIEval |  |  |  |  |  |
| MMLU |  |  |  |  |  |
| GSM8K |  |  |  |  |  |
| BBH |  |  |  |  |  |
| TruthfulQA MC2 |  |  |  |  |  |
| ARC Challenge |  |  |  |  |  |

### W4

| 数据集 | FP | W4 MSE | W4 dist_overlap | W4 weighted+reg | weighted+reg - MSE |
| --- | --- | --- | --- | --- | --- |
| AGIEval |  |  |  |  |  |
| MMLU |  |  |  |  |  |
| GSM8K |  |  |  |  |  |
| BBH |  |  |  |  |  |
| TruthfulQA MC2 |  |  |  |  |  |
| ARC Challenge |  |  |  |  |  |

### W4 Head-Focus Ablation

| 数据集 | FP | W4 weighted+reg | W4 weighted+reg+head-focus | head-focus - weighted+reg |
| --- | --- | --- | --- | --- |
| AGIEval |  |  |  |  |
| MMLU |  |  |  |  |
| GSM8K |  |  |  |  |
| BBH |  |  |  |  |
| TruthfulQA MC2 |  |  |  |  |
| ARC Challenge |  |  |  |  |

## 后续填充规则

后台实验完成后，只需要读取以下文件填表：

- `weighted_reg_hard/results/bit2/eval.json`
- `weighted_reg_hard/results/bit3/eval.json`
- `weighted_reg_hard/results/bit4/eval.json`
- `weighted_reg_hard/results/bit4/eval_head_focus_ablation.json`

如果 W4 head-focus ablation 在任务分数上也优于 weighted+reg，则说明头部高分 token 的重叠面积不仅是更清晰的诊断指标，也可能是更有效的优化目标。反之，如果分布层提升但任务分数不涨，则 head-focus 更适合作为可视化和诊断工具，而不是默认训练目标。