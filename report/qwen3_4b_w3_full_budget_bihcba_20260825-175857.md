# Qwen3-4B W3 双锚条件块投影完整实验报告

时间：2026-08-25 17:58:57 CST

## 1. 实验目的

完整预算 AutoRound/MSE 的整体质量显著高于完整预算 QDQ-Trust，但二者优化目标不同：前者偏向块响应重构，后者偏向末端词表行为与部署位移控制。本实验检验两类解是否包含互补的块级量化方案，而不是继续把一个全局 checkpoint 强行作为另一个的替代品。

具体地，以完整预算 AutoRound 为重构锚点，以完整预算 QDQ-Trust 为行为候选，在 held-out WikiText-2 validation 上逐块测量完整模型 NLL 条件边际；分别运行前向和反向确定性遍历，只依据 validation NLL 冻结方向，然后打开 test PPL 与六项下游任务。

本实验不重新训练模型、不做随机种子消融。选择与评测严格在单张可见 GPU 上顺序执行。

## 2. 实验原理

设重构锚点为 $M^A$，行为候选为 $M^C$，decoder block 集合为 $\{1,\ldots,L\}$。对当前已接受模型 $M_S$ 和候选块 $l$，定义 held-out 条件价值

\[
\Delta_l(S)=\mathcal L_{\mathrm{val}}(M_S)-
\mathcal L_{\mathrm{val}}(M_{S\cup\{l\}}).
\]

仅当 $\Delta_l(S)\ge 10^{-5}$ 时才接收候选块。该准则评估的是**完整模型中的条件边际**，而非块自身的局部重构误差。前向与反向遍历产生两个确定性组合，最终选择 validation NLL 较低者；test 与任务标签不参与方向选择。

本实验可解释为双锚条件块投影：AutoRound 给出低重构风险可行点，QDQ 给出行为方向候选，held-out 反事实准则把后者稀疏投影到不会增加目标域 NLL 的块组合。最终模型仍是标准 packed W3 权重，不增加 adapter、路由器或推理分支。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507 |
| 量化格式 | symmetric integer W3A16，group size 128 |
| 重构锚点 | 完整预算 AutoRound：128×2048，200 iterations |
| 行为候选 | 完整预算 QDQ-Trust：128×2048，200 iterations |
| 选择数据 | WikiText-2 raw validation，32×2048 |
| 选择 token | 65,504 个预测 token；前向与反向各访问一次 |
| 接收阈值 | NLL improvement $\ge 10^{-5}$ |
| 方向 | `conditional_forward` 与 `conditional_reverse` |
| 冻结规则 | 选择 validation final NLL 较低的方向；test 未打开 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测 | batch size 8，bfloat16，lm-evaluation-harness 0.4.4 |
| 可训练参数 | 0（复用冻结 checkpoint） |
| 额外推理参数/分支 | 0 / 0 |
| GPU | 物理 GPU 0，NVIDIA A100-SXM4-80GB；严格单卡顺序运行 |

## 4. 实验步骤

1. 加载完整预算 AutoRound 锚点与完整预算 QDQ 候选。
2. 在相同 32×2048 validation segments 上执行前向条件选择。
3. 从原始锚点重新开始，在完全相同数据上执行反向条件选择。
4. 比较两个方向的最终 validation NLL；前向更低，因此冻结前向组合。
5. 在方向和接受块集合冻结后，运行完整 WikiText-2 test PPL。
6. 运行规定的六项完整 lm-eval 任务。
7. 与两个父 checkpoint、OmniQuant 和此前小预算 Bi-HCBA 比较。

## 5. 选择结果

锚点初始 validation NLL 为 2.428181。

| 方向 | 最终 validation NLL↓ | 相对 validation PPL 改善↑ | 接受块数 | 耗时 |
|---|---:|---:|---:|---:|
| **前向** | **2.386828** | **4.0509%** | 8 | 397.25 秒 |
| 反向 | 2.389171 | 3.8259% | 11 | 396.87 秒 |

冻结选择为前向，接受块集合为：

```text
[3, 4, 7, 9, 10, 17, 30, 35]
```

仅 8/36 个 QDQ 候选块被接收，而完整 QDQ checkpoint 自身明显差于 AutoRound。这构成关键机制证据：行为候选不是全局更好的替代模型，但其中存在少量能在强重构锚点上提供正条件价值的块。

块 35 的条件 NLL 改善为 0.013195，是最大单块收益；块 10 为 0.008003；其余多数中后层候选为负。该分布否定“简单替换最后若干层”或“QDQ 全局更优”的解释。

## 6. 完整结果

### 6.1 PPL 与六任务宏平均

| 方法 | WikiText-2 PPL↓ | 六任务宏平均↑ |
|---|---:|---:|
| LightCompress OmniQuant | 12.3398 | 63.49% |
| QDQ-Trust（小预算） | 12.2790 | 64.28% |
| 小预算 QDQ + Bi-HCBA | 11.9767 | 64.47% |
| 完整预算 QDQ | 12.6550 | 64.32% |
| 完整预算 AutoRound | 12.0977 | 65.13% |
| **双锚条件块投影（本实验）** | **11.6873** | **65.45%** |

相对完整预算 AutoRound：

- test PPL 从 12.0977 降至 11.6873，改善 **3.39%**；
- 六任务宏平均从 65.13% 提升至 65.45%，提高 **0.32 个百分点**；
- 在不增加任何推理参数的前提下，同时改进语言模型风险与平均下游能力。

相对完整 QDQ：PPL 改善 7.65%，六任务宏平均提高 1.13 个百分点。这说明收益来自条件组合，而不是父候选自身的质量。

### 6.2 六项任务明细

| 任务 | 完整 AutoRound | 双锚条件块投影 | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | **53.24%** | 53.16% | -0.09 |
| ARC-Easy | **76.89%** | 76.56% | -0.34 |
| HellaSwag | **64.65%** | 64.34% | -0.31 |
| LAMBADA | 56.05% | **58.10%** | **+2.06** |
| PIQA | 74.05% | **74.48%** | +0.44 |
| WinoGrande | 65.90% | **66.06%** | +0.16 |
| **宏平均** | 65.13% | **65.45%** | **+0.32** |

本方法为 3 胜 3 负，并非逐任务支配。宏平均正收益主要由 LAMBADA 的 2.06 个百分点提升驱动；ARC-C、ARC-E 和 HellaSwag 的回退都小于 0.34 个百分点。论文必须同时报告这些单项回退，不能只写平均数。

## 7. 方法意义与边界

该结果首次在本仓库的强同格式基线之上形成完整正证据：同一 Qwen3-4B W3A16/G128 设置下，PPL 与六任务宏平均都超过完整预算 AutoRound，并且也超过公开 Qwen3 兼容 OmniQuant。更重要的是，它把此前分散的三个发现统一起来：

1. **局部重构锚点有效**：完整 AutoRound 是强父模型，不能被弱预算对照替代；
2. **行为候选具有异质块价值**：完整 QDQ 全局失败，但少量块仍提供正完整模型边际；
3. **块交互必须条件评估**：前向与反向接受集合不同，方向只能在 held-out 风险上冻结。

这比“单独使用 QDQ”更适合作为新主方法雏形，可暂命名为 **Dual-Anchor Counterfactual Quantization Projection（DACQP）**。其主张应限定为：在重构解与行为解之间进行 held-out、块级、条件组合，可把一个全局较差的行为候选稀疏投影到强重构锚点上，并在零推理开销下改善两类总体指标。

当前仍不能宣称广义 SOTA，原因是：

- 完整正结果目前只有 Qwen3-4B；
- 六任务提升为平均提升而非逐项支配；
- 方法需要生成两个父 checkpoint，并额外进行两次 validation 遍历，训练/选择成本高于单次 AutoRound；
- 还需与 TesseraQ、AWQ 及跨模型规模的完整预算结果比较。

下一步优先级应是 Qwen3-8B 的同协议复现；若跨规模仍同时改善 PPL 与宏平均，再扩展到 Llama 3.1-8B。14B/32B/70B 应放在方法稳定之后顺序执行。

## 8. 证据位置

- 运行脚本：`code/research_propagation/run_full_budget_bihcba_qwen3_4b_w3_20260825.sh`
- 结果目录：`code/research_propagation/results/qwen3_4b_w3_full_budget_bihcba_20260825/`
- 前向选择：`conditional_forward_selection.json`
- 反向选择：`conditional_reverse_selection.json`
- 冻结方向：`frozen_direction_choice.json`
- 冻结 test PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- 最终 checkpoint：`conditional_forward/`

终端返回码为 0；六任务结果记录 `completed_tasks=6`、`complete=true`。
