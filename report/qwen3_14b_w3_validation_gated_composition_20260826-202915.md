# Qwen3-14B W3A16/G128 验证约束块组合正式实验报告

## 1. 实验目的

验证“全块量化候选并不稳定，但其中可能包含局部有益块”这一假设，并检验验证集约束的反事实块组合能否在不提高平均位宽、不更新参数且不使用测试指标选模的条件下，同时超过完整预算 AutoRound 的 WikiText-2 PPL 和六任务宏平均准确率。

## 2. Motivation

Qwen3-14B 的配对实验表明，本文全块候选相对 AutoRound 的 PPL 退化 1.2659%，六任务宏平均下降 0.1612 个百分点；但 HellaSwag 和 LAMBADA 分别提高 0.1792 和 0.6404 个百分点。这种“整体退化、局部受益”现象说明候选量化器不是全局一致地更差，而是不同块的量化码变化产生异质性的误差传播结果。

传统做法只有两个极端：保留整个 AutoRound 模型，或接受整个新候选。二者都忽略了量化模型天然具有块可组合结构。更合理的目标是把强基线当作安全锚点，将候选块视为反事实动作，并在独立验证前缀上判断每个动作是否同时改善语言建模风险与全精度教师决策保真度。

## 3. 方法

令 $q_A$ 为完整预算 AutoRound 锚点，$q_C^{(l)}$ 为本文候选的第 $l$ 个量化块，$q_S$ 为当前已经接受若干替换后的模型。对每个块构造反事实模型

$$q_{S\leftarrow C_l}=q_S\setminus q_S^{(l)}\cup q_C^{(l)}.$$

在 WikiText-2 validation 的 32×2048 个 token 片段上，只有下列三个条件同时满足时才接受该块：

$$\mathcal L_{\mathrm{NLL}}(q_{S\leftarrow C_l})
\leq \mathcal L_{\mathrm{NLL}}(q_S)-10^{-5},$$

$$\mathcal V_{\mathrm{margin}}(q_{S\leftarrow C_l},q_F)
\leq \mathcal V_{\mathrm{margin}}(q_S,q_F),$$

$$C_{\mathrm{flip}}(q_{S\leftarrow C_l},q_F)
\leq C_{\mathrm{flip}}(q_S,q_F),$$

其中 $q_F$ 是 BF16 全精度模型，$\mathcal V_{\mathrm{margin}}$ 衡量量化模型对教师 top-1/top-2 决策间隔的侵蚀，$C_{\mathrm{flip}}$ 统计教师高置信 token 上的 top-1 翻转。三个约束采用 Pareto 可行域而非经验加权和，因此不需要为不同模型重新调节损失权重。

为降低贪心顺序偏差，分别执行从浅到深和从深到浅的条件扫描；在完全不读取 test PPL 或下游任务结果的前提下，以 validation NLL 更低的安全方向冻结最终模型。若没有块满足条件，算法返回原始 AutoRound 锚点，形成显式的验证集安全回退。

## 4. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-14B，14.7683B 参数，40 层 |
| 锚点 | AutoRound，对称 W3A16/G128，128×2048，200 iterations |
| 候选 | 部署投影约束量化，对称 W3A16/G128，128×2048，200 iterations |
| FP 教师 | Qwen3-14B BF16 |
| 选择集 | WikiText-2 raw validation，32×2048，65,504 个预测 token |
| 选择方向 | 0→39 与 39→0，条件贪心 |
| NLL 接收阈值 | 改善至少 $10^{-5}$ |
| 教师风险容差 | margin regression ≤ 0；confident-flip increase ≤ 0 |
| 测试 PPL | WikiText-2 raw test，sequence length 2048 |
| 下游任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 训练参数 | 0；组合阶段不训练任何参数 |
| 推理额外参数 | 0 |
| 硬件 | 单张 NVIDIA A100-SXM4-80GB |

模型身份、锚点和候选均在实验前冻结；test PPL 与六任务指标只在方向与块集合冻结后计算。

## 5. 选择结果

前向与反向扫描均只接受第 10 个块，最终模型一致，说明该替换不依赖扫描顺序。验证风险变化如下：

| 验证指标 | AutoRound 锚点 | 最终组合 | 变化 |
|---|---:|---:|---:|
| mean NLL↓ | 2.215540 | **2.214982** | -0.000558 |
| validation 相对 PPL↓ | — | **-0.0558%** | 改善 |
| FP top-1 agreement↑ | 84.9292% | **84.9689%** | +0.0397 pp |
| confident flips↓ | 2957 | **2909** | -48 |
| confident-flip rate↓ | 6.0504% | **5.9522%** | -0.0982 pp |
| mean margin violation↓ | 0.539067 | **0.538386** | -0.000681 |

第 10 块同时通过 NLL、教师 margin 和高置信翻转三个零回退门禁；其余 39 个块均被拒绝。

## 6. 完整测试结果

| 方法 | PPL↓ | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 六任务平均↑ | 实际平均位宽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 完整候选 | 9.7960 | 57.4232 | 81.3973 | **76.1303** | **66.5826** | 78.0740 | 72.2968 | 71.9840 | 4.5027 |
| AutoRound 锚点 | 9.6736 | **58.2765** | 81.3973 | 75.9510 | 65.9422 | 78.4548 | 72.8493 | 72.1452 | 4.5027 |
| **验证约束块组合** | **9.6636** | 58.1911 | **81.8182** | 75.9112 | 66.0974 | **78.4548** | **73.1650** | **72.2730** | 4.5027 |

相对 AutoRound，最终组合的 test PPL 降低 0.1031%，六任务宏平均提高 0.1278 个百分点；ARC-E、LAMBADA 和 WinoGrande分别提高 0.4209、0.1552 和 0.3157 个百分点，PIQA 持平，ARC-C 和 HellaSwag分别下降 0.0853 和 0.0398 个百分点。宏平均提升较小且单任务差异大多低于各自标准误，因此应表述为“观测到双指标改善”，不能据此声称统计显著地全面提高所有任务。

## 7. 位宽与资源

| 项目 | 结果 |
|---|---:|
| 算法口径有效平均位宽 | 4.481737 bit/parameter |
| 实际打包平均位宽 | 4.502705 bit/parameter |
| 打包 payload | 7.7413 GiB |
| 相对锚点额外推理参数 | 0 |
| 相对锚点额外推理计算 | 0 |
| 组合阶段训练参数 | 0 |
| 选择与完整评测总墙钟时间 | 9395.28 s（约 2 h 37 min） |

最终模型只离线替换一个同格式量化块，因此位宽、内存布局和推理算子与 AutoRound 锚点保持一致。

## 8. 结论

该实验首次在 Qwen3-14B 上证明：全块候选虽然显著劣于 AutoRound，但验证集约束的反事实组合可以从中识别一个稳定有益块，并在完全相同的 4.5027-bit 打包预算下同时降低 test PPL、提高六任务宏平均。它比“统一调节 clipping/scale”更接近可投稿的方法创新，因为核心对象是离散量化策略的条件组合与教师决策安全域，而不是经验超参数扫描。

这仍不是充分的 SOTA 结论：还需补齐 GPTQ、OmniQuant、TesseraQ 等同位宽基线，并在 Qwen3-4B/8B/32B 与 Llama 模型上验证跨规模一致性。当前 14B 结果可作为 V10 的正向主表条目和方法机制证据。

## 9. 原始证据

- 结果目录：`code/research_propagation/results/qwen3_14b_w3_full_budget_pareto_bihcba_20260825/`
- 实验协议：`run_protocol.json`
- 前向/反向选择：`conditional_forward_selection.json`、`conditional_reverse_selection.json`
- 冻结决策：`frozen_direction_choice.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`
- 有效位宽：`effective_bitwidth.json`
