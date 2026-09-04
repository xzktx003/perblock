# Llama-3-70B W3 AutoRound 失效机制审计

- 时间：2026-09-04 12:37:04 CST
- 状态：完成
- 结论强度：机制排除证据充分；尚不能外推到其他 AutoRound 版本、位宽或模型

## 1. 实验目的

在相同 W3A16、group size 128 与端到端平均位宽口径下，回答以下问题：

1. Llama-3-70B 上 AutoRound 的异常质量是否来自 W3 packed checkpoint 的位布局错误；
2. 异常是否由本仓库对 AutoRound 优化步骤的审计 hook 引入；
3. 局部逐块重构损失下降，是否足以推出完整部署模型质量改善；
4. 在开始下一轮昂贵实验前，应当设置什么可审计的提前熔断条件。

本报告研究的是官方 Meta Llama 3 70B checkpoint，而不是 Llama-3.1-70B。模型身份审计记录为 70.553706496B 个存储参数、80 个 Transformer 块、hidden size 8192、intermediate size 28672。

## 2. 实验原理

设第 (l) 个量化块的局部部署误差为 (e_l)，末端隐状态扰动的一阶近似为

\[
\Delta h_L \approx \sum_l J_{l\rightarrow L}e_l.
\]

逐块 MSE 只约束 \(\lVert e_l\rVert\)，既不约束下游传播增益 \(\lVert J_{l\rightarrow L}\rVert\)，也不约束不同块误差在末端空间中的相长。因而“每个块的局部 loss 均下降”与“完整模型 PPL/任务准确率改善”是两个不同命题。

为定位异常，本实验采用逐层反事实排除：

- **打包实现反事实**：不改量化值，只比较 pack 前 QDQ 输出与 pack 后反量化输出；
- **优化器反事实**：保持相同模型、位宽、group size、打包与加载链路，把 200 步学习替换为纯 RTN；
- **仓库 hook 反事实**：绕过 `quantize_consumer_projected.py`，直接调用未打补丁的 AutoRound API；
- **公共强基线**：使用相同 128×2048 校准预算的 GPTQModel-v7，判断异常是否属于模型本身不可量化。

只有当 packing、模型固有难度与本仓库 hook 都被排除后，才把原因定位到该版本 AutoRound 的 W3 学习轨迹，而不是凭单次坏结果归因。

## 3. 实验配置

### 3.1 公共设置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/llama3-70b-hf`，Meta Llama 3 70B |
| 权重量化 | 对称整数 W3A16，group size 128 |
| 校准集 | `NeelNanda/pile-10k` |
| 校准预算 | 128 条 × 2048 token |
| PPL | WikiText-2 raw test，sequence length 2048，141 段 |
| 准确率 | ARC-C、ARC-E、HellaSwag 报 `acc_norm`；LAMBADA、PIQA、WinoGrande 报 `acc` |
| 硬件 | 单张 NVIDIA A100-SXM4-80GB |
| AutoRound | 本地 0.12.0 代码；每块 200 次更新；batch size 8；low-GPU-memory |
| GPTQ | GPTQModel 7.0.0；desc_act、true_sequential、static_groups；batch size 1 |
| 运行精度 | BF16；packed code 为 INT32 容器 |

### 3.2 公平位宽口径

算法平均位宽计入 W3 code、FP16 group scale 与未量化 BF16 参数；实际平均位宽直接按 safetensors payload 除以原模型逻辑参数量。embedding、lm head、norm、`g_idx` 与 INT32 对齐均计入实际 payload。

### 3.3 主要产物

- 审计 hook AutoRound：`code/research_propagation/results/llama3_70b_w3_autoround_full_128x2048_i200_20260901-113030/`
- 未修改 API 参考：`code/research_propagation/results/llama3_70b_w3_autoround_reference_i200_auto_round_20260904-085841/`
- 纯 RTN 反事实：`code/research_propagation/results/llama3_70b_w3_autoround_rtn_pack_diag_20260904-083955/`
- W3 pack/dequant parity：`code/research_propagation/results/autoround_w3_pack_parity_llama3_70b_20260904.json`
- GPTQ 强基线：`code/research_propagation/results/llama3_70b_w3_gptqmodel_full_128x2048_20260901-013557/`

## 4. 实验步骤

1. 对模型 checkpoint 做参数量、架构和文件完整性审计。
2. 使用仓库审计 hook 运行完整 AutoRound 200-step W3，并完成 PPL、六任务与实际位宽测量。
3. 在 Llama-3-70B 的四种真实线性层形状上，生成同一组 W3 code/scale/zero-point，比较 pack 前 QDQ 与 pack 后反量化输出。
4. 使用相同 AutoRound pack/load 链路运行纯 RTN，完成全量 PPL-2048 与位宽审计。
5. 绕过仓库 hook，按 AutoRound 原生 API 重新运行 200-step 学习，只在 PPL 熔断门前评测，不再浪费六任务计算。
6. 与同校准预算 GPTQModel-v7 的完整结果比较。
7. 所有已完成对照的临时 packed checkpoint 在指标与位宽证据落盘后删除，仅保留日志、JSON 与报告。

## 5. 实验结果

### 5.1 端到端结果

| 方法/反事实 | 学习步数 | PPL↓ | 六任务宏平均↑ | 算法平均 bit | 实际平均 bit | 解释 |
|---|---:|---:|---:|---:|---:|---|
| GPTQModel-v7 | 二阶求解 | **7.5619** | **63.2895%** | 3.5087 | 3.5343 | 模型在同位宽下可正常量化 |
| AutoRound 纯 RTN | 0 | 9.2621 | 未运行 | 3.5087 | 3.5314 | pack/load 链路正常 |
| AutoRound 原生 API | 200 | 6201.4066 | 熔断未运行 | 3.5087 | 3.5314 | 无仓库 hook 仍崩溃 |
| AutoRound + 审计 hook | 200 | 7213.1104 | 33.5623% | 3.5087 | 3.5314 | 完整失败复现 |

审计 hook 运行的逐任务结果为：ARC-C 23.8055%、ARC-E 36.0690%、HellaSwag 27.7634%、LAMBADA 3.9977%、PIQA 57.7258%、WinoGrande 52.0126%。这些数值接近低能力或随机决策区间，与 PPL 7213.11 一致，不是单一任务异常。

### 5.2 局部 loss 与完整质量方向相反

两条 200-step 轨迹均报告局部重构 loss 下降：

- 审计 hook：第 0 块从 0.000512 降至 0.000001，第 79 块从 0.063290 降至 0.034512；
- 原生 API：第 0 块从 0.000512 降至 0.000001，第 79 块从 0.063772 降至 0.034379。

然而完整模型 PPL 分别达到 7213.11 和 6201.41。这个观察比“局部指标与下游指标相关性弱”更强：在实际优化轨迹中，局部目标确实被成功降低，但优化方向没有被完整模型风险所约束，最终跨过部署悬崖。

### 5.3 pack/dequant parity

| Llama-3-70B 线性层形状 | 相对 L2 误差 | 最大绝对误差 | 有限值 | 通过 |
|---|---:|---:|---|---|
| attention 8192→8192 | 3.3580e-4 | 0.03125 | 是 | 是 |
| KV projection 8192→1024 | 3.4186e-4 | 0.015625 | 是 | 是 |
| MLP up 8192→28672 | 3.3848e-4 | 0.03125 | 是 | 是 |
| MLP down 28672→8192 | 3.4064e-4 | 0.06250 | 是 | 是 |

误差量级与 FP16 反量化舍入一致，四种真实形状均通过。结合纯 RTN 的 PPL 9.2621，可排除“W3 位布局整体错误导致所有 checkpoint 损坏”。

### 5.4 运行成本与熔断收益

- 审计 hook AutoRound：量化约 4 小时 26 分；因为旧门禁只检查 PPL 是否有限，错误地把 7213.11 判为通过，六任务又消耗约 64.27 小时，总计约 68.96 小时。
- 原生 API AutoRound：量化约 3 小时 12 分，PPL 后在 12235.9 秒处结束，没有运行六任务。
- 纯 RTN：总计 983.1 秒。

新增 `code/research_propagation/ppl_sanity_gate.py` 强制检查：PPL artifact 必须为 2048 序列、至少一个完整 segment、正且有限，并满足实验前登记的绝对阈值；可选地还能检查相对参考模型退化。该门禁只分配后续计算，不把失败结果改写成有效模型。

## 6. 机制判断

| 假设 | 证据 | 判断 |
|---|---|---|
| Llama-3-70B 天生无法做 W3 | GPTQ 7.5619；RTN 9.2621 | 排除 |
| AutoRound W3 packing 普遍错误 | 四种真实形状 parity 通过；RTN 完整 PPL 正常 | 排除 |
| 本仓库 hook 引入灾难性更新 | 未修改原生 API 仍为 PPL 6201.41 | 排除 |
| 200-step 局部优化轨迹造成全局失稳 | 只改变“是否学习”便从 9.2621 变为 6201.41；局部 loss 同时下降 | 当前最符合证据 |

因此，当前最小且可证伪的结论是：**在本地 AutoRound 0.12.0、Meta Llama 3 70B、对称 W3/G128 和 128×2048 配置下，逐块学习轨迹会产生严重的端到端失稳；该失稳不是 packed W3 格式或仓库 hook 的必要结果。**

这不是“AutoRound 在所有模型上失效”的结论。AutoRound 在 Qwen3-4B/8B/14B/32B 与 Llama-3.1-8B 上已有正常结果；当前官方文档也专门提示 Transformers 中 3-bit 近期可能存在准确率问题并建议使用 `auto_gptq` 格式。格式建议能够提高评测互操作性，但纯 RTN 与 parity 证据表明，它不能解释或自动修复本次学习轨迹的数值崩溃。

## 7. 对论文动机与方法的影响

该结果不应被包装成又一个“调小学习率”的工程故事。它直接强化论文的核心问题：

> 局部可优化，不等于局部更新可组合；真正需要约束的是部署态动作相对强参考解的距离，以及该动作在当前完整模型中的条件风险。

下一轮正式实验据此采用三层保护：

1. 候选生成仍只训练 rounding、clipping 与 scale，冻结原模型权重；
2. 每一步在真实反量化权重空间限制相对参考 QDQ 解的位移，零或非有限 scale 被定义为超出所有有限可信域，并回投到可行参考点；
3. 完整候选只用于提供候选块，最终模型从同位宽 GPTQ 强参考出发做条件风险认证，并保留空集回退。即使所有候选块均失败，最终模型也不会比 GPTQ 参考更差。

第三点是 70B 场景相对 V14 的重要推广：参考模型不再被固定为 AutoRound，而允许使用任意相同 W3 拓扑的强 PTQ checkpoint。论文应把贡献表述为“强参考解上的风险受控组合”，而不是“修复 AutoRound 的一个超参数”。

## 8. 已知限制

1. 原生 API 对照使用本地 AutoRound 0.12.0；尚未在 0.15.0 重新完成 70B 全预算实验。
2. 原生 API 对照在 PPL 熔断后没有运行六任务；其 PPL 已足以判定不应继续消耗计算，但不能据此补写六任务数值。
3. parity 验证的是打包与反量化一致性，不是某个 CUDA W3 kernel 的吞吐或数值一致性。
4. 绝对 PPL 熔断是计算安全门，不是方法的最终选择准则，也不能替代 held-out 条件风险认证。
5. 70B 最终 DPRQ 结果尚未生成；在结果完成前不得声称 70B 超过 GPTQ 或达到普适 SOTA。

## 9. 软件修正与验证

- 回移 AutoRound 官方 PR #1853 的核心 GPTQ-v1 导出路径：使用本地 reference `QuantLinear` packer、显式保存 `g_idx`，并规范对称 zero-point；
- 新增 W3 grouped pack/dequant 数值往返测试；
- 新增 PPL 提前熔断工具与退化候选 scale 的可信域回投；
- 测试：`46 passed`（投影、CLI、PPL gate、W3 export）；额外端到端 Qwen3-0.6B 诊断已用 GPTQModel 7 成功加载标准 W3 checkpoint 并完成全量 PPL-2048。

参考上游变更：AutoRound [PR #1853](https://github.com/intel/auto-round/pull/1853)；GPTQModel 7 支持相关 [PR #1772](https://github.com/intel/auto-round/pull/1772)。
