# Qwen3-4B W3A16/G128 有效平均位宽审计报告

## 1. 实验目的

补齐 Qwen3-4B 完整预算 AutoRound 与本文同格式组合的端到端平均位宽证据，避免把名义 W3 错写为全模型平均 3 bit，并为 V10 与 OmniQuant 的同位宽比较提供统一口径。

## 2. 实验原理

算法口径同时统计 3-bit 量化 Linear code、每组 FP16 scale、BF16 未量化参数以及可选 zero-point。实际口径直接读取 AutoRound packed safetensors 中每个张量的 dtype 与 shape，累计 BF16、FP16 和 INT32 payload。本文组合只替换同格式量化块，因此与 AutoRound 的 packed 布局和平均位宽相同。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 锚点 | Qwen3-4B 完整预算 AutoRound W3A16/G128 |
| 权重量化 | symmetric integer W3，group size 128 |
| scale | FP16，每组 16 bit |
| 未量化参数 | BF16，16 bit |
| packed checkpoint | `code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model` |
| 审计工具 | `code/public_baselines/audit_effective_bitwidth.py` |
| 计算设备 | CPU；未运行 GPU 推理 |

## 4. 实验步骤

1. 从全精度 safetensors 元数据读取全部逻辑参数形状。
2. 按 Transformer Linear 名称规则识别量化矩阵。
3. 计算 3-bit code、FP16 scale 和 BF16 残余参数的算法位宽。
4. 从 packed checkpoint 读取各张量 dtype，累计实际 payload。
5. 以全模型逻辑参数数为分母计算平均 bit/parameter。

## 5. 实验结果

| 项目 | 结果 |
|---|---:|
| 全模型逻辑参数 | 4,022,468,096 |
| 量化 Linear 参数 | 3,633,315,840 |
| 量化参数占比 | 90.3255% |
| 量化矩阵数 | 252 |
| group 数 | 28,385,280 |
| 算法口径平均位宽 | 4.370587 bit/parameter |
| 实际 packed 平均位宽 | **4.391757 bit/parameter** |
| 实际 packed payload | 2.056559 GiB |
| 相对 BF16 压缩率（算法口径） | 3.6608× |

实际 payload 中 BF16 参数占 6,226,436,096 bit，INT32 packed code/qzeros 占 10,985,103,360 bit，FP16 scale 占 454,164,480 bit。实际口径比算法口径高 0.02117 bit/parameter，来自当前导出布局中的整数物理对齐与 qzeros payload。

## 6. 结论

Qwen3-4B 的真实端到端平均位宽是 4.3918 bit/parameter，而不是 3 bit。DPRQ 只在 AutoRound 与候选之间离线替换同格式块，因此与 AutoRound 使用完全相同的 4.3918-bit packed 预算。LightCompress OmniQuant 的非对称 W3 理论 zero-point 开销与当前 AutoRound 的实际 qzeros/对齐开销处于同一位宽档，V10 可在明确“实际/等价”口径后进行同平均位宽质量比较。

## 7. 原始证据

- 审计 JSON：`code/public_baselines/results/effective_bitwidth_qwen3_4b_20260827/autoround.json`
- 审计实现：`code/public_baselines/audit_effective_bitwidth.py`
- AutoRound 正式报告：`report/qwen3_4b_w3_full_budget_autoround_20260825-154953.md`
