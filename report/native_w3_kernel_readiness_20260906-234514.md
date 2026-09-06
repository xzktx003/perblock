# 原生 W3 推理内核与系统指标就绪度审计

## 实验目的

判断当前正式 CIRS/DPRQ 结果能否支持原生 W3 端到端加速、吞吐或显存峰值主张，并为后续系统实验冻结一个不会把压缩率、数值质量与内核速度混为一谈的比较协议。

## 实验原理

低比特 checkpoint 的物理存储变小，不自动等价于推理更快。只有当运行时直接在 packed W3 权重上完成乘法或融合反量化，而不是先展开为 BF16/FP16 权重再调用通用矩阵乘，并且与 BF16 和同格式 W3 基线在相同硬件、batch、上下文和生成长度下测量，才能归因端到端延迟与吞吐收益。因此本审计分别核对：正式评测加载器、W3 线性层前向路径、已安装后端及其 3-bit 支持范围。

## 实验配置

- 审计时间：2026-09-06 23:45:14 CST
- 代码提交：`aaa8b08af8c1b74082072727824763a0630ed010`
- GPU：8 × NVIDIA A100-SXM4-80GB
- 驱动：570.158.01
- PyTorch：2.7.0+cu126
- Triton：3.3.0
- GPTQModel：7.0.0
- Transformers：5.7.0.dev0
- 正式样例：Qwen3-32B CIRS，整数 W3A16/G128，实际平均位宽 3.759005 bit/parameter
- 正式质量评测：WikiText-2 raw test，seqlen=2048；六任务为 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande
- 本轮性质：只读系统审计，不运行性能实验，不执行种子消融

## 实验步骤

1. 读取 Qwen3-32B CIRS 正式 PPL 与运行协议，确认实际加载器和后端记录。
2. 检查仓库通用 Torch W3 `QuantLinear.forward` 是否在矩阵乘前展开整数码。
3. 检查 Triton v2、GPTQModel Marlin、IPEX、HPU、ARK 与 vLLM 扩展声明的位宽支持范围。
4. 检查当前 Python 环境中 vLLM、SGLang、ExLLaMAV2、独立 Marlin、Triton 与 GPTQModel 的可用性。
5. 将可支持主张、不可支持主张和未来性能协议分开记录。

## 审计结果

### 1. 正式质量结果没有记录原生 W3 后端

Qwen3-32B CIRS 的正式 PPL 文件记录 `loader="transformers"`、`gptq_backend=null`；已有 GPTQModel 格式对照记录的是 `loader="gptqmodel"`、`gptq_backend="torch"`。这些记录足以复核模型质量与 checkpoint 可加载性，但不能证明使用了专门的 W3 GEMM 内核。

### 2. 当前通用 Torch W3 路径是“解包后矩阵乘”

`code/auto_round_extension/torch/qlinear_torch.py` 的 3-bit 分支先用位移和掩码把 `qweight` 与 `qzeros` 展开，再按 group 应用 scale/zero-point，生成与输入相同浮点 dtype 的 `weights`，最后执行 `torch.matmul(x, weights)`。该路径保留 packed checkpoint 的磁盘负载，却会在前向中物化浮点权重；它不是原生 packed-W3 GEMM。

### 3. 仓库内已检查的高性能后端不覆盖 W3

- Triton v2 `QuantLinear` 只接受 2、4、8 bit，而且其注释说明该版本也先调用反量化 kernel、再用 `torch.matmul`。
- GPTQModel Marlin 的 `SUPPORTS_BITS` 为 `[4, 8]`，没有 3-bit 类型映射。
- IPEX、HPU、ARK 与当前 vLLM 扩展的相应路径也没有形成一条已验证的 CUDA W3 融合执行链。
- 当前环境可导入 Triton 与 GPTQModel，但不能导入 vLLM、SGLang、ExLLaMAV2 或独立 Marlin 包。仅“安装了 Triton”不构成 W3 内核可用证据。

### 4. 当前可以与不可以支持的论文主张

可以支持：

- 最终 checkpoint 的实际 payload、平均位宽和量化元数据开销；
- 在相同或接近实际平均位宽下的 PPL 与六任务质量 Pareto；
- CIRS 不增加在线参数、路由分支或 token 级算法步骤。

不可以支持：

- 相对 BF16、AWQ、GPTQ、AutoRound 或 TesseraQ 的端到端延迟加速比；
- 原生 W3 prefill/decode 吞吐；
- 由平均位宽直接推算的显存峰值、能耗或带宽收益。

V19 已按此边界表述：研究对象是相同存储预算下的质量，而不是未经测量的 kernel 加速，并在局限性中明确缺少 native W3 prefill/decode 数据。

## 后续系统实验的冻结协议

只有在新增或接入经过数值一致性验证的 packed-W3 GEMM 后，才启动系统实验，并在运行前固定以下条件：

1. 对 CIRS 与每个 W3 基线使用同一种 packing format 和同一个执行内核；BF16 作为独立上界，不允许基线走更快的专用内核而本文走 Torch 解包路径。
2. 分开测量 prefill 与 decode；至少报告 batch size、输入长度、输出长度、KV-cache dtype、张量并行度和 GPU 数量。
3. 先 warm-up，再记录中位数和尾延迟；吞吐同时报告 token/s 与请求/s，并记录 CUDA 同步位置。
4. 使用实际保存的单一 checkpoint，记录运行时选择的量化层类与后端；不得只依据配置文件中的 `bits=3` 推断内核类型。
5. 同时报告磁盘 payload、加载后静态显存、峰值显存和质量回归，避免用任一代理替代完整系统证据。
6. 在计时前完成层级数值一致性与端到端 PPL 复核；若内核改变数值语义，性能结果不得与当前质量表直接拼接。

## 结论

本轮作出 no-go 决策：不运行一个注定由 Torch 解包路径主导、且无法归因到原生 W3 内核的“速度实验”。当前论文的压缩质量、实际位宽与存储 Pareto 主张有效，native W3 延迟、吞吐、峰值显存和能耗仍是明确的未验证边界。该结论避免把工程运行时间伪装成方法贡献，也为未来内核到位后的公平系统比较保留了预先冻结的协议。
