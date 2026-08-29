# Qwen3-14B TesseraQ 原生 W3 部署投影正式实验报告

## 1. 实验目的

Qwen3-14B TesseraQ 的公开 LightCompress 结果此前来自 BF16 fake-dequantized checkpoint。它证明算法质量，但不能直接证明真实 packed payload、zero-point 编码和重新加载后的部署质量。实验目标是把 TesseraQ 的离散 W3 解投影到可重新加载的原生 packed 格式，并回答：

1. zero-point 取值覆盖 0–7 时，能否无歧义地保存全部非对称 W3 码？
2. BF16 优化缓冲转成部署 FP16 scale 时，怎样避免重新舍入造成的额外漂移？
3. packed 模型的 PPL、六任务准确率和真实 payload 是否保留 fake TesseraQ 的优势？

## 2. 实验原理

### 2.1 固定离散码

LightCompress checkpoint 保存每个量化 Linear 的 `buf_scales`、`buf_zeros`、`buf_output_scale_factor` 和 fake QDQ 权重。首先按 TesseraQ 的 rectified-sigmoid 公式恢复有效 scale，并由 fake 权重恢复一次整数码：

\[
c=\operatorname{round}(w/s+z),\qquad c\in\{0,\ldots,7\}.
\]

后续部署投影始终冻结整数码与 zero-point，不重新搜索 rounding。

### 2.2 闭式 FP16 scale 投影

直接把 BF16 优化 scale 转为 FP16 会产生额外 QDQ 漂移。固定整数码后，每组部署 scale 有闭式最小二乘解：

\[
s_g^*=\frac{\sum_i(c_i-z_g)w_i}{\sum_i(c_i-z_g)^2}.
\]

随后把 `s_g*` 投影到 FP16 scale 网格，并用固定码重建部署权重。该步骤不使用校准数据、不训练权重，也不改变 W3 code。

### 2.3 原生 zero-point 格式

正式 checkpoint 使用 AutoRound 原生 `packing_format=auto_round`，直接保存 0–7 zero-point。没有使用 GPTQ-v1 的 `zero-1` 编码，因为 TesseraQ 中存在 139,297 个 `zero=0` group；后者会把 zero=0 环绕为 8，无法保持原解。

## 3. 实验配置

- 模型：Qwen3-14B，40 个 Transformer block，约 14.768B 逻辑参数。
- 源 checkpoint：LightCompress TesseraQ asymmetric W3A16/G128 fake-dequantized checkpoint。
- 目标格式：AutoRound native asymmetric integer W3A16/G128 packed checkpoint。
- scale：每组 FP16；zero-point：每组 3 bit；未量化参数：BF16。
- 新增训练：无；校准 token：0；优化更新：0；可训练参数：0。
- 固定码策略：从 TesseraQ 缓冲恢复一次后冻结。
- scale 策略：固定码条件下 least-squares，再转 FP16。
- GPU：单张 NVIDIA A100-SXM4-80GB，物理 GPU 2。
- PPL：WikiText-2 raw test，sequence length 2048，146 个片段、298,862 token。
- 准确率工具：lm-eval。
- 任务：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande。
- 运行入口：`code/research_propagation/run_tesseraq_native_pack_qwen3_14b_w3_20260829.sh`。
- 结果目录：`code/research_propagation/results/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829/`。

## 4. 实验步骤

1. 对 fake checkpoint 做模型身份门禁，确认 Qwen3、40 层、hidden size 5120。
2. 读取 280 个目标 Linear 的 fake 权重和 TesseraQ 量化缓冲。
3. 恢复 13,212,057,600 个固定 W3 code 和 103,219,200 个 group zero-point。
4. 对每组执行闭式 FP16 scale 投影，并逐层验证 pack/unpack 后权重不再变化。
5. 保存 5 个 safetensors shard，重新通过 Transformers 加载 packed checkpoint。
6. 完成 PPL-2048、六任务与 packed payload 位宽审计。
7. 与原 fake TesseraQ、AutoRound 和 DPRQ 比较。

## 5. 实验结果

### 5.1 部署投影误差

| 指标 | 数值 |
|---|---:|
| 量化 Linear 数 | 280 |
| W3 code 数 | 13,212,057,600 |
| group 数 | 103,219,200 |
| 直接元数据 scale 的 QDQ SSE | 131.689794 |
| 闭式 FP16 scale 投影后的 QDQ SSE | 5.381178 |
| 投影后/直接打包 SSE | 4.0863% |
| 相对 fake 权重最大绝对漂移 | 0.00268555 |
| pack/unpack round-trip 最大误差 | 0 |

闭式 scale 投影将直接元数据打包的 QDQ 漂移降低 95.91%，并保证写入 packed tensor 后不再发生二次码变化。

### 5.2 PPL 与六任务

| 模型 | WikiText-2 PPL↓ | 六任务平均↑ | 位宽口径 |
|---|---:|---:|---|
| AutoRound | 9.673591 | 72.1452% | 实际 packed |
| DPRQ | 9.663620 | 72.2729% | 实际 packed |
| TesseraQ fake | 9.564251 | 72.5423% | 逻辑等价 |
| **TesseraQ native packed + LSQ projection** | **9.563826** | **72.4493%** | **实际 packed** |

相对结果：

- 相对 AutoRound：PPL 降低 1.1347%，宏平均提高 0.3041 个百分点。
- 相对 DPRQ：PPL 降低 1.0327%，宏平均提高 0.1763 个百分点。
- 相对 fake TesseraQ：PPL 改善 0.0044%，宏平均下降 0.0930 个百分点。

逐任务结果：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 58.2765 | 81.1869 | 76.8472 | 66.9125 | 78.7813 | 72.6914 | 72.4493 |

packed 与 fake 的宏平均差异为 0.093 个百分点，低于预先声明的 0.10 pp fidelity gate；PPL 没有回退。该 packed 模型仍同时优于当前实际 packed AutoRound 与 DPRQ。

### 5.3 实际位宽与文件负载

| 指标 | 算法审计 | 实际 safetensors payload |
|---|---:|---:|
| 有效平均位宽 | 4.502705 bit/parameter | 4.502705 bit/parameter |
| checkpoint payload | 7.741308 GiB | 7.741308 GiB |
| 相对 BF16 压缩率 | 3.5534× | 3.5534× |

实际 payload 与算法位宽逐 bit 一致，证明此前的等价位宽已经兑现为真实 packed 存储，而不是用 BF16 fake 文件大小替代部署成本。

### 5.4 资源

- 打包与保存：296.10 秒，即 0.0823 GPU-hours。
- PPL：144.23 秒。
- 六任务：12,132.36 秒，即 3.3701 GPU-hours。
- 本阶段没有新增量化训练；TesseraQ 原始训练成本仍应单独报告为 4.01 GPU-hours。

## 6. 异常与修复

完整运行在所有模型评测结束后返回退出码 1，原因是最后的 CPU 汇总脚本按旧版 lm-eval 的 `results` 层级读取，而当前正式 JSON 使用 `task_metrics`。该错误没有影响 packed checkpoint、PPL、六任务或位宽审计；修正汇总层级后只重新生成 `deployment_projection_comparison.json`，没有重跑任何 GPU 评测。最终 fidelity gate 通过。

## 7. 结论

本实验关闭了 V13 最重要的系统证据缺口：Qwen3-14B TesseraQ 的优势可以投影为真实、可重新加载、准确计费的非对称 W3 packed checkpoint。固定码的闭式 FP16 scale 投影不是新的大规模训练模块，而是由“优化态 scale 与部署态 scale 网格不一致”现象直接导出的最小部署干预。

这一结果关闭了 TesseraQ 从 fake checkpoint 到真实 packed checkpoint 的部署证据缺口，但不等于完成 DPRQ 的强锚点创新。后续已以该模型为安全锚点，在互斥数据上筛选并认证 AutoRound 的条件有益块；筛选集出现 6 个候选，但独立认证正序与逆序均接受 0 块。因此当前证据只支持固定码部署投影，不支持“异构块拼接可以进一步超过 TesseraQ”。完整负结果见 `report/qwen3_14b_w3_strong_anchor_block_certification_20260829-134624.md`。
