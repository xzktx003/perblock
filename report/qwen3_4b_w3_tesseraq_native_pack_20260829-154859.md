# Qwen3-4B TesseraQ 原生 W3 正式实验报告

## 1. 实验目的

在 Qwen3-4B 的相同端到端平均位宽下补充 TesseraQ 强基线，并关闭公开实现只生成 BF16 fake-dequantized checkpoint 的部署证据缺口。实验回答三个问题：

1. TesseraQ 在 Qwen3-4B 上能否超过完整预算 AutoRound、OmniQuant 与本文 DPRQ？
2. 优化态量化参数能否在冻结 W3 离散码后无损投影到可重新加载的 native packed 格式？
3. 真实 packed payload 是否与理论平均位宽逐 bit 一致？

## 2. 实验原理

TesseraQ 在冻结全精度权重的前提下，以块输出重构为目标联合优化 clipping、软硬舍入与 group scale。训练采用 10 个逐渐收紧的 threshold 阶段，每阶段 250 次更新，每个 block 总计 2,500 次更新。

公开实现完成训练后保存 BF16 fake-dequantized 权重及 `buf_scales`、`buf_zeros` 和 output-scale relaxation。部署阶段先从这些状态恢复一次整数码

\[
c=\operatorname{round}(w/s+z),\qquad c\in\{0,\ldots,7\},
\]

随后冻结 $c$ 与 $z$。固定码条件下，每个 group 的部署 scale 使用闭式最小二乘投影

\[
s_g^*=\frac{\sum_i(c_i-z_g)w_i}{\sum_i(c_i-z_g)^2},
\]

再写入 FP16 scale 网格。最终使用 native AutoRound asymmetric W3 格式直接保存 0–7 zero-point，不使用会混淆 zero=0 端点的 GPTQ `zero-1` 编码。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507，4.022468B 参数，36 个 block |
| 公开实现 | ModelTC/LightCompress，commit `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 方法 | TesseraQ + fixed-code least-squares deployment projection |
| 格式 | asymmetric integer W3A16，group size 128 |
| 校准数据 | C4，256×2048，preprocess `c4_gptq` |
| TesseraQ 预算 | 10 threshold stages × 250 iterations/block，batch size 2 |
| 全精度权重 | 冻结 |
| 部署投影训练 | 0 token、0 次梯度更新、0 个可训练参数 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 2 |
| 运行入口 | `code/public_baselines/run_lightcompress_tesseraq_qwen3_w3_packed_20260829.sh 4b 2` |
| 结果目录 | `code/public_baselines/results/lightcompress_tesseraq_qwen3_4b_w3_native_pack_20260829/` |

固定 seed 42 仅用于确定实验配置，不进行种子消融。

## 4. 实验步骤

1. 校验 Qwen3-4B 模型身份、参数量、公开代码提交和兼容补丁。
2. 使用 C4 256×2048 数据对 36 个 block 运行 TesseraQ。
3. 从成功保存的 fake checkpoint 恢复所有 W3 code、scale 和 zero-point。
4. 冻结 code 与 zero-point，执行每组闭式 FP16 scale 投影并打包。
5. 从 native packed checkpoint 重新加载模型，完成 PPL-2048 与六任务评测。
6. 独立累计逻辑 bit 与 safetensors payload bit，要求二者严格相等。
7. 全部门禁通过后删除不再需要的 BF16 fake checkpoint。

## 5. 实验结果

### 5.1 同平均位宽质量比较

| 方法 | 实际/等价平均 bit | WikiText-2 PPL↓ | 六任务宏平均↑ | 位宽证据 |
|---|---:|---:|---:|---|
| OmniQuant | 4.391757 | 12.339796 | 63.4865% | 等价 |
| AutoRound | 4.391757 | **12.097689** | 65.1302% | 实际 packed |
| TesseraQ + native projection | 4.391757 | 12.110977 | 65.4357% | 实际 packed |
| **DPRQ** | 4.391757 | **11.687254** | **65.4501%** | 实际 packed |

相对比较：

- TesseraQ 相对 OmniQuant 将 PPL 降低 1.8543%，宏平均提高 1.9492 个百分点，形成双指标优势。
- TesseraQ 相对 AutoRound 的宏平均提高 0.3055 个百分点，但 PPL 高 0.1098%，两者互不支配。
- DPRQ 相对 TesseraQ 的 PPL 低 3.6255%，宏平均高 0.0144 个百分点；因此 Qwen3-4B 当前已运行方法中仍由 DPRQ 双指标领先。

TesseraQ 逐任务结果如下：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 宏平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 53.9249% | 78.2828% | 65.0568% | 56.1032% | 74.2111% | 65.0355% | 65.4357% |

### 5.2 部署投影误差

| 指标 | 数值 |
|---|---:|
| 量化 Linear | 252 |
| 固定 W3 code | 3,633,315,840 |
| group 数 | 28,385,280 |
| 直接使用优化态 metadata scale 的 QDQ SSE | 32.225436 |
| 闭式 FP16 scale 投影后的 QDQ SSE | 1.404488 |
| 投影后/直接 metadata SSE | 4.3583% |
| SSE 降低比例 | 95.6417% |
| 最大绝对部署漂移 | 0.00292969 |

Qwen3-14B 上同一投影曾将额外 QDQ SSE 降低 95.91%；4B 再次得到 95.64% 的降低。这是目前“优化态 scale 与部署态 scale 网格失配”跨两个模型规模稳定的直接证据。

### 5.3 实际位宽与资源

| 指标 | 数值 |
|---|---:|
| 算法平均位宽 | 4.391757377 bit/parameter |
| 实际 payload 平均位宽 | 4.391757377 bit/parameter |
| packed safetensors payload | 2.056559 GiB |
| 相对 BF16 压缩率 | 3.6432× |
| TesseraQ 训练与 fake 保存 | 4,634.10 秒（1.2873 GPU-hours） |
| 固定码打包 | 105.13 秒 |
| PPL | 48.39 秒 |
| 六任务累计 | 2,173.67 秒 |

实际 payload 与算法位宽严格相等。该证据只证明存储/权重带宽负载，没有测量 native kernel 的吞吐或端到端延迟，因此不声称速度提升。

### 5.4 Checkpoint 清理

所有 packed 评测与位宽门禁通过后，删除了中间路径

`/var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_4b_w3_native_pack_20260829`

共释放 8,226,906,106 bytes。删除不可恢复，但最终 native packed checkpoint、运行日志、配置、PPL、六任务和位宽审计均保存在项目 `code/` 结果目录中。

## 6. 结果解释

Qwen3-4B 与 Qwen3-14B 呈现不同的方法排序：14B 上 TesseraQ 同时超过 DPRQ，而 4B 上 DPRQ 仍双指标领先。这否定了“更高预算的块重构方法在所有规模上必然更强”的简单解释，也说明候选质量具有模型规模相关的非均匀性。

相反，部署失配现象在两个规模上高度稳定：固定码闭式投影均消除了约 96% 的 metadata-to-deployment 额外 QDQ SSE。按照 `research_taste.md` 的现象优先准则，后续论文应区分两条证据：

1. 块候选排序尚未跨规模稳定，不能据此宣称统一 SOTA；
2. 优化态量化参数与真实部署网格失配已经跨 4B/14B 复现，值得继续在 8B/32B 验证其机制边界。

## 7. 结论

Qwen3-4B TesseraQ 的正式 native packed 复现完成。它双指标超过 OmniQuant，并以更高宏平均与 AutoRound 构成 Pareto；但没有超过 DPRQ。固定码部署投影在真实 4.391757 bit/parameter payload 下保留模型质量，并将额外 QDQ SSE 降低 95.64%。下一步应在 Qwen3-8B 复用完全相同协议，验证该部署失配现象是否继续稳定，同时补齐 Qwen3-4B/8B 的完整预算 GPTQ。
