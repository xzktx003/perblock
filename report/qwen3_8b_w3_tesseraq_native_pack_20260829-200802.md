# Qwen3-8B TesseraQ 原生 W3 正式实验报告

## 1. 实验目的

在 Qwen3-8B 上以与 4B、14B 完全相同的 TesseraQ 配方补齐强 W3A16/G128 基线，并验证固定码部署投影现象能否跨模型规模稳定。实验不根据 4B 或 14B 结果调节配置，避免把模型特定的超参数搜索误写成方法收益。

## 2. 实验原理

TesseraQ 冻结全精度权重，在 10 个 threshold 阶段中联合优化 clipping、软硬舍入和 group scale，每阶段 250 次更新。训练后从 BF16 fake checkpoint 恢复 W3 code $c$ 与非对称 zero-point $z$，并冻结二者。每组部署 scale 使用

\[
s_g^*=\frac{\sum_i(c_i-z_g)w_i}{\sum_i(c_i-z_g)^2}
\]

闭式投影到 FP16 scale 网格，再保存为 native asymmetric integer W3 checkpoint。投影不使用额外校准 token、不执行梯度更新，也不引入推理参数。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-8B，8.190735B 参数，36 个 block |
| 公开实现 | ModelTC/LightCompress，commit `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 量化 | asymmetric W3A16，group size 128 |
| 校准 | C4，256×2048，preprocess `c4_gptq` |
| TesseraQ 预算 | 10 stages × 250 iterations/block，batch size 2 |
| 全精度权重 | 冻结 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 2 |
| 运行入口 | `code/public_baselines/run_lightcompress_tesseraq_qwen3_w3_packed_20260829.sh 8b 2` |
| 结果目录 | `code/public_baselines/results/lightcompress_tesseraq_qwen3_8b_w3_native_pack_20260829/` |

固定 seed 42 仅用于确定配置，不进行种子消融。

## 4. 实验步骤

1. 校验模型身份、公开代码提交和 Qwen3 兼容补丁。
2. 使用固定 C4 配方对全部 36 个 block 运行 TesseraQ。
3. 恢复并冻结 6,945,767,424 个 W3 code 和 54,263,808 个 group zero-point。
4. 执行闭式 FP16 scale 投影，写入 native packed checkpoint。
5. 从 packed checkpoint 重载并顺序运行 PPL-2048 与六项任务。
6. 审计算法平均位宽和实际 safetensors payload；要求逐 bit 一致。
7. 全部评测成功后删除 BF16 fake checkpoint。

## 5. 实验结果

### 5.1 同平均位宽主结果

| 方法 | 平均 bit | WikiText-2 PPL↓ | 六任务宏平均↑ | 位宽证据 |
|---|---:|---:|---:|---|
| OmniQuant | 5.101838 | 11.550866 | 66.1808% | 等价 |
| TesseraQ + native projection | 5.101838 | 11.290825 | 67.8124% | 实际 packed |
| AutoRound | 5.101838 | 11.184046 | **68.9843%** | 实际 packed |
| **DPRQ** | 5.101838 | **11.142900** | 68.9333% | 实际 packed |

相对比较：

- 相对 OmniQuant，TesseraQ 的 PPL 降低 2.2513%，宏平均提高 1.6316 个百分点，双指标领先。
- 相对 AutoRound，TesseraQ 的 PPL 高 0.9547%，宏平均低 1.1719 个百分点。
- 相对 DPRQ，TesseraQ 的 PPL 高 1.3275%，宏平均低 1.1209 个百分点。

因此，Qwen3-8B 上 TesseraQ 是强于 OmniQuant 的有效基线，但没有达到当前 AutoRound/DPRQ 前沿。

逐任务结果：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 宏平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 51.2799% | 76.0522% | 71.1412% | 63.6716% | 76.9314% | 67.7979% | 67.8124% |

### 5.2 部署投影误差

| 指标 | 数值 |
|---|---:|
| 量化 Linear | 252 |
| 直接 metadata scale 的 QDQ SSE | 84.528820 |
| 闭式 FP16 scale 投影后的 QDQ SSE | 3.352230 |
| 投影后/直接 metadata SSE | 3.9658% |
| SSE 降低比例 | 96.0342% |
| 最大绝对部署漂移 | 0.00268555 |

4B、8B、14B 的部署投影分别将额外 QDQ SSE 降低 95.64%、96.03% 和 95.91%。这一现象已经跨三个 Qwen3 规模稳定，而 TesseraQ 相对其他方法的质量排序并不稳定。

### 5.3 位宽与资源

| 指标 | 数值 |
|---|---:|
| 算法平均位宽 | 5.101837596 bit/parameter |
| 实际 payload 平均位宽 | 5.101837596 bit/parameter |
| packed payload | 4.864740 GiB |
| 相对 BF16 压缩率 | 3.1361× |
| TesseraQ 训练与 fake 保存 | 8,317.12 秒（2.3103 GPU-hours） |
| 固定码打包 | 166.75 秒 |
| PPL | 82.64 秒 |
| 六任务累计 | 6,789.22 秒（1.8859 GPU-hours） |

平均位宽较 4B/14B 更高是因为 Qwen3-8B 仅有 84.80% 参数属于目标 Transformer Linear，未量化 embedding、输出头及其他 BF16 参数占比更高；不是把 W3 矩阵改成了 5 bit。

### 5.4 Checkpoint 清理

完成 native packed 重载、PPL、六任务和位宽门禁后，删除中间 fake checkpoint：

`/var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_8b_w3_native_pack_20260829`

共释放 16,718,715,669 bytes；该删除不可恢复。最终 4.8647 GiB packed checkpoint与全部实验结果保留在项目 `code/` 目录中。

## 6. 结果解释

三个规模的结果揭示了两种不同稳定性：

1. **部署失配高度稳定。** 固定码闭式投影在 4B/8B/14B 上都消除了约 96% 的 metadata-to-FP16-grid 额外误差。
2. **方法排序明显非均匀。** TesseraQ 在 14B 双指标最优，在 4B 形成 AutoRound Pareto 但被 DPRQ 轻微支配，在 8B 则明显落后 AutoRound/DPRQ。

因此不能把“增加块重构预算”当作统一答案。若将部署投影写入论文主方法，核心论点应是训练态与部署态数值表示之间的系统失配，而不是宣称 TesseraQ 在所有模型上更强。

## 7. 结论

Qwen3-8B TesseraQ 的实际 packed 复现完成。它在相同 5.101838 bit/parameter 下双指标超过 OmniQuant，但没有超过 AutoRound或DPRQ。固定码投影的误差降低规律已从 4B/14B 扩展到 8B，为现象优先的论文叙事提供了更强证据。下一步应补做 Qwen3-32B，以检验该现象能否在深层、大规模模型和当前 OmniQuant PPL 前沿下继续成立。
