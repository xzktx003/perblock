# Qwen3-8B LightCompress OmniQuant W3A16/G128 强基线报告

## 1. 实验目的

使用公开 Qwen3 兼容实现，在 Qwen3-8B 上复现 OmniQuant 强预算 W3A16/G128 基线，并与 AutoRound、本文全块候选和验证约束组合按端到端平均位宽进行比较。

## 2. 实验原理

OmniQuant 通过可学习权重裁剪（LWC）优化量化范围，以块输出重构为目标。本实验使用 ModelTC/LightCompress 提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`，启用 LWC、关闭 LET，采用非对称 W3A16/G128。原始 BF16 权重不更新。

原始 OmniQuant 仓库没有 Qwen3 适配，因此应将该基线准确表述为“OmniQuant via LightCompress Qwen3-compatible implementation”。兼容补丁只处理 Qwen3/Transformers 5 接口和 text-only 导入，不修改 OmniQuant 目标。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-8B，8.1907B 参数 |
| 方法 | OmniQuant，LWC=true，LET=false |
| 格式 | asymmetric W3A16，group size 128 |
| 校准 | WikiText-2，128×2048，20 epochs，batch size 1 |
| 校准 seed | 2 |
| PPL | WikiText-2 raw test，sequence length 2048，146 segments |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 硬件 | 单张 A100-SXM4-80GB |
| 软件 | Torch 2.7.0+cu126，Transformers 5.7.0.dev0 |

OmniQuant 的校准 token 与优化轮数均显著高于本文轻量方法，且非对称量化比对称格式多一个零点自由度，因此属于偏向公开基线的压力测试。

## 4. 实验步骤

1. 固定 LightCompress 上游提交与已记录兼容补丁哈希。
2. 校验 Qwen3-8B 模型身份和 8.1907B 参数规模。
3. 使用 WikiText-2 128×2048 样本执行 20 epochs LWC 优化。
4. 保存已经施加量化误差的 BF16 fake-dequantized 检查点。
5. 使用项目统一评测器重新加载检查点，计算完整 PPL 和六任务准确率。
6. 按非对称 W3/G128 码、scale、zero point 与 BF16 残留参数计算理论部署平均位宽。

## 5. 实验结果

| 方法 | PPL↓ | 六任务宏平均↑ | 端到端平均位宽 |
|---|---:|---:|---:|
| LightCompress OmniQuant | 11.5509 | 66.1808% | 5.1018 |
| 完整本文候选 | 11.5489 | 68.1979% | 5.1018（实际 packed） |
| AutoRound | 11.1840 | **68.9843%** | 5.1018（实际 packed） |
| 验证约束组合 | **11.1429** | 68.9333% | 5.1018（实际 packed） |

OmniQuant 的各任务结果为：ARC-C 51.1945%、ARC-E 76.9781%、HellaSwag 69.2492%、LAMBADA 59.3441%、PIQA 74.8096%、WinoGrande 65.5091%。

相对 OmniQuant，验证约束组合的 PPL 降低 3.5328%，六任务宏平均提高 2.7526 个百分点；AutoRound 的 PPL 降低 3.1757%，宏平均提高 2.8035 个百分点。OmniQuant 虽使用非对称格式和更大训练预算，仍未达到同平均位宽的 AutoRound/本文组合。

## 6. 位宽与资源

| 项目 | 结果 |
|---|---:|
| 量化参数占比 | 84.8003% |
| OmniQuant 理论平均位宽 | 5.101838 bit/parameter |
| AutoRound 实际 packed 平均位宽 | 5.101838 bit/parameter |
| OmniQuant 理论部署大小 | 4.8647 GiB |
| LightCompress fake checkpoint | 16,598,637,104 bytes |
| OmniQuant 量化/保存时间 | 16,876.53 s（约 4 h 41 min） |

LightCompress 保存的是 BF16 fake-dequantized checkpoint，文件大小不能当作部署压缩大小。值得注意的是，OmniQuant 非对称零点开销与 AutoRound INT32 物理打包对齐开销在该模型上恰好得到相同的 5.101838 bit/parameter，因此两者属于严格接近的平均位宽比较。

## 7. 结论

Qwen3-8B OmniQuant 强预算复现已完成。本文验证约束组合在完全相同的端到端平均位宽下显著优于该公开 Qwen3 兼容 OmniQuant 实现的 PPL 与六任务宏平均，但仍未在准确率上超过 AutoRound（低 0.051 个百分点）。因此 8B 可声称“超过 OmniQuant 并改善 AutoRound PPL，同时保持任务准确率基本持平”，不能声称全面支配 AutoRound。

## 8. 原始证据

- 配置：`code/public_baselines/lightcompress_omniquant_qwen3_8b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_omniquant_qwen3_8b_w3_20260827.sh`
- 结果目录：`code/public_baselines/results/lightcompress_omniquant_qwen3_8b_w3_official_20260827/`
- `run_manifest.json`、`resolved_config.yml`、`wikitext2_ppl_full.json`、`six_tasks_full.json`
- `effective_bitwidth.json`、`checkpoint_provenance.json`、完整日志
