# Qwen3-14B LightCompress OmniQuant W3A16/G128 强基线报告

## 1. 实验目的

在 Qwen3-14B 上补齐公开 Qwen3 兼容的 OmniQuant 强预算基线，并在相同端到端平均位宽下与 GPTQModel-v7、AutoRound 和 DPRQ 比较。该实验检验 DPRQ 的 14B 改善是否只来自较弱锚点，而不是在同一部署预算下超过另一类可学习裁剪方法。

## 2. 实验原理

OmniQuant 以块输出重构为目标，通过可学习权重裁剪（LWC）优化每组量化范围。本实验固定 ModelTC/LightCompress 提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`，启用 LWC、关闭 LET，采用非对称 W3A16/G128；BF16 权重不更新。原始 OmniQuant 仓库不支持 Qwen3，因此本文将该基线准确称为“OmniQuant via LightCompress Qwen3-compatible implementation”。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-14B，14.7683072B 参数，40 层 |
| 方法 | LightCompress OmniQuant，LWC=true，LET=false |
| 格式 | asymmetric W3A16，group size 128 |
| 校准 | WikiText-2，128×2048，20 epochs，batch size 1 |
| 校准 seed | 2（固定公开配置，不做种子消融） |
| PPL | WikiText-2 raw test，sequence length 2048，146 segments |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测 batch size | 4 |
| 硬件 | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 0 |
| 软件 | Torch 2.7.0+cu126，Transformers 5.7.0.dev0 |

OmniQuant 使用的优化轮数远高于 AutoRound/DPRQ 的每块 200 次更新，且非对称格式具有额外零点自由度，因此这是偏向公开基线的强预算比较。

## 4. 实验步骤

1. 校验模型架构、40 层深度和 14.7683072B 存储参数规模。
2. 固定 LightCompress 上游提交、兼容补丁状态和完整解析配置。
3. 使用 WikiText-2 128×2048 序列执行 20 epochs LWC 优化。
4. 保存施加量化误差的 BF16 fake-dequantized 检查点。
5. 由统一项目评测器重新加载检查点，计算完整 WikiText-2 PPL 和六任务准确率。
6. 按非对称 W3/G128 码、16-bit scale、3-bit zero point 与 BF16 残留参数计算端到端平均位宽。
7. 指标与 provenance 完整落盘后删除 fake checkpoint，只保留可复现配置、日志和结果文件。

## 5. 实验结果

| 方法 | PPL↓ | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 六任务平均↑ | 平均 bit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPTQModel-v7 | 9.9896 | 55.8874 | 78.1566 | 75.0846 | 59.3053 | 77.5843 | 69.7711 | 69.2982 | 4.5069 |
| OmniQuant | 9.9267 | 57.4232 | 80.4714 | 75.0149 | 65.3406 | 78.2916 | 71.4286 | 71.3284 | 4.5027 |
| AutoRound | 9.6736 | **58.2765** | 81.3973 | **75.9510** | 65.9422 | **78.4548** | 72.8493 | 72.1452 | 4.5027 |
| **DPRQ** | **9.6636** | 58.1911 | **81.8182** | 75.9112 | **66.0974** | **78.4548** | **73.1650** | **72.2730** | 4.5027 |

DPRQ 相对 OmniQuant 的 PPL 降低 2.6500%，六任务宏平均提高 0.9446 个百分点；相对 AutoRound 的 PPL 降低 0.1031%，宏平均提高 0.1278 个百分点。OmniQuant 虽明显优于 GPTQModel-v7，但仍没有达到 AutoRound 或 DPRQ。

该结果把 14B 的主张从“超过经典 GPTQ”加强为“在相同 4.5027-bit 部署预算下，同时超过 GPTQ、OmniQuant 和 AutoRound”。它仍不能推出跨模型普适 SOTA，因为 Llama-3.1-8B 上 TesseraQ 更强，且 Qwen3-32B 的 OmniQuant/TesseraQ 尚未完成。

## 6. 位宽与资源

| 项目 | 结果 |
|---|---:|
| 被量化参数占比 | 89.4622% |
| OmniQuant 理论平均位宽 | 4.502705 bit/parameter |
| AutoRound/DPRQ 实际打包平均位宽 | 4.502705 bit/parameter |
| 理论部署大小 | 7.7413 GiB |
| 相对 BF16 压缩率 | 3.5534× |
| OmniQuant 量化与保存时间 | 36,601.88 s（10 h 10 min） |
| 统一 PPL 时间 | 58.96 s |
| 六任务累计评测时间 | 1,396.19 s |

LightCompress fake checkpoint 约 28GB，仅用于离线复现和统一评测，不代表部署大小。结果验证完成后已按用户要求删除，不影响已保存指标和 provenance。

## 7. 结论

Qwen3-14B OmniQuant 强预算复现成功。DPRQ 在完全相同的端到端平均位宽下同时取得更低 PPL 和更高六任务宏平均，且不增加推理参数或改变部署布局。这是当前 Qwen3-14B 上最强的同邻域本地证据，但论文应将其限定为已复现方法集合，而不是宣称覆盖所有 W3 方法的领域 SOTA。

## 8. 原始证据

- 配置：`code/public_baselines/lightcompress_omniquant_qwen3_14b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_omniquant_qwen3_14b_w3_20260827.sh`
- 结果目录：`code/public_baselines/results/lightcompress_omniquant_qwen3_14b_w3_official_20260827/`
- 运行证据：`run_manifest.json`、`resolved_config.yml`、`runner.log`、`run.log`
- 评测证据：`wikitext2_ppl_full.json`、`six_tasks_full.json`
- 位宽与模型证据：`effective_bitwidth.json`、`model_identity.json`、`checkpoint_provenance.json`
