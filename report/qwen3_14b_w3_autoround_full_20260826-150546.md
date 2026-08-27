# Qwen3-14B AutoRound W3A16/G128 正式基线实验报告

## 1. 实验目的

在与本文方法一致的模型、校准数据、权重量化格式和评测协议下，建立 Qwen3-14B 的 AutoRound 强基线。该结果用于后续判断本文方法在相同有效平均位宽附近是否获得真实收益，而不是与名义位宽相同但模型残留精度或元数据成本不同的方法进行不公平比较。

## 2. 实验原理

AutoRound 冻结全精度模型权重，以可学习的舍入变量和量化范围为优化对象，在校准样本上最小化量化块输出与全精度块输出之间的重构误差。实验采用对称整数 W3A16、分组大小 128；注意 W3 仅描述被量化 Linear 权重的整数码位宽。嵌入层、归一化层、输出头以及每组 scale 仍以更高精度存储，因此端到端有效平均位宽高于 3 bit。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-14B，14,768,307,200 个存储参数 |
| 架构 | 40 层，hidden size 5120，intermediate size 17408 |
| 量化方法 | AutoRound |
| 量化格式 | 对称整数 W3A16，group size 128 |
| 校准数据 | NeelNanda/pile-10k |
| 校准规模 | 128 条，每条 2048 tokens |
| 优化设置 | 每块 200 次迭代，batch size 4 |
| PPL 数据 | WikiText-2 raw test，sequence length 2048 |
| 准确率工具 | lm-eval-harness |
| 准确率任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 准确率 batch size | 8 |
| 硬件 | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 0 |
| 软件版本锚点 | AutoRound 仓库提交 `0c5189a82a9431d383291bcdb146ad15f61e373a` |

模型身份预检已通过：模型标签要求 10.5B--17.5B 参数，实际为 14.7683B；8 个 BF16 safetensors 分片、443 个张量均完整可读。

## 4. 实验步骤

1. 从 safetensors 元数据读取参数规模与架构签名，拒绝模型标签和真实规模不一致的输入。
2. 固定随机种子 42，从 Pile-10k 构造 128×2048 的校准集。
3. 对 40 个 Transformer block 的 280 个 Linear 矩阵执行对称 W3/G128 AutoRound；`lm_head` 保持 BF16。
4. 保存部署态量化检查点，并重新加载该检查点。
5. 以 sequence length 2048 计算完整 WikiText-2 test PPL。
6. 分别运行六项零样本准确率评测，再计算未加权宏平均。
7. 根据模型结构和实际打包张量审计端到端有效平均位宽。

## 5. 实验结果

### 5.1 困惑度与六任务准确率

| 指标 | 结果 |
|---|---:|
| WikiText-2 PPL | 9.673591 |
| ARC-Challenge (`acc_norm`) | 58.2765% |
| ARC-Easy (`acc_norm`) | 81.3973% |
| HellaSwag (`acc_norm`) | 75.9510% |
| LAMBADA (`acc`) | 65.9422% |
| PIQA (`acc`) | 78.4548% |
| WinoGrande (`acc`) | 72.8493% |
| 六任务宏平均 | **72.1452%** |

六项任务均完成，无缺失指标。PPL 与准确率均来自保存后的部署态检查点，而非训练过程中的伪量化模型。

### 5.2 位宽、存储与资源

| 项目 | 结果 |
|---|---:|
| 被量化参数占比 | 89.4622% |
| 算法口径有效平均位宽 | 4.481737 bit/parameter |
| 实际打包 payload 平均位宽 | 4.502705 bit/parameter |
| 实际打包 payload | 7.7413 GiB |
| 相对 BF16 压缩率（算法口径） | 3.5700× |
| 量化调优时间 | 2621.91 s |
| 量化命令墙钟时间 | 43 min 56.29 s |
| 峰值 GPU 显存（程序报告） | 19.96 GB |
| 峰值主存（`/usr/bin/time`） | 37,204,680 KB |
| 量化与全套评测总墙钟时间 | 9252.55 s（约 2 h 34 min） |

算法口径 4.4817 bit 与实际打包口径 4.5027 bit 的差异来自整数张量的物理打包对齐；后续论文主表必须同时报告方法格式和端到端有效平均位宽。

## 6. 结论与后续比较规则

本实验给出了可复现的 Qwen3-14B AutoRound 正式基线：PPL 9.6736、六任务宏平均 72.1452%，实际打包平均位宽 4.5027 bit/parameter。该结果本身不证明本文方法优于 AutoRound；只有当后续方法在相同 Qwen3-14B、相同校准预算、相同 W3A16/G128 和接近 4.50 bit 的端到端位宽下获得更低 PPL或更高六任务平均时，才构成公平改进证据。

## 7. 结果文件

- 原始目录：`code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/`
- 模型身份：`model_identity.json`
- 实验协议：`run_protocol.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务准确率：`six_tasks_full.json`
- 有效位宽：`effective_bitwidth.json`
- 量化日志：`quantize.log`
