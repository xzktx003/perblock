# SliderQuant Qwen3-4B W3 正式实验报告

## 1. 实验目的

在与本文 Qwen3-4B 主赛道相同的 W3A16、group size 128 和 `seqlength=2048` 条件下，复现 ICLR 2026 SliderQuant 的官方滑动窗口训练方法，回答两个问题：

1. 近期跨层可学习 PTQ 在同一模型和接近平均位宽下能否超过本仓库 DPRQ；
2. SliderQuant 是否适合作为新方法的强候选生成器，而非只引用论文中不同模型的结果。

## 2. 实验原理

SliderQuant 将逐层独立恢复改为跨层滑动窗口恢复，并在单个窗口内把量化比例从 0.5 渐进提高到 1.0。正式配置同时优化 rank-4 LoRA、channel scaling 和 learnable weight clipping；学习率与论文附录保持一致。训练完成后，通过官方 `test_mode + weight_merge` 路径将恢复参数合并进量化模型，再由本仓库统一评测器计算完整 WikiText-2 PPL 和六项零样本准确率。

兼容性补丁只允许本地 WikiText-2 快照、禁用 Transformers 4.52 对 Qwen3 的不兼容 TP plan，并为缺失的输出着色包提供无颜色回退。它不改变优化目标、窗口、量化器或训练超参数。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507 |
| 方法来源 | SliderQuant 官方仓库提交 `bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf` |
| 权重量化 | W3，group size 128，非对称、有零点 |
| 激活/训练精度 | A16 / BF16 |
| 校准集 | WikiText-2 raw train，本地快照 |
| 校准预算 | 128×2048 token，batch size 1 |
| 渐进比例 | `[0.5, 1.0]` |
| 滑动窗口 | 浅层递增窗口 4；中层窗口 2、stride 1；深层递减窗口 4 |
| 训练轮数 | 20 epochs（每个渐进阶段 10 epochs） |
| 可训练量 | rank-4 LoRA、channel scale、LWC |
| 学习率 | LoRA `1e-4`；scale `1e-3`；LWC `1e-2`；线性衰减 |
| PPL | WikiText-2 raw test 全集，`seqlength=2048` |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 软件 | PyTorch 2.4.0，Transformers 4.52.4，Datasets 4.0.0，lm-eval 0.4.4 |
| GPU | 单张 A100 80GB；本实验未并发运行其他仓库实验 |
| 随机种子 | 42（固定协议；未做种子消融） |

正式配置 SHA-256 为 `9298ea745646833ecdcacaea72159ad335ecd6acfd43ababd20a03f1a8e5afc3`，兼容补丁 SHA-256 为 `bb227a56e178ecfe6c9e24cf987da81b77312078c6fbb28184cdd2796199df21`。

## 4. 实验步骤

1. 固定官方提交并应用最小兼容补丁。
2. 加载 Qwen3-4B 和 128 个长度 2048 的 WikiText-2 校准片段。
3. 执行两阶段、37 个跨层窗口的 SliderQuant 恢复，共 20 epochs。
4. 保存离线恢复参数，并通过官方测试路径重新加载和合并。
5. 先在 WikiText-2 test 全集上执行 PPL-2048 门禁；PPL 小于 100 后继续六任务评测。
6. 按标准整数 W3/G128 载荷组成审计等价平均位宽；由于官方输出不是 packed checkpoint，不报告虚构的实际文件位宽。

## 5. 实验结果

### 5.1 主结果

| 指标 | SliderQuant |
|---|---:|
| 等价平均位宽 | 4.391757 bit/parameter |
| WikiText-2 mean NLL | 2.521104 |
| WikiText-2 PPL | 12.442330 |
| ARC-Challenge | 51.8771% |
| ARC-Easy | 77.7357% |
| HellaSwag | 62.6768% |
| LAMBADA | 53.1535% |
| PIQA | 74.3743% |
| WinoGrande | 63.6148% |
| 六任务宏平均 | 63.9054% |

PPL 使用 146 个完整段、298,862 个有效预测 token。六个任务全部完成，未触发熔断。

### 5.2 与同模型近邻位宽方法的比较

| 方法 | 平均位宽 | PPL↓ | 六任务宏平均↑ | 位宽口径 |
|---|---:|---:|---:|---|
| GPTQModel-v7 | 4.3994 | 12.4567 | 63.8044% | packed 实际 |
| AutoRound | 4.3918 | 12.0977 | 65.1302% | packed 实际 |
| DPRQ | 4.3918 | **11.6873** | **65.4501%** | packed 实际 |
| SliderQuant | 4.391757 | 12.4423 | 63.9054% | 算法等价 |

SliderQuant 相对 GPTQ 的 PPL 略低约 0.12%，宏平均高 0.10 个百分点；但相对 AutoRound 的 PPL 高约 2.85%，宏平均低 1.22 个百分点；相对 DPRQ 的 PPL 高约 6.46%，宏平均低 1.54 个百分点。因此它不是当前同模型 W3 前沿，也不能支持“近期方法直接替换 DPRQ”的结论。

### 5.3 资源与产物

| 项目 | 结果 |
|---|---:|
| 官方训练墙钟时间 | 4.52 小时 |
| 统一评测墙钟时间 | 1,003.23 秒 |
| 训练峰值已分配显存 | 13,279.36 MB |
| 离线恢复参数大小 | 260,440,354 bytes |
| 恢复参数 SHA-256 | `c6719984334bb0dbce193c92fd5cc3b353d3cc2177b31fc1464da474279958fa` |
| packed checkpoint | 无 |

机器可读结果位于 `code/public_baselines/results/sliderquant_qwen3_4b_w3_128x2048_e20_20260905/`。

## 6. 结论与后续决策

该复现提供了一个有效但不领先的近期强基线。按 `research_taste.md` 的标准，不能通过继续调学习率或堆叠 SliderQuant 来包装创新。更有证据基础的方向是：把 SliderQuant 视为与 AutoRound 不同的候选来源，研究候选块的终端扰动为何随已接受集合改变符号，并用交互感知的集合目标寻找可能发生误差抵消的组合，最后仍用互斥数据做完整模型风险认证。

后续候选交互实验已经结束，正式恢复参数已在 2026-09-06 删除，释放 260,440,354 bytes；训练日志、固定配置、哈希、PPL、六任务和等价位宽证据完整保留。该参数不是最终部署 checkpoint，可由固定官方提交与脚本重新训练生成。当前结果不提供真实 kernel 加速或 packed 文件大小证据。
