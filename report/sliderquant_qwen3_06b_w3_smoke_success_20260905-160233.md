# SliderQuant Qwen3-0.6B W3 冒烟实验报告

## 1. 实验目的

验证 SliderQuant 官方训练目标能否在本仓库固定环境中完成以下闭环：Qwen3 模型加载、WikiText-2 本地校准、W3A16/G128 非对称量化、滑动窗口逐层恢复、离线参数保存、参数合并以及 `seqlength=2048` 的完整 WikiText-2 困惑度评测。本实验仅是工程与协议门禁，不用于主结果表，也不用于声称精度竞争力。

## 2. 实验原理

SliderQuant 通过跨层滑动窗口联合恢复量化误差，并在层内采用从部分量化到全部量化的渐进比例。当前配置包含浅层递增窗口、中层长度为 2 的滑动窗口和深层递减窗口；每个窗口对 rank-4 LoRA 参数和 learnable weight clipping 参数进行优化。训练结束后，官方 `test_mode + weight_merge` 路径将恢复参数合入 W3 权重，再进行最终模型评测。

兼容性补丁只处理三项运行问题：从本地保存的 WikiText-2 加载数据、禁用 Transformers 4.52 对 Qwen3 自动注入的 tensor-parallel plan，以及在缺少 `termcolor` 时退化为无颜色输出。补丁不改变 SliderQuant 的目标函数、窗口调度、量化器或更新规则。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-0.6B` |
| 方法 | SliderQuant 官方 adaptive-window objective |
| 官方仓库提交 | `bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf` |
| 权重量化 | W3，group size 128，非对称、有零点 |
| 激活 | A16 / BF16 执行 |
| 校准集 | WikiText-2 raw train，本地快照 |
| 校准规模 | 2 个样本，每个 2048 token |
| 训练 | 2 个渐进阶段，比例 `[0.5, 1.0]`；每阶段 1 epoch |
| 恢复参数 | rank-4 LoRA，LoRA lr `1e-4`；LWC lr `1e-2` |
| 窗口 | 浅/深层窗口 4，中层窗口 2、stride 1 |
| 评测集 | WikiText-2 raw test 全集 |
| PPL 协议 | `seqlength=2048`，146 段，298,862 个有效预测 token |
| 软件 | PyTorch 2.4.0，Transformers 4.52.4，Datasets 4.0.0，lm-eval 0.4.4 |
| 随机种子 | 42（固定协议；未进行种子消融） |

配置文件 SHA-256 为 `7f4611fac6646d631f2c4a094969af92d9f59b5527bffa02aefb4edae23ec5e6`；兼容补丁 SHA-256 为 `bb227a56e178ecfe6c9e24cf987da81b77312078c6fbb28184cdd2796199df21`。

## 4. 实验步骤

1. 从固定提交检出 SliderQuant，并应用最小兼容性补丁。
2. 在单张 A100 80GB 上加载 Qwen3-0.6B 和 2 个校准序列。
3. 按官方浅层递增—中层滑动—深层递减窗口顺序，执行两阶段渐进 W3 恢复。
4. 保存离线 `slider_parameters.pth`，使用官方测试路径重新加载并合并参数。
5. 在 WikiText-2 test 全集上按 2048 长度计算逐 token NLL 与 PPL。
6. 写出机器可读的 `run_protocol.json`、`wikitext2_ppl_full.json` 和 `summary.json`。

## 5. 实验结果

| 指标 | 结果 |
|---|---:|
| 训练状态 | 成功 |
| 训练总墙钟时间 | 约 101 秒（日志 15:58:25--16:00:06） |
| 训练峰值已分配显存 | 4,211.07 MB |
| WikiText-2 mean NLL | 4.474985 |
| WikiText-2 PPL | 87.793310 |
| PPL 技术门禁（<100） | 通过 |
| 六任务准确率 | 未运行（冒烟协议主动跳过） |
| 离线恢复参数大小 | 37,871,642 bytes |
| 离线恢复参数 SHA-256 | `8f3dd5f724d2ecdfa0eae74037976eb10808ccf9088ce412e86d4efec221015e` |
| 可部署 packed checkpoint | 无 |

结果位于 `code/public_baselines/results/sliderquant_qwen3_06b_w3_smoke_20260905/`。

## 6. 结论与边界

本实验成功验证了 SliderQuant 在当前 Qwen3/Transformers 环境中的完整训练—合并—评测链路，因而可以进入正式 Qwen3-4B 实验。PPL 87.79 只在极小校准和极少 epoch 的 0.6B 冒烟设定下成立，不能与正式基线比较，也不能说明 SliderQuant 在本仓库目标赛道上优于现有方法。离线参数并非 packed W3 部署载荷，因此本结果也不提供真实存储或推理加速证据。
