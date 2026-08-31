# Llama-3.1-70B 正式实验就绪性与模型身份审计

时间：2026-09-01 01:24:58 CST

## 1. 审计目的

在启动单卡 W3 正式量化前，确认本机现有 70B 权重是否确为 Llama-3.1-70B，并核验模型获取、GPU、CPU 内存、磁盘和低显存量化路径是否满足实验门禁。该审计用于避免把 Llama 3 70B 误标为 Llama 3.1 70B；本次不启动量化或评测。

## 2. 审计原理

模型身份不能只依赖目录名或参数规模。本文同时检查：

1. 本地 `config.json` 的上下文长度和架构字段；
2. Meta 官方 `llama-models` 仓库声明的模型族上下文长度与 Hugging Face 仓库名；
3. Hugging Face 模型元数据中的 gated 状态、revision 和 shard SHA-256；
4. 本地 shard SHA-256 与官方 Llama 3、Llama 3.1 两个 70B 基础模型的逐文件对照。

只有配置身份与权重哈希都闭合，才允许把正式结果写成 Llama-3.1-70B。

## 3. 审计步骤

1. 在 `/data01/datasets`、Hugging Face 缓存和当前挂载目录中搜索 70B 权重；
2. 读取 `/data01/datasets/llama3-70b-hf/config.json`；
3. 通过 Agent Reach 的 GitHub 路径查询 Meta 官方仓库：
   - [`models/sku_types.py`](https://github.com/meta-llama/llama-models/blob/main/models/sku_types.py)；
   - [`models/sku_list.py`](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)；
4. 查询 [`meta-llama/Llama-3.1-70B`](https://huggingface.co/meta-llama/Llama-3.1-70B) 与 [`meta-llama/Meta-Llama-3-70B`](https://huggingface.co/meta-llama/Meta-Llama-3-70B) 的公开模型元数据；
5. 对本地第 1 与第 30 个 safetensors shard 计算 SHA-256，并与两个官方仓库的 LFS SHA-256 对照；
6. 检查 A100 显存、主机内存、可用磁盘，以及 AutoRound `low_gpu_mem_usage`/CPU 分块卸载实现。

## 4. 模型身份结果

本机只发现一份 70B 权重：`/data01/datasets/llama3-70b-hf`。其主要配置为 80 层、hidden size 8192、64 个 attention head、8 个 KV head、词表 128256、RoPE theta 500000，`max_position_embeddings=8192`。

Meta 官方代码将 Llama 3.1 模型族的上下文长度定义为 131072，并把 70B 基础模型仓库指向 `meta-llama/Llama-3.1-70B`。更关键的是，权重哈希给出确定判别：

| shard | 本地 SHA-256 | 官方 Llama 3 70B | 官方 Llama 3.1 70B | 判定 |
|---|---|---|---|---|
| `model-00001-of-00030.safetensors` | `4f104f144adbec815eb1b5951dc689d4d3f6d7381052564696a56ee8e0a7ad43` | 完全一致 | `92e6aaec8ce635dd03df1279fd60bdfd8bd2025be61ff63961c8dfcc467108fb` | Llama 3 |
| `model-00030-of-00030.safetensors` | `5cac7625f2323d0f4faf2960d3359bc0efcee360fd842495a3b57a997d6d7e89` | 完全一致 | `d7ab65186aa6cb9123672ef9612033688a5156e7823fbea2ffefc1144d96c152` | Llama 3 |

因此，本地权重确定为 Meta Llama 3 70B，而不是配置陈旧的 Llama 3.1 70B。它可以作为补充架构实验，但不能替代论文计划中的 Llama-3.1-70B。

## 5. 实验资源配置与可行性

| 项目 | 审计结果 |
|---|---|
| GPU | 8 张 NVIDIA A100-SXM4-80GB；审计时 GPU 2--7 空闲 |
| 正式并发约束 | 后续仍只允许 1 个 GPU 实验同时运行 |
| 主机内存 | 975 GiB，总可用约 902 GiB |
| `/data01` 可用磁盘 | 559 GiB |
| 本地/官方 BF16 shard payload | 30 个 shard，共 141,107,497,872 bytes（131.42 GiB） |
| 量化路径 | AutoRound 先在 CPU 加载模型；`low_gpu_mem_usage` 逐块搬运到单卡，`low_cpu_mem_usage` 与 immediate packing 支持完成块的磁盘卸载 |
| 计划协议 | W3A16、group size 128、Pile-10k `128×2048`、200 iterations、PPL seqlen 2048、六任务统一评测 |

从硬件容量与代码路径看，正确模型到位后具备单卡低显存运行条件。正式启动前仍应使用 batch size 1 做无优化的装载/单块门禁，验证峰值显存、即时打包和卸载目录；该门禁不产生论文结果。

## 6. 当前阻塞项与结论

官方 Llama-3.1-70B 仓库是 `gated: manual`。当前环境的 Hugging Face CLI 未登录，且本机没有已授权的 Llama-3.1-70B 缓存，因此无法在不引入错误模型的前提下启动正式实验。

结论：Llama-3.1-70B 证据门禁保持未完成；阻塞原因是正确的 gated 权重尚未在本机可用，而不是 GPU、CPU 内存或磁盘容量不足。不得将现有 `/data01/datasets/llama3-70b-hf` 的结果写成 Llama-3.1-70B。正确权重可见后，下一步按“身份哈希门禁 → 单块装载门禁 → 完整 AutoRound/TesseraQ/DPRQ → packed 位宽审计 → PPL 与六任务”的顺序执行。
