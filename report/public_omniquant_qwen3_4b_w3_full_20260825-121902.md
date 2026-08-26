# Qwen3-4B W3 公开 OmniQuant 全量复现实验报告

时间：2026-08-25 12:19:02 CST

## 1 实验目的

V8 的 ICLR 风格审稿将“缺少协议兼容的公开强基线”列为最主要实验缺口。本实验使用公开代码复现 Qwen3-4B 的 OmniQuant W3A16/G128 基线，并运行仓库规定的完整 WikiText-2 PPL 与六项 lm-eval 任务，检验 QDQ-Trust 的收益是否只来自较弱的 AutoRound/MSE 与同 token GPTQ 对照。

本实验不做 smoke 测试，不做随机种子消融。量化、PPL 和六任务均在单张 GPU 上顺序完成。

## 2 实验原理

OmniQuant 通过可学习权重 clipping 与等价变换降低块级重构误差 [Shao et al., ICLR 2024 Spotlight]。本次使用 LightCompress 中的 OmniQuant 实现，只启用 learnable weight clipping，关闭 LET。Qwen3 的全精度权重在训练过程中不更新。

原始 OmniQuant 仓库没有 Qwen3 适配，因此本实验采用公开的 Qwen3 兼容实现 ModelTC/LightCompress，并固定到提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`。这一基线应称为“OmniQuant via LightCompress Qwen3-compatible implementation”，不能写成原始 OmniQuant 官方仓库已经支持 Qwen3。

为了给公开基线充分预算，OmniQuant 使用 128×2048 WikiText-2 校准 token、20 epochs 和非对称 W3。相比之下，QDQ-Trust 使用 16×512 Pile-10k token、30 iterations 和对称 W3。OmniQuant 的唯一校准 token 多 32 倍，名义 per-block token-iteration 乘积约多 21.33 倍，并且非对称量化通常具有更大的表示自由度。因此，这是一项偏向公开基线的质量比较，而不是同 token 对照。

## 3 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 公开实现 | `https://github.com/ModelTC/LightCompress` |
| 固定提交 | `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 方法 | OmniQuant，LWC=true，LET=false |
| 量化格式 | W3A16，非对称，group size 128 |
| 校准集 | WikiText-2 train，`wikitext2_gptq` 预处理 |
| 校准预算 | 128 samples × 2048 tokens = 262,144 唯一 token |
| 训练 | 20 epochs，LWC lr=0.01，weight decay=0 |
| 随机种子 | 2，仅作为公开配置固定值，不做种子消融 |
| 全精度权重 | 冻结 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 六任务指标 | ARC-C/ARC-E/HellaSwag 使用 acc_norm；其余使用 acc |
| 评测 batch | 8 |
| 计算 dtype | bfloat16 |
| 评测工具 | lm-evaluation-harness 0.4.4；仓库统一评测器 |
| 环境 | PyTorch 2.7.0+cu126，Transformers 5.7.0.dev0，Datasets 3.6.0 |
| GPU | 物理 GPU 1，NVIDIA A100-SXM4-80GB |
| 并发 | 所有正式运行严格单卡顺序执行 |

## 4 Qwen3 接口兼容与审计

LightCompress 固定提交能够识别 Qwen3 模型，但与当前 Transformers 接口存在两处不兼容：

1. 当前 Qwen3 block 需要显式 `position_embeddings`。补丁从首次捕获的 block kwargs 中逐样本传递该字段。
2. 当前 `Qwen3DecoderLayer` 直接返回张量，旧 OmniQuant 路径无条件取 `output[0]`，会误删 batch 维。补丁改为仅在返回值为 tuple 时取第一项。

此外，LightCompress 顶层导入默认加载视觉与视频依赖。本实验只保留量化、Qwen3 与 PPL 所需导入，不改变 OmniQuant 数学目标。完整兼容补丁存于：

`code/public_baselines/lightcompress_text_only_imports.patch`

补丁通过以下验证：

- `git diff --check`；
- `git apply --reverse --check`；
- checkout diff 与归档补丁 SHA-256 均为 `8593fca9965613c33f803ef036917291d81bf068a3bf508dc54f20ea2f39dc22`；
- `py_compile` 覆盖 runner、`llmc/__main__.py` 和 `omniq.py`。

## 5 实验步骤

1. 固定 LightCompress 提交并应用最小 Qwen3/text-only 兼容补丁。
2. 使用公开推荐量级的 128×2048 WikiText-2 校准数据运行 36 个 block，每块 20 epochs。
3. 将完成训练的模型部署为 fake-dequantized Hugging Face checkpoint。
4. 从冻结 checkpoint 使用统一 `evaluate_ppl.py` 运行完整 WikiText-2 test PPL。
5. 使用统一 `evaluate_six_tasks.py` 顺序运行六个完整任务，每完成一项即写入 JSON。
6. 依据固定 primary metric 重算宏平均，并与 QDQ-Trust、Bi-HCBA 的冻结结果比较。
7. 计算 checkpoint、配置、tokenizer 和兼容补丁哈希，记录失败运行与恢复过程。

## 6 全量结果

### 6.1 WikiText-2 PPL 与宏平均

| 方法 | 对称性 | 唯一量化校准 token | Test PPL ↓ | 六任务宏平均 ↑ |
|---|---|---:|---:|---:|
| AutoRound/MSE | 对称 | 8,192 | 15.8988 | 61.15% |
| 同 token GPTQModel 7.0 | 对称 | 8,192 | 12.9724 | 60.92% |
| LightCompress OmniQuant | **非对称** | **262,144** | 12.3398 | 63.49% |
| QDQ-Trust | 对称 | 8,192 | **12.2790** | **64.28%** |
| QDQ-Trust + Bi-HCBA | 对称 | 8,192 | **11.9767** | **64.47%** |

相对 LightCompress OmniQuant：

- QDQ-Trust 将 PPL 降低 0.49%，六任务宏平均提高 0.79 个百分点；
- QDQ-Trust + Bi-HCBA 将 PPL 降低 2.94%，六任务宏平均提高 0.98 个百分点。

LightCompress 内置评测在 retry2 完整训练后得到 12.330714 PPL。统一评测器从最终冻结 checkpoint 得到 12.339796。主表使用后者，因为 QDQ-Trust、Bi-HCBA 与其他基线均由同一评测器计算。

### 6.2 六项任务

| 任务 | OmniQuant | QDQ-Trust | QDQ 相对 OmniQuant | Bi-HCBA | Bi-HCBA 相对 OmniQuant |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 51.11% | **52.22%** | +1.11 pp | 52.05% | +0.94 pp |
| ARC-Easy | **76.52%** | 75.00% | -1.52 pp | 75.34% | -1.18 pp |
| HellaSwag | 62.96% | **63.94%** | +0.99 pp | 63.77% | +0.82 pp |
| LAMBADA | 52.65% | 54.90% | +2.25 pp | **56.08%** | +3.43 pp |
| PIQA | 73.29% | 73.23% | -0.05 pp | **73.67%** | +0.38 pp |
| WinoGrande | 64.40% | **66.38%** | +1.97 pp | 65.90% | +1.50 pp |
| 宏平均 | 63.49% | **64.28%** | +0.79 pp | **64.47%** | +0.98 pp |

QDQ-Trust 相对 OmniQuant 为 4 胜 2 负，Bi-HCBA 为 5 胜 1 负。OmniQuant 在 ARC-Easy 上最好，说明本文方法并非逐任务支配；QDQ-Trust 的优势来自其在 ARC-C、HellaSwag、LAMBADA 和 WinoGrande 上的合计收益。

## 7 成本与部署差异

| 项目 | LightCompress OmniQuant | QDQ-Trust | QDQ-Trust + Bi-HCBA |
|---|---:|---:|---:|
| 唯一量化校准 token | 262,144 | 8,192 | 8,192 |
| 量化 epochs/iterations | 20 | 30 | 30 |
| 名义 per-block token-iterations | 5,242,880 | 245,760 | 245,760 |
| 额外选择 token-visits | 0 | 0 | 131,008 |
| 全精度可训练权重 | 0 | 0 | 0 |
| 最终评测 checkpoint | fake-dequantized BF16 权重 | packed W3 | packed W3 |
| 额外推理分支 | 0 | 0 | 0 |

成功的 OmniQuant 量化与保存耗时 9,825.61 秒，即 2.729 GPU-hours。完整 PPL 耗时 17.73 秒，六任务合计 516.67 秒，成功流程总计约 2.878 单卡 GPU-hours。峰值显存未在本轮统一记录，不能补写估计值。

LightCompress 保存的是已经应用量化误差的 fake-dequantized checkpoint，文件大小约 8.16 GB；它没有生成可直接比较部署大小的 packed W3 文件。QDQ-Trust 导出 packed W3。因此，PPL 与准确率属于可比较的模型质量指标，checkpoint 大小、吞吐和实际内存占用不能据此表直接比较。

## 8 执行异常与恢复记录

所有异常都发生在单卡运行中，并保留独立结果目录：

1. 初次运行在 block 0 前因缺少 Qwen3 `position_embeddings` 退出，耗时 60.09 秒。
2. retry1 完成 block 0 后，因旧接口无条件 `output[0]` 删除 batch 维而退出，耗时 323.12 秒。
3. retry2 完成全部 36 块和内置 PPL 12.330714，保存前因重复部署 fake-quant 模块退出，耗时 9,789.24 秒。
4. retry3 完成全部训练并成功部署，写 checkpoint 时因 `/data01` 空间耗尽退出，耗时 9,781.76 秒。919,339,008 字节的不完整文件被移动到 `/var/tmp/perblock_failed_fake_quant_model_retry3_20260825`，没有删除，并明确标记为不可加载。
5. retry4 将 checkpoint 保存到 `/var/tmp`，完整训练、部署与保存成功，退出码为 0。

失败运行合计产生约 5.543 单卡 GPU-hours 的兼容与基础设施开销。这部分不是算法训练成本，不计入主表，但作为复现成本保留。

## 9 结果解释

这项实验解决了 V8 最主要的基线缺口。QDQ-Trust 不仅超过同 token GPTQ 和 AutoRound/MSE，也在更少校准 token、更小名义优化预算和更严格对称 W3 格式下，超过公开 Qwen3 兼容 OmniQuant 的 PPL 与六任务宏平均。由此可以把主张从“仓库同协议锚点领先”推进为“在 Qwen3-4B W3A16/G128 上超过一个公开强 PTQ 实现”。

但该结果仍不足以宣称广义 W3 SOTA。原因有三点：

1. 公开 OmniQuant 使用非对称量化，而本文使用对称量化；这使比较更有利于 OmniQuant，但数值格式并非完全相同。
2. OmniQuant 来自 LightCompress 的 Qwen3 兼容实现，而非原始 OmniQuant 仓库；兼容补丁虽然不改变算法目标，仍应公开。
3. 当前只在 Qwen3-4B 完成该公开基线复现。Qwen3-8B 和 Meta-Llama-3-8B 尚无同实现直接表。

因此，论文可以把该实验作为 Qwen3-4B 主表的公开强基线，同时继续将跨模型结论限定为相对各自 MSE/AutoRound 锚点。

## 10 结果文件

- 源配置：`code/public_baselines/lightcompress_omniquant_qwen3_4b_w3_official.yml`
- 审计 runner：`code/public_baselines/run_lightcompress_baseline.py`
- Qwen3 兼容补丁：`code/public_baselines/lightcompress_text_only_imports.patch`
- 成功运行日志：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/run.log`
- 成功 manifest：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/run_manifest.json`
- PPL：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/wikitext2_ppl_full.json`
- 六任务：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/six_tasks_full.json`
- 比较汇总：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/comparison_summary.json`
- checkpoint provenance：`code/public_baselines/results/lightcompress_omniquant_qwen3_4b_w3_official_retry4_20260825/checkpoint_provenance.json`
- 外置完整 checkpoint：`/var/tmp/perblock_lightcompress_checkpoints/retry4_20260825/fake_quant_model`

完整 checkpoint 的 `model.safetensors` SHA-256 为：

`793dc202c7d93b54f8fb0e667ba8e9daaacd8d1d5a66b670a5affb23c41039c1`
