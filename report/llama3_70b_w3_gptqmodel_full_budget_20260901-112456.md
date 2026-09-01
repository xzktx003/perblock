# Llama 3 70B W3 完整预算 GPTQModel-v7 正式基线报告

时间：2026-09-01 11:24:56 CST

## 1. 实验目的

补齐论文目标中的最后一个大模型规模，在经过官方权重哈希确认的 Meta Llama 3 70B 基础模型上运行与 Qwen3-4B/8B/14B/32B 相同的完整预算 GPTQModel-v7 W3 基线，并同时报告 PPL-2048、六任务准确率、实际 packed 平均位宽和物理 payload。该实验不冒充 Llama-3.1-70B，也不在缺少同模型其他方法时声称 70B SOTA。

## 2. 实验原理

GPTQ 使用校准激活构造逐层二阶近似，在顺序量化权重列时把当前量化误差补偿到未量化列。本实验采用 GPTQModel 7.0.0 的 activation order、true sequential 和 static groups，量化目标为对称整数 W3A16/G128。

70B BF16 checkpoint 为 141,107,497,872 bytes，无法整体放入单张 80 GB A100。GPTQModel 的未量化模型先在 CPU 建立 checkpoint-backed lazy source，再逐层搬运到唯一可见 GPU；完成层写入位于本次结果目录的临时 offload 空间。该调整只改变内存执行方式，不改变校准样本、Hessian 统计、量化位宽或 GPTQ 更新规则。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/llama3-70b-hf`，Meta Llama 3 70B base |
| 模型身份 | 70.553706496B stored parameters；80 层；hidden size 8192；首末 shard SHA-256 与官方 Meta-Llama-3-70B 一致 |
| 方法 | GPTQModel 7.0.0 |
| 权重格式 | symmetric integer W3A16，group size 128 |
| GPTQ 选项 | `desc_act=true`、`true_sequential=true`、`static_groups=true` |
| 校准集 | `NeelNanda/pile-10k` |
| 校准预算 | 128 个样本，每个 2048 token，seed 42 |
| 量化 batch | 1 |
| PPL | WikiText-2 raw test，seqlen 2048，141 segments，288,627 tokens |
| 准确率 | lm-eval：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测 batch | 1 |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 2 |
| 推理加载 | GPTQModel loader，Torch backend，BF16 非量化算子 |
| 结果目录 | `code/research_propagation/results/llama3_70b_w3_gptqmodel_full_128x2048_20260901-013557/` |

## 4. 实验步骤

1. 读取 config 与 30 个 safetensors header，完成模型规模和架构身份门禁；
2. 检查 `/data01` 可用空间：599,893,811,200 bytes，高于保守门禁 316,574,734,112 bytes；
3. 按 seed 42 导出 Pile-10k 的 128×2048 token 窗口；
4. 在单卡上逐层运行 GPTQModel-v7 W3/G128，完成层使用结果目录内的 checkpoint-backed offload；
5. 保存 native packed checkpoint；
6. 使用 seqlen 2048 评测 WikiText-2 PPL；
7. 依次完成六项 lm-eval 任务；
8. 根据参考模型逻辑参数量和 packed safetensors payload 审计实际平均位宽；
9. 质量门禁通过后删除 packed checkpoint，保留 JSON、校准 token 和完整日志。

## 5. 实验结果

### 5.1 WikiText-2 与六任务

| 指标 | 结果 |
|---|---:|
| WikiText-2 PPL | **7.5618847** |
| ARC-Challenge (`acc_norm`) | 36.9454% |
| ARC-Easy (`acc_norm`) | 59.2172% |
| HellaSwag (`acc_norm`) | 72.5752% |
| LAMBADA (`acc`) | 68.7173% |
| PIQA (`acc`) | 72.9053% |
| WinoGrande (`acc`) | 69.3765% |
| 六任务宏平均 | **63.2895%** |

六个任务均完整结束，没有缺失值或非有限分数。该结果首先构成 70B 同协议 GPTQ 锚点；在 AutoRound、QuaRot/旋转候选和 DPRQ 尚未完成前，不能据此判断 70B Pareto 前沿。

### 5.2 实际平均位宽与存储

| 项目 | 结果 |
|---|---:|
| 总逻辑参数 | 70,553,706,496 |
| W3 量化参数 | 68,451,041,280（97.0198%） |
| 非量化参数 | 2,102,665,216 |
| 算法平均位宽 | 3.508705 bit/parameter |
| packed payload | 29.028824 GiB |
| 实际 packed 平均位宽 | **3.534268 bit/parameter** |
| packed 开销 | 0.025563 bit/parameter |
| 相对 BF16 理论压缩比 | 4.5601× |

虽然量化矩阵使用 W3，embedding、LM head、norm 和其他残余参数仍保留 BF16，且 packed tensor 存在索引/对齐开销，因此端到端平均位宽是 3.5343 bit，而不是精确 3.0 bit。这正是本文使用实际平均位宽而非方法名称比较的原因。

### 5.3 时间与资源

| 阶段 | 用时 |
|---|---:|
| GPTQ 量化与保存 | 1:43:00 |
| PPL | 233.52 s |
| 六任务累计 | 28,746.59 s（约 7.99 h） |
| 完整协议 | 35,267.38 s（约 9.80 h） |
| 量化进程最大 RSS | 13,729,356 KiB |

本次总耗时主要来自 70B 的完整六任务 batch-1 评测，而不是量化阶段。量化日志显示逐层计算期间 GPU 显存可控，未发生 OOM。

## 6. 质量门禁与清理

正式质量门禁全部通过：PPL 有限、六任务完成、实际 packed 位宽高于算法位宽且开销小于 0.1 bit/parameter。随后删除 packed checkpoint 31,187,369,379 bytes（29.0455 GiB），不可恢复；结果目录保留约 18 MiB 的 JSON 与日志。

临时 `gptq_offload` 目录在 packed checkpoint 成功保存后已不存在。该次运行的 offload 清理字节数原本记录在 checkpoint 内部元数据中，随后与 checkpoint 一起删除；不影响 PPL、任务或位宽证据。runner 已修正为后续在删除 checkpoint 前把 `gptqmodel_v7_metadata.json` 复制到结果根目录。

## 7. 结论与下一步

Llama 3 70B 的完整预算 GPTQModel-v7 正式锚点已经闭合：在实际 3.534268 bit/parameter 下取得 7.561885 PPL 与 63.2895% 六任务宏平均。下一步应保持单实验运行，先完成 QuaRot/旋转基线，再运行完整预算 AutoRound；只有得到相同约 3.53 bit 邻域的候选与参考 checkpoint 后，才能执行 DPRQ 条件认证并把 70B 结果纳入 V15 Pareto 表。
