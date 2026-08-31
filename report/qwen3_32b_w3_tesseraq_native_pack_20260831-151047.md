# Qwen3-32B TesseraQ 原生 W3 正式实验报告

## 1. 实验目的

补齐 Qwen3-32B 的 TesseraQ W3A16/G128 强基线，在与 AutoRound、DPRQ、OmniQuant 相同的端到端平均位宽下比较 PPL 与六任务能力，并检验“优化态 scale 与部署态 FP16 scale 网格失配”能否从 4B/8B/14B 扩展到 32B。

## 2. 实验原理

TesseraQ 冻结全精度权重，在每个 block 上运行 10 个 threshold 阶段，每阶段 250 次更新，联合优化 clipping、离散舍入状态和 group scale。训练完成后，从 fake checkpoint 恢复 W3 code $c$ 和 zero-point $z$，冻结两者，并在每组上计算闭式部署 scale：

\[
s_g^*=\frac{\sum_i(c_i-z_g)w_i}{\sum_i(c_i-z_g)^2}.
\]

该 scale 随后投影到运行时实际保存的 FP16 网格。模型以 native AutoRound asymmetric W3 格式打包，直接表示 0–7 zero-point。部署投影不使用额外数据、不训练参数、不改变离散码。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-32B，32.762123B 逻辑参数，64 个 block |
| 公开实现 | ModelTC/LightCompress，commit `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 量化 | asymmetric integer W3A16，group size 128 |
| 校准 | C4，256×2048，preprocess `c4_gptq` |
| TesseraQ 预算 | 10 stages × 250 iterations/block，batch size 2 |
| 全精度权重 | 冻结 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 2 |
| 训练入口 | `code/public_baselines/run_lightcompress_tesseraq_qwen3_w3_packed_20260829.sh 32b 2` |
| 续接入口 | `code/public_baselines/resume_tesseraq_qwen3_32b_pack_eval_20260830.sh 2` |
| 结果目录 | `code/public_baselines/results/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829/` |

固定 seed 42 仅定义配置，不做种子消融。

## 4. 实验步骤

1. 校验模型身份、32.762B 参数规模、64 层结构和公开代码提交。
2. 使用固定 C4 配方对全部 block 运行 TesseraQ，并保存分片 fake checkpoint。
3. 根据 `model.safetensors.index.json` 读取 2 个 shard 中的量化状态。
4. 恢复并冻结 31,205,621,760 个 W3 code 和 243,793,920 个 group zero-point。
5. 执行闭式 FP16 scale 投影，保存 native packed checkpoint。
6. 从 packed 模型重载，完成 PPL-2048 与六任务评测。
7. 对算法 bit 与物理 safetensors payload 做逐 bit 审计。
8. 全部门禁通过后删除 63 GB BF16 fake checkpoint。

## 5. 实验结果

### 5.1 同平均位宽质量—存储 Pareto

| 方法 | 平均 bit | WikiText-2 PPL↓ | 六任务宏平均↑ | 位宽证据 |
|---|---:|---:|---:|---|
| GPTQModel-v7 | 3.7627 | 8.982106 | 71.0292% | 实际 packed |
| OmniQuant | 3.759005 | **8.222210** | 73.4863% | 等价 |
| TesseraQ + native projection | 3.759005 | 8.314903 | 73.5947% | 实际 packed |
| DPRQ | 3.759005 | 8.572186 | 73.6897% | 实际 packed |
| AutoRound | 3.759005 | 8.569966 | **73.7174%** | 实际 packed |

TesseraQ 的相对变化为：

- 相对 AutoRound：PPL 降低 2.9762%，宏平均低 0.1226 个百分点；
- 相对 DPRQ：PPL 降低 3.0014%，宏平均低 0.0950 个百分点；
- 相对 OmniQuant：PPL 高 1.1273%，宏平均高 0.1084 个百分点。

因此，OmniQuant、TesseraQ 与 AutoRound/DPRQ 构成三个互不支配的 Pareto 区域；不能用单一 PPL 或宏平均宣称统一 SOTA。TesseraQ 显著收窄了 32B 上“最低 PPL”与“最高任务均值”之间的差距。

逐任务结果：

| ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | 宏平均 |
|---:|---:|---:|---:|---:|---:|---:|
| 59.8976% | 81.6919% | 80.3924% | 66.1168% | 80.3047% | 73.1650% | 73.5947% |

### 5.2 部署投影误差

| 指标 | 数值 |
|---|---:|
| 量化 Linear | 448 |
| 直接 metadata scale 的 QDQ SSE | 284.913382 |
| 闭式 FP16 scale 投影后的 QDQ SSE | 12.033442 |
| 投影后/直接 metadata SSE | 4.2235% |
| SSE 降低比例 | 95.7765% |
| 最大绝对部署漂移 | 0.00329590 |

对应的跨规模结果为：4B 95.64%、8B 96.03%、14B 95.91%、32B 95.78%。部署网格失配及闭式投影收益在四个Qwen3规模上高度稳定。

### 5.3 实际位宽与存储

| 指标 | 数值 |
|---|---:|
| 算法平均位宽 | 3.759004654 bit/parameter |
| 实际 payload 平均位宽 | 3.759004654 bit/parameter |
| packed payload | 14.336893 GiB |
| 相对 BF16 压缩率 | 4.2564× |

算法与物理payload逐bit一致。32B平均位宽低于4B/8B/14B，是因为被W3量化的Transformer Linear占总参数比例更高，并非使用了低于3 bit的矩阵编码。

### 5.4 计算成本

| 阶段 | 时间 |
|---|---:|
| TesseraQ训练与fake保存 | 33,392.46秒（9.2757 GPU-hours） |
| sharded fixed-code打包 | 688.93秒（0.1914 GPU-hours） |
| PPL-2048 | 440.57秒 |
| 六任务 | 111,906.67秒（31.0852 GPU-hours） |
| 打包与评测续接总计 | 113,088秒（31.4133 GPU-hours） |

六任务耗时异常高来自通用Torch `QuantLinear`参考路径，而不是量化训练成本。本文没有native W3 kernel延迟数据，因此该耗时只作为复现实验资源披露，不能反向解释为部署吞吐。

### 5.5 执行异常与恢复

首次长运行的对话终端中断后留下一个失去父级日志管道的孤儿进程；它在block 11停止产生可审计进度，未保存模型。第二次预检因孤儿进程仍占用约40GB显存而在pretrain评测阶段OOM。两次日志分别保存在：

- `code/public_baselines/results/lightcompress_tesseraq_qwen3_32b_w3_native_pack_interrupted_20260829-215620/`
- `code/public_baselines/results/lightcompress_tesseraq_qwen3_32b_w3_native_pack_preflight_oom_20260829-221836/`

正式训练随后在持久tmux终端从头执行，return code 0。训练完成后，通用packer因只支持单个`safetensors`文件而拒绝32B的2-shard checkpoint；该错误发生在训练完成后，没有修改模型。加入HF shard-index只读支持并通过7项测试后，仅续接打包和评测，没有重复训练。

### 5.6 Checkpoint清理

全部评测与位宽门禁通过后，删除了：

`/var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829`

共释放66,999,143,259 bytes，删除不可恢复。最终14.3369GiB native packed模型和全部正式证据保存在项目`code/`目录。

## 6. 结果解释

Qwen3四个规模呈现两个层次的结论。

第一，方法质量排序依赖模型规模：TesseraQ在14B双指标领先，在32B形成接近两端最优点的Pareto，在4B/8B则没有超过DPRQ。增加局部重构预算不是普遍充分条件。

第二，部署失配机制不依赖上述排序：四个规模中，直接把优化态scale写入FP16部署网格都会产生显著额外误差，而冻结code后的闭式投影稳定消除约96%的该项SSE。该现象比某一个模型上的分数领先更适合作为论文的机制主线。

## 7. 结论

Qwen3-32B TesseraQ原生W3实验完成。它在实际3.759005 bit/parameter下将AutoRound/DPRQ的PPL降低约3%，同时把宏平均回退限制在0.123/0.095个百分点；与OmniQuant则形成PPL—准确率Pareto。至此Qwen3-4B/8B/14B/32B的TesseraQ强基线和真实部署位宽证据均已补齐。下一步应把四规模部署失配曲线做成论文Figure 1，并补齐Qwen3-4B/8B的完整预算GPTQ；Llama-3.1-70B仍按计划最后执行。
