# Qwen3-8B W3 Bi-HCBA 跨规模验证与能力保持失败报告

时间：2026-08-25 01:43:05 CST

## 1 实验目的

V6 的主要审稿风险是 Bi-HCBA 只在 Qwen3-4B 上验证。本实验把消费者引导候选、前向/反向条件块认证、WikiText-2 test PPL 和规定六任务完整迁移到 Qwen3-8B，检验第二阶段能否同时改善语言建模风险与下游平均准确率。

实验还追加两项不使用下游标签的选择信号：16×2048 FP teacher alignment，以及 C4 validation 32×2048 PPL。目的不是事后调权重，而是检查现有通用验证指标能否在 test 前识别下游回退。

## 2 实验原理

锚点为已有 Qwen3-8B QDQ-Trust W3 checkpoint。消费者候选使用与 Qwen3-4B 完全相同的中间 logit-lens 提议、Huber 梯度冲突投影和 QDQ 位移约束。Bi-HCBA 分别按自然层序和反向层序遍历，每次只接受降低当前完整模型 selection NLL 的块。

方向首先由 WikiText-2 selection NLL 冻结。由于反向方向 NLL 更低，主协议选中反向模型。test PPL 与六任务随后打开。为诊断跨域选择问题，实验在结果已知后补充 C4 和 teacher alignment；这些诊断不能被倒推成事先成立的方法保证。

## 3 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-8B` |
| 量化格式 | integer W3A16，group size 128，对称量化 |
| QDQ 锚点 | `qwen3_8b_w3_s42_20260822/loq_qdq_hash_d010_gpu0_s42` |
| 校准数据 | NeelNanda/pile-10k，16×512，8,192 token |
| 训练 | 每块 30 iterations，batch size 2，SignSGD，cosine scheduler |
| 可训练范围 | rounding、clipping、scale；FP 权重冻结 |
| QDQ | anchor-normalized weight displacement，budget 0.10，4096 samples/layer |
| 消费者候选 | middle consumer projection，32 positions，anchor strength 0.05 |
| 选择数据 | WikiText-2 raw validation，32×2048，65,504 token |
| C4 诊断 | C4 validation，固定前 32×2048，65,504 token |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 单张 NVIDIA A100 80GB；量化与评测严格顺序 |
| 随机性 | 固定既有 seed 42 协议，不做种子消融 |

消费者候选量化调优耗时 335.98 秒，峰值 VRAM 7.22GB、峰值 RAM 14.49GB。前向与反向选择耗时分别为 691.99 秒和 679.04 秒。

## 4 实验步骤

1. 复用已有 QDQ-Trust 8B checkpoint 作为锚点。
2. 按 4B 正式配方训练完整 36 块消费者候选。
3. 在相同 32×2048 selection 数据上分别运行前向与反向 HCBA。
4. 仅按 selection NLL 选择反向方向并冻结 checkpoint。
5. 运行完整 WikiText-2 test PPL。
6. PPL 改善后运行规定六项完整 lm-eval 任务。
7. 六任务发现宏平均回退，因此不继续运行昂贵的 GSM8K。
8. 为分析选择失效，补充前向模型的 test PPL 与六任务，并对锚点、前向、反向模型运行 C4 PPL 和 teacher alignment。

## 5 候选与选择结果

完整消费者候选的 WikiText-2 full validation PPL 为 12.5001。selection 子集上，锚点 NLL 为 2.385086。

| 方向 | 最终 selection NLL ↓ | 相对 PPL 改善 ↑ | 接受块数 | 接受集合 |
|---|---:|---:|---:|---|
| 前向 | 2.358243 | 2.6486% | 8 | [4, 7, 11, 21, 28, 29, 33, 34] |
| **反向** | **2.357598** | **2.7114%** | 10 | [4, 7, 11, 14, 21, 24, 28, 29, 33, 34] |

反向集合是前向集合加块 14 和 24。它与 4B 的关系相反：4B 反向集合是前向集合删去三个块。该差异说明双向作用不是复刻固定层号启发式。

## 6 WikiText-2 test PPL

| 模型 | Test PPL ↓ | 相对 QDQ 锚点 |
|---|---:|---:|
| QDQ-Trust 锚点 | 11.5097 | 基准 |
| 前向 HCBA | 11.2064 | -2.635% |
| **反向 HCBA** | **11.1968** | **-2.718%** |

两个方向均显著改善 test PPL，且 selection NLL 更低的反向方向也获得更低 test PPL。因而 Bi-HCBA 的同域语言建模选择成功泛化。

## 7 六任务完整结果

| 任务 | QDQ-Trust 锚点 | 前向 HCBA | 反向 HCBA |
|---|---:|---:|---:|
| ARC-Challenge | 51.79% | **51.88%** | 50.77% |
| ARC-Easy | **75.88%** | 75.84% | 75.76% |
| HellaSwag | **70.44%** | 70.30% | 70.27% |
| LAMBADA | **62.06%** | 61.56% | 61.69% |
| PIQA | 75.24% | **75.35%** | 75.24% |
| WinoGrande | **69.53%** | 68.43% | 68.43% |
| **宏平均** | **67.49%** | 67.23% | 67.03% |

前向相对锚点回退 0.27 个百分点，反向回退 0.47 个百分点。两个模型仍高于 AutoRound/MSE 的 65.27%，但都没有改善当前 QDQ-Trust 锚点。单项差异多数小于各任务一次评测的标准误，然而宏平均方向一致为负，因此本实验不能作为 Bi-HCBA 的跨模型能力保持正证据。

## 8 C4 跨域 PPL 诊断

| 模型 | C4 validation PPL ↓ |
|---|---:|
| 4B QDQ 锚点 | 19.8836 |
| 4B 前向 HCBA | 19.7995 |
| **4B 反向 HCBA** | **19.7495** |
| 8B QDQ 锚点 | 18.0909 |
| **8B 前向 HCBA** | **17.8575** |
| 8B 反向 HCBA | 17.8660 |

4B 的 WikiText 与 C4 都偏好反向方向；8B 的 WikiText 偏好反向，而 C4 偏好前向，出现方向排序冲突。但是，8B 前向虽然 C4 最优，其六任务宏平均仍低于锚点。因此跨域 PPL 非退化或简单方向投票不能单独保证下游能力保持。

## 9 Teacher alignment 诊断

| 模型 | Top-1 agreement ↑ | Fragile agreement ↑ | Confident flip ↓ | Margin violation ↓ |
|---|---:|---:|---:|---:|
| 4B QDQ 锚点 | 78.997% | 50.212% | 10.187% | 0.8356 |
| 4B 反向 HCBA | 78.557% | 49.642% | 10.577% | 0.8678 |
| 8B QDQ 锚点 | 81.076% | 52.266% | 8.871% | 0.7562 |
| 8B 反向 HCBA | 80.725% | 51.499% | 9.077% | 0.7729 |

严格非退化安全门同时拒绝 4B 正候选和 8B 回退候选。4B 的 alignment 退化甚至不弱于 8B，说明这些 token-level FP 一致性指标无法区分当前下游结果。把该安全门直接拼接进 Bi-HCBA 会产生明显假阴性。

## 10 尝试过但不成立的修复

1. **更低 selection NLL：** 选择反向 8B，PPL 更好但宏平均回退更多。
2. **更少接受块：** 前向只有 8 块，宏平均仍回退 0.27 个百分点。
3. **严格 teacher alignment 非退化：** 同时拒绝 4B 正候选与 8B 负候选。
4. **C4 跨域 PPL：** 8B 前向在 C4 最优，但仍未保持六任务锚点。

这些失败说明当前问题不是再调一个顺序或标量权重，而是 LM NLL 与任务能力之间存在不可消除的目标错位。

## 11 结论

Bi-HCBA 在 Qwen3-8B 上稳定降低 selection、WikiText test 和 C4 PPL，但没有保持 QDQ-Trust 的六任务宏平均。它因此只跨模型验证了“语言建模风险选择”，没有跨模型验证“能力安全组合”。

论文中必须据此做两项修订：

1. Qwen3-4B 的 Bi-HCBA 仍是完整正结果，但不能推广成跨模型普遍有效的第二阶段。
2. Qwen3-8B 应完整报告为 PPL 正、任务平均负的混合结果；最终部署若要求通用任务能力，应回退到 QDQ-Trust 锚点。

后续方法若要解决该失配，需要预先定义与任务能力相关、但不使用 test 标签的独立验证风险。仅靠 WikiText、C4 或 token-level FP alignment 无法从现有两个模型中可靠区分正负候选。任何新的风险组合都必须在第三个模型或预注册协议上验证，不能继续对当前结果事后调权重。

## 12 结果文件

- 8B 消费者候选：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/hierarchical_lens_qdq_d010/`
- 前向选择：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/conditional_forward_selection.json`
- 反向选择：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/conditional_reverse_selection.json`
- 前向 test PPL：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/conditional_forward_test_ppl.json`
- 反向 test PPL：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/conditional_reverse_test_ppl.json`
- 前向六任务：`code/research_propagation/results/six_task_20260825_qwen3_8b_hcba_direction/qwen3_8b_forward_hcba.json`
- 反向六任务：`code/research_propagation/results/six_task_20260824_qwen3_8b_bihcba/qwen3_8b_bihcba.json`
- C4 指标：各 checkpoint 下的 `ppl_c4_validation_32x2048.json`
- Teacher alignment：各 checkpoint 下的 `teacher_alignment_validation_16x2048.json`
- 安全门诊断：`code/research_propagation/results/frontier_qwen3_8b_w3_20260824/alignment_safe_selection.json`
