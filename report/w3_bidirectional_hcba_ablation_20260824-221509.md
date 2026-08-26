# Qwen3-4B W3 双向 HCBA 条件性与顺序消融报告

时间：2026-08-24 22:15:09 CST

## 1 实验目的

V5 的 ICLR 风格审稿指出，原始 Held-out Counterfactual Block Acceptance，简称 HCBA，只与“接受全部候选块”比较，尚未证明以下两个问题：

1. 相对当前已接受模型计算条件边际，是否优于所有块相对原始锚点独立评分后一次性合并；
2. 固定自然层序是否掩盖明显的顺序依赖。

本实验不重新训练模型，不做随机种子消融。所有选择方法复用同一个 Qwen3-4B W3A16 锚点、同一个消费者引导候选和同一份完整 selection 数据，仅改变块价值的计算方式与遍历顺序。实验目标是直接检验 HCBA 的方法假设，并判断是否需要把单向 HCBA 修订为确定性的双向版本。

## 2 实验原理

设锚点为 $M^A$，消费者引导候选为 $M^C$，块集合为 $\{0,\ldots,L-1\}$。三种选择方式如下。

### 2.1 前向条件 HCBA

按 $0\rightarrow L-1$ 遍历。每个块相对当前已接受模型测量完整模型 selection NLL 改善，只有改善不小于 $10^{-5}$ 时才接受。这是 V4/V5 使用的原始方法。

### 2.2 独立评分后合并

每个候选块都只相对最初锚点评分，不让此前接受结果改变参考模型。所有独立改善不小于 $10^{-5}$ 的块一次性合并，然后重新测量组合 NLL。这是检验“条件边际是否必要”的直接对照。

### 2.3 反向条件 HCBA

按 $L-1\rightarrow0$ 遍历，其余接受规则与前向 HCBA 完全一致。该对照不引入随机顺序，也不使用 test 或下游任务调参，直接检验固定自然层序的影响。

若前向与反向都运行，则定义双向 HCBA：只比较二者在同一 selection 数据上的最终 NLL，选择风险更低的组合。test PPL、六任务和 GSM8K 在方向冻结后才打开。

## 3 实验配置

| 项目 | 配置 |
|---|---|
| 基础模型 | Qwen3-4B-Instruct-2507 |
| 量化格式 | integer W3A16，group size 128，对称量化 |
| 锚点 | `loq_qdq_hash_d010_gpu7_s42` |
| 候选 | `hierarchical_lens_qdq_d010` |
| 选择数据 | WikiText-2 raw validation，前 32×2048 |
| 每次选择 token | 65,504 个预测 token |
| 接受阈值 | NLL 改善至少 $10^{-5}$ |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GSM8K | 完整 test split，1,319 题 CoT，batch size 4，不使用 chat template |
| 模型加载 | Transformers，BF16 计算 |
| GPU | 单张 NVIDIA A100 80GB，物理 GPU 3 |
| 并发 | 三种选择与全部评测严格顺序执行，同一时刻只占一张 GPU |
| 随机性 | 复用冻结 checkpoint 与固定数据，无种子消融 |

双向方法使用相同的 65,504 个唯一 selection token，但前向与反向各计算一次，因此产生 131,008 个 selection token-visits。前向加反向选择实测耗时为 975.71 秒。第一阶段 8,192 个校准 token 与 selection 数据合计仍为 73,696 个唯一数据 token；若按计算访问计数，则不应把双向方法简称为“8K-token 方法”。

## 4 代码修改与验证

`select_counterfactual_blocks.py` 新增三种显式模式：

- `conditional_forward`；
- `conditional_reverse`；
- `independent_merge`。

默认模式保持 `conditional_forward`，因此已有调用行为不变。独立模式先恢复锚点再评估下一个块，评分完成后统一合并接受块并重新计算完整 NLL。

构造性单元测试使用两个各自有利、共同替换却有害的块，验证条件选择会拒绝破坏性交互，而独立合并会暴露组合退化。执行命令：

```bash
PYTHONPATH=code pytest -q code/research_propagation/tests/test_select_counterfactual_blocks.py
```

结果：5 passed。没有使用 smoke 模型或 smoke 数据作为论文证据。

## 5 实验步骤

1. 读取现有前向 HCBA 的正式 32×2048 selection 记录。
2. 在相同锚点、候选、selection 数据和阈值下运行 `independent_merge`。
3. 在完全相同协议下运行 `conditional_reverse`。
4. 只比较 selection NLL，冻结最终方向。反向 NLL 更低，因此选择反向模型。
5. 对反向模型运行完整 WikiText-2 test PPL。
6. PPL 通过后，运行六项完整 lm-eval 任务。
7. 六任务通过后，运行完整 1,319 题 GSM8K CoT。
8. 对独立合并与前向 checkpoint 计算 SHA-256，判断它们是否为相同部署模型。

## 6 选择结果

| 选择方式 | 最终 selection NLL ↓ | selection PPL 相对改善 ↑ | 接受块数 | 耗时 |
|---|---:|---:|---:|---:|
| 前向条件 HCBA | 2.410306 | 2.4867% | 13 | 483.01 秒 |
| 独立评分后合并 | 2.410306 | 2.4867% | 13 | 551.64 秒 |
| **反向条件 HCBA** | **2.410064** | **2.5103%** | **10** | 492.70 秒 |

三种方式的初始 NLL 均为 2.435488。前向和独立方式接受完全相同的集合：

```text
[2, 7, 11, 12, 13, 18, 20, 21, 26, 30, 32, 33, 34]
```

两者导出的 `model.safetensors` 也具有相同 SHA-256：

```text
ca89e53c8b09c649cc7c15436bd664b28734d71e3d177d23344fc51773e90bae
```

因此，在自然层序下，条件评分没有改变本候选的选择结果。这个负结论削弱了“原始前向结果已经证明条件交互必要”的表述。

反向 HCBA 接受的集合按层号排序为：

```text
[2, 7, 11, 12, 20, 21, 30, 32, 33, 34]
```

与前向集合相比，反向条件遍历剔除了块 13、18 和 26。后层先进入当前模型后，这三个块不再提供正条件价值。该结果说明条件性确实存在，但只在改变遍历方向后显现。

### 6.1 条件翻转机制

| 块 | 独立锚点 $\Delta$ | 前向当前模型 $\Delta$ | 反向当前模型 $\Delta$ | 反向决策 |
|---:|---:|---:|---:|---|
| 13 | +0.00009273 | +0.00046950 | -0.00007625 | 拒绝 |
| 18 | +0.00128564 | +0.00079963 | -0.00031662 | 拒绝 |
| 26 | +0.00003512 | +0.00042685 | -0.00014767 | 拒绝 |

三个块的独立与前向条件改善均为正，说明它们在锚点或浅层先接受的上下文中有利；当反向遍历已经接受一组后层块后，三者的改善全部变为负。这里观察到的是条件边际的符号翻转，而不是同一正收益的轻微排序变化。该表为双向认证捕获块交互提供了比最终指标更直接的机制证据。

## 7 冻结 test PPL

| 模型 | Test PPL ↓ | 相对自然层序 |
|---|---:|---:|
| QDQ-Trust 锚点 | 12.2790 | +2.52% |
| 前向 HCBA | 11.9894 | 基准 |
| **双向 HCBA 选中的反向模型** | **11.9767** | **降低 0.106%** |

反向模型相对同 token GPTQ 的 12.9724 降低 7.68%，相对 AutoRound/MSE 的 15.8988 降低 24.67%。以 BF16 PPL 10.0557 和 AutoRound/MSE 的差距定义量化退化，反向模型恢复 67.12%，但仍未达到 BF16。

## 8 六任务完整结果

| 任务 | 前向 HCBA | 反向 HCBA | 变化 |
|---|---:|---:|---:|
| ARC-Challenge | 52.2184% | 52.0478% | -0.1706pp |
| ARC-Easy | 74.8737% | **75.3367%** | **+0.4630pp** |
| HellaSwag | 63.4336% | **63.7722%** | **+0.3386pp** |
| LAMBADA | **56.3555%** | 56.0838% | -0.2717pp |
| PIQA | 73.6670% | 73.6670% | 0.0000pp |
| WinoGrande | 65.5091% | **65.9037%** | **+0.3946pp** |
| **宏平均** | 64.3430% | **64.4685%** | **+0.1255pp** |

反向模型在三项任务上提高、一项持平、两项下降，宏平均提高 0.13 个百分点。与 QDQ-Trust 锚点的 64.2782% 相比，双向选择的最终模型提高 0.19 个百分点。差异较小，本文只将其表述为平均准确率保持并略有改善。

## 9 GSM8K 完整结果

| 模型 | Flexible exact match ↑ | Strict exact match ↑ |
|---|---:|---:|
| AutoRound/MSE | 58.61% | 62.24% |
| QDQ-Trust 锚点 | 71.80% | **68.92%** |
| 前向 HCBA | 72.55% | 68.61% |
| **双向 HCBA 选中的反向模型** | **74.07%** | 68.46% |

反向模型相对前向 HCBA 的 flexible exact match 提高 1.52 个百分点，相对 QDQ-Trust 提高 2.27 个百分点。Strict exact match 相对前向下降 0.15 个百分点，相对 QDQ-Trust 下降 0.45 个百分点。该结果支持 flexible 主指标改善，但不支持两个答案抽取口径一致获胜。

## 10 结论

本消融得到三个结论。

1. **前向条件性不是原结果的必要解释。** 自然层序 HCBA 与独立评分后合并接受同一集合，并导出字节级相同的模型。
2. **块价值具有顺序相关的条件性。** 反向遍历在后层已接受的条件下拒绝块 13、18、26，selection NLL、test PPL、六任务宏平均和 GSM8K flexible 指标均优于前向结果。
3. **双向确定性选择比固定自然层序更合理。** 前向与反向都只访问相同 selection 数据，最终方向在打开 test 前由 NLL 冻结。它不消除所有顺序依赖，但用固定两方向覆盖了最直接的拓扑不确定性，并保持零额外推理参数。

论文方法应从固定自然层序 HCBA 修订为 Bidirectional HCBA，简称 Bi-HCBA。与此同时，必须保留独立合并的负结论，不能声称条件贪心在所有方向和候选上都优于独立评分。当前证据支持的更精确主张是：双向条件认证能识别前向独立合并遗漏的后层条件冗余，并在无 test 选择的前提下形成更强的部署模型。

## 11 执行异常与恢复

首次启动使用主环境但未加入本地 AutoRound 包路径，在模型加载前退出；第二次使用旧环境，因 tokenizer 配置版本不兼容退出；第三次在 GPU 7 上因其他共享进程占满显存，在第一次 NLL 前退出。这些运行没有生成选择结果，也未计入实验表。最终正式结果使用当前主环境、`PYTHONPATH=code` 和物理 GPU 3 完整生成。

六任务首次启动误把 GPU 参数写成字符串 `gpu3`，在 CUDA 初始化前退出；修正为整数 `3` 后完整完成。所有正式选择与评测均为单卡顺序运行。

## 12 结果文件

- 选择程序：`code/research_propagation/select_counterfactual_blocks.py`
- 单元测试：`code/research_propagation/tests/test_select_counterfactual_blocks.py`
- 独立选择记录：`code/research_propagation/results/frontier_qwen3_4b_w3_20260824_hcba_ablation/independent_merge_selection.json`
- 独立合并 checkpoint：`code/research_propagation/results/frontier_qwen3_4b_w3_20260824_hcba_ablation/independent_merge/`
- 反向选择记录：`code/research_propagation/results/frontier_qwen3_4b_w3_20260824_hcba_ablation/conditional_reverse_selection.json`
- 反向 checkpoint：`code/research_propagation/results/frontier_qwen3_4b_w3_20260824_hcba_ablation/conditional_reverse/`
- 反向 test PPL：`code/research_propagation/results/frontier_qwen3_4b_w3_20260824_hcba_ablation/conditional_reverse_test_ppl.json`
- 反向六任务：`code/research_propagation/results/six_task_20260824_hcba_order_ablation/conditional_reverse_hcba.json`
- 反向 GSM8K：`code/research_propagation/results/generation_20260824_hcba_order_ablation/conditional_reverse_hcba.json`
