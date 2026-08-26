# W3 六项下游任务配对验证报告

时间：2026-08-22 18:59:32 CST

## 实验目的

验证 QDQ-manifold LOQ 在降低 WikiText-2 PPL 的同时，是否破坏仓库原本较好的下游能力。严格使用仓库 `AGENTS.md` 规定的 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande 六项任务，对相同模型、位宽、校准 token 和随机种子的仓库 AutoRound/MSE 与当前候选进行完整配对评测。

## 实验原理

PPL 只能衡量自回归似然，不能替代选择题、常识推理和词预测准确率。主结论要求两个条件同时成立：

1. WikiText-2 sequence-length-2048 PPL 不高于强基线；
2. 六项任务宏平均不退化，并报告逐任务胜负，避免宏平均掩盖严重单任务回撤。

本报告统一采用常见 normalized accuracy：ARC-C、ARC-E、HellaSwag 使用 `acc_norm`；LAMBADA、PIQA、WinoGrande 使用 `acc`。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-4B-Instruct-2507` |
| 量化 | W3A16，symmetric，group size 128 |
| 校准集 | NeelNanda/pile-10k |
| 校准预算 | 16 samples × 512 tokens，30 iterations，batch 2 |
| 随机种子 | 42 |
| 基线 | AutoRound/MSE，同校准 token |
| 候选 | 中间层 Huber + 末层 Band-RKL/FKL + QDQ displacement trust，budget 0.10 |
| 可训练参数 | rounding/clipping/scale；FP 权重全部冻结 |
| 评测工具 | lm-evaluation-harness，本地已安装版本；task-by-task，预初始化 Transformers 模型 |
| 评测 batch | 8 |
| 评测 dtype | bfloat16 |
| GPU | 基线物理 GPU 5；候选物理 GPU 7；均为 NVIDIA A100-SXM4-80GB |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |

## 实验步骤

1. 使用完全相同的 Pile-10k token windows 分别导出 AutoRound/MSE 和 LOQ+QDQ packed W3 检查点。
2. 分别加载 packed 检查点，以 task-by-task 模式顺序运行六项 lm-eval 任务。
3. 每完成一个任务立即写入 JSON checkpoint，保留 raw metric、样本数与耗时。
4. 通过 `summarize_six_tasks.py` 强制按固定 primary metric 重算宏平均，避免旧 evaluator 在 ARC-E 上优先选择 raw `acc`。
5. 将六任务结果与完整 WikiText-2 PPL 一并判断。

## 实验结果

| 任务 | AutoRound/MSE | LOQ+QDQ | 绝对提升 |
|---|---:|---:|---:|
| ARC-Challenge (`acc_norm`) | 49.49 | **52.22** | **+2.73** |
| ARC-Easy (`acc_norm`) | 74.16 | **75.00** | **+0.84** |
| HellaSwag (`acc_norm`) | 60.45 | **63.94** | **+3.50** |
| LAMBADA OpenAI (`acc`) | 47.66 | **54.90** | **+7.24** |
| PIQA (`acc`) | 72.14 | **73.23** | **+1.09** |
| WinoGrande (`acc`) | 62.98 | **66.38** | **+3.39** |
| **六任务宏平均** | **61.15** | **64.28** | **+3.13** |

逐任务胜/平/负为 **6/0/0**。相对宏平均提升为 5.12%。

| PPL 指标 | AutoRound/MSE | LOQ+QDQ | 相对变化 |
|---|---:|---:|---:|
| WikiText-2 PPL（2048） | 15.8988 | **12.2790** | **-22.77%** |

## 结果解释

当前 W3 候选同时改善 PPL 和六项准确率，没有出现“用似然换任务能力”的冲突。最大收益来自 LAMBADA（+7.24 个百分点），与 PPL 大幅下降方向一致；ARC、HellaSwag、PIQA 和 WinoGrande 也全部为正，说明收益并非只来自词预测任务。

这组结果否定了“当前筛选方法在同协议下普遍破坏仓库量化效果”的假设，但仍有三个边界：

1. 当前是单模型、单 seed 的下游表；PPL 已有三 seed，任务准确率还需跨模型/更多 seed。
2. 校准预算是快速筛选的 16×512×30，不能代替仓库 W4 128×512×200 或 W2 AutoRound-Best 512×2048×1000 公平复验。
3. GPTQModel 7.0 的同 token PPL 已完成，下游六任务正在运行；其结果完成前不能声称超过所有强基线。

## 复现命令与证据

```bash
bash code/research_propagation/run_six_task_eval_20260822.sh \
  code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/loq_qdq_hash_d010_gpu7_s42 \
  loq_qdq_w3_s42 7 qwen3_4b_w3_s42_20260822 8
```

- 聚合表：`code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/paired_summary.json`
- 候选 raw：`code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/loq_qdq_w3_s42.json`
- 基线 raw：`code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/mse_standard_w3_s42.json`
- PPL/部署审计：`report/w3_qdq_trust_screen_20260822-1705.md`
