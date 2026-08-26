# W3 QDQ 因果消融六任务报告（2026-08-22 20:12）

## 实验目的

验证 W3 正向结果究竟来自传播/词表路由损失本身，还是来自部署态 QDQ 信赖域对不受控量化器更新的约束。该消融直接比较仓库 MSE、无 QDQ 的 LOQ、完整 LOQ+QDQ，避免把工程组合的整体提升错误归因给新约束。

## 实验原理

三组实验共享同一全精度模型、量化格式、校准 token、seed 和优化预算。无约束 LOQ 与完整方法使用相同的中间 Huber response loss 和末块 Band-RKL/FKL，唯一关键区别是是否在每次量化器更新后执行 anchor-error-normalized post-QDQ displacement projection。若传播损失单独有效，则无约束 LOQ 不应系统性低于仓库 MSE；若 QDQ 是必要机制，则加入约束后应同时改善 PPL 和多数下游任务。

## 实验配置

- 模型：Qwen3-4B-Instruct-2507
- 量化：W3A16，group size 128
- 校准：Pile-10k，16 samples × sequence length 512 × 30 iterations
- batch size：8
- seed：42
- 基线：AutoRound MSE
- 消融：LOQ Huber + terminal Band-RKL/FKL，无 QDQ
- 完整方法：同一 LOQ + weight-QDQ，δ=0.10
- PPL：WikiText-2 raw test，sequence length 2048
- 准确率工具：lm-evaluation-harness
- 规定任务：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande
- 指标：ARC-C/ARC-E/HellaSwag 使用 acc_norm，其余使用 acc
- GPU：A100 80GB

## 实验步骤

1. 复用相同协议生成的仓库 MSE、无约束 LOQ 和完整 LOQ+QDQ checkpoints。
2. 对每个 checkpoint 运行完整 WikiText-2 PPL，sequence length 固定为 2048。
3. 对三个 checkpoint 使用相同 batch size 和任务版本逐任务评测六项准确率。
4. 统一用 `summarize_six_tasks.py` 重新选择协议指标并计算宏平均与成对差值。

## 实验结果

### PPL

| 方法 | WikiText-2 PPL ↓ | 相对无约束 LOQ |
|---|---:|---:|
| AutoRound MSE | 15.898841 | -14.46% |
| LOQ，无 QDQ | 18.586733 | — |
| LOQ + QDQ | 12.278954 | -33.94% |

### 六项准确率

| 方法 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | WinoGrande | Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| AutoRound MSE | 49.49 | 74.16 | 60.45 | 47.66 | 72.14 | 62.98 | 61.15 |
| LOQ，无 QDQ | 47.53 | 76.14 | 58.40 | 45.10 | 71.71 | 64.96 | 60.64 |
| LOQ + QDQ | 52.22 | 75.00 | 63.94 | 54.90 | 73.23 | 66.38 | 64.28 |

完整方法相对无约束 LOQ 的任务差值为：

- ARC-C：+4.69 个百分点
- ARC-E：-1.14 个百分点
- HellaSwag：+5.54 个百分点
- LAMBADA：+9.80 个百分点
- PIQA：+1.52 个百分点
- WinoGrande：+1.42 个百分点
- Macro：+3.64 个百分点，5/0/1 胜/平/负

无约束 LOQ 相对仓库 MSE 的 macro 低 0.51 个百分点、PPL 高 16.91%；完整方法相对仓库 MSE 则 macro 高 3.13 个百分点且六项全部胜出。由此可以排除“传播损失本身已经足够”这一解释。

## 结论

QDQ 是 W3 工作区的必要因果组件，而非装饰性正则：同一传播目标在无约束时比仓库 MSE 更差，加入部署态信赖域后同时取得显著 PPL 改善和 5/6 的成对任务改善，并最终在 6/6 任务上超过仓库基线。ARC-E 的单项负差说明约束并非对每个任务单调改善，也必须如实保留。

该结果与 W4 安全区形成互补：W4 投影几乎不激活，传播路由目标可直接改善；W3 更新跨越更多量化边界，QDQ 将有用的行为梯度限制在可部署的安全邻域中。

## 原始证据

- `code/research_propagation/results/six_task_qwen3_4b_w3_s42_ablation_20260822/summary.json`
- `code/research_propagation/results/six_task_qwen3_4b_w3_s42_ablation_20260822/loq_unconstrained_w3_s42.json`
- `code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/mse_standard_w3_s42.json`
- `code/research_propagation/results/six_task_qwen3_4b_w3_s42_20260822/loq_qdq_w3_s42.json`
- 无约束 checkpoint：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/loq_unconstrained_gpu7_s42/`
- 完整 checkpoint：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/loq_qdq_hash_d010_gpu7_s42/`

## 剩余风险

- 当前因果六任务消融只有 seed 42；多 seed 显著性仍主要来自 PPL。
- ARC-E 对无约束版本更有利，说明任务间存在权衡；论文不能声称逐任务单调性。
- 该结果证明约束必要，但尚不能单独证明 anchor-error normalization 优于所有其他信赖域定义；需要保留 code-flip、response-diagonal 等对照。
