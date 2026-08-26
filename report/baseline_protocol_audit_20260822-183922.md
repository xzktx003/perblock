# 仓库原方法与当前低比特方法的公平协议审计

时间：2026-08-22 18:39:22 CST

## 实验目的

核查“当前修改后效果特别差”是否来自算法本身退化，还是来自位宽、校准预算或评测协议不一致；明确当前结果中哪些可以与仓库原方法比较，哪些只能作为快速筛选或压力测试。

## 实验原理

量化比较只有在模型、位宽、group size、校准语料、样本数、校准序列长度、优化迭代、随机种子和测试协议一致时才是配对比较。PPL 还必须固定测试语料和 sequence length。任何一个关键维度不同，绝对数值只能描述各自设置，不能用来声明算法优劣。

## 实验配置审计

| 协议 | 位宽 | 校准样本 | 校准长度 | 迭代 | batch | 用途 |
|---|---:|---:|---:|---:|---:|---|
| 当前 W3/W2 快速筛选 | W3/W2A16 | 16 | 512 | 30 | 2 | 低成本方法筛选 |
| 仓库既有 W4 研究协议 | W4A16 | 128 | 512 | 200 | 8 | 与仓库 2026-04 至 2026-06 W4 表保持连续 |
| AutoRound 文档基础预设 | W4A16 | 128 | 2048 | 200 | 8 | 通用官方 recipe |
| AutoRound-Best 文档预设 | W2A16 | 512 | 2048 | 1000 | 8 | 文档明确推荐的 2-bit 高精度 recipe |

统一 PPL 测试配置：WikiText-2 raw test，sequence length 2048，146 个完整片段，298,862 个预测 token，bfloat16。

## 实验步骤

1. 读取仓库 `code/docs/step_by_step_CN.md` 的 recipe 推荐与详细参数表。
2. 读取仓库既有 W4 报告，核验本地研究实际使用的 128×512×200 配置。
3. 对照当前 `quantize_consumer_projected.py` 检查点的 `exp_config.json`，确认快速筛选为 16×512×30。
4. 读取同协议 W3、W2、GPTQ 与 FP PPL 原始 JSON。
5. 新增带协议防误用的配对 runner；它拒绝以 W2 `standard` 冒充 W2 `best`，并为每次运行保存 `run_protocol.json`。

## 已有结果

| 同协议比较 | 基线 PPL↓ | 当前方法 PPL↓ | 相对变化 |
|---|---:|---:|---:|
| Qwen3-4B-Instruct W3，16×512×30，AutoRound/MSE | 15.8988 | **12.2790** | **-22.77%** |
| Qwen3-4B-Instruct W3，同 16×512 token 的 GPTQModel 7.0 | 12.9724 | **12.2790** | **-5.35%** |
| Qwen3-4B-Instruct W2，16×512×30，AutoRound/MSE | 281.0858 | **49.6106** | **-82.35%** |
| FP16 参考 | 10.0557 | — | — |

W3 当前候选在相同小预算下没有变差；它优于 AutoRound/MSE 和同 token GPTQ。W2 当前候选也显著修复了相同小预算基线，但绝对 PPL 49.61 仍远高于 FP16，因此只证明极低位宽下的相对恢复能力。

早期 Fisher、adjoint、multi-block、code-flip-only 等候选曾产生 PPL 141–1216 的严重退化。这些均已淘汰并保留为失败消融，不能代表当前主方法。

## 关键结论

1. “研究过程中部分修改变得特别差”属实；这些失败不是最终可接受结果。
2. 当前 W3 主候选在严格同协议 PPL 上没有退化，但六项下游能力仍在运行，完成前不能声称总体更好。
3. W2=49.6106 不能用于声称超过仓库最佳，因为仓库明确推荐 W2 使用 512×2048×1000 的 AutoRound-Best，而当前比较只有 16×512×30。
4. 仓库既有 W4 表采用的任务集合与当前规定的六任务并不完全相同，历史均值只能作背景，必须用相同六任务重测。
5. 后续正式表至少包含：本地 W4 128×512×200 配对结果、W2 AutoRound-Best 512×2048×1000 配对结果、W3 六任务和 GPTQ 六任务。任何候选若在下游均值明显退化，即使 PPL 更好也不进入主方法。

## 复现与证据位置

- 公平预算 runner：`code/research_propagation/run_paired_fair_budget_qdq_20260822.sh`
- W3 PPL：`code/research_propagation/results/qwen3_4b_instruct_w3_s42_20260822/`
- W2 修正结果：`code/research_propagation/results/qwen3_4b_instruct_w2_s42_20260822/loq_qdq_hash_v2_d010_gpu7_s42/`
- GPTQ 强基线报告：`report/w3_gptq_strong_baseline_20260822-1813.md`
- AutoRound recipe 文档：`code/docs/step_by_step_CN.md`
