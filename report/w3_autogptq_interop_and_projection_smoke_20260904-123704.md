# W3 AutoGPTQ 互操作与退化投影冒烟报告

- 时间：2026-09-04 12:37:04 CST
- 状态：完成
- 用途：工程正确性诊断，不进入论文效果主表，不属于种子消融

## 1. 实验目的

验证两条正式 70B 实验的前置链路：

1. 本仓库 AutoRound 0.12.0 回移官方新导出逻辑后，W3/G128 checkpoint 能否由 GPTQModel 7 标准加载；
2. 启用 DPRQ 的部署态 QDQ 位移约束后，训练 hook、W3 导出、PPL-2048 与 checkpoint 清理能否端到端闭环。

## 2. 实验原理

第一条链路使用纯 RTN，排除训练算法，仅检验 W3 code、scale、zero-point 与 `g_idx` 的序列化互操作性。第二条链路启用 DPRQ 候选生成，但将预算缩小为 1 条 2048-token 校准序列和每块 1 次更新；它只验证程序路径，不估计正式方法效果。

首次 DPRQ 冒烟在第 0 块发现候选 effective scale 为零。按照可信域定义，参考点 \(\alpha=0\) 必须始终可行，因此修正后的投影器不再抛错，而把零/非有限候选记为最大有限位移风险，并沿 \(\alpha\in[0,1]\) 回投；若没有其他可行点，则显式恢复参考量化器参数。

## 3. 实验配置

| 项目 | 设置 |
|---|---|
| 模型 | `/data01/datasets/Qwen3-0.6B`；实际存储参数 0.751632384B |
| 量化 | 对称 W3A16，group size 128 |
| 导出 | `auto_gptq`，GPTQ-v1 packed layout |
| 加载 | GPTQModel 7.0.0，Torch backend |
| PPL | WikiText-2 raw test，sequence length 2048，146 段 |
| GPU | 单张 A100-SXM4-80GB（物理 GPU 2） |
| RTN 冒烟 | 0 次更新，`disable_opt_rtn=True` |
| DPRQ 冒烟 | Pile-10k，1×2048，1 次更新，batch size 1，QDQ 位移预算 0.10 |

结果目录：

- RTN 互操作：`code/research_propagation/results/qwen3_0p75b_w3_autoround_reference_i0_auto_gptq_20260904-131700/`
- 首次退化诊断：`code/research_propagation/results/qwen3_0p75b_w3_dprq_candidate_1x2048_i1_20260904-134000/`
- 修正后 DPRQ：`code/research_propagation/results/qwen3_0p75b_w3_dprq_candidate_1x2048_i1_20260904-135000/`

## 4. 实验步骤

1. 用真实 W3 grouped tensor 运行 CPU pack/dequant 往返单元测试。
2. 对 Qwen3-0.6B 执行纯 RTN，导出 `auto_gptq`，使用 GPTQModel 加载并跑全量 PPL-2048。
3. 启用 DPRQ 候选生成做最小冒烟，记录 zero-scale 失败边界。
4. 修正投影器并新增退化回归测试，再以相同配置重跑。
5. 对成功 checkpoint 审计 packed payload，并删除两次成功冒烟 checkpoint。

## 5. 实验结果

| 路径 | PPL | 实际平均 bit | 导出/加载 | checkpoint |
|---|---:|---:|---|---|
| 纯 RTN `auto_gptq` | 94.2438 | 5.1702 | 通过 | 已删除 497,294,896 bytes |
| DPRQ 首次冒烟 | 未生成 | 未生成 | 第 0 块 zero-scale 被旧逻辑拒绝 | 未生成有效 checkpoint |
| DPRQ 修正后冒烟 | 52.6215 | 5.1702 | 通过 | 已删除 497,314,225 bytes |

0.6B 模型的端到端平均位宽明显高于大型模型，是因为只有 58.59% 参数属于目标 Transformer 线性矩阵，大量 embedding/lm-head BF16 参数占据 payload；它不能与 70B 的约 3.53 bit/parameter 直接比较。这里报告位宽仅用于验证审计工具没有隐藏参数。

修正后 46 项相关测试全部通过，包括 QDQ 投影、参数路由、PPL 熔断和 W3 pack/dequant 往返。DPRQ 冒烟的 52.6215 PPL 不用于算法结论，因为它只有 1 条校准样本、每块 1 次更新；其唯一结论是正式路径能够完成训练、标准导出、标准加载、PPL 与清理闭环。

## 6. 结论与风险

标准 `auto_gptq` W3 导出已具备正式实验所需的互操作性。退化 scale 修正保持了方法的理论不变量：参考量化解始终属于可行域，非法候选不能让优化过程崩溃或污染参考点。

剩余风险是 GPTQModel 日志会忽略 AutoRound 私有的实验字段；这些字段已另存为 `exp_config.json`，不参与推理。正式 70B 运行仍需以 PPL-2048 和实际 packed 位宽作为独立质量门，不能由小模型冒烟替代。
