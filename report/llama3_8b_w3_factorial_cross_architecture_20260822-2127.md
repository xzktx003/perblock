# Llama-3-8B W3 跨架构 2×2 因子实验报告

## 实验目的

检验在 Qwen3 上有效的 LOQ+QDQ 方法能否迁移到 Llama 架构，并分离方法目标与 AutoRound `alg_ext` 的独立效应和交互效应，避免用异常崩溃的弱基线制造夸大收益。

## 实验原理

设置两个二元因子：损失/约束为仓库 MSE 或 LOQ+QDQ，算法扩展为关闭或开启 `alg_ext`。四个单元使用完全相同模型、bit width、group size、校准 token、迭代数与 seed。以 NLL 做差分中的差分，因为 NLL 是可加的 token 级风险；PPL 用于主结果展示。

validation 负责配置选择。test 只评测 validation 选择出的组合候选与最强仓库安全锚点。六任务在配置冻结后完整运行，不参与选择。

## 实验配置

- 模型：Meta-Llama-3-8B base
- 量化：W3A16，group size 128
- 校准：Pile-10k，16 samples × 512 tokens，30 iterations，batch size 2
- Seed：42，deterministic CUDA kernels
- 两个因子：`{MSE, LOQ+QDQ}` × `{alg_ext off, alg_ext on}`
- QDQ：weight metric，budget 0.10，4096 sampled weights/layer
- PPL：WikiText-2 validation/test，sequence length 2048
- 对齐：validation 16 × 2048 tokens
- GPU：A100 80GB；量化脚本峰值 6.66GB

## 实验步骤

1. 运行两臂均开启 `alg_ext` 的配对量化和 validation 评估。
2. 发现 MSE+`alg_ext` 异常崩溃后，不直接采用该比较结论。
3. 追加两臂均关闭 `alg_ext` 的配对实验，构成完整 2×2 因子表。
4. 以五项 validation 非退化门槛分别审查同扩展开关内的候选。
5. 冻结最强仓库锚点 MSE/no-`alg_ext` 与组合候选 LOQ+QDQ/`alg_ext`，运行 test PPL。
6. 对两个冻结 checkpoint 完整运行六项规定任务评测并做配对汇总。

## 实验结果

### Validation 2×2 因子表

| 方法 | `alg_ext` off | `alg_ext` on |
|---|---:|---:|
| 仓库 MSE | 19.8513 | 1347.4013 |
| LOQ+QDQ | 41.5288 | **8.3699** |

- LOQ+QDQ 在关闭扩展时相对 MSE 恶化，安全门控拒绝该候选。
- `alg_ext` 在 MSE 下灾难性崩溃，不能作为唯一主基线。
- 两者组合反而取得最低 PPL，说明是强互补交互而非两个独立正向主效应。
- NLL 差分中的差分为 `-5.8194`，量级远大于任一安全主效应。

### 相对最强仓库锚点

| 冻结配置 | Validation PPL | Test PPL |
|---|---:|---:|
| MSE，`alg_ext` off | 19.8513 | 18.6878 |
| LOQ+QDQ，`alg_ext` on | **8.3699** | **8.1407** |
| 相对变化 | **-57.84%** | **-56.44%** |

组合候选不仅超过异常的 equal-`alg_ext` MSE，也超过四格中最强的仓库安全锚点，因此跨架构 PPL 信号成立。但这仍是 16×512×30 的低成本 screen，而非 Llama 的最佳大预算结果。

### 六任务跨架构结果

| 任务 | 最强仓库锚点 | LOQ+QDQ/`alg_ext` | 差值（百分点） |
|---|---:|---:|---:|
| ARC-Challenge | 38.48% | **47.53%** | **+9.04** |
| ARC-Easy | 62.37% | **73.65%** | **+11.28** |
| HellaSwag | 64.21% | **73.91%** | **+9.70** |
| LAMBADA | 24.32% | **69.03%** | **+44.71** |
| PIQA | 74.21% | **77.53%** | **+3.32** |
| WinoGrande | 63.77% | **70.72%** | **+6.95** |
| Macro average | 54.56% | **68.73%** | **+14.17** |

候选相对最强仓库锚点为 **6 胜 / 0 平 / 0 负**。PPL 与六任务 accuracy 同向改善，且任务增益并非仅由 LAMBADA 驱动：除 LAMBADA 外的五项也全部改善。

### 有效组件语义

源码审计确认，`enable_alg_ext` 在本 runner 中保留 activation-imatrix scale search 与 WrapperV2，但其构造期绑定的 trimmed-MSE loss 被随后安装的 runner loss 覆盖。因而表中的 MSE/`alg_ext` 实际是“imatrix initializer + WrapperV2 + 标准 hidden MSE”，候选是“同 initializer/wrapper + routed Huber/Band-KL + QDQ”。该 2×2 表检验的是初始化/包装与目标/约束的交互，不是两个不同 MSE 公式的比较。

## 当前结论与风险

跨架构结果支持“行为路由目标与 QDQ 部署约束能够稳定并利用 imatrix 的激进 scale 初始化”这一机制假设，比简单声称 LOQ 单独普适更准确。完整候选在 PPL、冻结 test 和六项任务上均超过最强仓库锚点，因此 `cross_architecture` 证据门可以完成。剩余风险是低校准预算以及 base 而非 instruct Llama；这些限制不能由当前 6/6 结果消除。
