# Llama-3.1-8B W3 LightCompress TesseraQ 公开强配方完整实验报告

时间：2026-08-26 08:56:23 CST

## 1. 实验目的

使用公开 LightCompress TesseraQ 强配方，在 Llama-3.1-8B W3A16/G128 上检验当前仓库方法是否达到同等有效平均位宽下的前沿水平。该实验按 TesseraQ 自身推荐的 C4/多阶段优化协议运行，不做种子消融，也不削弱对方预算。

## 2. 实验原理

TesseraQ 先进行权重 clipping 和量化范围初始化，再以软硬舍入变量及可学习 scale 执行渐进式硬化。十个 threshold 阶段逐步固定离散舍入状态，每阶段优化 250 次，最终将舍入变量硬化并保存非对称 W3/G128 fake-quant checkpoint。与 AutoRound/QDQ 类似，它只在离线阶段优化量化自由度，部署时没有适配器。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Meta-Llama-3.1-8B-Instruct |
| 实现 | ModelTC/LightCompress |
| 固定提交 | `86f564ddb1d6548b228c67a10509a4ed7264345c` |
| 量化格式 | asymmetric W3A16，group size 128 |
| 校准数据 | C4 |
| 校准规模 | 256×2048 = 524,288 tokens |
| seed | 42（固定公开协议） |
| 每阶段 iterations | 250 |
| threshold 阶段 | 10 |
| 每块总更新 | 2500 |
| 优化变量 | rounding + scale |
| learning rate | 5e-4 |
| batch size | 2 |
| clipping | enabled，v1 |
| PPL | WikiText-2 raw test，seqlength 2048 |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| GPU | 物理 GPU 0，单张 A100-SXM4-80GB |

## 4. 位宽与预算公平性

有效位宽审计表明：

| 方法 | 有效平均 bit/parameter |
|---|---:|
| 仓库 Pareto 双锚实际 packed checkpoint | **4.83035** |
| TesseraQ asymmetric W3/G128 理论 packed | **4.83035** |

两者平均位宽相同。仓库对称导出格式实际保存 packed qzeros，而 TesseraQ 非对称格式需要每组 3-bit zero-point，两项开销恰好一致。因此不能用“非对称 TesseraQ 位宽更高”解释结果。

TesseraQ 的优化预算更大：校准 token 是主方法单个父模型的 2 倍；每块 2500 次更新是 AutoRound/QDQ 200 次的 12.5 倍。该差异应作为效率对比，而不能抹去同位宽质量优势。

## 5. 兼容性与执行完整性

实验使用独立 LightCompress worktree，并应用项目内保存的 Llama 文本导入/Transformers-5 输出兼容补丁。补丁增加 Tensor decoder-layer 输出支持和 position embedding 透传，不改变 TesseraQ 损失、threshold、优化器或量化公式。

| 项目 | 结果 |
|---|---|
| checkout diff SHA256 | `48240b959a6f0453dfbd29b82e13aa06250fa6864583f479b0bc1a6ceb3ebf2a` |
| visible GPU count | 1 |
| LightCompress 返回码 | 0 |
| 量化/保存耗时 | 8173.63 秒（约 2 小时 16 分） |
| 训练异常 | 无 NaN/异常退出 |
| 32 块结果 | 每块 before/after reconstruction loss 均有记录 |

## 6. 完整结果

| 方法 | 有效平均 bit | Test PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| GPTQModel-v7 | 4.83531 | 13.9899 | 54.5020% |
| AWQ | 4.80998（理论） | 10.4617 | 67.2529% |
| AutoRound | 4.83035 | 8.6835 | 62.7005% |
| QDQ | 4.83035 | 8.7282 | 66.0910% |
| Pareto 双锚投影 | 4.83035 | 8.5241 | 65.7535% |
| **TesseraQ** | **4.83035** | **8.4395** | **69.8093%** |

在相同有效平均位宽下，TesseraQ 相对当前 Pareto 双锚投影：

- Test PPL 进一步降低 **0.9930%**；
- 六任务宏平均提高 **4.0558 个百分点**。

| 任务 | Pareto 双锚 | TesseraQ | TesseraQ−双锚（pp） |
|---|---:|---:|---:|
| ARC-Challenge | 39.08% | **50.26%** | +11.18 |
| ARC-Easy | 65.28% | **75.04%** | +9.76 |
| HellaSwag | 74.94% | **75.26%** | +0.33 |
| LAMBADA | **69.12%** | 68.15% | -0.97 |
| PIQA | 74.76% | **78.24%** | +3.48 |
| WinoGrande | 71.35% | **71.90%** | +0.55 |
| **宏平均** | 65.75% | **69.81%** | **+4.06** |

TesseraQ 在五项任务及 PPL 上胜出，当前方法只在 LAMBADA 上更高。因此这是严格的同位宽主结果失败，不能把当前仓库方法写成 SOTA。

## 7. 方法修订方向

该结果说明仅在 AutoRound 与 QDQ 两个父模型之间做反事实选块，候选集合仍不够强。按用户提出的顺序，后续主方法改为：

1. **QuaRot 预条件化**：先用正交旋转均化权重/激活几何，消除病态方向与离群值；
2. **旋转流形上的量化微调**：再训练 rounding、clipping、scale，而不是从未旋转权重直接优化；
3. **教师决策 Pareto 投影**：最后在旋转后的多个量化候选间进行安全组合。

新的目标不是靠更高位宽超过 TesseraQ，而是在相同约 4.83 bit/parameter 下达到或超过其 PPL/宏平均，并报告 QuaRot 在线 Hadamard 的实际延迟。

## 8. 证据位置

- 源配置：`code/public_baselines/lightcompress_tesseraq_llama31_8b_w3_official.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_tesseraq_llama31_8b_w3_20260826.sh`
- 审计 runner：`code/public_baselines/run_lightcompress_baseline.py`
- 兼容补丁：`code/public_baselines/lightcompress_llama_text_only_transformers5.patch`
- 结果目录：`code/public_baselines/results/lightcompress_tesseraq_llama31_8b_w3_official_20260826/`
- 外置 checkpoint：`/var/tmp/perblock_lightcompress_checkpoints/tesseraq_llama31_8b_w3_official_20260826/fake_quant_model`
- 有效位宽：`code/public_baselines/results/effective_bitwidth_llama31_8b_20260826/tesseraq.json`
- PPL：`wikitext2_ppl_full.json`
- 六任务：`six_tasks_full.json`

端到端终端返回码为 0；六任务记录 `completed_tasks=6`、`complete=true`。
