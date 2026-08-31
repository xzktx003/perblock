# Qwen3-14B 固定码部署投影配对消融实验报告

时间：2026-09-01 00:23:14 CST

## 1. 实验目的

检验“优化态 scale 与 FP16 部署网格失配”是否只是局部数值诊断，还是会因果地改变完整模型质量。实验构造两份 Qwen3-14B native W3 checkpoint：一份直接把 TesseraQ 序列化 metadata scale 写入 FP16；另一份固定全部 W3 code 和 zero-point，只将每组 scale 替换为闭式最小二乘解后再写入同一 FP16 网格。两者使用完全相同的模型、离散码、位宽、运行时格式和评测协议。

该消融不改变随机种子，不重新训练，不使用额外校准 token；唯一处理变量是部署 scale。

## 2. 实验原理

对一组冻结整数码 $c_i$、zero-point $z$ 和目标 fake 权重 $w_i$，部署反量化权重为

\[
\widehat w_i(s)=(c_i-z)s.
\]

固定 code 后的平方误差是关于单一 scale 的凸二次函数，其连续最优解为

\[
s^*=\frac{\sum_i(c_i-z)w_i}{\sum_i(c_i-z)^2}.
\]

将 $s^*$ 四舍五入到最近的正 FP16 数值，可得到 FP16 可表示 scale 集合上的离散最优点，因为目标可写为 $A(s-s^*)^2+C$。该操作不改 code、不改 zero-point、不训练参数，也不增加运行时状态。

因果配对的关键门禁不是“配置看起来相同”，而是直接比较两份 packed checkpoint 中所有 `qweight` 和 `qzeros` tensor。只有逐元素完全相等时，质量差异才能归因于 scale 投影。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-14B，14.768307B 逻辑参数，40 个 block |
| 源状态 | 同一 TesseraQ BF16 fake checkpoint |
| 量化 | asymmetric integer W3A16，group size 128 |
| 对照 | 直接 metadata scale → FP16 |
| 处理 | fixed-code least-squares scale → FP16 |
| 额外校准 token | 0 |
| 额外梯度更新 | 0 |
| 可训练参数 | 0 |
| PPL | WikiText-2 raw test，sequence length 2048，146 段，298,862 token |
| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 评测 | Transformers/native AutoRound QuantLinear，BF16，任务 batch size 4 |
| GPU | 单张 NVIDIA A100-SXM4-80GB，物理 GPU 1 |
| 运行入口 | `code/research_propagation/run_tesseraq_metadata_pack_qwen3_14b_w3_20260831.sh` |
| 结果目录 | `code/research_propagation/results/qwen3_14b_w3_tesseraq_native_pack_metadata_20260831/` |

## 4. 实验步骤

1. 验证源 fake checkpoint、已有最小二乘 checkpoint 和 Qwen3-14B 模型身份。
2. 从源状态恢复 W3 code 与 zero-point，直接把 metadata scale 投影到 FP16 并打包对照 checkpoint。
3. 逐 tensor 对比对照与最小二乘 checkpoint 的 `qweight/qzeros`，验证离散码完全相同；同时统计发生变化的 scale。
4. 从对照 checkpoint 重新加载，运行 PPL-2048 与完整六任务。
5. 对两份 checkpoint 做实际 payload 位宽审计，并汇总配对质量差异。
6. 全部门禁通过后删除对照 checkpoint 和不再需要的 BF16 fake checkpoint。

## 5. 实验结果

### 5.1 固定码因果门禁

| 指标 | 数值 |
|---|---:|
| `qweight/qzeros` tensor 数 | 560 |
| 比较的离散 tensor 元素数 | 1,248,307,200 |
| 离散 tensor 是否逐元素相同 | 是 |
| scale tensor 数 | 280 |
| scale 元素数 | 103,219,200 |
| 改变的 scale 元素数 | 95,124,302（92.16%） |
| 最大 scale 绝对变化 | 0.003173828125 |

两份 checkpoint 的离散码与 zero-point 完全一致，只有 FP16 scale 发生变化。因此下述结果是严格固定码配对，而不是两个量化训练随机运行之间的比较。

### 5.2 部署误差与模型质量

| 方法 | 实际平均 bit | 部署 QDQ SSE↓ | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|---:|
| 直接 metadata scale | 4.502705 | 132.025562 | **9.563720** | 72.3615% |
| 固定码最小二乘投影 | 4.502705 | **5.381178** | 9.563826 | **72.4493%** |
| 变化 | 0 | **−95.9241%** | +0.0011% | **+0.0878 pp** |

固定码投影几乎消除了 metadata-to-deployment 局部 SSE，但 PPL 没有改善，反而出现 0.0011% 的数值级回退；六任务宏平均提高 0.0878 个百分点。该幅度小于把它写成显著能力提升所需的证据强度。

逐任务变化为：

| 任务 | 直接 metadata | 固定码投影 | 变化（pp） |
|---|---:|---:|---:|
| ARC-C | 57.7645% | 58.2765% | +0.5119 |
| ARC-E | 81.4394% | 81.1869% | −0.2525 |
| HellaSwag | 76.9070% | 76.8472% | −0.0597 |
| LAMBADA | 66.7378% | 66.9125% | +0.1747 |
| PIQA | 78.9445% | 78.7813% | −0.1632 |
| WinoGrande | 72.3757% | 72.6914% | +0.3157 |

逐任务三升三降，进一步表明局部权重 SSE 与最终行为不是单调同一目标。

### 5.3 计算成本与 checkpoint 清理

| 阶段 | 时间 |
|---|---:|
| direct-metadata 打包 | 292.18 秒 |
| PPL-2048 | 143.60 秒 |
| 六任务合计 | 12,123.17 秒 |
| 完整流程 | 12,606 秒（3.5017 小时） |

门禁通过后删除：

- direct-metadata packed checkpoint：8,323,918,093 bytes；
- 已完成用途的 TesseraQ BF16 fake checkpoint：30,167,609,473 bytes。

合计释放 38,491,527,566 bytes，删除不可恢复。正式日志、完整评测 JSON、位宽审计、固定码验证和清理记录保存在项目 `code/` 目录。

## 6. 结果解释

本实验给出两个必须分开的结论。

第一，部署网格失配是真实且可精确修复的数值问题。固定码闭式投影在不改变任何离散码与存储预算的情况下，将额外 QDQ SSE 降低 95.924%，与此前 4B/8B/32B 的约 96% 诊断一致。它适合作为 native packing 的正确性步骤，保证写入的 scale 是该固定码解在部署网格上的最优表示。

第二，这一局部数值改善不足以解释完整模型前沿。PPL 几乎不变，六任务平均仅有 0.0878 个百分点的混合变化；因此不能把投影包装成主要 SOTA 来源。更重要的研究问题仍是：局部量化改动经过多层传播后，是否真正改善完整部署模型。这个负结果直接支持 V14 将“局部代理—全模型行为错位”作为主现象，并把固定码投影降级为部署闭合组件与机制边界。

## 7. 结论

固定码 FP16 scale 投影是一个数学精确、零训练、零部署开销的打包修复，但当前配对证据不支持它单独成为 ICLR 级质量方法。它的贡献是消除数值实现歧义、建立严格部署态 checkpoint，并反证“局部 SSE 大幅下降必然带来 PPL 或任务能力提升”。论文应把这项结果作为连接部署正确性与传播风险的关键消融，而不是把约 96% 的 SSE 数字误写成约 96% 的模型质量恢复。
