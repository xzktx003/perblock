# Llama-3.1-8B QuaRot→TesseraQ W3A16 实验报告（2026-08-26 12:19:38）

## 实验目的

验证用户提出的“先 QuaRot，再训练量化参数”流程是否能在相同有效平均位宽下改善 W3A16/G128 量化。对照为不经过旋转、直接执行 TesseraQ 的公开强配方。

## 实验原理

实验采用严格两阶段流程：

1. QuaRot 将随机正交 Hadamard 旋转融合到 BF16 权重，并在注意力输出投影与 MLP 下投影保留在线 Hadamard；
2. TesseraQ 在旋转后的模型上分阶段训练 clipping、scale 和 rounding 参数，模型原始权重不作为自由的全参数微调变量；
3. 在线旋转在 LightCompress 内存模型中保持激活，因此 WikiText-2 PPL 在 `fake_quant` 阶段原位评测，避免普通 Hugging Face 加载器忽略旋转缓冲区。

## 实验配置

- 模型：Meta-Llama-3.1-8B-Instruct
- 第一阶段输入：QuaRot 变换后的 BF16 检查点
- 量化格式：非对称 W3A16，group size 128
- 有效平均位宽：约 4.830 bit/逻辑参数
- 未量化参数：embedding、LM head、Norm 等，约占 13.09%，保持 BF16
- 校准集：C4，256 个样本，每个样本 2048 tokens
- TesseraQ：10 个阈值阶段，每阶段 250 次迭代，即每块 2500 次更新
- 训练 batch size：2
- 学习率：rounding `5e-4`，scale `5e-4`
- clipping：开启，版本 v1
- 在线旋转：开启，FP32 Hadamard
- PPL：WikiText-2，sequence length 2048，batch size 1
- 单卡：物理 GPU 0
- 随机种子：42（固定，不做种子消融）
- LightCompress 提交：`86f564ddb1d6548b228c67a10509a4ed7264345c`

## 实验步骤

1. 加载已完成的 QuaRot BF16 检查点；
2. 重新插入 32 个注意力输出投影的部分在线旋转和 32 个 MLP 下投影的全在线旋转；
3. 使用固定 C4 校准窗口逐块搜索 clipping 阈值；
4. 逐块训练 scale 与 rounding 参数并冻结最终量化网格；
5. 在保持在线旋转的内存模型上执行 WikiText-2 全量 PPL；
6. 保存 fake-quant 检查点与运行审计信息。

## 实验结果

| 方法 | 名义格式 | 有效平均位宽 | WikiText-2 PPL ↓ | 六任务宏平均 ↑ |
|---|---:|---:|---:|---:|
| TesseraQ | W3A16/G128 | 4.830 | **8.4395** | **69.8093** |
| QuaRot→TesseraQ | W3A16/G128 | 4.830 | 9.7905 | 待在线旋转评测器完成 |

QuaRot→TesseraQ 相对直接 TesseraQ 的 PPL 恶化：

\[
\frac{9.7905-8.4395}{8.4395}\times 100\% \approx 16.01\%.
\]

训练与量化内部总耗时为 11189.95 秒，约 3.11 小时。实验正常结束，无 NaN，32/32 个 Transformer 块全部完成。

## 结论

在当前非对称 W3A16/G128、C4 256×2048、TesseraQ 强配方下，“先 QuaRot”不是无条件有效的预处理，反而显著恶化 WikiText-2 PPL。合理解释是：TesseraQ 已在原坐标系内充分优化 clipping、scale 和 rounding；固定随机旋转改变了每组 128 个权重的分组边界与局部损失几何，而 TesseraQ 的逐块重构目标未对旋转本身进行联合选择。

因此后续不能把 QuaRot 作为本文方法默认必选模块。更合理的方法创新是把旋转纳入受约束选择或训练：只有当旋转在独立验证集上改善序列 NLL 和决策风险时才接受，或联合优化结构化旋转与量化网格。当前结果作为负结果保留，不能选择性隐藏。

六任务准确率尚未报告，因为保存后的标准 Hugging Face 模型不会自动重建在线 Hadamard 运算；直接评测会得到数学上错误的模型。必须先实现并验证在线旋转加载器，方可开展 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA 与 WinoGrande 的正式评测。

## 证据路径

- 结果目录：`code/public_baselines/results/lightcompress_quarot_tesseraq_llama31_8b_w3_20260826/`
- 完整日志：`runner.log`、`run.log`
- 运行清单：`run_manifest.json`
- 解析配置：`resolved_config.yml`
- 检查点证明：`checkpoint_provenance.json`
- 配置：`code/public_baselines/lightcompress_quarot_tesseraq_llama31_8b_w3.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_quarot_tesseraq_llama31_8b_w3_20260826.sh`
- fake-quant 检查点：`/var/tmp/perblock_lightcompress_checkpoints/quarot_tesseraq_llama31_8b_w3_20260826/fake_quant_model`
