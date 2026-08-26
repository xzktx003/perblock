# Llama-3.1-8B QuaRot 第一阶段成功报告（2026-08-26 09:10:19）

## 实验目的

构造“先 QuaRot、后量化参数训练”的严格两阶段流程：第一阶段只生成旋转后的 BF16 基座，第二阶段才在该基座上训练 W3A16/G128 的 scale、clipping 与 rounding 参数。

## 实验原理

QuaRot 将正交 Hadamard 旋转离线融合进嵌入、输出头和线性权重，以降低离群值对低比特量化的破坏。Llama 注意力输出投影采用跨 32 个头的部分在线 Hadamard，MLP 下投影采用 14336=28×512 的全在线 Hadamard。因此后续训练与推理必须保留在线旋转，不能把变换后的权重当成普通 Hugging Face 模型直接评测。

## 实验配置

- 模型：Meta-Llama-3.1-8B-Instruct
- 上游工具：LightCompress，提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`
- 旋转：Hadamard，FP32 计算，在线旋转开启
- Hadamard 后端：数学等价的纯 PyTorch FWHT 回退，无新增依赖
- 目标量化格式：非对称 W3A16，group size 128
- WikiText-2 PPL 预检查：sequence length 2048，batch size 1
- 单卡：物理 GPU 0
- 随机种子：42（固定，不做种子消融）

## 实验步骤

1. 加载原始 BF16 模型，解除输入嵌入与输出头的权重共享。
2. 构造归一化随机 Hadamard 正交矩阵并旋转嵌入与输出头。
3. 逐块融合 LayerNorm、旋转 q/k/v、gate/up/down 等线性层。
4. 为 32 个注意力输出投影和 32 个 MLP 下投影写入在线旋转标记。
5. 保存旋转后的 BF16 检查点，供第二阶段量化参数训练加载。

## 实验结果

- 返回码：0
- 32/32 个 Transformer 块全部完成
- LightCompress 内部耗时：122.52 秒
- 外部审计耗时：131.57 秒
- 检查点大小：约 15 GiB（BF16 过渡检查点，不是部署位宽）
- 检查点包含 64 个 `buf_rotate` 标记，与 32 个注意力输出投影和 32 个 MLP 下投影一致。
- 检查点路径：`/var/tmp/perblock_lightcompress_checkpoints/quarot_llama31_8b_w3_stage1_retry1_20260826/transformed_model`

本阶段只证明 QuaRot 预变换流程成功，不能单独宣称量化精度提升。最终结论必须由第二阶段 QuaRot→TesseraQ/本文方法的同平均位宽 PPL 与六任务准确率给出。

## 数值与实现验证

纯 PyTorch FWHT 回退通过 8 项测试：

- 1/2/4/8/32 维结果与显式正交 Hadamard 矩阵乘法一致；
- 变换前后二范数一致；
- 4096 维路径与 LightCompress 原始参考实现完全一致；
- 14336=28×512 维路径最大绝对误差约 `1.43e-6`；
- CUDA 4096 维二范数误差为 0（测试精度下）。

## 证据路径

- 结果目录：`code/public_baselines/results/lightcompress_quarot_llama31_8b_w3_stage1_retry1_20260826/`
- 运行清单：`run_manifest.json`
- 完整日志：`runner.log`
- 检查点证明：`checkpoint_provenance.json`
- 配置：`code/public_baselines/lightcompress_quarot_llama31_8b_w3_stage1_retry1.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_quarot_llama31_8b_w3_stage1_retry1_20260826.sh`
- 回退补丁：`code/public_baselines/lightcompress_quarot_torch_fwht_fallback.patch`
- 回退测试：`code/public_baselines/test_lightcompress_quarot_fwht_fallback.py`
