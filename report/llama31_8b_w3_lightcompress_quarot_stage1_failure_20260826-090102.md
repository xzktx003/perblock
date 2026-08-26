# Llama-3.1-8B QuaRot 第一阶段失败记录（2026-08-26 09:01:02）

## 实验目的

按照“先 QuaRot、后量化参数训练/微调”的顺序，将 Llama-3.1-8B-Instruct 变换到旋转后的 BF16 基座，并为后续同平均位宽的 W3A16/G128 TesseraQ 或本文方法训练保存检查点。

## 实验原理

QuaRot 通过正交 Hadamard 旋转抑制激活和权重离群值。离线旋转融合到权重中，注意力输出投影和 MLP 下投影保留在线 Hadamard 变换；因此第二阶段量化或训练必须加载变换后的模型并启用 `online_rotate: true`，不能把它当成普通未旋转模型直接训练。

## 实验配置

- 模型：Meta-Llama-3.1-8B-Instruct
- 上游工具：LightCompress，固定提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`
- 旋转：Hadamard，`fp32_had: true`，`online_rotate: true`
- 目标格式记录：非对称 W3A16，group size 128
- PPL 配置：WikiText-2，sequence length 2048，batch size 1
- GPU：单卡物理 GPU 0
- 随机种子：42（固定配置，不开展种子消融）
- 配置文件：`code/public_baselines/lightcompress_quarot_llama31_8b_w3_stage1.yml`
- 运行脚本：`code/public_baselines/run_lightcompress_quarot_llama31_8b_w3_stage1_20260826.sh`

## 实验步骤

1. 加载原始 BF16 模型并解除词嵌入与输出头的权重绑定。
2. 构造归一化随机 Hadamard 正交矩阵并旋转嵌入、输出头及每个 Transformer 块。
3. 对在线旋转位置插入 `RotateLinear`，计划保存 QuaRot 变换后的 BF16 模型。
4. 变换第 1 个块时终止，未进入第二阶段量化训练，也未产生可评测检查点。

## 实验结果

- 返回码：1
- 已运行时间：62.63 秒
- 完成状态：失败
- 失败位置：第 1/32 个 Transformer 块的 `apply_exact_had_to_linear`
- 根因：上游将 `fast_hadamard_transform` 作为可选依赖导入；导入失败后只打印警告，但后续仍直接调用该未定义对象，触发 `NameError`。
- 本次结果不能用于评价 QuaRot 的模型质量，因为变换尚未完成。

关键错误：

```text
NameError: name 'fast_hadamard_transform' is not defined
```

## 修复与验证计划

不新增依赖，使用数学等价的纯 PyTorch 归一化 Walsh-Hadamard 快速变换作为回退。回退实现必须先通过以下检查，再使用新目录重跑，且保留本失败目录：

1. 与显式正交 Hadamard 矩阵乘法一致；
2. 保持向量二范数；
3. 覆盖 Llama-3.1-8B 的 4096 维全旋转与 14336=28×512 维分解旋转；
4. CPU 和 CUDA 路径均可执行。

## 证据路径

- 运行清单：`code/public_baselines/results/lightcompress_quarot_llama31_8b_w3_stage1_20260826/run_manifest.json`
- 完整日志：`code/public_baselines/results/lightcompress_quarot_llama31_8b_w3_stage1_20260826/runner.log`
- 解析后配置：`code/public_baselines/results/lightcompress_quarot_llama31_8b_w3_stage1_20260826/resolved_config.yml`
- 回退补丁：`code/public_baselines/lightcompress_quarot_torch_fwht_fallback.patch`
- 数值测试：`code/public_baselines/test_lightcompress_quarot_fwht_fallback.py`
