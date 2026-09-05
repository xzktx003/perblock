# D²Quant Qwen3-0.6B W3 最小烟测失败报告

## 实验目的

在启动 Qwen3-4B-Instruct-2507 的正式同平均比特基线前，以最小配置验证 D²Quant 官方代码固定提交、Qwen3 模型加载、W3/G128 量化入口和本仓库评测封装能否连通。本次烟测只检查执行链，不用于论文精度比较。

## 实验原理

D²Quant 的 W3 配置由以下模块组成：先执行 group-wise Hadamard 旋转，再以 GPTAQ 完成逐层权重量化，并启用 DSQ 与 DAC。烟测把校准样本数缩减为 2、DSQ 迭代数缩减为 1，同时跳过 PPL 与下游任务评测，从而只验证量化前端和接口兼容性。

## 实验配置

- 模型：`/data01/datasets/Qwen3-0.6B`
- 方法：D²Quant 官方 W3 配置
- 官方仓库：`XIANGLONGYAN/D2Quant`
- 固定提交：`3dd04ae89c966163ad6d8338dfac812e4390b4ed`
- 权重位宽/组大小：W3/G128，非对称量化
- 旋转：QuaRot-style group-wise Hadamard
- 后端：GPTAQ
- 增强模块：DSQ、DAC
- 校准数据：WikiText-2 raw v1 train
- 校准样本与序列长度：2 × 2048
- DSQ 迭代：1
- 随机种子：42（固定运行条件，不进行种子消融）
- 软件：PyTorch 2.4.0、Transformers 4.52.4、Datasets 4.0.0、lm-eval 0.4.4
- GPU：单 GPU；实验期间未启动其他本项目实验
- PPL/任务：本次跳过；正式评测将使用 WikiText-2、`seqlength=2048` 及 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande

## 实验步骤

1. 从固定提交准备 D²Quant 源码与 WikiText-2 数据。
2. 由 `run_d2quant_baseline.py` 写入运行协议与环境信息。
3. 调用官方 `get_model` 加载 Qwen3-0.6B。
4. 若模型加载成功，则进入最小 W3/G128 量化；本次在第 3 步终止。

## 实验结果

实验未产生量化结果或 checkpoint。模型加载阶段抛出：

```text
TypeError: Qwen3ForCausalLM.__init__() got an unexpected keyword argument 'dtype'
```

根因是 D²Quant 当前官方代码面向较新的 Transformers，将 `dtype="auto"` 作为 `from_pretrained` 参数；本仓库已有可复用评测环境使用 Transformers 4.52.4，该版本会把 `dtype` 继续传给 `Qwen3ForCausalLM.__init__`，因而报错。此失败发生在权重加载期间，不能用于评价 D²Quant 的量化质量或运行成本。

## 修复与后续验证

兼容补丁仅把三个模型加载入口的 `dtype="auto"` 改为旧版等价参数 `torch_dtype="auto"`，不改变量化数学、校准数据或评测协议；同时保留此前针对 Qwen3 layer 属性差异的只读兼容处理。后续必须使用新的结果目录重跑烟测，成功后才允许启动正式 Qwen3-4B W3/G128 实验。

## 产物

- 失败记录：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_20260905/run/failure.json`
- 运行协议：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_20260905/run/run_protocol.json`
- 完整日志：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_20260905/runner.log`
- 兼容补丁：`code/public_baselines/patches/d2quant_qwen3_transformers452.patch`
