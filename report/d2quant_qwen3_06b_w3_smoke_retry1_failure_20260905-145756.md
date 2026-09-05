# D²Quant Qwen3-0.6B W3 烟测重试 1 失败报告

## 实验目的

验证第一次烟测发现的 `dtype` 参数兼容问题修复后，D²Quant 固定提交能否在本仓库既有 Qwen3 评测环境中完成模型加载并进入 W3/G128 量化。该运行仍是最小链路测试，不用于论文效果比较。

## 实验原理

保持 D²Quant 官方 W3 方法组成不变，只增加模型加载 API 的版本兼容：将新版 Transformers 使用的 `dtype="auto"` 改为 Transformers 4.52.4 接受的等价参数 `torch_dtype="auto"`。量化配置仍为 group-wise Hadamard、GPTAQ、DSQ 与 DAC。

## 实验配置

- 模型：`/data01/datasets/Qwen3-0.6B`
- D²Quant 提交：`3dd04ae89c966163ad6d8338dfac812e4390b4ed`
- W3/G128，非对称；WikiText-2 校准 2 × 2048；DSQ 迭代 1
- 固定种子：42（不做种子消融）
- 单 GPU：物理 GPU 2
- 软件：PyTorch 2.4.0、Transformers 4.52.4、Datasets 4.0.0、lm-eval 0.4.4
- PPL 与六任务：跳过

## 实验步骤

1. 对固定提交应用 `dtype` 与 Qwen3 layer 属性兼容补丁。
2. 在全新的 `retry1` 结果目录写入运行协议。
3. 调用修复后的 `get_qwen` 加载模型。
4. 计划在加载成功后执行 2 样本、1 迭代量化；实际在第 3 步终止。

## 实验结果

终端在约 4.5 秒后以状态码 1 退出，未产生量化结果或 checkpoint。新错误为：

```text
TypeError: argument of type 'NoneType' is not iterable
```

栈追踪表明，Transformers 4.52.4 的 Qwen3 配置默认携带 `base_model_tp_plan`，但该版本只有在 PyTorch 2.5 及以上才初始化 `ALL_PARALLEL_STYLES`；当前 PyTorch 2.4.0 下该注册表为 `None`，模型 `post_init` 却仍执行成员判断。这是 Transformers 4.52.4 与 PyTorch 2.4.0 的张量并行元数据兼容问题，与 D²Quant 的量化数值无关。

## 修复与后续验证

下一版兼容补丁在 Qwen3 单 GPU 加载前显式读取配置并把 `base_model_tp_plan` 设为 `None`，再把该配置传给 `from_pretrained`。这只关闭当前实验未使用的张量并行计划，不改变权重、前向函数、量化器或评测协议。后续使用 `retry2` 新目录复测，仍不覆盖任何既有失败证据。

## 产物

- 失败记录：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry1_20260905/run/failure.json`
- 运行协议：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry1_20260905/run/run_protocol.json`
- 日志：`code/public_baselines/results/d2quant_qwen3_06b_w3_smoke_ns2_i1_retry1_20260905/runner.log`
