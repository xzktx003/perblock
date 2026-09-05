# D²Quant Qwen3-4B W3 正式复现失败报告

## 实验目的

在与本文 Qwen3-4B-Instruct-2507 主结果相同的 checkpoint、W3/G128 主约束及接近等效平均位宽下，复现近期 D²Quant 官方代码的 W3 配置，为 GPTQ、AutoRound 与本文方法之外补充 2026 年强基线。

## 实验原理

D²Quant 通过 group-wise Hadamard 旋转抑制异常值，再以 GPTAQ 进行逐层二阶权重量化；对 down projection 使用三基二值展开的 DSQ，对层归一化残差使用 DAC。正式配置先进行 128 × 2048 WikiText-2 校准和 15 次 DSQ 交替优化，计划随后评测 WikiText-2 PPL 及六项零样本任务。

## 实验配置

- 模型：`/data01/datasets/Qwen3-4B-Instruct-2507`
- D²Quant 官方提交：`3dd04ae89c966163ad6d8338dfac812e4390b4ed`
- 位宽：W3/G128，非对称量化
- 后端：GPTAQ；启用 DSQ、DAC
- 旋转：QuaRot-style group-wise Hadamard
- 校准：WikiText-2 raw v1 train，128 × 2048
- DSQ 迭代：15
- 固定种子：42（不做种子消融）
- GPU：单卡物理 GPU 2；启动前约 53 GiB 空闲
- 软件：PyTorch 2.4.0、Transformers 4.52.4、Datasets 4.0.0、lm-eval 0.4.4
- 计划 PPL：WikiText-2，`seqlength=2048`
- 计划任务：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande，batch size 8

## 实验步骤

1. 加载模型并应用经烟测验证的版本兼容补丁。
2. 完成 36 层 group-wise Hadamard 旋转。
3. 使用 128 × 2048 校准样本逐层运行 GPTAQ、DSQ、DAC。
4. 计划完成全部 36 层后运行 PPL；PPL 不高于 100 时再运行六任务。
5. 实际在第 3 步处理第 3 个 transformer block 时终止。

## 实验结果

模型加载和全部 36 层旋转成功；前两个 block 完成了量化与 DAC。第三个 block 的一个 W3 DSQ group 在求解 3 × 3 法方程时出现奇异矩阵：

```text
torch._C._LinAlgError: torch.linalg.solve: (Batch element 81):
The solver failed because the input matrix is singular.
```

实验在约 222 秒量化进度处退出，未产生完整量化模型、PPL、六任务精度或 checkpoint，因此不能作为论文基线数值。GPU 显存未耗尽，错误是 DSQ 三个二值基在某个 group 上线性相关导致的数值秩亏，而不是 OOM。

## 原因验证与最小修复

官方 `dsq_3bit.py` 已为法方程声明可选 ridge 参数，但默认值为 0，且官方 pipeline 未传入非零值。进一步用全零矩阵和常数矩阵进行确定性复现，两者均在相同 `torch.linalg.solve` 处产生奇异错误。

后续采用不改变目标函数的最小修复：非奇异 batch 仍使用直接求解；仅对 `solve_ex` 返回秩亏的 batch 使用 Moore--Penrose 伪逆求最小范数解。该处理不引入训练、额外模型参数或位宽变化，但正式论文中必须标为“固定官方提交 + 数值稳定补丁”，不能声称是官方原样结果。

## 产物

- 失败记录：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_20260905/run/failure.json`
- 运行协议：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_20260905/run/run_protocol.json`
- 量化调试日志：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_20260905/run/quantize_debug.log`
- 控制台日志：`code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_20260905/runner.log`

## 后续门禁

修复后必须在全新 `retry1` 目录完整重跑，不能从本次内存状态恢复。只有全部量化、PPL、六任务和等效平均位宽审计均完成，结果才可进入论文表格。
