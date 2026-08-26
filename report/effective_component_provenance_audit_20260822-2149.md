# QDQ-Trust 有效组件与 `alg_ext` 交互审计

## 审计目的

明确实验中 `enable_alg_ext`、仓库 MSE、路由目标和 QDQ 信赖域各自实际执行的功能，避免把 AutoRound 构造期安装的扩展损失错误归因给已经被 runner 覆盖的实验结果，并为跨架构 2×2 因子分析建立可复核的组件定义。

## 实现原理

AutoRound 的 `wrapper_autoround` 在 `enable_alg_ext=true` 时执行三类改变：注册 imatrix 激活统计、使用 `WrapperLinearV2` 及其 activation-imatrix scale search、在实例上绑定 `_get_loss_ext`。QDQ-Trust runner 在 AutoRound 构造完成后调用 `install_patch`，再次在实例上绑定 `_get_loss`。因此扩展的 wrapper 与 imatrix 初始化被保留，但扩展的 trimmed-MSE loss 不再执行。

runner 的 `mode=mse` 分支调用构造 patch 前捕获的 `BaseCompressor._get_loss`，所以该分支的有效目标是标准 hidden-state MSE；`mode=loq` 的有效目标是中间块 Huber 与末块 Band-RKL/FKL。两者在 `enable_alg_ext=true` 时都使用同一个 imatrix scale initializer/WrapperLinearV2，但不是 `_get_loss_ext`。

## 审计步骤

1. 检查 `code/auto_round/alg_ext.py` 中 `wrapper_autoround`、`_get_loss_ext`、`WrapperLinearV2` 和 imatrix hook。
2. 检查 `quantize_consumer_projected.py` 中 AutoRound 构造与 `install_patch` 的调用顺序。
3. 验证 `install_patch` 同时替换类方法和实例方法，且 `mode=mse` 明确调用捕获的 `BaseCompressor._get_loss`。
4. 新增纯函数 `resolve_effective_method_components`，将配置解析为实际 initializer、wrapper、objective 与 deployment constraint。
5. 用四项单元测试锁定组件语义，防止后续报告再次混淆。

## 审计结果

| 配置 | 有效初始化/包装 | 有效损失 | 部署约束 |
|---|---|---|---|
| MSE，`alg_ext=false` | 标准 AutoRound | 标准 hidden MSE | 无 |
| LOQ，`alg_ext=false` | 标准 AutoRound | middle Huber + terminal Band-RKL/FKL | QDQ（若启用） |
| MSE，`alg_ext=true` | imatrix scale search + WrapperV2 | **标准 hidden MSE** | 无 |
| LOQ，`alg_ext=true` | imatrix scale search + WrapperV2 | middle Huber + terminal Band-RKL/FKL | QDQ |

因此 Llama 的 2×2 因子实验应解释为“initializer/wrapper × objective/constraint”的交互，而不能写成“trimmed-MSE 扩展损失 × LOQ”的比较。Qwen 和 Llama 上 `MSE+alg_ext` 很差、`LOQ+QDQ+alg_ext` 很好，当前支持的机制假设是：行为路由目标与部署 QDQ 约束能够利用并稳定 imatrix 的激进 scale 初始化，而不是扩展损失本身贡献了收益。

## 验证

- 测试：`PYTHONPATH=code pytest -q code/research_propagation/tests/test_method_provenance.py`
- 结果：4 passed
- 新增代码：`code/research_propagation/method_provenance.py`
- 新增测试：`code/research_propagation/tests/test_method_provenance.py`

## 剩余风险

当前运行中的 W2 配对任务在同一 shell 中先运行基线、再运行候选。为保证其代码冻结，本轮没有修改正在被后续候选调用的 `quantize_consumer_projected.py`；待 W2 两臂完成后，再把有效组件字典写入新 checkpoint 的 `exp_config.json`。现有 checkpoint 的组件语义由本报告和源码审计恢复，旧 metadata 本身尚未包含该字段。
