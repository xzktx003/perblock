# Qwen3-14B W3 强锚点块互补筛选与独立认证实验报告

## 1. 实验目的

Qwen3-14B TesseraQ 原生 packed 模型已在相同实际平均位宽下优于 AutoRound，但整体较弱的方法仍可能在少数层保留互补的离散量化解。本实验检验以下可证伪假设：

> 在 TesseraQ 强锚点上替换少量 AutoRound block，若筛选收益反映稳定的块级互补性，则该收益应在互斥的独立校准片段上同时改善语言模型 NLL、教师决策边界误差与高置信翻转数。

实验不使用测试集选择、不放宽失败门限、不保存未通过认证的混合 checkpoint。

## 2. 实验原理

### 2.1 强锚点反事实筛选

以真实 packed TesseraQ 为锚点，每次只把一个 Transformer block 替换成 packed AutoRound 的对应 block，其他 block 保持不变。对于量化模型 $q$ 和浮点教师 $p$，在相同 token 上计算三类风险：

1. 语言模型平均负对数似然（NLL）；
2. 相对浮点教师的平均决策边界违反量；
3. 教师高置信位置上的 top-1 翻转数。

候选 block 只有在三项风险均不回退且 NLL 至少改善 $10^{-5}$ 时才进入 shortlist。

### 2.2 互斥数据认证

筛选使用 WikiText-2 validation 的前 8 个 2048-token 片段；认证使用从 offset 8 开始的后 24 个片段，两者不重叠。认证按 shortlist 正序和逆序分别执行条件贪心替换，并使用与筛选完全相同的 Pareto 门限。若任一风险违反门限，则拒绝该 block。

该协议用于区分“筛选切分上的相关性”与“跨切分稳定的条件因果收益”。

## 3. 实验配置

- 浮点教师：Qwen3-14B BF16。
- 强锚点：TesseraQ native asymmetric W3A16/G128 packed checkpoint。
- 候选：AutoRound symmetric W3A16/G128 packed checkpoint。
- 锚点实际平均位宽：4.502705 bit/parameter。
- 筛选数据：WikiText-2 raw validation，8 个片段，16,376 token，offset 0。
- 认证数据：WikiText-2 raw validation，24 个片段，49,128 token，offset 8。
- sequence length：2048。
- 选择门限：NLL improvement $\ge 10^{-5}$；margin regression $\le 0$；confident-flip increase $\le 0$。
- 可训练参数：0；新增推理参数：0；测试集选择：无。
- GPU：单张 NVIDIA A100-SXM4-80GB，物理 GPU 2。
- 筛选入口：`code/research_propagation/run_tessera_anchor_screen_qwen3_14b_w3_20260829.sh`。
- 认证入口：`code/research_propagation/run_tessera_anchor_certify_qwen3_14b_w3_20260829.sh`。
- 结果目录：
  - `code/research_propagation/results/qwen3_14b_w3_tessera_anchor_autoround_screen_20260829/`
  - `code/research_propagation/results/qwen3_14b_w3_tessera_anchor_autoround_certify_20260829/`

## 4. 实验步骤

1. 加载浮点教师、TesseraQ packed 锚点与 AutoRound packed 候选。
2. 在筛选切分上评估锚点风险，并逐 block 做单点反事实替换。
3. 仅保留同时通过 NLL、margin 和 confident-flip 三重门限的 block。
4. 在完全互斥的认证切分上，按正序和逆序执行条件替换。
5. 若没有候选通过认证，输出空选择并停止；不生成混合模型，不运行测试集评测。

## 5. 实验结果

### 5.1 筛选切分呈现局部互补性

筛选集上的锚点风险为 NLL 2.024997、top-1 agreement 86.3337%、高置信翻转 645、平均 margin violation 0.470195。40 个 block 中有 6 个同时通过三重门限：

| block | NLL 改善↑ | margin 变化↓ | 高置信翻转变化↓ |
|---:|---:|---:|---:|
| 0 | 0.000406 | -0.000842 | 0 |
| 4 | 0.000678 | -0.002183 | -13 |
| 32 | 0.001837 | -0.000705 | -8 |
| 34 | 0.003729 | -0.002691 | -9 |
| 35 | 0.001492 | -0.003372 | -13 |
| 38 | 0.005493 | -0.000823 | -9 |

筛选结果不是均匀分布：通过项集中在 block 32–38 的后段，并包含 block 0、4 两个前段位置。这说明整体较弱的 AutoRound 解在特定筛选片段上确实存在局部互补信号。

### 5.2 独立认证拒绝全部候选

认证集锚点风险为 NLL 2.275563、top-1 agreement 85.4767%、高置信翻转 2,062、平均 margin violation 0.512675。正序与逆序均接受 0 个 block：

| block | 认证 NLL 改善↑ | margin 变化↓ | 翻转变化↓ | 拒绝原因 |
|---:|---:|---:|---:|---|
| 0 | 0.000787 | -0.000654 | +7 | 高置信翻转回退 |
| 4 | -0.000371 | -0.000290 | +1 | NLL、翻转回退 |
| 32 | -0.002649 | -0.000097 | +12 | NLL、翻转回退 |
| 34 | 0.001292 | +0.003803 | +21 | margin、翻转回退 |
| 35 | -0.000930 | -0.000684 | -3 | NLL 回退 |
| 38 | 0.003957 | +0.000193 | +19 | margin、翻转回退 |

最终模型与强锚点完全相同；`accepted_blocks=[]`，没有保存异构混合 checkpoint，也没有使用测试集指标做二次选择。

### 5.3 资源与运行状态

- 筛选运行约 349.62 秒。
- 正向认证约 188.16 秒；逆向认证使用相同规模与协议。
- 认证脚本正常退出，最终选择文件为 `frozen_certified_choice.json`。

## 6. 结果解释

这次结果否定了“一个小筛选切分上的块级 Pareto 改善足以证明稳定互补性”的假设。尤其是 block 38：筛选集 NLL 改善最大且另外两项风险下降，但认证集虽然仍改善 NLL，却同时增加 margin violation 和 19 个高置信翻转。由此可见，单切分的块替换收益可能是内容相关的偶然匹配，不能直接升级为部署方法。

该负结果也给方法边界带来明确约束：

1. 不应把 AutoRound block 拼接作为当前主方法模块；
2. 不应通过放宽门限或反复搜索切分来制造正结果；
3. 如果未来继续研究非均匀块分配，需要先发现跨数据域稳定、能预测最终行为损失的信号，再设计干预。

## 7. 结论

强锚点条件下的块级互补信号没有通过独立认证，因此当前最可靠的贡献仍是：发现优化态 scale 与部署态 FP16 scale 网格之间的失配，并在冻结 W3 离散码的条件下进行闭式部署投影。块拼接路线暂不进入论文主方法，只作为诊断实验和失败边界报告。
