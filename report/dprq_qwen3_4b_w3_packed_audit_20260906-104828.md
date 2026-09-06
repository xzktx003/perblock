# Qwen3-4B-Instruct-2507 DPRQ 真实 packed W3 审计报告

## 1. 实验目的

将测试前冻结的 DPRQ 块集合重新物化为标准 packed W3 checkpoint，替代旧 BF16 fake-quant 评测口径，并审计真实平均位宽与重载质量。

## 2. 实验原理

从强 AutoRound 锚点出发，只复制冻结选择中的候选块 packed tensor。父模型均为 `auto_round:auto_gptq` W3/G128，组合器保持权重码、scale、zero-point 与加载格式一致。测试指标不参与选择；只有 packed PPL 通过预注册 5% 保险丝后才运行六任务。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507 |
| 量化 | 整数 W3A16/G128 |
| 锚点 | /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model |
| 候选 | /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/qwen3_4b_w3_qdq_full_128x2048_i200_20260825/model |
| 冻结接受块 | [3, 4, 7, 9, 10, 17, 30, 35] |
| 格式桥 | auto_round:auto_gptq → auto_round:auto_gptq；转换 0 个张量 |
| PPL | WikiText-2 raw test，seqlen=2048 |
| 准确率 | ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 设备 | 单张物理 GPU 1 |
| 随机种子消融 | 未执行 |

## 4. 实验步骤

1. 复制测试前冻结的选择 manifest，不重新搜索或调参。
2. 组合并重载标准 packed W3 checkpoint。
3. 先运行 PPL 保险丝，再运行六任务与物理 payload 位宽审计。
4. 全部门禁通过后，删除两份旧 BF16 fake-quant 条件 checkpoint。

## 5. 实验结果

| 口径 | 平均 bit | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| 旧 BF16 fake-quant（不计部署位宽） | -- | 11.6873 | 65.4501% |
| 标准 packed DPRQ | 4.391757 | 11.6873 | 65.4501% |

重载 packed checkpoint 相对旧 fake 口径：PPL 变化 +0.0000%，宏平均变化 +0.0000 个百分点。

### 5.1 六任务明细

| 任务 | 主指标 |
|---|---:|
| arc_challenge | 53.1570% |
| arc_easy | 76.5572% |
| hellaswag | 64.3398% |
| lambada_openai | 58.1021% |
| piqa | 74.4831% |
| winogrande | 66.0616% |

## 6. 资源、结论与边界

- 总耗时：2262 秒。
- 真实 packed checkpoint 保留；删除两份旧 fake checkpoint，共释放 4.135 GiB，不可恢复但可由冻结选择和父 checkpoint 重建。
- 该实验修复部署与位宽证据口径，不改变 DPRQ 选择方法。
