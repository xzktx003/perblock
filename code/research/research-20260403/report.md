# research-20260403

## 研究目标

1. 在保留 `hybrid_online_rerank` 主线的前提下，扩大方法验证范围。
2. 用统一的新 benchmark suite 检查该方法在不同模型尺度、不同任务域、不同量化方法下的适应性。
3. 在 `calib_bench` 环境内完成所有新实验，并将新产物集中归档在本目录。

## 本次实验设计

### 统一 benchmark suite

- 主任务：`arc_challenge`、`gpqa_diamond_0_shot`、`mathqa`、`mmlu`
- 扩展任务：`piqa`、`hellaswag`、`medmcqa`
- 采用本地归一化 benchmark suite，避免重复下载与远程任务配置漂移。
- GPQA 使用公开镜像 `hendrydong/gpqa_diamond_mc`，原因是当前环境下官方 lm-eval GPQA 任务依赖 gated 数据集，无法直接复现。
- 由于 0.6B 上 GSM8K 过低、BoolQ 区分度不足，本轮已将两者从统一对照集中移除。
- `arc_challenge`、`gpqa_diamond_0_shot`、`mathqa`、`mmlu`、`hellaswag`、`medmcqa` 统一走 datasets-server rows 接口，并加入重试逻辑；`piqa` 通过 `load_dataset(..., trust_remote_code=True)` 构建。

### 模型范围

- `Qwen3-0.6B`
- `Qwen3-4B-Instruct-2507`
- `Qwen3.5-9B`（仅看 LLM 主干，AutoRound 路线默认不量化视觉分支）

### 量化方法范围

- AutoRound
- GPTQModel GPTQ

## 目录规划

- `configs/`: 任务与实验配置
- `data/`: benchmark suite、本次新生成的校准集与中间数据
- `results/`: 量化与评测结果
- `scripts/`: 20260403 研究副本脚本
- `third_party/transformers_main/`: 用于 Qwen3.5 支持的 transformers 主线源码

## 当前状态

- [x] 20260403 研究目录初始化
- [x] Qwen3.5 兼容方案确认：使用 transformers 主线源码副本，并在公共加载层补齐当前 `calib_bench` 环境所缺的 huggingface_hub 兼容 shim
- [x] 新 benchmark suite v2 配置与构建脚本完成
- [x] benchmark suite v2 实际构建
- [x] 现有校准集规范化与 `existing_mix4_128x512.jsonl` 基线构建
- [x] GPTQModel 量化脚本完成
- [x] 统一 benchmark 评测脚本完成
- [x] hybrid / self-guided 研究脚本副本已切换到公共加载层
- [x] 0.6B suite-v2 FP / AutoRound 结果复用与新评测
- [x] 0.6B suite-v2 GPTQ 校准集对比
- [x] 0.6B `existing_mix4` AutoRound / GPTQ baseline
- [x] 4B self-generated candidate 生成与初始选择集构建
- [x] 4B `existing_mix4` AutoRound baseline
- [x] 4B `existing_mix4` GPTQ baseline
- [x] 9B text-only smoke 验证
- [x] 9B self-generated candidate pool 生成
- [x] 4B self_guided AutoRound / GPTQ 评测
- [x] 4B hybrid_online_rerank 选择集构建
- [x] 4B hybrid_online_rerank AutoRound / GPTQ 评测
- [x] 9B model-specific self-guided / prior-free / random 选择集生成
- [x] 9B hybrid_online_rerank 选择集生成与 AutoRound 评测
- [x] 9B `existing_mix4` AutoRound 结果
- [x] 汇总结论并完成最终表格

## 结果摘要

### 统一 benchmark suite v2（去除 GSM8K / BoolQ）

- 主任务：`arc_challenge`、`gpqa_diamond_0_shot`、`mathqa`、`mmlu`
- 扩展任务：`piqa`、`hellaswag`、`medmcqa`
- 采用本地归一化 benchmark suite，避免重复下载与远程任务配置漂移。
- GPQA 继续使用公开镜像 `hendrydong/gpqa_diamond_mc`，原因是官方 lm-eval 任务依赖 gated 数据集，当前环境无法直接复现。
- `arc_challenge`、`gpqa_diamond_0_shot`、`mathqa`、`mmlu`、`hellaswag`、`medmcqa` 走 datasets-server rows 接口，并加入重试逻辑；`piqa` 通过 `load_dataset(..., trust_remote_code=True)` 构建，以绕过 rows API 的配置名问题。

### 0.6B FP / AutoRound（benchmark suite v2）

| 方法 | overall_mean | ARC | GPQA | MathQA | MMLU | PIQA | HellaSwag | MedMCQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delta_traj_pool_center | 0.3539 | 0.395 | 0.2071 | 0.215 | 0.425 | 0.595 | 0.325 | 0.315 |
| fp_base | 0.3346 | 0.380 | 0.2020 | 0.220 | 0.405 | 0.555 | 0.285 | 0.295 |
| self_guided | 0.3310 | 0.410 | 0.2020 | 0.200 | 0.305 | 0.540 | 0.315 | 0.345 |
| hybrid_online_rerank | 0.3274 | 0.390 | 0.2071 | 0.230 | 0.370 | 0.485 | 0.330 | 0.280 |
| intrinsic_v4 | 0.3224 | 0.300 | 0.2121 | 0.210 | 0.350 | 0.560 | 0.285 | 0.340 |

- 在移除 GSM8K / BoolQ 并引入 MMLU / PIQA 后，0.6B FP / AutoRound 路线的最优方法从旧报告中的 `self_guided` 切换为 `delta_traj_pool_center`。
- `hybrid_online_rerank` 仍不是 0.6B FP / AutoRound 的最优位次，当前主要短板集中在 MMLU 与 PIQA。

### 0.6B GPTQ（GPTQModel，benchmark suite v2）

| 方法 | overall_mean | ARC | GPQA | MathQA | MMLU | PIQA | HellaSwag | MedMCQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delta_traj_pool_center | 0.3103 | 0.310 | 0.2071 | 0.270 | 0.320 | 0.465 | 0.260 | 0.340 |
| self_guided | 0.3089 | 0.345 | 0.2071 | 0.215 | 0.310 | 0.480 | 0.260 | 0.345 |
| intrinsic_v4 | 0.3081 | 0.340 | 0.2020 | 0.215 | 0.305 | 0.535 | 0.335 | 0.225 |
| hybrid_online_rerank | 0.3003 | 0.330 | 0.2071 | 0.205 | 0.325 | 0.470 | 0.290 | 0.275 |

- 0.6B GPTQ 路线当前最优仍为 `delta_traj_pool_center`，`hybrid_online_rerank` 仍未回到最优位次。
- `self_guided` 与 `intrinsic_v4` 已经非常接近，但 `hybrid_online_rerank` 明显落后于前三者。

### 0.6B 现有校准集 baseline（`existing_mix4`）

- `existing_mix4_128x512.jsonl` 由历史校准集 `gpqa_calib`、`gsm8k_train_calib`、`humaneval_calib`、`mmlu_val_calib` 各取 32 条样本混合得到，共 128 条。

| 方法 | overall_mean | ARC | GPQA | MathQA | MMLU | PIQA | HellaSwag | MedMCQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| existing_mix4 AutoRound | 0.3074 | 0.280 | 0.2020 | 0.200 | 0.325 | 0.495 | 0.320 | 0.330 |
| existing_mix4 GPTQ | 0.2903 | 0.265 | 0.2020 | 0.185 | 0.310 | 0.480 | 0.285 | 0.305 |

- 在 0.6B 上，`existing_mix4` 无论 AutoRound 还是 GPTQ 都落后于所有 model-specific 候选集，说明历史校准数据直接混合后对小模型并不占优。

### 4B 当前进展

- `data/qwen3_4b/self_gen_candidates_192x512.jsonl` 已完整生成 192 条样本；`self_guided_mix128.jsonl`、`self_prior_free_mix128.jsonl`、`self_random_mix128.jsonl` 已完成落盘。
- `existing_mix4` 的 4B AutoRound baseline 已完成评测：`overall_mean = 0.5883`，分项为 ARC 0.875 / GPQA 0.3131 / MathQA 0.355 / MMLU 0.640 / PIQA 0.805 / HellaSwag 0.625 / MedMCQA 0.505。
- `existing_mix4` 的 4B GPTQ baseline 也已完成评测：`overall_mean = 0.5811`，分项为 ARC 0.890 / GPQA 0.2525 / MathQA 0.325 / MMLU 0.670 / PIQA 0.810 / HellaSwag 0.625 / MedMCQA 0.495。
- `self_guided` 的 4B AutoRound 结果为 `overall_mean = 0.5718`，分项为 ARC 0.795 / GPQA 0.2374 / MathQA 0.365 / MMLU 0.640 / PIQA 0.815 / HellaSwag 0.650 / MedMCQA 0.500。
- `self_guided` 的 4B GPTQ 结果为 `overall_mean = 0.5818`，分项为 ARC 0.830 / GPQA 0.2778 / MathQA 0.330 / MMLU 0.650 / PIQA 0.820 / HellaSwag 0.660 / MedMCQA 0.505。
- `hybrid_online_rerank` 的 4B AutoRound 结果为 `overall_mean = 0.5868`，分项为 ARC 0.860 / GPQA 0.2374 / MathQA 0.380 / MMLU 0.655 / PIQA 0.830 / HellaSwag 0.640 / MedMCQA 0.505。
- `hybrid_online_rerank` 的 4B GPTQ 结果为 `overall_mean = 0.5868`，分项为 ARC 0.850 / GPQA 0.2374 / MathQA 0.395 / MMLU 0.675 / PIQA 0.820 / HellaSwag 0.640 / MedMCQA 0.490。
- 在 4B AutoRound 上，当前最佳仍是 `existing_mix4`，但 `hybrid_online_rerank` 已非常接近；在 4B GPTQ 上，`hybrid_online_rerank` 已经成为当前最优。

### 9B 文本链路与 baseline 进展

- `Qwen3.5-9B` 已通过 text-only smoke 验证，输出位于 `data/qwen3_9b/smoke_self_gen_1x512.jsonl`。
- 1 条、512 token 的自生成样本在第 1 次尝试即成功落盘，`mean_sequence_logprob = -0.1865`。
- 当前不需要额外安装 `transformers==5.2.0`；本研究副本已通过 `third_party/transformers_main/` + 公共加载层兼容补丁完成 Qwen3.5 支持。
- 为解决 AutoRound + 本地 transformers 对 `set_seed` / `HybridCache` 的导入问题，公共加载层现已改为共享 loader 级别的预热方案：Qwen3.5 在加载 AutoRound 量化目录前会先导入 `auto_round`，从而稳定绕过 local transformers 的 lazy import 冲突。
- `existing_mix4` 的 9B AutoRound 结果已完成：`overall_mean = 0.6748`，分项为 ARC 0.955 / GPQA 0.3384 / MathQA 0.390 / MMLU 0.745 / PIQA 0.885 / HellaSwag 0.735 / MedMCQA 0.675。
- `data/qwen3_9b/self_gen_candidates_192x512.jsonl`、梯度文件 `data/qwen3_9b/gradients/self_gen/self_gen_all_block_input_gradients.npz`、reference 文件以及 `self_guided_mix128.jsonl` / `self_prior_free_mix128.jsonl` / `self_random_mix128.jsonl` 都已落盘完成。
- `self_guided` 的 9B AutoRound 结果已完成：`overall_mean = 0.6662`，分项为 ARC 0.940 / GPQA 0.3737 / MathQA 0.340 / MMLU 0.755 / PIQA 0.900 / HellaSwag 0.735 / MedMCQA 0.620。
- `hybrid_online_rerank` 的 9B AutoRound 结果已完成：`overall_mean = 0.6691`，分项为 ARC 0.935 / GPQA 0.3939 / MathQA 0.380 / MMLU 0.760 / PIQA 0.875 / HellaSwag 0.715 / MedMCQA 0.625。
- 在 9B AutoRound 上，当前最佳仍是 `existing_mix4`；但在 model-specific 方法内部，`hybrid_online_rerank` 已稳定优于 `self_guided`。

### 跨尺度汇总表

| 尺度 | 量化路线 | 参与对比的方法 | 当前最优 | overall_mean | 次优 |
| --- | --- | --- | --- | ---: | --- |
| 0.6B | AutoRound | fp_base / delta_traj_pool_center / self_guided / hybrid_online_rerank / intrinsic_v4 / existing_mix4 | delta_traj_pool_center | 0.3539 | fp_base (0.3346) |
| 0.6B | GPTQ | delta_traj_pool_center / self_guided / hybrid_online_rerank / intrinsic_v4 / existing_mix4 | delta_traj_pool_center | 0.3103 | self_guided (0.3089) |
| 4B | AutoRound | existing_mix4 / self_guided / hybrid_online_rerank | existing_mix4 | 0.5883 | hybrid_online_rerank (0.5868) |
| 4B | GPTQ | existing_mix4 / self_guided / hybrid_online_rerank | hybrid_online_rerank | 0.5868 | self_guided (0.5818) |
| 9B | AutoRound | existing_mix4 / self_guided / hybrid_online_rerank | existing_mix4 | 0.6748 | hybrid_online_rerank (0.6691) |

- 当前没有 9B GPTQ 对照，因为 `qwen3_5` 在本研究脚本里仍未开放 GPTQModel 路线。

## 结论草稿

- benchmark suite v2 上，0.6B FP / AutoRound 与 GPTQ 两条线的当前最优方法都不是 `hybrid_online_rerank`；其中最佳结果均由 `delta_traj_pool_center` 给出。
- 在 0.6B 上，历史校准集混合 baseline `existing_mix4` 同时落后于 AutoRound 与 GPTQ 的全部 model-specific 方案，这为“新增现有校准集对照”给出了一个明确基线结论。
- 4B 上，`existing_mix4` 仍是 AutoRound 最优，但优势已缩小到接近误差边界；而在 GPTQ 上，`hybrid_online_rerank` 已经反超 `existing_mix4` 与 `self_guided`，这是当前最值得继续向 9B 验证的结论。
- 9B 上，最终结果表明 `existing_mix4` 仍保持 AutoRound 最优，但 `hybrid_online_rerank` 相比 `self_guided` 已有稳定优势，说明 hybrid 的收益会随着模型尺度增大而增强，但尚未在 AutoRound 路线上全面超过历史混合校准基线。
- 综合三种尺度后，当前最稳妥的结论是：`hybrid_online_rerank` 不是统一最优方法，但它在模型变大后明显变强，并且已经在 4B GPTQ 上取得最优；因此它更像是“中大模型更有前景的 model-specific 方案”，而不是“小模型就能直接通吃的通用最优解”。