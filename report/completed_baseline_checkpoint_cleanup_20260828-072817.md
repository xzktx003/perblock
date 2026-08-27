# 已完成公开基线 Checkpoint 清理记录

## 目的

删除已经完成统一评测且可由固定配置重建的公开对照方法 checkpoint，释放系统盘空间；保留原始模型、实验配置、日志、指标 JSON、位宽审计和论文报告。

## 删除前验证

删除前逐项确认对应结果目录存在，关键正式实验包含 `run_manifest.json`、PPL、六任务结果和 checkpoint provenance。QuaRot 中间模型已完成后续 QuaRot→TesseraQ 实验并形成正式负结果报告，因此无需继续保留变换后权重。

## 永久删除目录

- `/var/tmp/perblock_lightcompress_checkpoints/awq_llama31_8b_w3_official_20260826`（约 15GB）
- `/var/tmp/perblock_lightcompress_checkpoints/omniquant_qwen3_14b_w3_official_20260827`（约 28GB）
- `/var/tmp/perblock_lightcompress_checkpoints/omniquant_qwen3_8b_w3_official_20260827`（约 16GB）
- `/var/tmp/perblock_lightcompress_checkpoints/quarot_llama31_8b_w3_stage1_20260826`（空壳目录）
- `/var/tmp/perblock_lightcompress_checkpoints/quarot_llama31_8b_w3_stage1_retry1_20260826`（约 15GB）
- `/var/tmp/perblock_lightcompress_checkpoints/quarot_tesseraq_llama31_8b_w3_20260826`（约 16GB）
- `/var/tmp/perblock_lightcompress_checkpoints/tesseraq_llama31_8b_w3_official_20260826`（约 16GB）
- `/var/tmp/perblock_lightcompress_checkpoints/retry4_20260825`（约 7.7GB；核验为已完成的 Qwen3-4B OmniQuant）

这些目录已永久删除，无法直接恢复，但均可由仓库内固定脚本和配置重新生成。首次删除的目录表观合计约 106GB；根文件系统可用空间从约 419GB 增至约 495GB。核验 `retry4_20260825` 后又释放约 7.7GB，可用空间升至约 503GB。实际增量受文件稀疏性、单位取整和同时期文件变化影响。

## 保留项

- `/data01/datasets/` 下全部原始模型。
- `code/public_baselines/results/` 下全部日志、清单与正式指标。
- `code/public_baselines/` 下全部运行脚本和配置。
- `report/` 下全部实验报告。
- `/var/tmp/perblock_lightcompress_checkpoints/` 当前没有遗留的公开基线 checkpoint。

## 验证结果

删除脚本对根目录和每个目标名称执行白名单校验；删除后逐项确认目标不存在。根文件系统当前可用约 503GB。
