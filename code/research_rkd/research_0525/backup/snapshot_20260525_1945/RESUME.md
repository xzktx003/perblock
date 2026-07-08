# research_0525 恢复指南

## 当前状态（2026-05-25 19:45）

实验仍在 **GPU 0** 后台运行，主进程：

```bash
research_rkd/research_0525/scripts/run_experiment.sh
```

### 已完成

| 项目 | Qwen3-8B | Qwen3.5-9B |
| --- | --- | --- |
| W4 量化（MSE / 0519 / tau065 / DTRW） | 全部完成 | 未开始 |
| Probe overlap + 图表 | 完成 | 未开始 |
| tau 敏感性曲线 | 完成 | 未开始 |
| lm-eval 六任务 | **进行中** | 未开始 |

Qwen3-8B lm-eval 进度（checkpoint 写入 `results/qwen3_8b/bit4/eval.json`）：

- FP：6/6（复用）
- w4_mse：6/6
- w4_overlap_0519：进行中（日志显示 BBH generate ~45%）
- w4_overlap_tau065、w4_overlap_dual_tau_rw：待跑

### 日志与备份

| 文件 | 说明 |
| --- | --- |
| `logs/qwen3_8b_w4_20260525_094241.log` | 当前模型详细日志（实时追加） |
| `logs/full_experiment_20260525_094241.log` | 全流程 tee 日志 |
| `PROGRESS.json` | 机器可读进度快照 |
| `backup/snapshot_20260525_1945.tar.gz` | **会话关闭前备份**（日志 + probe + 部分 eval + 图表） |
| `backup/snapshot_20260525_1945/` | 同上，解压目录 |

## 下次恢复会话

1. **看进度**（不要高频轮询，几小时看一次即可）：

```bash
tail -20 research_rkd/research_0525/logs/qwen3_8b_w4_20260525_094241.log
cat research_rkd/research_0525/PROGRESS.json
```

2. **若进程已退出且 eval 未完成**，可续跑（`--skip-existing` 会跳过已完成量化）：

```bash
cd /data01/home/chenzx/project/auto-round
export CUDA_VISIBLE_DEVICES=0
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research_rkd/research_0525/scripts/run_one_model.py \
  --model-id qwen3_8b \
  --model /data01/datasets/Qwen3-8B \
  --config research_rkd/research_0525/EXPERIMENT_CONFIG.json \
  --device cuda:0 --quant-device-map 0 \
  --trust-remote-code --force-llm-mode --skip-existing
```

Qwen3.5-9B 在 Qwen3-8B 完成后由 `run_experiment.sh` 自动启动；若整条流水线已断：

```bash
export CUDA_VISIBLE_DEVICES=0
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research_rkd/research_0525/scripts/run_one_model.py \
  --model-id qwen35_9b \
  --model /data01/datasets/Qwen3.5-9B \
  --config research_rkd/research_0525/EXPERIMENT_CONFIG.json \
  --device cuda:0 --quant-device-map 0 \
  --trust-remote-code --force-llm-mode --skip-existing
```

3. **实验全部完成后重建报告**：

```bash
/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python \
  research_rkd/research_0525/scripts/build_report.py
```

4. **恢复备份**（如需对比关闭会话时的快照）：

```bash
tar -xzf research_rkd/research_0525/backup/snapshot_20260525_1945.tar.gz \
  -C research_rkd/research_0525/backup/
```

## 粗估剩余时间

- Qwen3-8B 剩余 3 列 eval（0519 在 BBH，之后 tau065、DTRW）：约 **15–20 h**
- Qwen3.5-9B 量化 + eval：约 **12–15 h**
- 合计停止时间粗估：**2026-05-26 下午 ~ 2026-05-27 凌晨**

## 关键结论（基于已完成的 probe，详见 report.md）

- **tau=0.65** probe overlap 0.9228，接近 0519（0.9269），且在 tau=1.0 评估时相对 MSE 优势大于 0519
- **DTRW** probe 仅 0.8570，低于 MSE，当前超参需后续消融
- 下游 lm-eval 仅 w4_mse 六任务完整，均值 0.6749（与 0519 报告一致）
