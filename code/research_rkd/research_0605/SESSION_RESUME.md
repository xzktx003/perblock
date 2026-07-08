# 0605 会话恢复指南

关闭 Cursor 会话后，新会话中可直接说：**「搜集 0605 结果填表」**。

## 一键汇总

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0605

# 1. 查看后台评测是否还在跑
cat logs/parallel_eval.pids | while read p; do ps -p "$p" -o pid,etime,cmd 2>/dev/null || echo "done $p"; done

# 2. 各模型进度（partial 文件内任务数）
python3 - <<'PY'
import json
from pathlib import Path
res = Path("results/qwen3_8b/bit4")
for p in sorted(res.glob("eval.partial.w4_*.json")):
    d = json.loads(p.read_text())
    k = p.stem.replace("eval.partial.", "")
    n = len(d["results"].get(k, {}).get("task_metrics", {}))
    print(f"{k}: {n}/10")
PY

# 3. 合并 partial → eval.json → 更新 report
python scripts/merge_eval_partials.py
python scripts/build_report.py
```

## 文件位置

| 内容 | 路径 |
|---|---|
| 合并评测 | `results/qwen3_8b/bit4/eval.json` |
| 分模型 partial | `results/qwen3_8b/bit4/eval.partial.w4_*.json` |
| 训练 loss | `results/loss_dynamics.json` |
| 报告 | `report.md` |
| 缺口 | `GAPS.md` |
| 进度 | `PROGRESS.json` |
| 理论 | `THEORY.md` |

## 并行布局（本次启动）

- **GPU 0**：`band_rkl`（与 vllm 共享，单进程）
- **GPU 6**：`band_rkl_lr025`、`band_rkl_rel`、`mse_band_rkl`（三进程并行）

日志：`logs/eval_<model>_gpu<N>.log`

## 若评测中断后续跑

```bash
# 推荐：setsid 脱离会话，关闭 Cursor 后仍继续
bash scripts/launch_detached.sh

# 或单模型续跑（自动 reuse partial）
CUDA_VISIBLE_DEVICES=6 bash scripts/run_eval_one_model.sh 6 band_rkl_lr025 \
  results/qwen3_8b/bit4/models/band_rkl_lr025
```

## 本次后台任务（2026-06-07 11:57 setsid 启动）

| GPU | 模型 | 日志 |
|-----|------|------|
| 0 | band_rkl | `logs/eval_band_rkl_gpu0.log` |
| 6 | band_rkl_lr025, band_rkl_rel, mse_band_rkl | `logs/eval_*_gpu6.log` |

PID 列表：`logs/parallel_eval.pids`  
预计单模型 10 task 需数小时（BBH 最慢）；partial 每完成一 task 写入 `eval.partial.w4_*.json`。
