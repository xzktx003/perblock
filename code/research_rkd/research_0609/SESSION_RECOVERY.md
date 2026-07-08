# 关会话后恢复指南

## 当前后台任务

| GPU | 脚本 | 内容 |
|-----|------|------|
| **GPU0** | `run_overnight_gpu0.sh` | Arabic ④ Huber 评测 |
| **GPU7** | `run_overnight_gpu7.sh` | Arabic ⑤ LOQ 评测 → LR 消融量化/评测 |

两者均为 `setsid` 独立 session，关 IDE 不中断。

## 检查是否在跑

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0609

cat logs/overnight_gpu0.pid && kill -0 $(cat logs/overnight_gpu0.pid) && echo "GPU0 OK"
cat logs/overnight_gpu7.pid && kill -0 $(cat logs/overnight_gpu7.pid) && echo "GPU7 OK"

tail -20 logs/overnight_gpu0.log
tail -20 logs/overnight_gpu7.log
python3 scripts/collect_calib_status.py
```

## 若意外中断，重新拉起

```bash
cd /data01/home/chenzx/project/auto-round/research_rkd/research_0609
setsid -f bash scripts/run_overnight_gpu0.sh >> logs/overnight_gpu0_nohup.log 2>&1 &
setsid -f bash scripts/run_overnight_gpu7.sh >> logs/overnight_gpu7_nohup.log 2>&1 &
```

（脚本内 `flock` 防重复；已完成的 7/7 评测会自动 skip。LR 消融由 GPU7 独占 `logs/lr_ablation.lock`。）

## 明早收集

```bash
python3 scripts/collect_calib_status.py
python3 scripts/build_downstream_table.py
python3 scripts/build_lr_ablation_table.py
python3 scripts/update_report_full.py --model qwen3_8b
```
