# GPU0/GPU7 夜间队列

> **GPU0** calib ④：`setsid -f bash scripts/run_overnight_gpu0.sh >> logs/overnight_gpu0_nohup.log 2>&1 &`  
> **GPU7** calib ⑤ + LR 消融：`setsid -f bash scripts/run_overnight_gpu7.sh >> logs/overnight_gpu7_nohup.log 2>&1 &`  
> 监控：`tail -f logs/overnight_gpu0.log` / `tail -f logs/overnight_gpu7.log`  
> 快照：`python3 scripts/collect_calib_status.py && python3 scripts/build_downstream_table.py`

## 分工

| GPU | 任务 |
|-----|------|
| **GPU0** | Arabic ④ Huber 评测（bbh 进行中 → 余 4 任务） |
| **GPU7** | Arabic ⑤ LOQ 评测 → LR 消融量化（4 peak，串行 quant）→ LR 评测 |

LR 使用 `logs/lr_ablation.lock`，避免与旧 GPU0 队列重复。

## 当前快照（启动前）

| 范围 | 状态 |
|------|------|
| pile ②③④⑤ | **7/7 齐** |
| GSM8K ② MSE | **7/7**（0528 exp1 复用，不重跑） |
| GSM8K ③ 末层RKL | 3/7（待 bbh+4） |
| GSM8K ④⑤ | **7/7 齐** |
| Arabic ② MSE | **7/7**（0528 复用） |
| Arabic ③ | 3/7（bbh 进行中） |
| Arabic ④⑤ | 量化完成，评测未启动 |
| LR 消融 | 仅 `middle0.0050` symlink |

## 执行顺序（单卡串行，`MAX_EVAL_JOBS=1`）

1. **校准评测**（跳过 ② MSE，避免与 0528 重复占 GPU）
   - `w4_loq_gsm8k_math_abl_tail` → 7/7
   - `w4_loq_arabic_abl_tail` → 7/7
   - `w4_loq_arabic_abl_mid` → 7/7
   - `w4_loq_arabic_loq` → 7/7
2. **LR 消融量化**（pile-10k，middle peak lr）
   - 0.0025 → 0.01 → 0.025 → 0.05（各：② MSE + ③④ merge⑤）
   - 0.005 链自主实验 checkpoint
3. **LR 消融评测**（各 peak：② + ⑤ 七任务）
4. **自动刷新** `downstream_table.md` / `report.md` / `lr_ablation_table.md`

## 明早收集

```bash
cd research_rkd/research_0609
python3 scripts/collect_calib_status.py
python3 scripts/build_downstream_table.py
python3 scripts/build_lr_ablation_table.py
python3 scripts/update_report_full.py --model qwen3_8b
```

## 预估耗时（串行）

| 阶段 | 粗估 |
|------|------|
| GSM8K ③ 余 4 任务（含 bbh） | ~5–7h |
| Arabic ③ 余 4 任务 | ~5–7h |
| Arabic ④⑤ 各 7 任务 | ~8–12h |
| LR 量化 4 点 | ~2–4h |
| LR 评测 5×2 | ~6–10h |

14h 内预期：**GSM8K/Arabic ③ 齐 + Arabic ④ 至少启动**；LR 量化可跑完 2–4 个 peak，评测视余量进行。
