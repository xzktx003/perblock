# 2026-05-20 可恢复评测状态

当前 0/7 号卡评测已经设置成可恢复模式：前台 VS Code 终端里的任务继续跑；另外每个模型都有一个 `setsid + nohup` 守护补跑队列在后台等待对应 GPU 空闲。如果 VS Code 断线导致前台任务被杀，后台队列会接管并从已有 JSON checkpoint 继续补跑。

## 重连后收集结果

```bash
cd /data01/home/chenzx/project/auto-round
research_rkd/research_0519/scripts/collect_eval_results.sh
```

这个命令会重新生成 `research_rkd/research_0519/report.md`，打印 active queue、每个 JSON 的任务完成数、结果文件列表和最新后台日志。

## 后台队列

- Qwen3-8B / GPU0: `research_rkd/research_0519/logs/qwen3_8b_gpu0_resumable.pid`
- Qwen3.5-9B / GPU7: `research_rkd/research_0519/logs/qwen35_9b_gpu7_resumable.pid`
- 日志: `research_rkd/research_0519/logs/*resumable_nohup*.log`
- 手动重新挂起后台队列: `research_rkd/research_0519/scripts/start_resumable_queues.sh`

后台队列默认任务顺序为 `mmlu,truthfulqa_mc2,arc_challenge,gsm8k,bbh,agieval`，batch size 为 4。每完成一个顶层任务，`evaluate_full_tasks.py --task-by-task` 会写一次 checkpoint JSON。

## 结果文件

- FP: `research_rkd/research_0519/results/<model>/fp_eval.json`
- Bit 结果: `research_rkd/research_0519/results/<model>/bit<bit>/eval.json`
- Report: `research_rkd/research_0519/report.md`

如果前台任务完整跑完，后台队列会复用已有 checkpoint 并跳过已完成项；如果前台任务中断，后台队列会在 GPU 空闲后继续补齐缺口。