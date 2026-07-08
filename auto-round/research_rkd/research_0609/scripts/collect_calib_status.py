#!/usr/bin/env python3
"""Collect calib-robustness progress into STATUS.json for session recovery."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results/qwen3_8b/bit4"
STATUS = ROOT / "STATUS.json"
TASKS = [
    "agieval",
    "mmlu",
    "gsm8k",
    "bbh",
    "truthfulqa_mc2",
    "arc_challenge",
    "mathqa",
]
CALIB_SETS = ("gsm8k_math", "arabic")
VARIANTS = (
    ("mse", "w4_mse"),
    ("abl_tail_a2_mse_last_band_fkl", "w4_loq"),
    ("abl_mid_h3_huber", "w4_loq"),
    ("loq_huber_last_band", "w4_loq"),
)
BIASED_CALIB_EVAL = (
    ROOT.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)
CALIB_MSE_RESULT_KEYS = {
    "gsm8k_math": "w4_gsm8k_math_mse",
    "arabic": "w4_arabic_mse",
}


def _pgrep(pattern: str) -> list[int]:
    try:
        out = subprocess.check_output(["pgrep", "-f", pattern], text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return []
    return [int(x) for x in out.split() if x.strip()]


def eval_key(suffix: str, variant: str, prefix: str) -> str:
    if prefix == "w4_mse":
        return f"w4_mse_{suffix}"
    return f"w4_loq_{suffix}_{variant}"


def eval_progress(suffix: str, variant: str, prefix: str) -> dict:
    key = eval_key(suffix, variant, prefix)
    model = EVAL_DIR / f"models_calib_{suffix}" / variant / "config.json"
    partial = EVAL_DIR / f"eval.partial.{key}.json"
    row = {
        "quant_done": model.exists(),
        "eval_tasks_done": 0,
        "eval_tasks_total": len(TASKS),
        "eval_complete": False,
        "mean": None,
        "source": "local",
    }
    if variant == "mse" and BIASED_CALIB_EVAL.exists():
        ref_key = CALIB_MSE_RESULT_KEYS.get(suffix)
        if ref_key:
            ref = json.loads(BIASED_CALIB_EVAL.read_text(encoding="utf-8"))
            tm = ref.get("results", {}).get(ref_key, {}).get("task_metrics", {})
            done = [t for t in TASKS if t in tm]
            if len(done) == len(TASKS):
                row["eval_tasks_done"] = len(done)
                row["eval_complete"] = True
                row["mean"] = sum(tm[t]["primary_score"] for t in done) / len(done)
                row["source"] = "0528_exp1_biased_calib"
                return row
    if not partial.exists():
        return row
    data = json.loads(partial.read_text(encoding="utf-8"))
    tm = data.get("results", {}).get(key, {}).get("task_metrics", {})
    done = [t for t in TASKS if t in tm]
    row["eval_tasks_done"] = len(done)
    row["eval_complete"] = len(done) == len(TASKS)
    if done:
        row["mean"] = sum(tm[t]["primary_score"] for t in done) / len(done)
    return row


def is_all_complete(status: dict) -> bool:
    for suffix in CALIB_SETS:
        for variant, prefix in VARIANTS:
            p = status["calib_progress"][suffix][variant]
            if not p["quant_done"] or not p["eval_complete"]:
                return False
    return True


def build_status() -> dict:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    calib_progress: dict[str, dict] = {}
    for suffix in CALIB_SETS:
        calib_progress[suffix] = {}
        for variant, prefix in VARIANTS:
            calib_progress[suffix][variant] = eval_progress(suffix, variant, prefix)

    quant_pids = _pgrep(r"quantize_(loq|with_objective)\.py.*models_calib_")
    eval_pids = _pgrep(r"evaluate_full_tasks\.py.*models_calib_")
    daemon_pids = _pgrep(r"run_persistent_calib_gpu0\.sh")

    n_quant_done = sum(
        1 for s in CALIB_SETS for v, _ in VARIANTS if calib_progress[s][v]["quant_done"]
    )
    n_eval_done = sum(
        1
        for s in CALIB_SETS
        for v, _ in VARIANTS
        if calib_progress[s][v]["eval_complete"]
    )
    total_jobs = len(CALIB_SETS) * len(VARIANTS)

    phase = "calib_robustness"
    if is_all_complete({"calib_progress": calib_progress}):
        phase = "calib_complete"

    prev = {}
    if STATUS.exists():
        prev = json.loads(STATUS.read_text(encoding="utf-8"))

    return {
        "phase": phase,
        "updated_at": now,
        "gpu": 0,
        "env": "xhquant_22",
        "eval_tasks": ",".join(TASKS),
        "pile_downstream": prev.get(
            "pile_downstream",
            {
                "phase": "complete",
                "finished_at": "2026-06-10T06:41:04",
                "means": {
                    "w4_mse": 0.6455,
                    "last_rkl": 0.6430,
                    "mid_huber": 0.6465,
                    "loq": 0.6465,
                },
            },
        ),
        "calib_sets": list(CALIB_SETS),
        "calib_variants": [v for v, _ in VARIANTS],
        "calib_progress_summary": {
            "quant_done": f"{n_quant_done}/{total_jobs}",
            "eval_complete": f"{n_eval_done}/{total_jobs}",
        },
        "calib_progress": calib_progress,
        "running": {
            "quant_pids": quant_pids,
            "eval_pids": eval_pids,
            "daemon_pids": daemon_pids,
        },
        "recovery": {
            "status_file": str(STATUS.relative_to(ROOT)),
            "table_file": "results/downstream_table.md",
            "report_file": "report.md",
            "daemon_log": "logs/persistent_calib_gpu0.log",
            "daemon_pid_file": "logs/persistent_calib_gpu0.pid",
            "overnight_cmd": "cd research_rkd/research_0609 && setsid -f bash scripts/run_overnight_gpu0.sh >> logs/overnight_gpu0_nohup.log 2>&1 &",
            "check_cmd": "cd research_rkd/research_0609 && python3 scripts/collect_calib_status.py && tail -30 logs/overnight_gpu0.log",
        },
        "notes": prev.get("notes", ""),
    }


def main() -> None:
    status = build_status()
    STATUS.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(status["calib_progress_summary"], ensure_ascii=False))
    print(f"wrote {STATUS}")
    if status["phase"] == "calib_complete":
        print("ALL CALIB JOBS COMPLETE")


if __name__ == "__main__":
    main()
