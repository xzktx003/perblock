#!/usr/bin/env python3
"""Unified STATUS for 8B + 9B LOQ pipelines."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    "agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa",
]
MODELS = ("qwen3_8b", "qwen35_9b")
CALIB = ("gsm8k_math", "arabic")
VARIANTS = ("mse", "abl_tail_a2_mse_last_band_fkl", "abl_mid_h3_huber", "loq_huber_last_band")


def pgrep(pattern: str) -> list[int]:
    try:
        out = subprocess.check_output(["pgrep", "-f", pattern], text=True, stderr=subprocess.DEVNULL)
        return [int(x) for x in out.split() if x.strip()]
    except subprocess.CalledProcessError:
        return []


def eval_progress(model: str, suffix: str | None, variant: str) -> dict:
    bit4 = ROOT / "results" / model / "bit4"
    if suffix:
        models = bit4 / f"models_calib_{suffix}" / variant / "config.json"
        if variant == "mse":
            key = f"w4_mse_{suffix}"
        else:
            key = f"w4_loq_{suffix}_{variant}"
    else:
        models = bit4 / "models" / variant / "config.json"
        key = {
            "mse": "w4_mse",
            "abl_tail_a2_mse_last_band_fkl": "w4_loq_abl_tail_a2_mse_last_band_fkl",
            "abl_mid_h3_huber": "w4_loq_abl_mid_h3_huber",
            "loq_huber_last_band": "w4_loq_loq_huber_last_band",
        }[variant]
    partial = bit4 / f"eval.partial.{key}.json"
    row = {"quant_done": models.exists(), "eval_complete": False, "eval_tasks_done": 0}
    if partial.exists():
        d = json.loads(partial.read_text())
        tm = d.get("results", {}).get(key, {}).get("task_metrics", {})
        done = [t for t in TASKS if t in tm]
        row["eval_tasks_done"] = len(done)
        row["eval_complete"] = len(done) == len(TASKS)
    return row


def main() -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status: dict = {
        "updated_at": now,
        "gpu": 0,
        "models": {},
        "running": {
            "master_pid": pgrep(r"run_master_persistent_gpu0\.sh"),
            "calib_eval": pgrep(r"evaluate_full_tasks\.py.*models_calib_"),
            "model_eval": pgrep(r"evaluate_full_tasks\.py.*(qwen3_8b|qwen35_9b)"),
            "quant": pgrep(r"quantize_(loq|with_objective)\.py"),
        },
    }
    for model in MODELS:
        pile = {v: eval_progress(model, None, v) for v in VARIANTS}
        calib = {
            s: {v: eval_progress(model, s, v) for v in VARIANTS} for s in CALIB
        }
        n_pile = sum(1 for v in pile.values() if v["eval_complete"])
        n_calib = sum(1 for s in calib for v in calib[s].values() if v["eval_complete"])
        status["models"][model] = {
            "pile_eval_complete": f"{n_pile}/{len(VARIANTS)}",
            "calib_eval_complete": f"{n_calib}/{len(CALIB) * len(VARIANTS)}",
            "pile": pile,
            "calib": calib,
        }

    phase = "in_progress"
    m8 = status["models"]["qwen3_8b"]
    m9 = status["models"]["qwen35_9b"]
    if m8["calib_eval_complete"] == "8/8" and m9["calib_eval_complete"] == "8/8" and m9["pile_eval_complete"] == "4/4":
        phase = "complete"
    elif m8["calib_eval_complete"] == "8/8":
        phase = "qwen35_9b_pipeline"
    else:
        phase = "qwen3_8b_calib_eval"

    status["phase"] = phase
    out = ROOT / "STATUS.json"
    out.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"phase": phase, "qwen3_8b": m8["calib_eval_complete"], "qwen35_9b": m9}, ensure_ascii=False))


if __name__ == "__main__":
    main()
