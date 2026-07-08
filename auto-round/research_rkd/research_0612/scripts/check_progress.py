#!/usr/bin/env python3
"""Auto-update report tables with latest eval results."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIT4 = ROOT / "results" / "qwen3_8b" / "bit4"
REF_0609 = ROOT.parent / "research_0609" / "results" / "qwen3_8b"
REPORT = ROOT / "report.md"
BIASED_CALIB_EVAL = (
    ROOT.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)
CALIB_MSE_KEYS = {"arabic": "w4_arabic_mse", "gsm8k": "w4_gsm8k_math_mse"}

TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
SHORT = {"truthfulqa_mc2": "truthfulqa", "arc_challenge": "arc_c"}


def load_calib_mse_scores(calib: str) -> dict[str, float]:
    if not BIASED_CALIB_EVAL.exists():
        return {}
    data = json.loads(BIASED_CALIB_EVAL.read_text())
    key = CALIB_MSE_KEYS[calib]
    tm = data.get("results", {}).get(key, {}).get("task_metrics", {})
    return {t: info["primary_score"] for t, info in tm.items() if t in TASKS}


def load_model_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    for key, val in data.get("results", {}).items():
        if key == "fp":
            continue
        if "task_metrics" in val:
            return {t: info["primary_score"] for t, info in val["task_metrics"].items()}
    return {}


def get_all_scores() -> dict[str, dict[str, float]]:
    scores = {}

    # FP
    fp_path = REF_0609 / "fp_eval.json"
    if fp_path.exists():
        d = json.loads(fp_path.read_text())
        scores["FP"] = {t: d["results"]["fp"]["task_metrics"][t]["primary_score"]
                       for t in d["results"]["fp"]["task_metrics"] if t in TASKS}

    # 0609 references
    for name, fname in [
        ("W4-MSE", "eval.partial.w4_mse.json"),
        ("LOQ", "eval.partial.w4_loq_loq_huber_last_band.json"),
    ]:
        s = load_model_scores(REF_0609 / "bit4" / fname)
        if s:
            scores[name] = {t: v for t, v in s.items() if t in TASKS}

    for name, fname in [
        ("W4-MSE", "eval.partial.w4_mse_arabic.json"),
        ("LOQ", "eval.partial.w4_loq_arabic_loq_huber_last_band.json"),
    ]:
        if name == "W4-MSE":
            s = load_calib_mse_scores("arabic")
        else:
            s = load_model_scores(REF_0609 / "bit4" / fname)
        if s:
            scores[f"{name}_ar"] = {t: v for t, v in s.items() if t in TASKS}

    for name, fname in [
        ("W4-MSE", "eval.partial.w4_mse_gsm8k_math.json"),
        ("LOQ", "eval.partial.w4_loq_gsm8k_math_loq_huber_last_band.json"),
    ]:
        if name == "W4-MSE":
            s = load_calib_mse_scores("gsm8k")
        else:
            s = load_model_scores(REF_0609 / "bit4" / fname)
        if s:
            scores[f"{name}_gsm"] = {t: v for t, v in s.items() if t in TASKS}

    # 0612 results
    for model_name in ["lalw_pile", "als_pile", "lalw_als_pile",
                       "lalw_arabic", "als_arabic", "lalw_als_arabic",
                       "lalw_gsm8k", "lalw_als_gsm8k"]:
        for suffix in ["", ".priority"]:
            path = BIT4 / f"eval.{model_name}{suffix}.json"
            s = load_model_scores(path)
            if s:
                existing = scores.get(model_name, {})
                existing.update(s)
                scores[model_name] = existing

    return scores


def main():
    scores = get_all_scores()

    print("=" * 80)
    print("CURRENT EVALUATION STATUS")
    print("=" * 80)

    # Pile comparison
    print("\n--- Pile-10k Calibration ---")
    pile_methods = [("FP", "FP"), ("W4-MSE", "W4-MSE"), ("LOQ", "LOQ"),
                    ("LALW", "lalw_pile"), ("ALS", "als_pile"), ("LALW+ALS", "lalw_als_pile")]
    print(f"{'Method':<12} " + " ".join(f"{t[:6]:>8}" for t in TASKS) + f" {'mean':>8} {'gap':>8}")
    for display, key in pile_methods:
        s = scores.get(key, {})
        if not s:
            continue
        vals = [f"{s[t]:.4f}" if t in s else "   —   " for t in TASKS]
        valid = [s[t] for t in TASKS if t in s]
        mean = f"{sum(valid)/len(valid):.4f}" if valid else "   —"
        fp = scores.get("FP", {})
        matched = [(fp[t], s[t]) for t in TASKS if t in s and t in fp]
        gap = f"+{(sum(f-m for f,m in matched)/len(matched))*100:.2f}%" if matched else "   —"
        print(f"{display:<12} " + " ".join(f"{v:>8}" for v in vals) + f" {mean:>8} {gap:>8}")

    # Arabic comparison
    print("\n--- Arabic Calibration (data shift) ---")
    ar_methods = [("FP", "FP"), ("W4-MSE", "W4-MSE_ar"), ("LOQ", "LOQ_ar"),
                  ("LALW", "lalw_arabic"), ("ALS", "als_arabic"), ("LALW+ALS", "lalw_als_arabic")]
    print(f"{'Method':<12} " + " ".join(f"{t[:6]:>8}" for t in TASKS) + f" {'mean':>8} {'gap':>8}")
    for display, key in ar_methods:
        s = scores.get(key, {})
        if not s:
            continue
        vals = [f"{s[t]:.4f}" if t in s else "   —   " for t in TASKS]
        valid = [s[t] for t in TASKS if t in s]
        mean = f"{sum(valid)/len(valid):.4f}" if valid else "   —"
        fp = scores.get("FP", {})
        matched = [(fp[t], s[t]) for t in TASKS if t in s and t in fp]
        gap = f"+{(sum(f-m for f,m in matched)/len(matched))*100:.2f}%" if matched else "   —"
        print(f"{display:<12} " + " ".join(f"{v:>8}" for v in vals) + f" {mean:>8} {gap:>8}")

    # GSM8K comparison
    print("\n--- GSM8K Calibration (domain shift) ---")
    gsm_methods = [("FP", "FP"), ("W4-MSE", "W4-MSE_gsm"), ("LOQ", "LOQ_gsm"),
                   ("LALW", "lalw_gsm8k"), ("LALW+ALS", "lalw_als_gsm8k")]
    print(f"{'Method':<12} " + " ".join(f"{t[:6]:>8}" for t in TASKS) + f" {'mean':>8} {'gap':>8}")
    for display, key in gsm_methods:
        s = scores.get(key, {})
        if not s:
            continue
        vals = [f"{s[t]:.4f}" if t in s else "   —   " for t in TASKS]
        valid = [s[t] for t in TASKS if t in s]
        mean = f"{sum(valid)/len(valid):.4f}" if valid else "   —"
        fp = scores.get("FP", {})
        matched = [(fp[t], s[t]) for t in TASKS if t in s and t in fp]
        gap = f"+{(sum(f-m for f,m in matched)/len(matched))*100:.2f}%" if matched else "   —"
        print(f"{display:<12} " + " ".join(f"{v:>8}" for v in vals) + f" {mean:>8} {gap:>8}")

    # Summary
    n_models_done = sum(1 for k in ["lalw_pile", "als_pile", "lalw_als_pile",
                                     "lalw_arabic", "als_arabic", "lalw_als_arabic",
                                     "lalw_gsm8k", "lalw_als_gsm8k"] if k in scores)
    print(f"\n--- Progress: {n_models_done}/8 models have results ---")


if __name__ == "__main__":
    main()
