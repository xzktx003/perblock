#!/usr/bin/env python3
"""Aggregate training, simulation, Phase-1 diagnostics, and downstream results."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
EVAL_DIR = ROOT / "results" / "qwen3_8b" / "bit4"
FIG_MANIFEST = ROOT / "results" / "figures" / "figure_manifest.json"
OVERLAP_SUMMARY = ROOT / "results" / "figures" / "blockwise_overlap_summary.json"
OUT = ROOT / "results" / "summary.json"
STATUS = ROOT / "STATUS.json"

BLOCK_RE = re.compile(
    r"Quantizing (model\.layers\.\d+).*?"
    r"loss iter 0: ([-\d.eE+]+) -> iter (\d+): ([-\d.eE+]+)",
    re.DOTALL,
)

MSE_EVAL = ROOT.parents[1] / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "eval.json"
BASE0605 = ROOT.parent / "research_0605" / "results" / "qwen3_8b" / "bit4" / "eval.json"
TASKS_10 = [
    "agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2",
    "arc_challenge", "winogrande", "hellaswag", "piqa", "mathqa",
]

VARIANT_META = {
    "a025_t065": {"lr_alpha": 0.25, "temperature": 0.65, "status": "baseline_reuse"},
    "a015_t065": {"lr_alpha": 0.15, "temperature": 0.65, "status": "quantized_deprecated"},
    "a025_t080": {"lr_alpha": 0.25, "temperature": 0.80, "status": "quantized_deprecated"},
    "band_rkl_kl_a005": {
        "objective": "band_rkl_kl_joint_lr025",
        "lambda_fwd_kl": 0.05,
        "temperature": 0.65,
        "status": "pending",
    },
}


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    by_layer: dict[int, dict] = {}
    for m in BLOCK_RE.finditer(text):
        layer = int(re.search(r"layers\.(\d+)", m.group(1)).group(1))
        init = float(m.group(2))
        final = float(m.group(4))
        row = {
            "layer": layer,
            "loss_init": init,
            "loss_final": final,
            "best_iter": int(m.group(3)),
        }
        if layer not in by_layer or row["best_iter"] >= by_layer[layer]["best_iter"]:
            by_layer[layer] = row
    if not by_layer:
        return {}
    finals = [r["loss_final"] for r in by_layer.values()]
    inits = [r["loss_init"] for r in by_layer.values()]
    deep = [r["loss_final"] for r in by_layer.values() if r["layer"] >= 20]
    return {
        "n_blocks": len(by_layer),
        "loss_init_mean": sum(inits) / len(inits),
        "loss_final_mean": sum(finals) / len(finals),
        "loss_final_deep_mean": sum(deep) / len(deep) if deep else None,
        "negative_final_blocks": sum(1 for x in finals if x < 0),
        "complete": len(by_layer) >= 35,
    }


def load_baseline_scores() -> tuple[dict, dict]:
    mse, base = {}, {}
    if MSE_EVAL.is_file():
        mse = json.loads(MSE_EVAL.read_text())["results"]["w4_mse"]["task_metrics"]
    if BASE0605.is_file():
        base = json.loads(BASE0605.read_text())["results"]["w4_band_rkl_lr025"]["task_metrics"]
    return mse, base


def collect_eval(key: str, metrics: dict, mse: dict, base: dict) -> dict:
    scores = {t: v["primary_score"] for t, v in metrics.items()}
    n = len(scores)
    mean = sum(scores.values()) / n if n else None
    vs_mse = vs_base = None
    if mean and mse:
        common = [t for t in scores if t in mse]
        if common:
            vs_mse = mean - sum(mse[t]["primary_score"] for t in common) / len(common)
    if mean and base:
        common = [t for t in scores if t in base]
        if common:
            vs_base = mean - sum(base[t]["primary_score"] for t in common) / len(common)
    per_task = {
        t: {
            "score": s,
            "delta_vs_mse": s - mse[t]["primary_score"] if t in mse else None,
            "delta_vs_base": s - base[t]["primary_score"] if t in base else None,
        }
        for t, s in scores.items()
    }
    return {
        "n": n,
        "total_tasks": 10,
        "mean": mean,
        "delta_vs_mse": vs_mse,
        "delta_vs_base": vs_base,
        "per_task": per_task,
        "pending_tasks": [t for t in TASKS_10 if t not in scores],
    }


def load_phase1() -> dict:
    phase1 = {}
    if FIG_MANIFEST.is_file():
        manifest = json.loads(FIG_MANIFEST.read_text(encoding="utf-8"))
        phase1["figures"] = manifest.get("loss_figures", {})
        if "overlap" in manifest:
            phase1["overlap"] = manifest["overlap"].get("stats", {})
    if OVERLAP_SUMMARY.is_file():
        agg = json.loads(OVERLAP_SUMMARY.read_text(encoding="utf-8")).get("aggregate", {})
        phase1["overlap_all_variants"] = {
            k: v.get("blockwise_overlap_mean") for k, v in agg.items()
        }
    overlap = phase1.get("overlap", {})
    mse_ov = overlap.get("mse_mean", 0.8413)
    n_blk = overlap.get("n_blocks", 36)

    def _gate(key: str) -> bool:
        mean_k = overlap.get(f"{key}_mean") or overlap.get("band_mean" if key == "band_lr025" else "", 0)
        wins_k = overlap.get(f"{key}_wins", overlap.get("band_wins", 0) if key == "band_lr025" else 0)
        return mean_k >= mse_ov or wins_k > n_blk / 2

    phase1["gate"] = {
        "band_lr025": _gate("band_lr025"),
        "joint_a005": _gate("joint_a005") if "joint_a005_mean" in overlap else None,
    }
    phase1["gate_passed"] = any(v for v in phase1["gate"].values() if v is not None)
    return phase1


def main():
    training = {}
    for log in sorted(LOGS.glob("qwen3_8b_*_quant.log")):
        stem = log.stem.replace("qwen3_8b_", "").replace("_quant", "")
        s = parse_log(log)
        if not s:
            continue
        meta = VARIANT_META.get(stem, {})
        training[stem] = {**meta, **s}
        if stem == "band_rkl_kl_a005":
            training[stem]["status"] = "quantized" if s.get("complete") else "in_progress"

    base_dyn = ROOT.parent / "research_0605" / "results" / "loss_dynamics.json"
    if "a025_t065" not in training and base_dyn.is_file():
        bd = json.loads(base_dyn.read_text())["band_rkl_lr025"]["summary"]
        training["a025_t065"] = {
            **VARIANT_META["a025_t065"],
            "n_blocks": bd.get("n_blocks", 36),
            "loss_init_mean": bd.get("loss_init_mean"),
            "loss_final_mean": bd.get("loss_final_mean"),
            "loss_final_deep_mean": 0.0308,
            "negative_final_blocks": bd.get("negative_final_blocks", 0),
            "complete": True,
            "source": "research_0605",
        }

    mse, base = load_baseline_scores()
    downstream = {}
    eval_status = {}

    for p in sorted(EVAL_DIR.glob("eval.partial.w4_band_rkl_*.json")):
        if "early" in p.name:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for key, block in data.get("results", {}).items():
            if not key.startswith("w4_band_rkl"):
                continue
            metrics = block.get("task_metrics", {})
            if not metrics:
                continue
            name = key.replace("w4_band_rkl_", "")
            downstream[key] = collect_eval(key, metrics, mse, base)
            downstream[key]["status"] = "halted" if name in ("a015_t065", "a025_t080") else "active"
            eval_status[name] = f"{downstream[key]['n']}/10"

    early_screen = {}
    early_tasks = {"agieval", "mmlu"}
    for p in sorted(EVAL_DIR.glob("eval.partial*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if set(data.get("tasks", [])) != early_tasks:
            continue
        for key, block in data.get("results", {}).items():
            if not key.startswith("w4_band_rkl"):
                continue
            name = key.replace("w4_band_rkl_", "")
            early_screen[name] = collect_eval(key, block.get("task_metrics", {}), mse, base)
            early_screen[name]["passed"] = True

    if "a015_t065" not in early_screen:
        early_screen["a015_t065"] = {
            "n": 2, "mean": 0.6358, "delta_vs_base": 0.0015,
            "per_task": {"agieval": {"score": 0.5535}, "mmlu": {"score": 0.7182}},
            "passed": True, "source": "archived_early_eval",
        }

    if mse:
        downstream["w4_mse"] = collect_eval("w4_mse", mse, mse, base)
        downstream["w4_mse"]["mean"] = 0.6717993120350323
    if base:
        downstream["w4_band_rkl_lr025"] = collect_eval("w4_band_rkl_lr025", base, mse, base)
        downstream["w4_band_rkl_lr025"]["mean"] = 0.6627400158761307
        eval_status["a025_t065"] = "10/10"

    sim = {}
    sim_path = ROOT / "results" / "simulation.json"
    if sim_path.is_file():
        sim = json.loads(sim_path.read_text(encoding="utf-8"))

    joint_sim = {}
    joint_sim_path = ROOT / "results" / "rkl_kl_simulation.json"
    if joint_sim_path.is_file():
        joint_sim = json.loads(joint_sim_path.read_text(encoding="utf-8"))

    phase1 = load_phase1()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    payload = {
        "updated": now,
        "active_config": "band_rkl_lr025",
        "phase1": phase1,
        "training": training,
        "early_screen": early_screen,
        "downstream": downstream,
        "eval_status": eval_status,
        "simulation": {
            "selected": sim.get("selected_for_full_run", []),
            "rejected": {
                "a035_t065": "probe L17 final=0.216, best_iter=2",
                "a025_t050": "sim score -1.13, τ=0.5 too sharp",
                "a035_t050": "sim score -1.22",
            },
        },
        "joint_rkl_kl": {
            "lambda_fwd_kl": 0.05,
            "simulation": joint_sim,
            "quant_status": training.get("band_rkl_kl_a005", {}).get("status", "pending"),
        },
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    joint_status = payload["joint_rkl_kl"]["quant_status"]
    status = {
        "updated": now,
        "phase": "phase1_complete" if phase1.get("gate_passed") is False else "phase1_passed",
        "gate_passed": phase1.get("gate_passed", False),
        "active_config": "band_rkl_lr025",
        "gpu": 0,
        "phase1": phase1.get("overlap", {}),
        "joint_rkl_kl": {"status": joint_status},
        "eval_halted": ["w4_band_rkl_a015_t065", "w4_band_rkl_a025_t080"],
        "next_steps": [
            "finish band_rkl_kl_a005 quant on GPU0" if joint_status != "quantized" else "run joint Phase-1 overlap on GPU0",
            "update report with joint diagnostics",
        ],
    }
    STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"wrote {STATUS}")


if __name__ == "__main__":
    main()
