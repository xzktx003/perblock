#!/usr/bin/env python3
"""Aggregate LOQ quant + Phase-1 L35 gate + downstream eval."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT = ROOT / "results" / "summary.json"
STATUS = ROOT / "STATUS.json"
OVERLAP = ROOT / "results" / "figures" / "blockwise_overlap_summary.json"
MSE_EVAL = ROOT.parents[1] / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "eval.json"

BLOCK_RE = re.compile(
    r"Quantizing (model\.layers\.\d+).*?"
    r"loss iter 0: ([-\d.eE+]+) -> iter (\d+): ([-\d.eE+]+)",
    re.DOTALL,
)
L35 = "model.layers.35"
GATE_REF = 0.913


def parse_log(path: Path) -> dict:
    if not path.is_file():
        return {"status": "missing"}
    text = path.read_text(encoding="utf-8", errors="replace")
    status = "done" if "model has been saved" in text else ("running" if "Quantizing" in text else "started")
    by_layer: dict[int, dict] = {}
    for m in BLOCK_RE.finditer(text):
        layer = int(re.search(r"layers\.(\d+)", m.group(1)).group(1))
        row = {"layer": layer, "loss_final": float(m.group(4)), "best_iter": int(m.group(3))}
        if layer not in by_layer or row["best_iter"] >= by_layer[layer]["best_iter"]:
            by_layer[layer] = row
    l35 = by_layer.get(35)
    return {
        "status": status,
        "n_blocks": len(by_layer),
        "complete": len(by_layer) >= 36,
        "l35_loss_final": l35["loss_final"] if l35 else None,
    }


def load_l35_gate() -> dict:
    if not OVERLAP.is_file():
        return {"mse_l35": None, "gate": GATE_REF, "ranking": []}
    data = json.loads(OVERLAP.read_text(encoding="utf-8"))
    l35_metrics = None
    for block in data.get("blocks", []):
        if block.get("block_name") == L35:
            l35_metrics = block.get("metrics", {})
            break
    if not l35_metrics:
        return {"mse_l35": None, "gate": GATE_REF, "ranking": []}

    mse_l35 = l35_metrics.get("w4_mse", {}).get("overlap_mean")
    gate = mse_l35 if mse_l35 is not None else GATE_REF
    ranking = []
    for method, vals in l35_metrics.items():
        if method == "w4_mse":
            continue
        ov = vals.get("overlap_mean")
        if ov is None:
            continue
        ranking.append({
            "method": method,
            "l35_overlap": ov,
            "delta_vs_mse": ov - mse_l35 if mse_l35 else None,
            "gate_pass": ov >= gate if mse_l35 else None,
        })
    ranking.sort(key=lambda r: r["l35_overlap"], reverse=True)
    return {"mse_l35": mse_l35, "gate": gate, "ranking": ranking}


def load_candidates() -> list[dict]:
    cfg_path = ROOT / "EXPERIMENT_CONFIG.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text()).get("candidates", [])
    names = sorted(p.name for p in (ROOT / "results/qwen3_8b/bit4/models").iterdir() if p.is_dir() and not p.name.endswith("_ref"))
    return [{"name": n, "phase": "unknown"} for n in names if n not in ("w4_mse_ref", "full_band_ref")]


def infer_phase(name: str) -> str:
    if name.startswith("abl_tail_"):
        return "tail_only"
    if name.startswith("abl_mid_"):
        return "middle_only"
    if name.startswith("loq_"):
        return "merged"
    return "unknown"


def main():
    gate = load_l35_gate()
    l35_rank = {r["method"]: r for r in gate["ranking"]}
    candidates = load_candidates()

    variants = {}
    for c in candidates:
        name = c["name"]
        phase = c.get("phase") or infer_phase(name)
        model_dir = ROOT / "results/qwen3_8b/bit4/models" / name
        g = l35_rank.get(name, {})
        variants[name] = {
            **c,
            "phase": phase,
            "quant": parse_log(LOGS / f"{name}_quant.log"),
            "model_exists": (model_dir / "config.json").is_file(),
            "l35_overlap": g.get("l35_overlap"),
            "l35_delta_vs_mse": g.get("delta_vs_mse"),
            "phase1_gate_pass": g.get("gate_pass"),
        }

    tail_winner = None
    best_tail = -1.0
    for n, v in variants.items():
        if infer_phase(n) == "tail_only" and v.get("l35_overlap") is not None:
            if v["l35_overlap"] > best_tail:
                best_tail = v["l35_overlap"]
                tail_winner = n

    passed = [n for n, v in variants.items() if v.get("phase1_gate_pass")]

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "phase1": gate,
        "phase1_passed": passed,
        "variants": variants,
        "round_a_winner": tail_winner,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    status = {
        "phase": "phase2_eval" if passed else "phase1_done",
        "updated_at": summary["updated_at"],
        "gpu": 0,
        "quant_complete": all(v.get("model_exists") for v in variants.values()),
        "phase1_passed": passed,
        "round_a_winner": tail_winner,
        "summary_file": str(OUT),
    }
    STATUS.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "winner": tail_winner, "mse_l35": gate["mse_l35"]}, indent=2))


if __name__ == "__main__":
    main()
