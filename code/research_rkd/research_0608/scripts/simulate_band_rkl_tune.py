#!/usr/bin/env python3
"""Screen Band-RKL (lr×α, τ) candidates via analytic + optional GPU mini-probe.

Uses 0605 per-block loss dynamics to extrapolate convergence under different α,
and softmax-band geometry to score temperature choices. Optionally runs a short
3-block quantization probe on GPU to validate top picks.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
LOSS_DIR = ROOT / "scripts"
PARENT_LOSS = WORKSPACE / "research_rkd" / "research_0605" / "scripts"
PARENT_DYNAMICS = WORKSPACE / "research_rkd" / "research_0605" / "results" / "loss_dynamics.json"

if str(PARENT_LOSS) not in sys.path:
    sys.path.insert(0, str(PARENT_LOSS))

from loss_functions import band_rkl, compute_distribution_pair  # noqa: E402

BLOCK_RE = re.compile(
    r"Quantizing (model\.layers\.\d+).*?"
    r"loss iter 0: ([-\d.eE+]+) -> iter (\d+): ([-\d.eE+]+)",
    re.DOTALL,
)

PROBE_LAYERS = (0, 17, 33)


def load_dynamics() -> dict:
    return json.loads(PARENT_DYNAMICS.read_text(encoding="utf-8"))


def extrapolate_alpha_score(dynamics: dict, alpha: float) -> dict:
    """Estimate final loss mean from 0605 band_rkl (α=1) and lr025 (α=0.25) anchors."""
    full = dynamics["band_rkl"]["summary"]["loss_final_mean"]
    low = dynamics["band_rkl_lr025"]["summary"]["loss_final_mean"]
    full_deep = _deep_mean(dynamics["band_rkl"]["per_block"])
    low_deep = _deep_mean(dynamics["band_rkl_lr025"]["per_block"])

    # Piecewise: α≤0.25 interpolate toward low anchor; α>0.25 toward full anchor.
    if alpha <= 0.25:
        t = alpha / 0.25
        est = low + t * (low - full) * 0.15  # slight uptick below 0.25
    else:
        t = (alpha - 0.25) / 0.75
        est = low + t * (full - low)

    if alpha <= 0.25:
        t = alpha / 0.25
        est_deep = low_deep + t * (low_deep - full_deep) * 0.1
    else:
        t = (alpha - 0.25) / 0.75
        est_deep = low_deep + t * (full_deep - low_deep)

    # Penalize overshoot: final loss too high (under-converged) or too low (collapse risk)
    target = low
    conv_penalty = abs(est - target) / max(target, 1e-6)
    stability = 0.0 if est < 0 else (0.0 if est > 0.2 else 1.0 - est / 0.2)

    return {
        "alpha": alpha,
        "est_final_mean": est,
        "est_deep_mean": est_deep,
        "conv_penalty": conv_penalty,
        "stability_bonus": stability,
    }


def _deep_mean(per_block: list[dict]) -> float:
    vals = []
    for row in per_block:
        m = re.search(r"layers\.(\d+)", row["block"])
        if m and int(m.group(1)) >= 20:
            vals.append(row["loss_final"])
    return sum(vals) / len(vals) if vals else 0.0


def temperature_band_score(tau: float, vocab: int = 151936, peak_ratio: float = 0.35) -> dict:
    """Synthetic logit peak + tail; score band-KL sensitivity vs τ=0.65 baseline."""
    torch.manual_seed(42)
    logits = torch.randn(32, vocab) * 0.5
    logits[:, 0] += 4.0
    logits[:, 1] += 3.0
    logits[:, 2] += 2.5

    def band_loss(t: float) -> float:
        p = F.softmax(logits / t, dim=-1)
        q = F.softmax((logits + torch.randn_like(logits) * 0.02) / t, dim=-1)
        return float(band_rkl(p, q, topk=64).item())

    base = band_loss(0.65)
    cur = band_loss(tau)
    # Sharper τ → larger gradient signal on head; softer → more tail mass in band
    tail_mass = 1.0 - float(F.softmax(logits / tau, dim=-1)[:, :64].sum(dim=-1).mean())
    head_focus = float(F.softmax(logits / tau, dim=-1).max(dim=-1).values.mean())

    # Prefer τ that keeps band loss in trainable range (not collapsed, not saturated)
    range_ok = 0.05 < cur < 0.5
    delta = abs(cur - base) / base
    return {
        "tau": tau,
        "band_loss": cur,
        "tail_mass": tail_mass,
        "head_focus": head_focus,
        "range_ok": range_ok,
        "tau_delta": delta,
    }


def score_candidate(alpha: float, tau: float, dynamics: dict) -> dict:
    a = extrapolate_alpha_score(dynamics, alpha)
    t = temperature_band_score(tau)
    # Lower is better for conv_penalty; want range_ok; mild τ change from 0.65
    score = (
        -2.0 * a["conv_penalty"]
        + 1.5 * a["stability_bonus"]
        - 0.5 * a["est_final_mean"]
        + (0.3 if t["range_ok"] else -1.0)
        - 0.2 * t["tau_delta"]
        + 0.1 * t["head_focus"]  # slight preference for discriminative bands
    )
    return {
        "lr_alpha": alpha,
        "temperature": tau,
        "lr": alpha / 200,
        "est_final_mean": a["est_final_mean"],
        "est_deep_mean": a["est_deep_mean"],
        "band_loss_synth": t["band_loss"],
        "tail_mass": t["tail_mass"],
        "score": score,
    }


def run_gpu_probe(
    py: str,
    model: str,
    candidates: list[dict],
    gpu: int,
    iters: int,
    nsamples: int,
) -> dict:
    """Short full-model quant with reduced samples/iters; parse 3 probe layers."""
    quant = PARENT_LOSS / "quantize_proper_rkl.py"
    probe_root = ROOT / "results" / "probe"
    probe_root.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}

    for cand in candidates:
        name = cand["name"]
        out_dir = probe_root / name
        log = ROOT / "logs" / f"probe_{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        if (out_dir / "config.json").exists():
            text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        else:
            cmd = [
                py,
                str(quant),
                "--model",
                model,
                "--output-dir",
                str(out_dir),
                "--objective",
                "band_rkl",
                "--lr",
                str(cand["lr_alpha"] / iters),
                "--temperature",
                str(cand["temperature"]),
                "--bits",
                "4",
                "--group-size",
                "128",
                "--seqlen",
                "512",
                "--nsamples",
                str(nsamples),
                "--iters",
                str(iters),
                "--batch-size",
                "8",
                "--device-map",
                "0",
                "--topk",
                "64",
                "--num-positions",
                "32",
                "--trust-remote-code",
                "--force-llm-mode",
            ]
            env = {"CUDA_VISIBLE_DEVICES": str(gpu), **dict(__import__("os").environ)}
            with open(log, "w", encoding="utf-8") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
            text = log.read_text(encoding="utf-8", errors="replace")

        layer_losses = {}
        for m in BLOCK_RE.finditer(text):
            layer = int(re.search(r"layers\.(\d+)", m.group(1)).group(1))
            if layer in PROBE_LAYERS:
                layer_losses[layer] = {
                    "init": float(m.group(2)),
                    "final": float(m.group(4)),
                    "best_iter": int(m.group(3)),
                }
        finals = [v["final"] for v in layer_losses.values()]
        inits = [v["init"] for v in layer_losses.values()]
        drop = sum((f - i) for f, i in zip(finals, inits)) / max(len(finals), 1)
        out[name] = {
            "probe_layers": layer_losses,
            "probe_final_mean": sum(finals) / max(len(finals), 1),
            "probe_drop": drop,
            "negative": any(f < 0 for f in finals),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "EXPERIMENT_CONFIG.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "simulation.json"))
    p.add_argument("--gpu-probe", action="store_true")
    p.add_argument("--probe-top", type=int, default=4)
    p.add_argument("--probe-iters", type=int, default=80)
    p.add_argument("--probe-nsamples", type=int, default=64)
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dynamics = load_dynamics()

    ranked = []
    for cand in cfg["candidates"]:
        if cand["name"] == "a025_t065":
            s = score_candidate(cand["lr_alpha"], cand["temperature"], dynamics)
            s["name"] = cand["name"]
            s["note"] = cand["note"]
            s["reuse_baseline"] = True
            ranked.append(s)
            continue
        s = score_candidate(cand["lr_alpha"], cand["temperature"], dynamics)
        s["name"] = cand["name"]
        s["note"] = cand["note"]
        s["reuse_baseline"] = False
        ranked.append(s)

    ranked.sort(key=lambda x: x["score"], reverse=True)

    probe_results = {}
    if args.gpu_probe:
        top = [c for c in ranked if not c.get("reuse_baseline")][: args.probe_top]
        probe_results = run_gpu_probe(
            cfg["environment"]["python"],
            cfg["models"]["qwen3_8b"],
            top,
            cfg["environment"]["gpu"],
            args.probe_iters,
            args.probe_nsamples,
        )
        for row in ranked:
            pr = probe_results.get(row["name"])
            if not pr:
                continue
            row["probe"] = pr
            if pr["negative"]:
                row["score"] -= 5.0
            else:
                row["score"] += max(0, 0.1 - pr["probe_final_mean"])

        ranked.sort(key=lambda x: x["score"], reverse=True)

    best_score = ranked[0]["score"]
    selected = []
    for row in ranked:
        if row.get("reuse_baseline"):
            selected.append(row["name"])
            continue
        if row["score"] < best_score - 0.8:
            continue
        if len([n for n in selected if n != "a025_t065"]) >= 3:
            continue
        selected.append(row["name"])

    payload = {
        "candidates_ranked": ranked,
        "selected_for_full_run": selected,
        "probe_results": probe_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=== Band-RKL tune simulation ===")
    for i, row in enumerate(ranked, 1):
        flag = " *" if row["name"] in selected else ""
        print(
            f"{i}. {row['name']} α={row['lr_alpha']} τ={row['temperature']} "
            f"score={row['score']:.3f} est_final={row['est_final_mean']:.4f}{flag}"
        )
    print(f"\nSelected: {selected}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
