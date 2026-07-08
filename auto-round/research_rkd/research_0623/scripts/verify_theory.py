#!/usr/bin/env python3
"""Mathematical verification for RLAS recurrence-position quantization theory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from hidden_losses_ext import hidden_recurrence_norm_cos  # noqa: E402
from linear_aware_adaptive import build_analysis, compute_rlas_als  # noqa: E402


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, np.generic)):
        return obj.item()
    return obj


def verify_lalw_normalization(lalw: dict) -> dict:
    alphas = np.array([v["alpha_weight"] for v in lalw.values()])
    mean_alpha = float(alphas.mean())
    return {
        "mean_alpha": mean_alpha,
        "pass": abs(mean_alpha - 1.0) < 1e-6,
        "min_alpha": float(alphas.min()),
        "max_alpha": float(alphas.max()),
    }


def verify_multiplicative_amplification(seq_len: int = 128, dim: int = 32, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((seq_len, dim)).astype(np.float32) * 0.1
    w_fp = rng.standard_normal((dim, dim)).astype(np.float32) * 0.02
    delta = 0.05
    w_q = w_fp * (1 + delta)

    y_fp = x @ w_fp
    y_q = x @ w_q
    additive_rel = np.linalg.norm(y_q - y_fp) / (np.linalg.norm(y_fp) + 1e-8)

    def recurrent_state(w):
        state = np.zeros((dim,), dtype=np.float32)
        outs = []
        for t in range(seq_len):
            g = 1 / (1 + np.exp(-float((x[t] @ w).mean()) * 2.0))
            g = np.clip(g, 0.05, 0.95)
            k = x[t] @ w
            v = x[t] @ w
            beta = g
            delta_v = beta * (v - state * 0.1)
            state = np.exp(g - 0.5) * state + k * delta_v * 0.1
            outs.append(state.copy())
        return np.stack(outs)

    state_fp = recurrent_state(w_fp)
    state_q = recurrent_state(w_q)
    mult_rel = np.linalg.norm(state_q - state_fp) / (np.linalg.norm(state_fp) + 1e-8)

    return {
        "additive_output_rel_err": float(additive_rel),
        "multiplicative_state_rel_err": float(mult_rel),
        "amplification_ratio": float(mult_rel / (additive_rel + 1e-8)),
        "pass": mult_rel > additive_rel * 1.2,
    }


def verify_position_weighting(seqlen: int = 64, dim: int = 128, seed: int = 2) -> dict:
    """Tail perturbation should incur higher recurrence loss than head perturbation."""
    gen = torch.Generator().manual_seed(seed)
    ref = torch.randn(2, seqlen, dim, generator=gen)
    noise = 0.2 * torch.randn(2, 8, dim, generator=gen)
    quant_tail = ref.clone()
    quant_tail[:, -8:, :] += noise
    quant_head = ref.clone()
    quant_head[:, :8, :] += noise

    loss_tail = float(hidden_recurrence_norm_cos(ref, quant_tail, seqlen=seqlen, gamma=0.1, power=2.0))
    loss_head = float(hidden_recurrence_norm_cos(ref, quant_head, seqlen=seqlen, gamma=0.1, power=2.0))
    return {
        "tail_perturbation_loss": loss_tail,
        "head_perturbation_loss": loss_head,
        "tail_to_head_ratio": loss_tail / (loss_head + 1e-12),
        "pass": loss_tail > loss_head * 1.15,
    }


def verify_rlas_als_coverage(analysis: dict) -> dict:
    rlas = analysis["rlas_als_selection"]
    n_lin = sum(
        1 for v in rlas.values() if v.get("layer_type") == "linear_attention" and v["loss_type"] == "recurrence_norm_cos"
    )
    n_full = sum(1 for v in rlas.values() if v.get("layer_type") == "full_attention")
    return {
        "linear_recurrence_layers": n_lin,
        "full_attention_layers": n_full,
        "pass": n_lin == 24,
    }


def verify_go_lalw_spread(analysis: dict) -> dict:
    rlas = analysis["rlas_lalw_weights"]
    base = analysis["baseline_lalw_weights"]
    layer_types = analysis["layer_types"]
    spreads = []
    for k in rlas:
        idx = analysis["structure_stats"][k]["layer_idx"]
        if layer_types.get(str(idx), layer_types.get(idx)) != "linear_attention":
            continue
        spreads.append(rlas[k]["alpha_weight"] - base[k]["alpha_weight"])
    spread = float(np.max(spreads) - np.min(spreads)) if spreads else 0.0
    return {"linear_alpha_spread_vs_base": spread, "pass": spread > 0.01}


def main():
    model_path = "/data01/datasets/Qwen3.5-9B"
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    analysis_path = out_dir / "linear_structure_analysis.json"
    if analysis_path.exists():
        analysis = json.loads(analysis_path.read_text())
    else:
        import auto_round.autoround as am

        am.is_mllm_model = lambda *_, **__: False
        sys.path.insert(0, str(WORKSPACE / "research" / "research-20260406" / "third_party" / "transformers_main" / "src"))
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True
        )
        analysis = build_analysis(model_path, model, beta=0.5)
        analysis_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")

    results = {
        "lalw_normalization": verify_lalw_normalization(analysis["rlas_lalw_weights"]),
        "multiplicative_amplification": verify_multiplicative_amplification(),
        "position_weighting": verify_position_weighting(),
        "rlas_als_coverage": verify_rlas_als_coverage(analysis),
        "go_lalw_spread": verify_go_lalw_spread(analysis),
    }
    results["all_pass"] = all(v.get("pass", False) for v in results.values())

    out_path = out_dir / "theory_verification.json"
    results = _json_safe(results)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    print("=== RLAS Theory Verification ===")
    for name, res in results.items():
        if name == "all_pass":
            continue
        status = "PASS" if res.get("pass") else "FAIL"
        print(f"[{status}] {name}")
        for k, v in res.items():
            if k != "pass":
                print(f"  {k}: {v}")
    print(f"\nOverall: {'ALL PASS' if results['all_pass'] else 'SOME FAILED'}")
    print(f"Saved: {out_path}")
    sys.exit(0 if results["all_pass"] else 1)


if __name__ == "__main__":
    main()
