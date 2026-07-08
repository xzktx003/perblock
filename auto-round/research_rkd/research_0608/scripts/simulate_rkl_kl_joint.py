#!/usr/bin/env python3
"""Synthetic check: band-RKL + forward-KL vs band-only gradient balance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from loss_functions import band_rkl, band_rkl_kl_joint, forward_kl_band, full_kl_qp  # noqa: E402


def synth_pair(vocab: int = 32000, peak: float = 4.0, noise: float = 0.03) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    logits = torch.randn(16, vocab) * 0.4
    logits[:, 0] += peak
    logits[:, 1] += peak - 0.5
    logits[:, 2] += peak - 1.0
    p = F.softmax(logits / 0.65, dim=-1)
    q = F.softmax((logits + torch.randn_like(logits) * noise) / 0.65, dim=-1)
    return p, q


def main():
    p, q = synth_pair()
    rows = []
    for lam in (0.0, 0.02, 0.05, 0.1, 0.2):
        loss = band_rkl_kl_joint(p, q, topk=64, lambda_fwd_kl=lam)
        br = band_rkl(p, q, topk=64)
        fk = forward_kl_band(p, q, topk=64)
        rows.append({
            "lambda_fwd_kl": lam,
            "band_rkl": float(br),
            "forward_kl_band": float(fk),
            "joint": float(loss),
        })

    # Recommend λ where forward term is ~5-15% of band_rkl (similar scale to MSE+Band 0.05)
    br0 = rows[1]["band_rkl"]  # lam=0.02
    rec = 0.05
    for r in rows:
        if r["lambda_fwd_kl"] == 0:
            continue
        ratio = (r["lambda_fwd_kl"] * r["forward_kl_band"]) / max(r["band_rkl"], 1e-12)
        r["fwd_contribution_ratio"] = ratio
        if 0.05 <= ratio <= 0.2:
            rec = r["lambda_fwd_kl"]

    out = {"synthetic": rows, "recommended_lambda_fwd_kl": rec, "full_kl_qp": float(full_kl_qp(p, q))}
    path = ROOT / "results" / "rkl_kl_simulation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
