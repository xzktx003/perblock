#!/usr/bin/env python3
"""Print summary stats for report; report.md is maintained manually."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.json"
CONFIG = ROOT / "EXPERIMENT_CONFIG.json"


def main():
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.is_file() else {}
    cfg = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {}
    ov = summary.get("phase1", {}).get("overlap", {})
    print("Phase-1 overlap:")
    print(f"  W4-MSE:     {ov.get('mse_mean', '—')}")
    print(f"  Band:       {ov.get('band_lr025_mean', ov.get('band_mean', '—'))}")
    print(f"  RKL+KL:     {ov.get('joint_a005_mean', '—')}")
    print(f"Phase-2 candidates: {len(cfg.get('phase2_candidates', []))}")
    print("Edit report.md directly; see EXPERIMENT_CONFIG.json for plan.")


if __name__ == "__main__":
    main()
