#!/usr/bin/env python3
"""Freeze verified Table 16 anchor/SPCR pairs for server-28 backfill runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RESULTS = PROJECT / "code/research_propagation/results"
RUNTIME_RESULTS = (
    PROJECT
    / "code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
)


def file_fingerprint(path: Path) -> dict[str, Any]:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        names = sorted(set(weight_map.values()))
        if not names:
            raise ValueError(f"empty safetensors weight_map: {index}")
    else:
        names = sorted(p.name for p in path.glob("model-*.safetensors"))
        if not names and (path / "model.safetensors").is_file():
            names = ["model.safetensors"]
        if not names:
            raise FileNotFoundError(f"no safetensors weights under {path}")
    rows = []
    for name in names:
        shard = path / name
        if not shard.is_file() or shard.stat().st_size <= 0:
            raise FileNotFoundError(f"checkpoint shard is missing or empty: {shard}")
        rows.append({"name": name, "size_bytes": shard.stat().st_size})
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"shard_count": len(rows), "total_bytes": sum(row["size_bytes"] for row in rows), "sha256_inventory": digest}


def make_pair(
    *,
    model: str,
    group: str,
    anchor: Path,
    spcr_run: Path,
    spcr: Path,
    summary_path: Path,
    expected_blocks: list[int],
    expected_bits: float,
    evidence_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for checkpoint in (anchor, spcr):
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(checkpoint / "config.json")
    final = spcr.parent
    evidence_name = group.replace("table3_", "")
    fallback_summary = evidence_dir / f"{evidence_name}_result_summary.json"
    fallback_composition = evidence_dir / f"{evidence_name}_composition_manifest.json"
    fallback_bitwidth = evidence_dir / f"{evidence_name}_effective_bitwidth.json"
    resolved_summary = summary_path if summary_path.is_file() else fallback_summary
    composition_path = final / "composition_manifest.json"
    if not composition_path.is_file():
        composition_path = fallback_composition
    bitwidth_path = final / "effective_bitwidth.json"
    if not bitwidth_path.is_file():
        bitwidth_path = fallback_bitwidth
    summary = json.loads(resolved_summary.read_text(encoding="utf-8"))
    composition = json.loads(composition_path.read_text(encoding="utf-8"))
    bitwidth = json.loads(bitwidth_path.read_text(encoding="utf-8"))
    accepted = sorted(int(value) for value in summary.get("accepted_blocks", []))
    composed = sorted(int(value) for value in composition.get("accepted_blocks", []))
    actual_bits = float(bitwidth["packed_checkpoint"]["effective_average_bits"])
    allowed_statuses = {"complete", "certificate_ready"}
    if summary.get("status") not in allowed_statuses:
        raise ValueError(f"SPCR summary is not complete: {summary_path}")
    if accepted != expected_blocks or composed != expected_blocks:
        raise ValueError(f"accepted-block mismatch for {model}: summary={accepted}; final={composed}")
    if abs(actual_bits - expected_bits) > 1e-8:
        raise ValueError(f"effective-bitwidth mismatch for {model}: {actual_bits} != {expected_bits}")

    anchor_inventory = file_fingerprint(anchor)
    spcr_inventory = file_fingerprint(spcr)
    specs = [
        {
            "label": f"{model} AutoRound W3A16/G128 anchor",
            "model": model,
            "method": "AutoRound anchor",
            "path": str(anchor),
            "accepted_blocks": [],
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": actual_bits,
        },
        {
            "label": f"{model} fused SPCR main checkpoint",
            "model": model,
            "method": "fused SPCR main checkpoint",
            "path": str(spcr),
            "accepted_blocks": accepted,
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": actual_bits,
        },
    ]
    evidence = {
        "model": model,
        "comparison_group": group,
        "accepted_blocks": accepted,
        "effective_bitwidth": actual_bits,
        "anchor": {"path": str(anchor), **anchor_inventory},
        "spcr": {"path": str(spcr), **spcr_inventory},
        "summary_path": str(resolved_summary),
        "composition_path": str(composition_path),
        "bitwidth_path": str(bitwidth_path),
    }
    return specs, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=RUNTIME_RESULTS / "logs/table3_gapfill_external_evidence_20261027",
    )
    args = parser.parse_args()

    pairs = [
        {
            "model": "Qwen3-32B",
            "group": "table3_qwen3_32b",
            "anchor": RESULTS / "qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            "spcr_run": RUNTIME_RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418",
            "spcr": RUNTIME_RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model",
            "summary": RUNTIME_RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/run/result_summary.json",
            "blocks": [13, 33, 34],
            "bits": 3.7590046539909143,
        },
        {
            "model": "Llama2-7B",
            "group": "table3_llama2_7b",
            "anchor": RUNTIME_RESULTS / "llama2_7b_autoround_w3a16g128_20261021-1850",
            "spcr_run": RUNTIME_RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930",
            "spcr": RUNTIME_RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930/quality/quality/final/model",
            "summary": RUNTIME_RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930/quality/result_summary.json",
            "blocks": [0, 10, 14, 15],
            "bits": 3.6489073907307152,
        },
        {
            "model": "Llama3.1-8B-Instruct",
            "group": "table3_llama31_8b",
            "anchor": RESULTS / "llama31_8b_w3_autoround_full_128x2048_i200_20260825/model",
            "spcr_run": RESULTS / "spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality",
            "spcr": RESULTS / "spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model",
            "summary": RESULTS / "spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/result_summary.json",
            "blocks": [6],
            "bits": 4.830352055813963,
        },
    ]

    out = RUNTIME_RESULTS / "logs" / f"table3_gapfill_specs_{args.stamp}"
    out.mkdir(parents=True, exist_ok=False)
    evidence = []
    for pair in pairs:
        specs, item = make_pair(
            model=pair["model"], group=pair["group"], anchor=pair["anchor"],
            spcr_run=pair["spcr_run"], spcr=pair["spcr"], summary_path=pair["summary"],
            expected_blocks=pair["blocks"], expected_bits=pair["bits"], evidence_dir=args.evidence_dir,
        )
        (out / f"{pair['group']}_model_specs.json").write_text(
            json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        evidence.append(item)
    manifest = {
        "purpose": "Fill the currently blank Table 16 deployment pairs with exact main-table checkpoints.",
        "document_token": "APhqdT2jMo2m2SxaSF9cpBdXnch",
        "document_revision": 1198,
        "table": 16,
        "stamp": args.stamp,
        "output_dir": str(out),
        "pairs": evidence,
        "excluded": {
            "Qwen3.8-27B": "No completed SPCR main-table checkpoint is available.",
            "Llama3.1-70B-Instruct": "No completed AutoRound/SPCR checkpoints are available.",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
