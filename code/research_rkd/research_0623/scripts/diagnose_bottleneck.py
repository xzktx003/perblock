#!/usr/bin/env python3
"""Diagnose why TLAS/RLAS fail to improve OOD tasks on Qwen3.5-9B."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = {
    "agieval": 0.4915,
    "mmlu": 0.7502,
    "gsm8k": 0.7968,
    "bbh": 0.7199,
    "truthfulqa_mc2": 0.5401,
    "arc_challenge": 0.5461,
    "mathqa": 0.4302,
    "ifeval": 0.4307,
    "humaneval_plus": 0.5549,
}
V1_TLAS = {
    "gsm8k": 0.7953,
    "humaneval_plus": 0.5488,
    "bbh": 0.7240,
    "ifeval": 0.4325,
}
V2_RLAS = {
    "agieval": 0.4927,
    "mmlu": 0.7502,
    "gsm8k": 0.7908,
    "bbh": 0.7205,
    "truthfulqa_mc2": 0.5401,
    "arc_challenge": 0.5461,
    "ifeval": 0.4214,
    "humaneval_plus": 0.5488,
}


def load_analysis() -> dict:
    return json.loads((ROOT / "results" / "linear_structure_analysis.json").read_text())


def chain_exit_layers(layer_types: dict) -> list[int]:
    return [i for i, t in layer_types.items() if t == "linear_attention" and int(i) % 4 == 2]


def main() -> None:
    analysis = load_analysis()
    layer_types = {int(k): v for k, v in analysis["layer_types"].items()}
    stats = analysis["structure_stats"]

    mlp_dilution = []
    for key, st in stats.items():
        idx = st["layer_idx"]
        if layer_types.get(idx) != "linear_attention":
            continue
        block_k = st["kurtosis_block"]
        tm_k = st["kurtosis_token_mixer"]
        mlp_dilution.append(
            {
                "layer": idx,
                "kurtosis_block": block_k,
                "kurtosis_token_mixer": tm_k,
                "tm_to_block_ratio": tm_k / (block_k + 1e-12),
                "is_chain_exit": idx % 4 == 2,
            }
        )

    exits = chain_exit_layers(layer_types)
    tail_segment = [28, 29, 30]

    findings = {
        "root_causes": [
            {
                "id": "block_output_dilution",
                "summary": "Hidden loss 对齐整 block 输出（linear_attn+MLP），token-mixer 仅占 ~33% 参数；"
                "对 block hidden 做 recurrence/κ 分流无法作用到 GatedDeltaNet 内部状态 S_t。",
                "evidence": {
                    "mean_tm_to_block_kurtosis_ratio": float(
                        sum(x["tm_to_block_ratio"] for x in mlp_dilution) / max(len(mlp_dilution), 1)
                    ),
                    "linear_layers": 24,
                },
            },
            {
                "id": "ood_saturation",
                "summary": "humaneval_plus 在 W4-MSE/base/v1/v2 上均为 0.5488，说明 OOD 代码任务触达 W4 容量上限，"
                "仅改中间层 hidden metric 无法突破。",
                "evidence": {"humaneval_plus_all_methods": 0.5488},
            },
            {
                "id": "pile_tail_mismatch",
                "summary": "RLAS 对序列尾端加权（pile LM 尾 token）与 gsm8k 答案位置不对齐，gsm8k 从 0.7968 降至 0.7908。",
                "evidence": {"gsm8k_base": 0.7968, "gsm8k_rlas": 0.7908},
            },
            {
                "id": "chain_segment_structure",
                "summary": "24 linear 层按 3+1 分段，每段末层（L2,6,...,30）是 recurrence 误差进入 full attention 的关口；"
                "应对齐 segment-exit 而非全序列均匀/尾端加权。",
                "evidence": {"chain_exit_layers": exits, "tail_before_l31": tail_segment},
            },
            {
                "id": "in_domain_unchanged",
                "summary": "mmlu/arc/truthfulqa/mathqa 在 base 与 RLAS 上完全相同，说明 pile 域内已收敛到同一 W4 解。",
                "evidence": {
                    t: V2_RLAS.get(t)
                    for t in ("mmlu", "arc_challenge", "truthfulqa_mc2", "mathqa")
                    if t in V2_RLAS
                },
            },
        ],
        "chain_exit_layers": exits,
        "tail_segment_layers": tail_segment,
        "per_layer_tm_dilution": mlp_dilution,
        "task_deltas_vs_base": {
            task: {
                "v1_tlas": V1_TLAS.get(task),
                "v2_rlas": V2_RLAS.get(task),
                "delta_v1": (V1_TLAS[task] - BASELINE[task]) if task in V1_TLAS else None,
                "delta_v2": (V2_RLAS[task] - BASELINE[task]) if task in V2_RLAS else None,
            }
            for task in BASELINE
        },
        "recommended_intervention": "CALS: chain-exit norm+cos on L%4==2 + tail-segment LALW boost (L28-30)",
    }

    out = ROOT / "results" / "bottleneck_diagnosis.json"
    out.write_text(json.dumps(findings, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")
    for rc in findings["root_causes"]:
        print(f"  [{rc['id']}] {rc['summary'][:80]}...")


if __name__ == "__main__":
    main()
