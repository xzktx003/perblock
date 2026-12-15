"""Representative multi-module real-geometry gate for CIRO-V2.

This CPU-only wrapper expands the exhaustive real packed check across all
seven supported projection types and early/middle/late layers.  It selects the
first, middle, and last row/group of each frozen module and compares CIRO's
implicit oracle with full pair enumeration on every slice.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation.evaluate_ciro_real_geometry_gate import (
    GROUP_SIZE,
    compare_slice,
    load_quant_state,
    sha256_file,
)
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


PROTOCOL = "ciro_representative_real_geometry_exhaustive_v1"
DEFAULT_MODULES = (
    "model.layers.0.self_attn.q_proj",
    "model.layers.18.self_attn.k_proj",
    "model.layers.35.self_attn.v_proj",
    "model.layers.0.self_attn.o_proj",
    "model.layers.18.mlp.gate_proj",
    "model.layers.35.mlp.up_proj",
    "model.layers.18.mlp.down_proj",
)


def representative_indices(size: int) -> list[int]:
    if int(size) <= 0:
        raise ValueError("size must be positive")
    return sorted({0, int(size) // 2, int(size) - 1})


def receiver_delta_signs(codes: Sequence[int], *, scale: Any, zero: Any) -> Counter[str]:
    result: Counter[str] = Counter()
    for raw_code in codes:
        code = int(raw_code)
        if code >= 7:
            continue
        delta = bf16_code_delta(scale, zero, code, 1)
        label = "zero" if delta == 0.0 else "positive" if delta > 0.0 else "negative"
        result[label] += 1
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    model_dir = Path(args.model_dir)
    modules = [str(item) for item in args.modules]
    if modules != list(DEFAULT_MODULES):
        raise ValueError("representative gate requires the frozen seven-module list and order")
    module_results = []
    all_slices = []
    aggregate_signs: Counter[str] = Counter()
    source_paths: dict[str, Path] = {}
    for module in modules:
        codes, zeros, scales, index_path, shard_path = load_quant_state(model_dir, module)
        source_paths["model_index"] = index_path
        source_paths[f"shard:{shard_path.name}"] = shard_path
        rows = representative_indices(int(codes.shape[0]))
        groups = representative_indices(int(scales.shape[1]))
        local_slices = []
        local_signs: Counter[str] = Counter()
        for row in rows:
            for group in groups:
                start = group * GROUP_SIZE
                stop = start + GROUP_SIZE
                local_codes = codes[row, start:stop].tolist()
                item = compare_slice(
                    module=module,
                    row=row,
                    group=group,
                    codes=local_codes,
                    scale=scales[row, group],
                    zero=zeros[row, group],
                )
                local_slices.append(item)
                all_slices.append(item)
                local_signs.update(
                    receiver_delta_signs(local_codes, scale=scales[row, group], zero=zeros[row, group])
                )
        aggregate_signs.update(local_signs)
        module_results.append(
            {
                "module": module,
                "rows": rows,
                "groups": groups,
                "slice_count": len(local_slices),
                "all_slices_match_exhaustive": all(item["matches_exhaustive"] for item in local_slices),
                "receiver_delta_sign_counts": dict(sorted(local_signs.items())),
                "slices": local_slices,
            }
        )
    passed = (
        len(all_slices) == 63
        and all(item["matches_exhaustive"] for item in all_slices)
        and aggregate_signs["positive"] > 0
        and aggregate_signs["negative"] > 0
        and all(item["scale_dtype"] == "torch.float16" for item in all_slices)
        and sum(int(item["implicit_stats"]["materialized_pairs"]) for item in all_slices) == 0
    )
    if not passed:
        raise RuntimeError("representative real-geometry gate failed")
    return {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "cuda_used": False,
        "model_loaded": False,
        "hidden_audit_accessed": False,
        "module_count": len(modules),
        "slice_count": len(all_slices),
        "all_slices_match_exhaustive": all(item["matches_exhaustive"] for item in all_slices),
        "receiver_delta_sign_counts": dict(sorted(aggregate_signs.items())),
        "total_brute_legal_pairs": sum(int(item["brute_stats"]["legal_pairs"]) for item in all_slices),
        "total_brute_exact_zero_pairs": sum(int(item["brute_stats"]["exact_zero_pairs"]) for item in all_slices),
        "total_implicit_queries": sum(int(item["implicit_stats"]["queries"]) for item in all_slices),
        "materialized_pair_records": sum(int(item["implicit_stats"]["materialized_pairs"]) for item in all_slices),
        "modules": module_results,
        "timing_seconds": time.perf_counter() - started,
        "sources": {
            label: {"path": str(path), "sha256": sha256_file(path)}
            for label, path in sorted(source_paths.items())
        },
        "evaluator": {"path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
    }


def write_result(output_dir: Path, result: Mapping[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "result.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--modules", nargs="+", default=list(DEFAULT_MODULES))
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    path = write_result(Path(args.output_dir), result)
    print(json.dumps({"output": str(path), "passed": result["passed"], "protocol": PROTOCOL}, sort_keys=True))


if __name__ == "__main__":
    main()
