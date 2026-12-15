"""Exhaustive CPU gate for CIRO over real packed W3/G128 geometry.

The script reads only selected quantization tensors from one model shard.  It
uses deterministic analytic fold terms and compares CIRO's implicit oracle to
explicit enumeration of every legal receiver/supplier pair in small real
row/group slices.  It never loads a Transformer, CUDA, calibration data, or a
hidden audit split.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from safetensors import safe_open
import torch

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.certified_implicit_root_oracle import RootPair, _stable_pair_id, exact_row_group_oracle
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


PROTOCOL = "ciro_real_packed_geometry_exhaustive_v1"
GROUP_SIZE = 128


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analytic_fold_terms(*, row: int, group: int, group_size: int = GROUP_SIZE) -> tuple[list[float], list[float]]:
    columns = torch.arange(group * group_size, (group + 1) * group_size, dtype=torch.float64)
    phase = columns + float(row + 1) * 0.6180339887498949
    fold0 = torch.sin(phase * 0.17320508075688773) + 0.25 * torch.cos(phase * 0.071)
    fold1 = torch.cos(phase * 0.131) - 0.20 * torch.sin(phase * 0.097)
    return fold0.tolist(), fold1.tolist()


def _stable_geometry_key(pair: RootPair) -> tuple[float, float, str]:
    return pair.lex_key()


def brute_force_row_group(
    *,
    module: str,
    row: int,
    group: int,
    codes: Sequence[int],
    scale: Any,
    zero: Any,
    fold_terms: tuple[Sequence[float], Sequence[float]],
    group_start_col: int,
    strict_safe: bool,
) -> tuple[RootPair | None, dict[str, int]]:
    if len(codes) != len(fold_terms[0]) or len(codes) != len(fold_terms[1]):
        raise ValueError("codes and fold terms must have the same length")
    rows: list[RootPair] = []
    legal_pairs = 0
    exact_zero_pairs = 0
    for receiver_local, receiver_code_raw in enumerate(codes):
        receiver_code = int(receiver_code_raw)
        if receiver_code >= 7:
            continue
        receiver_delta = bf16_code_delta(scale, zero, receiver_code, 1)
        if not math.isfinite(receiver_delta) or receiver_delta == 0.0:
            continue
        for supplier_local, supplier_code_raw in enumerate(codes):
            if receiver_local == supplier_local:
                continue
            supplier_code = int(supplier_code_raw)
            if supplier_code <= 0:
                continue
            legal_pairs += 1
            supplier_delta = bf16_code_delta(scale, zero, supplier_code, -1)
            if not math.isfinite(supplier_delta) or receiver_delta + supplier_delta != 0.0:
                continue
            exact_zero_pairs += 1
            fold0 = (
                receiver_delta * float(fold_terms[0][receiver_local])
                + supplier_delta * float(fold_terms[0][supplier_local])
            )
            fold1 = (
                receiver_delta * float(fold_terms[1][receiver_local])
                + supplier_delta * float(fold_terms[1][supplier_local])
            )
            if strict_safe and not (fold0 < 0.0 and fold1 < 0.0):
                continue
            receiver_col = group_start_col + receiver_local
            supplier_col = group_start_col + supplier_local
            legacy_id = (
                f"{module}|r{row:05d}|g{group:04d}"
                f"|recv{receiver_col:06d}|send{supplier_col:06d}"
            )
            stable_id = _stable_pair_id(
                module,
                row,
                group,
                float(receiver_delta),
                receiver_col,
                supplier_col,
            )
            rows.append(
                RootPair(
                    id=legacy_id,
                    module=module,
                    row=row,
                    group=group,
                    receiver_col=receiver_col,
                    supplier_col=supplier_col,
                    delta=float(receiver_delta),
                    fold_linear=(float(fold0), float(fold1)),
                    robust_cost=max(float(fold0), float(fold1)),
                    mean_cost=(float(fold0) + float(fold1)) / 2.0,
                    stable_pair_id=stable_id,
                )
            )
    best = min(rows, key=_stable_geometry_key) if rows else None
    return best, {"legal_pairs": legal_pairs, "exact_zero_pairs": exact_zero_pairs, "eligible_pairs": len(rows)}


def compare_slice(
    *,
    module: str,
    row: int,
    group: int,
    codes: Sequence[int],
    scale: Any,
    zero: Any,
) -> dict[str, Any]:
    folds = analytic_fold_terms(row=row, group=group)
    group_start = group * GROUP_SIZE
    implicit = exact_row_group_oracle(
        module=module,
        row=row,
        group=group,
        codes=codes,
        scales=scale,
        zeros=zero,
        fold_terms=folds,
        group_start_col=group_start,
        strict_safe=False,
    )
    brute, brute_stats = brute_force_row_group(
        module=module,
        row=row,
        group=group,
        codes=codes,
        scale=scale,
        zero=zero,
        fold_terms=folds,
        group_start_col=group_start,
        strict_safe=False,
    )
    oracle = implicit["best"]
    matches = (oracle is None and brute is None) or (
        oracle is not None
        and brute is not None
        and oracle.receiver_col == brute.receiver_col
        and oracle.supplier_col == brute.supplier_col
        and oracle.fold_linear == brute.fold_linear
        and oracle.robust_cost == brute.robust_cost
        and oracle.mean_cost == brute.mean_cost
    )
    return {
        "module": module,
        "row": row,
        "group": group,
        "scale": float(torch.as_tensor(scale)),
        "scale_dtype": str(torch.as_tensor(scale).dtype),
        "zero": float(torch.as_tensor(zero)),
        "matches_exhaustive": matches,
        "implicit": None if oracle is None else oracle.to_dict(),
        "brute": None if brute is None else brute.to_dict(),
        "implicit_stats": implicit["stats"],
        "brute_stats": brute_stats,
    }


def load_quant_state(model_dir: Path, module: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Path, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})
    names = {kind: f"{module}.{kind}" for kind in ("qweight", "qzeros", "scales")}
    shards = {str(weight_map.get(name, "")) for name in names.values()}
    if "" in shards or len(shards) != 1:
        raise ValueError("selected quant module tensors must exist in one model shard")
    shard_path = model_dir / next(iter(shards))
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        qweight = handle.get_tensor(names["qweight"])
        qzeros = handle.get_tensor(names["qzeros"])
        scales_raw = handle.get_tensor(names["scales"])
    out_features = int(scales_raw.shape[1])
    codes = unpack_weight_codes(qweight).long()
    zeros = _unpack_zero_codes(qzeros, bits=3, out_features=out_features).t().long() + 1
    scales = scales_raw.t().contiguous()
    if codes.shape[0] != out_features or zeros.shape != scales.shape:
        raise ValueError("unpacked quant state shape mismatch")
    if codes.shape[1] != scales.shape[1] * GROUP_SIZE:
        raise ValueError("quant state is not G128")
    return codes, zeros, scales, index_path, shard_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    model_dir = Path(args.model_dir)
    codes, zeros, scales, index_path, shard_path = load_quant_state(model_dir, args.module)
    rows = [int(value) for value in args.rows]
    groups = [int(value) for value in args.groups]
    if len(rows) != len(set(rows)) or len(groups) != len(set(groups)):
        raise ValueError("rows/groups must be unique")
    if any(row < 0 or row >= codes.shape[0] for row in rows):
        raise ValueError("row outside module")
    if any(group < 0 or group >= scales.shape[1] for group in groups):
        raise ValueError("group outside module")
    slices = []
    for row in rows:
        for group in groups:
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            slices.append(
                compare_slice(
                    module=args.module,
                    row=row,
                    group=group,
                    codes=codes[row, start:stop].tolist(),
                    scale=scales[row, group],
                    zero=zeros[row, group],
                )
            )
    passed = all(item["matches_exhaustive"] for item in slices)
    if not passed:
        raise RuntimeError("implicit root oracle does not match exhaustive enumeration")
    return {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "cuda_used": False,
        "hidden_audit_accessed": False,
        "model_loaded": False,
        "module": args.module,
        "rows": rows,
        "groups": groups,
        "slice_count": len(slices),
        "all_slices_match_exhaustive": passed,
        "slices": slices,
        "timing_seconds": time.perf_counter() - started,
        "sources": {
            "model_index": {"path": str(index_path), "sha256": sha256_file(index_path)},
            "tensor_shard": {"path": str(shard_path), "sha256": sha256_file(shard_path)},
            "evaluator": {"path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
        },
    }


def write_result(output_dir: Path, result: Mapping[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "result.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--module", default="model.layers.0.self_attn.v_proj")
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 17, 127])
    parser.add_argument("--groups", type=int, nargs="+", default=[0, 1, 19])
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    path = write_result(Path(args.output_dir), result)
    print(json.dumps({"output": str(path), "passed": result["passed"], "protocol": PROTOCOL}, sort_keys=True))


if __name__ == "__main__":
    main()
