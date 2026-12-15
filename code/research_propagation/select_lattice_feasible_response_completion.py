"""Lattice-feasible response completion (LFRC) structural pilot.

LFRC freezes the same sink-channel primary support used by the sink/local
repair line, then adds a same-row same-G128 compensation code only when the
real W3/BF16 lattice action is construction-feasible on both folds: target
response is non-worse than the primary and raw background response strictly
decreases.  Selection is candidate-free and freezes before any audit folds are
read.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.probe_option_action_response import module_layer, sha256_file, validate_manifest
from research_propagation.probe_option_action_response import validate_quant_module
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_group_conservative_sink_contrast import local_score
from research_propagation.select_sink_channel_code_atoms import choose_channel_from_stats
from research_propagation.select_sink_functional_code_projection import (
    load_fp_v_weights,
    validate_fp_shapes,
)
from research_propagation.standalone_code_selection import canonical_layout_sha256


LFRC_RULES = (
    "lfrc",
    "primary_only_128",
    "background_only_completion",
    "target_bcd_completion",
    "singleton_budget_matched",
    "local_sink_single_256",
)
EPS = 1.0e-30


def load_wiki_train_segment_range(anchor: str, *, start_segment: int, segments: int, seqlen: int = 2048) -> torch.Tensor:
    """Load only the requested contiguous WikiText-2 train segment tensor."""

    if start_segment < 0 or segments <= 0 or seqlen <= 0:
        raise ValueError("invalid Wiki train segment range")
    tokenizer = AutoTokenizer.from_pretrained(anchor)
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    start = start_segment * seqlen
    stop = (start_segment + segments) * seqlen
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt", add_special_tokens=False).input_ids[:, :stop]
    if ids.shape[1] < stop:
        raise ValueError("insufficient Wiki train tokens for LFRC segment range")
    return ids[:, start:stop].reshape(segments, seqlen).contiguous()


def load_construction_segments(anchor: str, *, seqlen: int = 2048, loader: Any = load_wiki_train_segment_range) -> torch.Tensor:
    return loader(anchor, start_segment=0, segments=2, seqlen=seqlen)


def load_audit_segments_after_freeze(anchor: str, frozen_path: Path, *, seqlen: int = 2048, loader: Any = load_wiki_train_segment_range) -> torch.Tensor:
    if not frozen_path.is_file():
        raise FileNotFoundError("frozen_selection.json must be written before audit segments are loaded")
    return loader(anchor, start_segment=2, segments=2, seqlen=seqlen)


def background_energy(cjj: float, ckk: float, cjk: float, a: float, b: float) -> float:
    """Raw uncentered background response energy E=(a x_j + b x_k)^2."""

    return float(a * a * cjj + 2.0 * a * b * cjk + b * b * ckk)


def target_change(jj: float, kk: float, jk: float, bj: float, bk: float, a: float, b: float = 0.0) -> float:
    """First-token teacher residual objective change for a two-code row action."""

    return float(a * a * jj + 2.0 * a * b * jk + b * b * kk - 2.0 * (a * bj + b * bk))


def continuous_background_completion(cjj: float, ckk: float, cjk: float, a: float, b: float) -> dict[str, float]:
    """Decompose E_B(a,b) into continuous lower bound plus lattice gap."""

    cjj = float(cjj)
    ckk = float(ckk)
    cjk = float(cjk)
    a = float(a)
    b = float(b)
    energy = background_energy(cjj, ckk, cjk, a, b)
    if ckk <= 0.0:
        b_star = 0.0
        lower = background_energy(cjj, ckk, cjk, a, 0.0)
        gap = energy - lower
    else:
        b_star = -a * cjk / ckk
        lower = a * a * (cjj - cjk * cjk / ckk)
        gap = ckk * (b - b_star) ** 2
    return {
        "b_star": float(b_star),
        "continuous_lower_bound": float(lower),
        "lattice_gap": float(gap),
        "energy": float(energy),
    }


def is_legal_w3_step(code: int, direction: int) -> bool:
    if direction not in (-1, 1):
        raise ValueError("direction must be ±1")
    return 0 <= int(code) + int(direction) <= 7


def _fold_pair_metrics(primary: dict[str, Any], move: dict[str, Any], fold: dict[str, Any]) -> dict[str, float]:
    row = int(primary["row"])
    k = int(move["k"])
    a = float(primary["delta"])
    b = float(move["delta"])
    target = target_change(
        float(fold["target_jj"]),
        float(fold["target_kk"][k]),
        float(fold["target_jk"][k]),
        float(fold["target_bj"][row]),
        float(fold["target_bk"][row, k]),
        a,
        b,
    )
    bg = background_energy(
        float(fold["background_jj"]),
        float(fold["background_kk"][k]),
        float(fold["background_jk"][k]),
        a,
        b,
    )
    cont = continuous_background_completion(
        float(fold["background_jj"]),
        float(fold["background_kk"][k]),
        float(fold["background_jk"][k]),
        a,
        b,
    )
    return {"target": target, "background": bg, **cont}


def primary_fold_metrics(primary: dict[str, Any], fold: dict[str, Any]) -> dict[str, float]:
    row = int(primary["row"])
    a = float(primary["delta"])
    target = float(local_score(float(fold["target_jj"]), float(fold["target_bj"][row]), a))
    background = background_energy(float(fold["background_jj"]), 0.0, 0.0, a, 0.0)
    return {"target": target, "background": background}


def evaluate_completion_move(primary: dict[str, Any], move: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    if len(folds) != 2:
        raise ValueError("LFRC construction requires exactly two folds")
    primary_metrics = [primary_fold_metrics(primary, fold) for fold in folds]
    pair_metrics = [_fold_pair_metrics(primary, move, fold) for fold in folds]
    feasible_target = all(pair["target"] <= base["target"] for pair, base in zip(pair_metrics, primary_metrics))
    feasible_background = all(pair["background"] < base["background"] for pair, base in zip(pair_metrics, primary_metrics))
    ratios = [pair["background"] / (base["background"] + EPS) for pair, base in zip(pair_metrics, primary_metrics)]
    return {
        "k": int(move["k"]),
        "direction": int(move["direction"]),
        "index": int(move["index"]),
        "delta": float(move["delta"]),
        "folds": pair_metrics,
        "primary_folds": primary_metrics,
        "target_feasible": bool(feasible_target),
        "background_feasible": bool(feasible_background),
        "feasible": bool(feasible_target and feasible_background),
        "worst_background_ratio": float(max(ratios)),
        "sum_target": float(sum(row["target"] for row in pair_metrics)),
        "sum_background": float(sum(row["background"] for row in pair_metrics)),
        "continuous_lower_bound_sum": float(sum(row["continuous_lower_bound"] for row in pair_metrics)),
        "lattice_gap_sum": float(sum(row["lattice_gap"] for row in pair_metrics)),
    }


def choose_lfrc_completion(primary: dict[str, Any], moves: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose one feasible k/sign by preregistered lexicographic order."""

    evaluated = [evaluate_completion_move(primary, move, folds) for move in moves]
    feasible = [row for row in evaluated if row["feasible"]]
    if not feasible:
        return {
            "accepted": False,
            "completion": None,
            "evaluated": evaluated,
            "feasible_count": 0,
            "feasible_rate": 0.0 if not evaluated else 0.0,
            "best_legal_gap": None,
        }
    chosen = min(feasible, key=lambda row: (float(row["worst_background_ratio"]), float(row["sum_target"]), int(row["k"]), int(row["direction"])))
    return {
        "accepted": True,
        "completion": chosen,
        "evaluated": evaluated,
        "feasible_count": len(feasible),
        "feasible_rate": len(feasible) / len(evaluated),
        "best_legal_gap": float(chosen["lattice_gap_sum"]),
    }


def choose_background_only_completion(primary: dict[str, Any], moves: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not moves:
        return None
    evaluated = [evaluate_completion_move(primary, move, folds) for move in moves]
    improving = [
        row for row in evaluated
        if all(pair["background"] < base["background"] for pair, base in zip(row["folds"], row["primary_folds"]))
    ]
    if not improving:
        return None
    return min(improving, key=lambda row: (float(row["worst_background_ratio"]), float(row["sum_background"]), int(row["k"]), int(row["direction"])))


def choose_target_bcd_completion(primary: dict[str, Any], moves: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not moves:
        return None
    evaluated = [evaluate_completion_move(primary, move, folds) for move in moves]
    improving = [
        row for row in evaluated
        if all(pair["target"] < base["target"] for pair, base in zip(row["folds"], row["primary_folds"]))
    ]
    if not improving:
        return None
    return min(improving, key=lambda row: (float(row["sum_target"]), float(row["worst_background_ratio"]), int(row["k"]), int(row["direction"])))


def build_group_legal_moves_cache(
    module: torch.nn.Module,
    *,
    primary_channel: int,
    group_size: int = 128,
) -> dict[str, Any]:
    """Unpack one module once and cache legal BF16 ±1 moves in the primary group."""

    validate_quant_module(module, expected_group_size=group_size)
    width = int(module.infeatures)
    outfeatures = int(module.outfeatures)
    if not 0 <= primary_channel < width:
        raise ValueError("primary channel out of range")
    group_start = primary_channel // group_size * group_size
    group_stop = min(group_start + group_size, width)
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (outfeatures, width):
        raise ValueError("qweight code shape does not match module features")
    zeros = _unpack_zero_codes(module.qzeros.detach().cpu(), bits=3, out_features=outfeatures).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    group_codes = codes[:, group_start:group_stop].contiguous()
    group_ids = torch.arange(group_start, group_stop, dtype=torch.long) // group_size
    group_zero = zeros[:, group_ids]
    group_scale = scales[:, group_ids]
    old = (group_scale * (group_codes.float() - group_zero.float())).to(torch.bfloat16).float()
    minus_codes = group_codes - 1
    plus_codes = group_codes + 1
    minus_legal = group_codes > 0
    plus_legal = group_codes < 7
    minus_delta = (group_scale * (minus_codes.float() - group_zero.float())).to(torch.bfloat16).float() - old
    plus_delta = (group_scale * (plus_codes.float() - group_zero.float())).to(torch.bfloat16).float() - old
    return {
        "group_start": int(group_start),
        "group_stop": int(group_stop),
        "width": int(width),
        "minus_delta": minus_delta.contiguous(),
        "plus_delta": plus_delta.contiguous(),
        "minus_legal": minus_legal.contiguous(),
        "plus_legal": plus_legal.contiguous(),
        "unpack_count": 1,
        "legal_action_count": int(minus_legal.sum().item() + plus_legal.sum().item()),
        "group": [group_start, group_stop],
    }


def row_moves_from_cache(cache: dict[str, Any], *, row: int, primary_channel: int | None = None) -> list[dict[str, Any]]:
    group_start = int(cache["group_start"])
    width = int(cache["width"])
    row = int(row)
    moves = []
    for direction, legal_key, delta_key in (
        (-1, "minus_legal", "minus_delta"),
        (1, "plus_legal", "plus_delta"),
    ):
        offsets = torch.nonzero(cache[legal_key][row], as_tuple=False).flatten().tolist()
        for offset in offsets:
            k = group_start + int(offset)
            if primary_channel is not None and k == int(primary_channel):
                continue
            moves.append({
                "row": row,
                "k": k,
                "index": row * width + k,
                "direction": direction,
                "delta": float(cache[delta_key][row, offset]),
            })
    return sorted(moves, key=lambda item: (int(item["k"]), int(item["direction"])))


def column_moves_from_cache(cache: dict[str, Any], *, column: int) -> list[dict[str, Any]]:
    group_start = int(cache["group_start"])
    group_stop = int(cache["group_stop"])
    if not group_start <= int(column) < group_stop:
        raise ValueError("column is outside cached group")
    offset = int(column) - group_start
    width = int(cache["width"])
    moves = []
    for direction, legal_key, delta_key in (
        (-1, "minus_legal", "minus_delta"),
        (1, "plus_legal", "plus_delta"),
    ):
        rows = torch.nonzero(cache[legal_key][:, offset], as_tuple=False).flatten().tolist()
        for row in rows:
            moves.append({
                "row": int(row),
                "k": int(column),
                "index": int(row) * width + int(column),
                "direction": direction,
                "delta": float(cache[delta_key][row, offset]),
            })
    return sorted(moves, key=lambda item: (int(item["row"]), int(item["direction"])))


def enumerate_same_group_moves(
    module: torch.nn.Module,
    *,
    row: int,
    primary_channel: int,
    group_size: int = 128,
    moves_cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cache = moves_cache or build_group_legal_moves_cache(module, primary_channel=primary_channel, group_size=group_size)
    return row_moves_from_cache(cache, row=row, primary_channel=primary_channel)


def make_bundle(
    *,
    global_id: int,
    family: str,
    primary: dict[str, Any],
    completion: dict[str, Any] | None,
    construction: dict[str, Any],
) -> dict[str, Any]:
    indices = [int(primary["index"])]
    directions = [int(primary["direction"])]
    deltas = [float(primary["delta"])]
    if completion is not None:
        indices.append(int(completion["index"]))
        directions.append(int(completion["direction"]))
        deltas.append(float(completion["delta"]))
    return {
        "global_id": int(global_id),
        "rule_family": family,
        "module": str(primary["module"]),
        "row": int(primary["row"]),
        "primary_channel": int(primary["channel"]),
        "indices": indices,
        "directions": directions,
        "deltas": deltas,
        "construction_target": float(construction["sum_target"]),
        "construction_background": float(construction["sum_background"]),
        "worst_background_ratio": float(construction["worst_background_ratio"]),
        "continuous_lower_bound": float(construction.get("continuous_lower_bound_sum", 0.0)),
        "lattice_gap": float(construction.get("lattice_gap_sum", 0.0)),
        "accepted_completion": completion is not None,
        "completion_channel": None if completion is None else int(completion["k"]),
    }


def build_primary_bundle(primary: dict[str, Any], folds: list[dict[str, Any]], *, global_id: int, family: str = "primary_only_128") -> dict[str, Any]:
    metrics = [primary_fold_metrics(primary, fold) for fold in folds]
    construction = {
        "sum_target": sum(row["target"] for row in metrics),
        "sum_background": sum(row["background"] for row in metrics),
        "worst_background_ratio": 1.0,
        "continuous_lower_bound_sum": sum(row["background"] for row in metrics),
        "lattice_gap_sum": 0.0,
    }
    return make_bundle(global_id=global_id, family=family, primary=primary, completion=None, construction=construction)


def build_lfrc_and_controls_for_primary(primary: dict[str, Any], moves: list[dict[str, Any]], folds: list[dict[str, Any]], *, global_start: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    primary_only = build_primary_bundle(primary, folds, global_id=global_start, family="primary_only_128")
    lfrc_choice = choose_lfrc_completion(primary, moves, folds)
    bg_choice = choose_background_only_completion(primary, moves, folds)
    target_choice = choose_target_bcd_completion(primary, moves, folds)
    cursor = global_start + 1
    bundles = [primary_only]
    if lfrc_choice["accepted"]:
        bundles.append(make_bundle(global_id=cursor, family="lfrc", primary=primary, completion=lfrc_choice["completion"], construction=lfrc_choice["completion"]))
    else:
        bundles.append(make_bundle(global_id=cursor, family="lfrc", primary=primary, completion=None, construction={
            "sum_target": primary_only["construction_target"],
            "sum_background": primary_only["construction_background"],
            "worst_background_ratio": 1.0,
            "continuous_lower_bound_sum": primary_only["construction_background"],
            "lattice_gap_sum": 0.0,
        }))
    cursor += 1
    bundles.append(make_bundle(
        global_id=cursor,
        family="background_only_completion",
        primary=primary,
        completion=bg_choice,
        construction=bg_choice or {
            "sum_target": primary_only["construction_target"],
            "sum_background": primary_only["construction_background"],
            "worst_background_ratio": 1.0,
            "continuous_lower_bound_sum": primary_only["construction_background"],
            "lattice_gap_sum": 0.0,
        },
    ))
    cursor += 1
    bundles.append(make_bundle(
        global_id=cursor,
        family="target_bcd_completion",
        primary=primary,
        completion=target_choice,
        construction=target_choice or {
            "sum_target": primary_only["construction_target"],
            "sum_background": primary_only["construction_background"],
            "worst_background_ratio": 1.0,
            "continuous_lower_bound_sum": primary_only["construction_background"],
            "lattice_gap_sum": 0.0,
        },
    ))
    return bundles, {
        "accepted": bool(lfrc_choice["accepted"]),
        "feasible_count": int(lfrc_choice["feasible_count"]),
        "feasible_rate": float(lfrc_choice["feasible_rate"]),
        "best_legal_gap": lfrc_choice["best_legal_gap"],
        "evaluated_count": len(lfrc_choice["evaluated"]),
    }


def select_top_primary_singletons(rows: list[dict[str, Any]], *, budget: int) -> list[dict[str, Any]]:
    best_by_row: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["module"]), int(row["row"]))
        old = best_by_row.get(key)
        if old is None or (float(row["construction_target"]), int(row["direction"]), str(row["module"]), int(row["row"])) < (
            float(old["construction_target"]),
            int(old["direction"]),
            str(old["module"]),
            int(old["row"]),
        ):
            best_by_row[key] = row
    ranked = sorted((row for row in best_by_row.values() if float(row["construction_target"]) < 0.0), key=lambda row: (float(row["construction_target"]), module_layer(str(row["module"])), int(row["row"]), int(row["direction"])))
    if len(ranked) < budget:
        raise ValueError("fewer than requested strictly negative primary singletons")
    return ranked[:budget]


def validate_bundle_selection(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], *, max_codes: int | None = None, exact_codes: int | None = None) -> dict[str, int]:
    seen_coords: set[tuple[str, int]] = set()
    seen_rows: set[tuple[str, int]] = set()
    codes = 0
    for global_id in selected_ids:
        row = rows_by_id[int(global_id)]
        row_key = (str(row["module"]), int(row["row"]))
        if row_key in seen_rows:
            raise ValueError("same output row selected more than once")
        seen_rows.add(row_key)
        for index in row["indices"]:
            coord = (str(row["module"]), int(index))
            if coord in seen_coords:
                raise ValueError("duplicate physical coordinate in selection")
            seen_coords.add(coord)
            codes += 1
    if exact_codes is not None and codes != exact_codes:
        raise ValueError(f"selection edits {codes} physical codes, expected {exact_codes}")
    if max_codes is not None and codes > max_codes:
        raise ValueError(f"selection edits {codes} physical codes, max {max_codes}")
    return {"bundle_count": len(selected_ids), "physical_code_count": codes, "unique_rows": len(seen_rows), "unique_atoms": len(seen_coords)}


def validate_bundle_replay_against_anchor(
    modules: dict[str, torch.nn.Module],
    rows_by_id: dict[int, dict[str, Any]],
    selections: dict[str, dict[str, Any]],
    *,
    expected_group_size: int = 128,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Verify frozen bundle atoms are legal one-step W3 moves with exact BF16 deltas."""

    unpacked: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def module_tables(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if name not in modules:
            raise ValueError(f"selected module missing from anchor: {name}")
        if name not in unpacked:
            module = modules[name]
            validate_quant_module(module, expected_group_size=expected_group_size)
            codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
            width = int(module.infeatures)
            if tuple(codes.shape) != (int(module.outfeatures), width):
                raise ValueError("qweight code shape does not match module features")
            zeros = _unpack_zero_codes(module.qzeros.detach().cpu(), bits=3, out_features=int(module.outfeatures)).t().long() + 1
            scales = module.scales.detach().cpu().float().t()
            unpacked[name] = (codes, zeros, scales)
        return unpacked[name]

    errors = []
    checked_atoms = 0
    for rule, selection in selections.items():
        for bundle_id in selection["bundle_ids"]:
            bundle = rows_by_id[int(bundle_id)]
            module_name = str(bundle["module"])
            codes, zeros, scales = module_tables(module_name)
            width = int(codes.shape[1])
            for index, direction, stored_delta in zip(bundle["indices"], bundle["directions"], bundle["deltas"]):
                index = int(index)
                direction = int(direction)
                row = index // width
                col = index % width
                code = int(codes[row, col])
                new_code = code + direction
                group = col // expected_group_size
                legal = direction in (-1, 1) and 0 <= new_code <= 7
                zero = zeros[row, group]
                scale = scales[row, group]
                old = (scale * (float(code) - float(zero))).to(torch.bfloat16).float()
                new = (scale * (float(new_code) - float(zero))).to(torch.bfloat16).float()
                actual_delta = float(new - old)
                delta_ok = math.isclose(actual_delta, float(stored_delta), rel_tol=0.0, abs_tol=atol)
                checked_atoms += 1
                if not legal or not delta_ok:
                    errors.append({
                        "rule": str(rule),
                        "bundle_id": int(bundle_id),
                        "module": module_name,
                        "index": index,
                        "direction": direction,
                        "old_code": code,
                        "new_code": new_code,
                        "legal": bool(legal),
                        "stored_delta": float(stored_delta),
                        "actual_delta": actual_delta,
                        "delta_ok": bool(delta_ok),
                    })
    return {
        "valid": not errors,
        "checked_atoms": int(checked_atoms),
        "unpacked_modules": int(len(unpacked)),
        "errors": errors,
    }


def compile_atomic_layout_and_selections(rows_by_id: dict[int, dict[str, Any]], selections: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    atom_keys: set[tuple[str, int, int]] = set()
    for selection in selections.values():
        for bundle_id in selection["bundle_ids"]:
            row = rows_by_id[int(bundle_id)]
            for index, direction in zip(row["indices"], row["directions"]):
                atom_keys.add((str(row["module"]), int(index), int(direction)))
    sorted_atoms = sorted(atom_keys, key=lambda item: (module_layer(item[0]), item[0], item[1], item[2]))
    atom_id = {key: i for i, key in enumerate(sorted_atoms)}
    by_module: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for (module, index, direction), gid in atom_id.items():
        by_module[module].append((gid, index, direction))
    layout = []
    cursor = 0
    for module in sorted(by_module, key=module_layer):
        entries = sorted(by_module[module])
        layout.append({
            "module": module,
            "start": cursor,
            "stop": cursor + len(entries),
            "indices": [int(item[1]) for item in entries],
            "directions": [int(item[2]) for item in entries],
        })
        cursor += len(entries)
    atom_selections = {}
    for rule, selection in selections.items():
        ids = []
        for bundle_id in selection["bundle_ids"]:
            row = rows_by_id[int(bundle_id)]
            ids.extend(atom_id[(str(row["module"]), int(index), int(direction))] for index, direction in zip(row["indices"], row["directions"]))
        if len(set(ids)) != len(ids):
            raise ValueError(f"{rule} expands to duplicate physical atoms")
        atom_selections[rule] = {"global_ids": sorted(int(value) for value in ids), "rule": selection["rule"]}
    return layout, atom_selections, selections


def selection_diagnostics(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int]) -> dict[str, float]:
    items = [rows_by_id[int(row_id)] for row_id in selected_ids]
    return {
        "bundle_count": float(len(items)),
        "physical_code_count": float(sum(len(item["indices"]) for item in items)),
        "target_change": float(sum(float(item["construction_target"]) for item in items)),
        "background_response_energy_raw": float(sum(float(item["construction_background"]) for item in items)),
        "continuous_lower_bound": float(sum(float(item.get("continuous_lower_bound", 0.0)) for item in items)),
        "lattice_gap": float(sum(float(item.get("lattice_gap", 0.0)) for item in items)),
    }


def bundle_metrics_by_fold(row: dict[str, Any], folds: list[dict[str, Any]]) -> list[dict[str, float]]:
    if len(folds) != 2:
        raise ValueError("diagnostics require two folds")
    primary = {
        "row": int(row["row"]),
        "delta": float(row["deltas"][0]),
        "channel": int(row["primary_channel"]),
        "index": int(row["indices"][0]),
        "direction": int(row["directions"][0]),
    }
    if len(row["indices"]) == 1:
        return [
            {
                "target_change": float(item["target"]),
                "background_response_energy_raw": float(item["background"]),
                "continuous_lower_bound": float(item["background"]),
                "lattice_gap": 0.0,
            }
            for item in (primary_fold_metrics(primary, fold) for fold in folds)
        ]
    completion_index = int(row["indices"][1])
    width = int(folds[0]["target_kk"].numel())
    move = {
        "k": completion_index % width,
        "index": completion_index,
        "direction": int(row["directions"][1]),
        "delta": float(row["deltas"][1]),
    }
    metrics = [_fold_pair_metrics(primary, move, fold) for fold in folds]
    return [
        {
            "target_change": float(item["target"]),
            "background_response_energy_raw": float(item["background"]),
            "continuous_lower_bound": float(item["continuous_lower_bound"]),
            "lattice_gap": float(item["lattice_gap"]),
        }
        for item in metrics
    ]


def aggregate_fold_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    return {
        "target_change": float(sum(item["target_change"] for item in metrics)),
        "background_response_energy_raw": float(sum(item["background_response_energy_raw"] for item in metrics)),
        "continuous_lower_bound": float(sum(item["continuous_lower_bound"] for item in metrics)),
        "lattice_gap": float(sum(item["lattice_gap"] for item in metrics)),
    }


def bundle_metrics_for_folds(row: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, float]:
    return aggregate_fold_metrics(bundle_metrics_by_fold(row, folds))


def selection_phase_diagnostics(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], coeffs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    by_fold = [{"target_change": 0.0, "background_response_energy_raw": 0.0, "continuous_lower_bound": 0.0, "lattice_gap": 0.0} for _ in range(2)]
    code_count = 0
    for row_id in selected_ids:
        row = rows_by_id[int(row_id)]
        code_count += len(row["indices"])
        for fold_index, metrics in enumerate(bundle_metrics_by_fold(row, coeffs[str(row["module"])])):
            for key in by_fold[fold_index]:
                by_fold[fold_index][key] += float(metrics[key])
    aggregate = aggregate_fold_metrics(by_fold)
    for bucket in by_fold + [aggregate]:
        bucket["bundle_count"] = float(len(selected_ids))
        bucket["physical_code_count"] = float(code_count)
    return {"fold0": by_fold[0], "fold1": by_fold[1], "aggregate": aggregate}


def bundle_dominance_for_folds(primary: dict[str, Any], pair: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, Any]:
    primary_metrics = bundle_metrics_by_fold(primary, folds)
    pair_metrics = bundle_metrics_by_fold(pair, folds)
    result: dict[str, Any] = {}
    for name, p_metrics, q_metrics in zip(("fold0", "fold1"), primary_metrics, pair_metrics):
        result[name] = {
            "target_nonworse": float(q_metrics["target_change"]) <= float(p_metrics["target_change"]),
            "background_lower": float(q_metrics["background_response_energy_raw"]) < float(p_metrics["background_response_energy_raw"]),
            "target_change": float(q_metrics["target_change"]),
            "primary_target_change": float(p_metrics["target_change"]),
            "background_response_energy_raw": float(q_metrics["background_response_energy_raw"]),
            "primary_background_response_energy_raw": float(p_metrics["background_response_energy_raw"]),
        }
    p_agg = aggregate_fold_metrics(primary_metrics)
    q_agg = aggregate_fold_metrics(pair_metrics)
    result["aggregate"] = {
        "target_nonworse": float(q_agg["target_change"]) <= float(p_agg["target_change"]),
        "background_lower": float(q_agg["background_response_energy_raw"]) < float(p_agg["background_response_energy_raw"]),
        "target_change": float(q_agg["target_change"]),
        "primary_target_change": float(p_agg["target_change"]),
        "background_response_energy_raw": float(q_agg["background_response_energy_raw"]),
        "primary_background_response_energy_raw": float(p_agg["background_response_energy_raw"]),
    }
    result["dominates_all_folds_and_aggregate"] = all(result[name]["target_nonworse"] and result[name]["background_lower"] for name in ("fold0", "fold1", "aggregate"))
    return result


def structure_gate_summary(
    *,
    primary_ids: list[int],
    lfrc_ids: list[int],
    rows_by_id: dict[int, dict[str, Any]],
    construction_metrics: dict[str, Any],
    audit_metrics: dict[str, Any],
    construction_dominance: list[dict[str, Any]],
    audit_dominance: list[dict[str, Any]],
    accepted_count: int,
    gate1_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence = gate1_evidence or {}
    primary_ok = (
        len(primary_ids) == 128
        and len(lfrc_ids) == 128
        and all(len(rows_by_id[int(row_id)]["indices"]) == 1 and float(rows_by_id[int(row_id)]["construction_target"]) < 0.0 for row_id in primary_ids)
        and validate_bundle_selection(rows_by_id, primary_ids, exact_codes=128)["unique_rows"] == 128
        and validate_bundle_selection(rows_by_id, lfrc_ids, max_codes=256)["bundle_count"] == 128
        and bool(evidence.get("frozen_before_audit", False))
        and int(evidence.get("candidate_checkpoints", -1)) == 0
        and int(evidence.get("candidate_quality_evaluations", -1)) == 0
        and bool(evidence.get("replay_valid", False))
        and bool(evidence.get("manifest_anchor_matches", False))
    )
    accepted_construction = [item for item, row_id in zip(construction_dominance, lfrc_ids) if rows_by_id[int(row_id)].get("accepted_completion")]
    construction_dom_ok = all(item["dominates_all_folds_and_aggregate"] for item in accepted_construction)
    audit_rule = audit_metrics["lfrc"]
    primary_rule = audit_metrics["primary_only_128"]
    audit_rule_ok = all(
        audit_rule[phase]["target_change"] <= primary_rule[phase]["target_change"]
        and audit_rule[phase]["background_response_energy_raw"] < primary_rule[phase]["background_response_energy_raw"]
        for phase in ("fold0", "fold1", "aggregate")
    )
    accepted_audit = [item for item, row_id in zip(audit_dominance, lfrc_ids) if rows_by_id[int(row_id)].get("accepted_completion")]
    accepted_dom_count = sum(1 for item in accepted_audit if item["dominates_all_folds_and_aggregate"])
    accepted_dom_rate = 1.0 if not accepted_audit else accepted_dom_count / len(accepted_audit)
    audit_bundle_ok = bool(accepted_audit) and accepted_dom_rate >= 0.5
    protection_ok = (
        audit_metrics["lfrc"]["aggregate"]["target_change"] <= audit_metrics["background_only_completion"]["aggregate"]["target_change"]
        and audit_metrics["lfrc"]["aggregate"]["background_response_energy_raw"] <= audit_metrics["target_bcd_completion"]["aggregate"]["background_response_energy_raw"]
    )
    gates = {
        "gate1_primary_legal_frozen_candidate_free": bool(primary_ok),
        "gate2_feasible_coverage_at_least_32": bool(accepted_count >= 32),
        "gate3_construction_bundle_dominance": bool(construction_dom_ok),
        "gate4_audit_rule_dominance": bool(audit_rule_ok),
        "gate5_audit_accepted_bundle_dominance_rate": bool(audit_bundle_ok),
        "gate6_dual_constraint_protection_value": bool(protection_ok),
        "accepted_audit_dominance_count": int(accepted_dom_count),
        "accepted_audit_dominance_denominator": int(len(accepted_audit)),
        "accepted_audit_dominance_rate": float(accepted_dom_rate),
        "gate1_evidence": evidence,
    }
    gates["overall_pass"] = all(value for key, value in gates.items() if key.startswith("gate"))
    return gates


def build_summary(
    *,
    frozen_sha256: str,
    selections: dict[str, dict[str, Any]],
    rows_by_id: dict[int, dict[str, Any]],
    layout: list[dict[str, Any]],
    elapsed_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "method": "LFRC-lattice-feasible-response-completion-v1",
        "candidate_checkpoints": 0,
        "candidate_quality_evaluations": 0,
        "frozen_selection_sha256": frozen_sha256,
        "layout_sha256": canonical_layout_sha256(layout),
        "selection_metrics": {rule: selection_diagnostics(rows_by_id, item["bundle_ids"]) for rule, item in selections.items()},
        "elapsed_seconds": float(elapsed_seconds),
        **(extra or {}),
    }


def _init_fold_coeff(module_names: list[str], outfeatures: dict[str, int], width: int) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "target_jj": torch.tensor(0.0, dtype=torch.float64),
            "target_kk": torch.zeros(width, dtype=torch.float64),
            "target_jk": torch.zeros(width, dtype=torch.float64),
            "target_bj": torch.zeros(outfeatures[name], dtype=torch.float64),
            "target_bk": torch.zeros(outfeatures[name], width, dtype=torch.float64),
            "background_jj": torch.tensor(0.0, dtype=torch.float64),
            "background_kk": torch.zeros(width, dtype=torch.float64),
            "background_jk": torch.zeros(width, dtype=torch.float64),
        }
        for name in module_names
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp-model", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("LFRC requires exactly one visible GPU")
    if args.budget != 128:
        raise ValueError("LFRC pilot preregisters budget=128 primaries")

    started = time.perf_counter()
    timings: dict[str, float] = {}
    forward_counts = {"construction_sink_stats": 0, "construction_coefficients": 0, "audit_coefficients": 0}
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    manifest = json.loads(args.manifest.read_text())
    checked_manifest = validate_manifest(manifest)
    if str(args.anchor) != str(checked_manifest["anchor"]):
        raise ValueError("args.anchor must exactly match manifest protocol.anchor")
    anchor, _wrapper = load_checkpoint(str(args.anchor), loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    anchor.eval()
    if hasattr(anchor, "config"):
        anchor.config.use_cache = False
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    v_modules = {name: module for name, module in anchor.named_modules() if name.endswith("self_attn.v_proj") and hasattr(module, "qweight")}
    fp_weights = load_fp_v_weights(args.fp_model)
    fp_config = validate_fp_shapes(fp_weights, v_modules, args.fp_model)
    module_names = sorted(v_modules, key=module_layer)
    width = int(next(iter(v_modules.values())).infeatures)
    outfeatures = {name: int(module.outfeatures) for name, module in v_modules.items()}
    construction_ids = load_construction_segments(str(args.anchor), seqlen=2048)
    construction_input_sha256 = hashlib.sha256(construction_ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    first_sum = torch.zeros(len(module_names), width, dtype=torch.float64)
    first_sq = torch.zeros_like(first_sum)
    bg_sq = torch.zeros_like(first_sum)

    def sink_stats_hook(layer: int):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float().cpu().double()
            first_sum[layer] += x[:, 0, :].sum(0)
            first_sq[layer] += x[:, 0, :].square().sum(0)
            bg_sq[layer] += x[:, 1:, :].square().sum((0, 1))
        return hook

    phase_started = time.perf_counter()
    handles = [v_modules[name].register_forward_hook(sink_stats_hook(i)) for i, name in enumerate(module_names)]
    try:
        with torch.inference_mode():
            for row in construction_ids:
                anchor(row.unsqueeze(0).to(device), use_cache=False)
                forward_counts["construction_sink_stats"] += 1
    finally:
        for handle in handles:
            handle.remove()
    timings["construction_sink_stats_seconds"] = time.perf_counter() - phase_started
    sink_channel, _score, _coh, _sel = choose_channel_from_stats(first_sum, first_sq, bg_sq, first_count=2, nonfirst_count=2 * 2047)
    group_start = int(sink_channel) // args.group_size * args.group_size
    group_stop = min(group_start + args.group_size, width)

    fold_coeffs = [_init_fold_coeff(module_names, outfeatures, width) for _ in range(2)]

    def coeff_hook(name: str, fold: int, phase_coeffs: list[dict[str, dict[str, Any]]]):
        def hook(_module, inputs, output):
            x = inputs[0].detach().float()
            hidden = output[0] if isinstance(output, tuple) else output
            fp = F.linear(x, fp_weights[name].to(x.device, dtype=x.dtype))
            residual0 = (fp[:, 0, :] - hidden[:, 0, :]).detach().float().cpu().double()[0]
            x_cpu = x.cpu().double()
            xj0 = x_cpu[:, 0, int(sink_channel)]
            bg_j = x_cpu[:, 1:, int(sink_channel)]
            base = phase_coeffs[fold][name]
            base["target_jj"] += xj0.square().sum()
            base["target_kk"][group_start:group_stop] += x_cpu[:, 0, group_start:group_stop].square().sum(0)
            base["target_jk"][group_start:group_stop] += (xj0.unsqueeze(-1) * x_cpu[:, 0, group_start:group_stop]).sum(0)
            base["target_bj"] += residual0 * float(xj0[0])
            base["target_bk"][:, group_start:group_stop] += residual0.unsqueeze(-1) * x_cpu[0, 0, group_start:group_stop].unsqueeze(0)
            base["background_jj"] += bg_j.square().sum()
            base["background_kk"][group_start:group_stop] += x_cpu[:, 1:, group_start:group_stop].square().sum((0, 1))
            base["background_jk"][group_start:group_stop] += (bg_j.unsqueeze(-1) * x_cpu[:, 1:, group_start:group_stop]).sum((0, 1))
        return hook

    phase_started = time.perf_counter()
    for fold in range(2):
        handles = [v_modules[name].register_forward_hook(coeff_hook(name, fold, fold_coeffs)) for name in module_names]
        try:
            with torch.inference_mode():
                anchor(construction_ids[fold].unsqueeze(0).to(device), use_cache=False)
                forward_counts["construction_coefficients"] += 1
        finally:
            for handle in handles:
                handle.remove()
    timings["construction_coefficients_seconds"] = time.perf_counter() - phase_started

    phase_started = time.perf_counter()
    move_caches = {
        name: build_group_legal_moves_cache(module, primary_channel=int(sink_channel), group_size=args.group_size)
        for name, module in v_modules.items()
    }
    timings["legal_move_cache_seconds"] = time.perf_counter() - phase_started
    unpack_count = sum(int(cache["unpack_count"]) for cache in move_caches.values())

    primary_candidates = []
    for name in module_names:
        moves = column_moves_from_cache(move_caches[name], column=int(sink_channel))
        for move in moves:
            folds = [fold_coeffs[0][name], fold_coeffs[1][name]]
            primary = {"module": name, "row": int(move["row"]), "channel": int(sink_channel), "index": int(move["index"]), "direction": int(move["direction"]), "delta": float(move["delta"])}
            construction_target = sum(primary_fold_metrics(primary, fold)["target"] for fold in folds)
            primary_candidates.append({**primary, "construction_target": float(construction_target)})
    primaries = select_top_primary_singletons(primary_candidates, budget=args.budget)

    rows = []
    bundle_meta = []
    cursor = 0
    legal_completion_actions_evaluated = 0
    for primary in primaries:
        moves = enumerate_same_group_moves(v_modules[primary["module"]], row=int(primary["row"]), primary_channel=int(sink_channel), group_size=args.group_size, moves_cache=move_caches[primary["module"]])
        bundles, meta = build_lfrc_and_controls_for_primary(primary, moves, [fold_coeffs[0][primary["module"]], fold_coeffs[1][primary["module"]]], global_start=cursor)
        rows.extend(bundles)
        bundle_meta.append({**meta, "module": primary["module"], "row": primary["row"]})
        legal_completion_actions_evaluated += int(meta["evaluated_count"])
        cursor += len(bundles)
    rows_by_id = {int(row["global_id"]): row for row in rows}
    by_primary = defaultdict(dict)
    for row in rows:
        by_primary[(row["module"], row["row"])][row["rule_family"]] = int(row["global_id"])
    accepted_count = sum(1 for item in bundle_meta if item["accepted"])
    lfrc_ids = [families["lfrc"] for families in by_primary.values()]
    primary_ids = [families["primary_only_128"] for families in by_primary.values()]
    bg_ids = [families["background_only_completion"] for families in by_primary.values()]
    target_ids = [families["target_bcd_completion"] for families in by_primary.values()]
    matched_code_count = 128 + accepted_count
    singleton_budget_rows = select_top_primary_singletons(primary_candidates, budget=matched_code_count)
    singleton_budget_matched = [build_primary_bundle(row, [fold_coeffs[0][row["module"]], fold_coeffs[1][row["module"]]], global_id=cursor + i, family="singleton_budget_matched") for i, row in enumerate(singleton_budget_rows)]
    cursor += len(singleton_budget_matched)
    singleton_256_rows = select_top_primary_singletons(primary_candidates, budget=256)
    singleton_256 = [build_primary_bundle(row, [fold_coeffs[0][row["module"]], fold_coeffs[1][row["module"]]], global_id=cursor + i, family="local_sink_single_256") for i, row in enumerate(singleton_256_rows)]
    rows.extend(singleton_budget_matched)
    rows.extend(singleton_256)
    rows_by_id = {int(row["global_id"]): row for row in rows}
    selections = {
        "lfrc": {"bundle_ids": lfrc_ids, "rule": "LFRC feasible pair or abstained primary singleton"},
        "primary_only_128": {"bundle_ids": primary_ids, "rule": "same frozen primary support, 128 codes"},
        "background_only_completion": {"bundle_ids": bg_ids, "rule": "same support, background-only completion"},
        "target_bcd_completion": {"bundle_ids": target_ids, "rule": "same support, target-only BCD completion"},
        "singleton_budget_matched": {"bundle_ids": [row["global_id"] for row in singleton_budget_matched], "rule": f"top sink singletons, {matched_code_count} codes"},
        "local_sink_single_256": {"bundle_ids": [row["global_id"] for row in singleton_256], "rule": "top sink singletons, 256 codes"},
    }
    validate_bundle_selection(rows_by_id, lfrc_ids, max_codes=256)
    validate_bundle_selection(rows_by_id, primary_ids, exact_codes=128)
    validate_bundle_selection(rows_by_id, selections["singleton_budget_matched"]["bundle_ids"], exact_codes=matched_code_count)
    validate_bundle_selection(rows_by_id, selections["local_sink_single_256"]["bundle_ids"], exact_codes=256)
    layout, atom_selections, bundle_selections = compile_atomic_layout_and_selections(rows_by_id, selections)
    actual_code_counts = {
        rule: validate_bundle_selection(rows_by_id, data["bundle_ids"])["physical_code_count"]
        for rule, data in selections.items()
    }
    construction_by_module = {name: [fold_coeffs[0][name], fold_coeffs[1][name]] for name in module_names}
    construction_selection_metrics = {
        rule: selection_phase_diagnostics(rows_by_id, data["bundle_ids"], construction_by_module)
        for rule, data in selections.items()
    }
    construction_dominance = [
        bundle_dominance_for_folds(rows_by_id[primary_id], rows_by_id[lfrc_id], construction_by_module[rows_by_id[lfrc_id]["module"]])
        for primary_id, lfrc_id in zip(primary_ids, lfrc_ids)
    ]
    replay_evidence = validate_bundle_replay_against_anchor(v_modules, rows_by_id, selections, expected_group_size=args.group_size)
    pre_audit_preparation_seconds = time.perf_counter() - started

    args.output.mkdir(parents=True)
    selection_frozen_at_unix = time.time()
    source_path = Path(__file__)
    fp_index_path = args.fp_model / "model.safetensors.index.json"
    frozen = {
        "method": "LFRC-lattice-feasible-response-completion-v1",
        "candidate_checkpoints": 0,
        "candidate_quality_evaluations": 0,
        "source_sha256": sha256_file(source_path),
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": sha256_file(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "anchor": str(args.anchor),
        "checked_manifest_anchor": str(checked_manifest["anchor"]),
        "fp_model": str(args.fp_model),
        "fp_index_sha256": sha256_file(fp_index_path) if fp_index_path.is_file() else None,
        "fp_config_sha256": sha256_file(args.fp_model / "config.json"),
        "anchor_config_sha256": sha256_file(args.anchor / "config.json") if (args.anchor / "config.json").is_file() else None,
        "fp_config_hidden_size": int(fp_config.get("hidden_size", width)),
        "construction_segments": [0, 1],
        "construction_input_sha256": construction_input_sha256,
        "selection_frozen_at_unix": float(selection_frozen_at_unix),
        "chosen_sink_channel": int(sink_channel),
        "sink_group": [group_start, group_stop],
        "layout": layout,
        "layout_sha256": canonical_layout_sha256(layout),
        "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
        "selections": atom_selections,
        "bundle_selections": bundle_selections,
        "actual_code_counts": actual_code_counts,
        "replay_validation": replay_evidence,
        "selected_bundle_details": {rule: [rows_by_id[int(row_id)] for row_id in data["bundle_ids"]] for rule, data in selections.items()},
        "feasibility": {
            "accepted_count": int(accepted_count),
            "abstained_count": int(args.budget - accepted_count),
            "feasible_rate": float(accepted_count / args.budget),
            "per_primary": bundle_meta,
        },
        "performance": {
            "unpack_count": int(unpack_count),
            "legal_completion_actions_evaluated": int(legal_completion_actions_evaluated),
            "forward_counts": forward_counts,
            "timing_seconds": timings,
            "pre_audit_preparation_seconds": float(pre_audit_preparation_seconds),
        },
    }
    (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(args.output / "frozen_selection.json")

    audit_started_at_unix = time.time()
    frozen_before_audit = bool(selection_frozen_at_unix <= audit_started_at_unix and (args.output / "frozen_selection.json").is_file())
    audit_ids = load_audit_segments_after_freeze(str(args.anchor), args.output / "frozen_selection.json", seqlen=2048)
    audit_input_sha256_by_fold = [
        hashlib.sha256(audit_ids[index:index + 1].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for index in range(2)
    ]
    audit_fold_coeffs = [_init_fold_coeff(module_names, outfeatures, width) for _ in range(2)]
    phase_started = time.perf_counter()
    for local_fold in range(2):
        handles = [v_modules[name].register_forward_hook(coeff_hook(name, local_fold, audit_fold_coeffs)) for name in module_names]
        try:
            with torch.inference_mode():
                anchor(audit_ids[local_fold].unsqueeze(0).to(device), use_cache=False)
                forward_counts["audit_coefficients"] += 1
        finally:
            for handle in handles:
                handle.remove()
    timings["audit_coefficients_seconds"] = time.perf_counter() - phase_started
    audit_by_module = {name: [audit_fold_coeffs[0][name], audit_fold_coeffs[1][name]] for name in module_names}
    audit_selection_metrics = {rule: selection_phase_diagnostics(rows_by_id, data["bundle_ids"], audit_by_module) for rule, data in selections.items()}
    audit_dominance = [
        bundle_dominance_for_folds(rows_by_id[primary_id], rows_by_id[lfrc_id], audit_by_module[rows_by_id[lfrc_id]["module"]])
        for primary_id, lfrc_id in zip(primary_ids, lfrc_ids)
    ]
    structure_gates = structure_gate_summary(
        primary_ids=primary_ids,
        lfrc_ids=lfrc_ids,
        rows_by_id=rows_by_id,
        construction_metrics=construction_selection_metrics,
        audit_metrics=audit_selection_metrics,
        construction_dominance=construction_dominance,
        audit_dominance=audit_dominance,
        accepted_count=accepted_count,
        gate1_evidence={
            "frozen_before_audit": frozen_before_audit,
            "candidate_checkpoints": 0,
            "candidate_quality_evaluations": 0,
            "replay_valid": bool(replay_evidence["valid"]),
            "replay_checked_atoms": int(replay_evidence["checked_atoms"]),
            "replay_error_count": len(replay_evidence["errors"]),
            "manifest_anchor_matches": str(args.anchor) == str(checked_manifest["anchor"]),
        },
    )

    audit = {
        "audit_segments": [2, 3],
        "audit_input_sha256_by_fold": audit_input_sha256_by_fold,
        "frozen_selection_sha256": frozen_sha,
        "selection_frozen_at_unix": float(selection_frozen_at_unix),
        "audit_started_at_unix": float(audit_started_at_unix),
        "frozen_before_audit": frozen_before_audit,
        "replay_validation": replay_evidence,
        "note": "audit coefficients were collected after frozen_selection.json was written",
        "selection_metrics": audit_selection_metrics,
        "bundle_dominance_all": audit_dominance,
        "accepted_completion_bundle_dominance": [
            item for item, lfrc_id in zip(audit_dominance, lfrc_ids)
            if rows_by_id[int(lfrc_id)].get("accepted_completion")
        ],
        "accepted_completion_dominance_denominator": int(sum(1 for lfrc_id in lfrc_ids if rows_by_id[int(lfrc_id)].get("accepted_completion"))),
        "structure_gates": structure_gates,
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    metrics = {
        "accepted_count": torch.tensor([accepted_count], dtype=torch.long),
        "feasible_counts": torch.tensor([item["feasible_count"] for item in bundle_meta], dtype=torch.long),
        "best_legal_gap": torch.tensor([0.0 if item["best_legal_gap"] is None else float(item["best_legal_gap"]) for item in bundle_meta], dtype=torch.float64),
    }
    save_file(metrics, str(args.output / "metrics.safetensors"))
    summary = build_summary(
        frozen_sha256=frozen_sha,
        selections=selections,
        rows_by_id=rows_by_id,
        layout=layout,
        elapsed_seconds=time.perf_counter() - started,
        extra={
            "sink_channel": int(sink_channel),
            "accepted_count": int(accepted_count),
            "abstained_count": int(args.budget - accepted_count),
            "source_sha256": sha256_file(source_path),
            "source_manifest_sha256": sha256_file(args.manifest),
            "manifest_sha256": sha256_file(args.manifest),
            "fp_index_sha256": sha256_file(fp_index_path) if fp_index_path.is_file() else None,
            "selection_frozen_at_unix": float(selection_frozen_at_unix),
            "audit_started_at_unix": float(audit_started_at_unix),
            "frozen_before_audit": frozen_before_audit,
            "audit_input_sha256_by_fold": audit_input_sha256_by_fold,
            "construction_selection_metrics": construction_selection_metrics,
            "audit_selection_metrics": audit_selection_metrics,
            "structure_gates": structure_gates,
            "replay_validation": replay_evidence,
            "actual_code_counts": actual_code_counts,
            "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
            "legal_completion_actions_evaluated": int(legal_completion_actions_evaluated),
            "unpack_count": int(unpack_count),
            "forward_counts": forward_counts,
            "timing_seconds": timings,
            "pre_audit_preparation_seconds": float(pre_audit_preparation_seconds),
            "total_seconds": float(time.perf_counter() - started),
            "physical_gpu": visible,
            "gpu_count": torch.cuda.device_count(),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "audit_sha256": sha256_file(args.output / "audit.json"),
            "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        },
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "selection_metrics"}, indent=2))


if __name__ == "__main__":
    main()
