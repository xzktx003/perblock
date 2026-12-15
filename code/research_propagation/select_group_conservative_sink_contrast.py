"""Group-conservative sink-contrast (GCSC) selector.

This is a candidate-free diagnostic selector for a frozen W3/G128 packed
anchor.  It freezes one shared sink input channel from construction segments,
freezes one same-G128 shadow channel per layer by a sink/background contrast
ratio, then analytically selects legal BF16 dequantized code actions.  It does
not train, create candidate checkpoints, or query downstream quality while
selecting.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.probe_option_action_response import module_layer, sha256_file, validate_manifest, validate_quant_module
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_sink_channel_code_atoms import channel_scores, choose_channel_from_stats
from research_propagation.select_sink_functional_code_projection import load_fp_v_weights, validate_fp_shapes
from research_propagation.standalone_code_selection import canonical_layout_sha256


RULES = (
    "gcsc_conservative_pair",
    "same_shadow_unconstrained_pair",
    "local_sink_single_128",
    "local_sink_single_256",
)


def choose_shadow_channels(
    sink_channel: int,
    first_sum: torch.Tensor,
    first_sq: torch.Tensor,
    background_sum: torch.Tensor,
    background_sq: torch.Tensor,
    *,
    first_count: int,
    background_count: int,
    group_size: int = 128,
    eps: float = 1e-30,
    first_cross_with_sink: torch.Tensor | None = None,
    background_cross_with_sink: torch.Tensor | None = None,
) -> tuple[list[int], torch.Tensor]:
    """Choose one same-group non-sink shadow per layer by the registered ratio."""

    if first_sum.shape != first_sq.shape or first_sum.shape != background_sum.shape or first_sum.shape != background_sq.shape:
        raise ValueError("shadow statistics must share shape [layers, width]")
    if first_sum.ndim != 2:
        raise ValueError("shadow statistics must have shape [layers, width]")
    if not 0 <= sink_channel < first_sum.shape[1]:
        raise ValueError("sink channel out of range")
    if first_count <= 0 or background_count <= 0:
        raise ValueError("counts must be positive")
    if first_cross_with_sink is not None and first_cross_with_sink.shape != first_sum.shape:
        raise ValueError("first cross statistics must match [layers, width]")
    if background_cross_with_sink is not None and background_cross_with_sink.shape != first_sum.shape:
        raise ValueError("background cross statistics must match [layers, width]")
    group_start = sink_channel // group_size * group_size
    group_stop = min(group_start + group_size, first_sum.shape[1])
    if group_stop - group_start < 2:
        raise ValueError("sink group must contain at least two channels")
    ratio = torch.full((first_sum.shape[0], first_sum.shape[1]), float("inf"), dtype=torch.float64)
    second_first_j = first_sq[:, sink_channel].double() / first_count
    second_bg_j = background_sq[:, sink_channel].double() / background_count
    for k in range(group_start, group_stop):
        if k == sink_channel:
            continue
        if first_cross_with_sink is None:
            # Kept for small unit tests that provide one-token sufficient stats;
            # the production path passes the exact streamed x_j*x_k term below.
            first_cross = (first_sum[:, sink_channel].double() / first_count) * (first_sum[:, k].double() / first_count)
        else:
            first_cross = first_cross_with_sink[:, k].double() / first_count
        if background_cross_with_sink is None:
            background_cross = (background_sum[:, sink_channel].double() / background_count) * (background_sum[:, k].double() / background_count)
        else:
            background_cross = background_cross_with_sink[:, k].double() / background_count
        first_diff_sq = (
            second_first_j
            + first_sq[:, k].double() / first_count
            - 2.0 * first_cross
        ).clamp_min(0.0)
        bg_diff_sq = (
            second_bg_j
            + background_sq[:, k].double() / background_count
            - 2.0 * background_cross
        ).clamp_min(0.0)
        ratio[:, k] = bg_diff_sq / (first_diff_sq + eps)
    chosen = [min(range(group_start, group_stop), key=lambda idx, layer=layer: (float(ratio[layer, idx]), idx)) for layer in range(first_sum.shape[0])]
    return [int(x) for x in chosen], ratio


def bf16_code_deltas_for_columns(
    module: torch.nn.Module,
    col_a: int,
    col_b: int,
    *,
    expected_group_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Return codes and exact deployed BF16 one-step deltas for two columns."""

    validate_quant_module(module, expected_group_size=expected_group_size)
    if col_a // expected_group_size != col_b // expected_group_size:
        raise ValueError("GCSC columns must be in the same quantization group")
    if col_a == col_b:
        raise ValueError("GCSC columns must be distinct")
    width = int(module.infeatures)
    if not (0 <= col_a < width and 0 <= col_b < width):
        raise ValueError("column out of range")
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (int(module.outfeatures), width):
        raise ValueError("qweight code shape does not match module features")
    zeros = _unpack_zero_codes(module.qzeros.detach().cpu(), bits=3, out_features=int(module.outfeatures)).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    group = col_a // expected_group_size

    def column(col: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = codes[:, col]
        zero = zeros[:, group]
        scale = scales[:, group]
        old = (scale * (current.float() - zero.float())).to(torch.bfloat16).float()
        minus = (scale * ((current - 1).float() - zero.float())).to(torch.bfloat16).float() - old
        plus = (scale * ((current + 1).float() - zero.float())).to(torch.bfloat16).float() - old
        return current, minus.double(), plus.double()

    code_a, minus_a, plus_a = column(col_a)
    code_b, minus_b, plus_b = column(col_b)
    return {
        "code_a": code_a,
        "code_b": code_b,
        "minus_a": minus_a,
        "plus_a": plus_a,
        "minus_b": minus_b,
        "plus_b": plus_b,
    }


def local_score(a: torch.Tensor | float, b: torch.Tensor | float, delta: torch.Tensor | float) -> torch.Tensor:
    """Squared residual objective change: A δ² - 2 B δ."""

    return torch.as_tensor(a, dtype=torch.float64) * torch.as_tensor(delta, dtype=torch.float64).square() - 2.0 * torch.as_tensor(b, dtype=torch.float64) * torch.as_tensor(delta, dtype=torch.float64)


def pair_local_score(
    jj: torch.Tensor | float,
    kk: torch.Tensor | float,
    jk: torch.Tensor | float,
    bj: torch.Tensor | float,
    bk: torch.Tensor | float,
    delta_j: torch.Tensor | float,
    delta_k: torch.Tensor | float,
) -> torch.Tensor:
    """Actual pair objective change for u = δj*xj + δk*xk."""

    dj = torch.as_tensor(delta_j, dtype=torch.float64)
    dk = torch.as_tensor(delta_k, dtype=torch.float64)
    return (
        torch.as_tensor(jj, dtype=torch.float64) * dj.square()
        + torch.as_tensor(kk, dtype=torch.float64) * dk.square()
        + 2.0 * torch.as_tensor(jk, dtype=torch.float64) * dj * dk
        - 2.0 * (torch.as_tensor(bj, dtype=torch.float64) * dj + torch.as_tensor(bk, dtype=torch.float64) * dk)
    )


def enumerate_row_bundles(
    module_name: str,
    module: torch.nn.Module,
    sink_channel: int,
    shadow_channel: int,
    coeffs: dict[str, torch.Tensor],
    *,
    group_size: int = 128,
    global_start: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Enumerate all legal per-row bundles for the four preregistered rules."""

    deltas = bf16_code_deltas_for_columns(module, sink_channel, shadow_channel, expected_group_size=group_size)
    rows: list[dict[str, Any]] = []
    cursor = global_start
    for row in range(int(module.outfeatures)):
        code_j = int(deltas["code_a"][row])
        code_k = int(deltas["code_b"][row])
        dj = {-1: float(deltas["minus_a"][row]), 1: float(deltas["plus_a"][row])}
        dk = {-1: float(deltas["minus_b"][row]), 1: float(deltas["plus_b"][row])}
        pair_jj = coeffs["pair_jj"][row]
        pair_kk = coeffs["pair_kk"][row]
        pair_jk = coeffs["pair_jk"][row]
        pair_bj = coeffs["pair_bj"][row]
        pair_bk = coeffs["pair_bk"][row]
        a_sink = coeffs["sink_a"]
        b_sink = coeffs["sink_b"][row]

        for sign in (-1, 1):
            if 0 <= code_j + sign <= 7 and 0 <= code_k - sign <= 7:
                rows.append({
                    "global_id": cursor,
                    "rule_family": "gcsc_conservative_pair",
                    "module": module_name,
                    "row": row,
                    "indices": [row * int(module.infeatures) + sink_channel, row * int(module.infeatures) + shadow_channel],
                    "directions": [sign, -sign],
                    "deltas": [dj[sign], dk[-sign]],
                    "group_sum_error": dj[sign] + dk[-sign],
                    "construction_score": float(pair_local_score(pair_jj, pair_kk, pair_jk, pair_bj, pair_bk, dj[sign], dk[-sign])),
                })
                cursor += 1
        for sign_j in (-1, 1):
            for sign_k in (-1, 1):
                if 0 <= code_j + sign_j <= 7 and 0 <= code_k + sign_k <= 7:
                    rows.append({
                        "global_id": cursor,
                        "rule_family": "same_shadow_unconstrained_pair",
                        "module": module_name,
                        "row": row,
                        "indices": [row * int(module.infeatures) + sink_channel, row * int(module.infeatures) + shadow_channel],
                        "directions": [sign_j, sign_k],
                        "deltas": [dj[sign_j], dk[sign_k]],
                        "group_sum_error": dj[sign_j] + dk[sign_k],
                        "construction_score": float(pair_local_score(pair_jj, pair_kk, pair_jk, pair_bj, pair_bk, dj[sign_j], dk[sign_k])),
                    })
                    cursor += 1
        for sign in (-1, 1):
            if 0 <= code_j + sign <= 7:
                rows.append({
                    "global_id": cursor,
                    "rule_family": "local_sink_single",
                    "module": module_name,
                    "row": row,
                    "indices": [row * int(module.infeatures) + sink_channel],
                    "directions": [sign],
                    "deltas": [dj[sign]],
                    "group_sum_error": dj[sign],
                    "construction_score": float(local_score(a_sink, b_sink, dj[sign])),
                })
                cursor += 1
    return rows, {"start": global_start, "stop": cursor}


def select_best_negative_per_row(rows: list[dict[str, Any]], family: str, budget: int) -> list[int]:
    """Select fixed-budget strictly negative bundles with one bundle per row."""

    if budget < 0:
        raise ValueError("budget must be nonnegative")
    best_by_row: dict[tuple[str, int], dict[str, Any]] = {}
    for item in rows:
        if item["rule_family"] != family:
            continue
        key = (str(item["module"]), int(item["row"]))
        old = best_by_row.get(key)
        if old is None or (float(item["construction_score"]), int(item["global_id"])) < (float(old["construction_score"]), int(old["global_id"])):
            best_by_row[key] = item
    ranked = sorted((item for item in best_by_row.values() if float(item["construction_score"]) < 0.0), key=lambda item: (float(item["construction_score"]), int(item["global_id"])))
    if len(ranked) < budget:
        raise ValueError(f"fewer than requested strictly negative {family} bundles")
    return [int(item["global_id"]) for item in ranked[:budget]]


def selections_have_legal_freeze(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], *, max_codes: int, pair: bool | None = None) -> dict[str, Any]:
    """Validate fixed selections: no repeated coordinate, one row bundle max."""

    seen_coords: set[tuple[str, int]] = set()
    seen_rows: set[tuple[str, int]] = set()
    code_count = 0
    for global_id in selected_ids:
        if global_id not in rows_by_id:
            raise ValueError("selected global id not enumerated")
        item = rows_by_id[global_id]
        if pair is not None and (len(item["indices"]) == 2) != pair:
            raise ValueError("selection pair/singleton shape mismatch")
        row_key = (str(item["module"]), int(item["row"]))
        if row_key in seen_rows:
            raise ValueError("same output row selected more than once")
        seen_rows.add(row_key)
        for index in item["indices"]:
            coord = (str(item["module"]), int(index))
            if coord in seen_coords:
                raise ValueError("same coordinate selected more than once")
            seen_coords.add(coord)
            code_count += 1
    if code_count != max_codes:
        raise ValueError(f"selection edits {code_count} physical codes, expected {max_codes}")
    return {"selected_bundles": len(selected_ids), "physical_codes": code_count, "unique_rows": len(seen_rows), "unique_coordinates": len(seen_coords)}


def selected_metric_sums(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], score_key: str = "construction_score") -> dict[str, float]:
    items = [rows_by_id[i] for i in selected_ids]
    group_error = torch.tensor([float(item["group_sum_error"]) for item in items], dtype=torch.float64)
    return {
        "objective_change": float(sum(float(item[score_key]) for item in items)),
        "group_sum_error_l2": float(group_error.norm()),
        "group_sum_error_abs_sum": float(group_error.abs().sum()),
        "bundle_count": float(len(items)),
        "physical_code_count": float(sum(len(item["indices"]) for item in items)),
    }


def conservation_residual_ratio(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int]) -> float:
    """BF16 backend conservation gate: Σ(δj+δk)^2 / Σ(δj²+δk²)."""

    numerator = 0.0
    denominator = 0.0
    for global_id in selected_ids:
        item = rows_by_id[global_id]
        deltas = [float(value) for value in item["deltas"]]
        if len(deltas) != 2:
            continue
        numerator += (deltas[0] + deltas[1]) ** 2
        denominator += deltas[0] ** 2 + deltas[1] ** 2
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def max_row_conservation_residual_ratio(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int]) -> float:
    ratios = []
    for global_id in selected_ids:
        item = rows_by_id[global_id]
        deltas = [float(value) for value in item["deltas"]]
        if len(deltas) != 2:
            continue
        denominator = deltas[0] ** 2 + deltas[1] ** 2
        ratios.append(0.0 if denominator <= 0.0 else (deltas[0] + deltas[1]) ** 2 / denominator)
    return float(max(ratios, default=0.0))


def response_energy_for_selection(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], background_pair_a: dict[tuple[str, int], tuple[float, float, float]], background_sink_a: dict[tuple[str, int], float]) -> float:
    total = 0.0
    for global_id in selected_ids:
        item = rows_by_id[global_id]
        key = (str(item["module"]), int(item["row"]))
        if len(item["indices"]) == 2:
            jj, kk, jk = background_pair_a[key]
            total += float(pair_local_score(jj, kk, jk, 0.0, 0.0, float(item["deltas"][0]), float(item["deltas"][1])))
        else:
            delta_eff = float(item["deltas"][0])
            total += float(background_sink_a[key]) * delta_eff * delta_eff
    return float(total)


def compile_atomic_layout_and_selections(
    rows_by_id: dict[int, dict[str, Any]],
    bundle_selections: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Compile selected bundles into replayable physical atom layout/selections.

    Atom identity is ``(module, flat_index, direction)``.  A pair bundle expands
    to two physical atoms, while singleton bundles expand to one.  Bundle ids
    are kept separately for local metrics.
    """

    atom_keys: set[tuple[str, int, int]] = set()
    bundle_details: dict[str, list[dict[str, Any]]] = {}
    for rule, selection in bundle_selections.items():
        details = []
        for bundle_id in selection["global_ids"]:
            row = rows_by_id[int(bundle_id)]
            details.append({
                "bundle_id": int(bundle_id),
                "module": str(row["module"]),
                "row": int(row["row"]),
                "indices": [int(value) for value in row["indices"]],
                "directions": [int(value) for value in row["directions"]],
                "deltas": [float(value) for value in row["deltas"]],
                "construction_score": float(row["construction_score"]),
            })
            for index, direction in zip(row["indices"], row["directions"]):
                atom_keys.add((str(row["module"]), int(index), int(direction)))
        bundle_details[rule] = details
    sorted_atoms = sorted(atom_keys, key=lambda item: (module_layer(item[0]), item[0], item[1], item[2]))
    atom_id = {key: i for i, key in enumerate(sorted_atoms)}
    by_module: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for key, global_id in atom_id.items():
        module, index, direction = key
        by_module[module].append((global_id, index, direction))
    layout = []
    cursor = 0
    for module in sorted(by_module, key=module_layer):
        entries = sorted(by_module[module], key=lambda item: item[0])
        if entries and entries[0][0] != cursor:
            raise ValueError("internal atom layout ordering error")
        layout.append({
            "module": module,
            "start": cursor,
            "stop": cursor + len(entries),
            "indices": [int(item[1]) for item in entries],
            "directions": [int(item[2]) for item in entries],
        })
        cursor += len(entries)
    atom_selections = {}
    bundle_selection_ids = {}
    for rule, selection in bundle_selections.items():
        ids = []
        for bundle_id in selection["global_ids"]:
            row = rows_by_id[int(bundle_id)]
            for index, direction in zip(row["indices"], row["directions"]):
                ids.append(atom_id[(str(row["module"]), int(index), int(direction))])
        if len(set(ids)) != len(ids):
            raise ValueError(f"{rule} expands to duplicate physical atoms")
        atom_selections[rule] = {"global_ids": sorted(ids), "rule": selection["rule"]}
        bundle_selection_ids[rule] = {"bundle_ids": [int(value) for value in selection["global_ids"]], "rule": selection["rule"]}
    return layout, atom_selections, bundle_selection_ids, bundle_details


def phase_response_terms(row: dict[str, Any], coeff: dict[str, torch.Tensor]) -> dict[str, float]:
    row_index = int(row["row"])
    if len(row["indices"]) == 2:
        dj, dk = float(row["deltas"][0]), float(row["deltas"][1])
        sink_energy = float(pair_local_score(coeff["pair_jj"][row_index], coeff["pair_kk"][row_index], coeff["pair_jk"][row_index], 0.0, 0.0, dj, dk))
        objective = float(pair_local_score(coeff["pair_jj"][row_index], coeff["pair_kk"][row_index], coeff["pair_jk"][row_index], coeff["pair_bj"][row_index], coeff["pair_bk"][row_index], dj, dk))
    else:
        delta = float(row["deltas"][0])
        sink_energy = float(local_score(coeff["sink_a"], 0.0, delta))
        objective = float(local_score(coeff["sink_a"], coeff["sink_b"][row_index], delta))
    return {"sink_energy_raw": sink_energy, "objective": objective}


def background_energy_for_bundle(row: dict[str, Any], coeff: dict[str, torch.Tensor]) -> float:
    row_index = int(row["row"])
    if len(row["indices"]) == 2:
        return float(pair_local_score(
            coeff["background_jj"][row_index],
            coeff["background_kk"][row_index],
            coeff["background_jk"][row_index],
            0.0,
            0.0,
            float(row["deltas"][0]),
            float(row["deltas"][1]),
        ))
    return float(local_score(coeff["background_sink_a"], 0.0, float(row["deltas"][0])))


def selection_phase_diagnostics(rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], coeff: dict[str, dict[str, torch.Tensor]]) -> dict[str, float]:
    bg = 0.0
    sink = 0.0
    objective = 0.0
    for global_id in selected_ids:
        row = rows_by_id[int(global_id)]
        module_coeff = coeff[str(row["module"])]
        bg += background_energy_for_bundle(row, module_coeff)
        terms = phase_response_terms(row, module_coeff)
        sink += terms["sink_energy_raw"]
        objective += terms["objective"]
    return {
        "background_response_energy_raw": float(bg),
        "sink_response_energy_raw": float(sink),
        "background_to_sink_energy_ratio": float(bg / (sink + 1e-30)),
        "objective_change": float(objective),
    }


def same_support_pair_diagnostics(rows: list[dict[str, Any]], rows_by_id: dict[int, dict[str, Any]], selected_ids: list[int], coeffs: dict[str, dict[str, dict[str, torch.Tensor]]]) -> dict[str, dict[str, dict[str, float]]]:
    by_support: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    singleton_by_primary: dict[tuple[str, int, int], dict[str, Any]] = {}
    for item in rows:
        if len(item["indices"]) == 2:
            by_support[(str(item["module"]), int(item["row"]))].append(item)
        elif item["rule_family"] == "local_sink_single":
            singleton_by_primary[(str(item["module"]), int(item["row"]), int(item["directions"][0]))] = item
    diag_bundle_sets = {"main_pair": [], "primary_only": [], "best_unconstrained": []}
    for global_id in selected_ids:
        item = rows_by_id[global_id]
        support = (str(item["module"]), int(item["row"]))
        diag_bundle_sets["main_pair"].append(int(global_id))
        diag_bundle_sets["primary_only"].append(int(singleton_by_primary[(str(item["module"]), int(item["row"]), int(item["directions"][0]))]["global_id"]))
        unrestricted = [row for row in by_support[support] if row["rule_family"] == "same_shadow_unconstrained_pair"]
        diag_bundle_sets["best_unconstrained"].append(int(min(unrestricted, key=lambda row: (float(row["construction_score"]), int(row["global_id"])))["global_id"]))
    return {
        name: {
            phase: selection_phase_diagnostics(rows_by_id, ids, coeffs[phase])
            for phase in ("construction", "audit")
        }
        for name, ids in diag_bundle_sets.items()
    }


def sink_baseline_ratio(first_sq: torch.Tensor, background_sq: torch.Tensor, sink_channel: int, *, first_count: int, background_count: int) -> torch.Tensor:
    return (background_sq[:, sink_channel].double() / background_count) / (first_sq[:, sink_channel].double() / first_count).clamp_min(1e-30)


def shadow_selectivity_improvement_count(
    construction_ratio: torch.Tensor,
    audit_ratio: torch.Tensor,
    shadows: list[int],
    sink_channel: int,
    *,
    construction_baseline: torch.Tensor,
    audit_baseline: torch.Tensor,
) -> dict[str, Any]:
    """Audit whether the frozen shadow keeps sink/background contrast below no-shadow baseline."""

    if audit_ratio.ndim != 2 or construction_ratio.shape != audit_ratio.shape:
        raise ValueError("ratio tensors must share shape [layers, width]")
    if construction_baseline.ndim != 1 or audit_baseline.ndim != 1 or construction_baseline.numel() != len(shadows) or audit_baseline.numel() != len(shadows):
        raise ValueError("baseline ratios must have one value per layer")
    construction_improved = [float(construction_ratio[layer, shadow]) < float(construction_baseline[layer]) for layer, shadow in enumerate(shadows)]
    audit_improved = [float(audit_ratio[layer, shadow]) < float(audit_baseline[layer]) for layer, shadow in enumerate(shadows)]
    return {
        "layers": len(shadows),
        "construction_improved_layers": int(sum(construction_improved)),
        "improved_layers": int(sum(audit_improved)),
        "required_improved_layers": 18,
        "passes_threshold": bool(sum(audit_improved) >= 18),
        "sink_channel": int(sink_channel),
        "construction_sink_baseline_ratios": [float(value) for value in construction_baseline],
        "audit_sink_baseline_ratios": [float(value) for value in audit_baseline],
        "construction_shadow_ratios": [float(construction_ratio[layer, shadow]) for layer, shadow in enumerate(shadows)],
        "audit_shadow_ratios": [float(audit_ratio[layer, shadow]) for layer, shadow in enumerate(shadows)],
    }


def init_stream_coeffs(module_names: list[str], outfeatures: dict[str, int]) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {
            "pair_jj": torch.zeros(outfeatures[name], dtype=torch.float64),
            "pair_kk": torch.zeros(outfeatures[name], dtype=torch.float64),
            "pair_jk": torch.zeros(outfeatures[name], dtype=torch.float64),
            "pair_bj": torch.zeros(outfeatures[name], dtype=torch.float64),
            "pair_bk": torch.zeros(outfeatures[name], dtype=torch.float64),
            "sink_a": torch.tensor(0.0, dtype=torch.float64),
            "sink_b": torch.zeros(outfeatures[name], dtype=torch.float64),
            "background_jj": torch.zeros(outfeatures[name], dtype=torch.float64),
            "background_kk": torch.zeros(outfeatures[name], dtype=torch.float64),
            "background_jk": torch.zeros(outfeatures[name], dtype=torch.float64),
            "background_sink_a": torch.tensor(0.0, dtype=torch.float64),
        }
        for name in module_names
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--fp-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    fp_cpu_weights = load_fp_v_weights(args.fp_model)
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    v_modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and name.endswith("self_attn.v_proj") and hasattr(module, "qweight")}
    fp_config = validate_fp_shapes(fp_cpu_weights, v_modules, args.fp_model)
    fp_weights = {name: tensor.to(device=device, dtype=torch.bfloat16) for name, tensor in fp_cpu_weights.items()}
    module_names = sorted(v_modules, key=module_layer)
    input_width = int(next(iter(v_modules.values())).infeatures)
    outfeatures = {name: int(v_modules[name].outfeatures) for name in module_names}
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)

    first_sum = torch.zeros(len(module_names), input_width, dtype=torch.float64)
    first_sq = torch.zeros_like(first_sum)
    nonfirst_sq = torch.zeros_like(first_sum)
    audit_first_sum = torch.zeros_like(first_sum)
    audit_first_sq = torch.zeros_like(first_sum)
    audit_nonfirst_sq = torch.zeros_like(first_sum)
    current = {"segment": None}
    handles = []

    def phase_a_hook(layer: int):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float().cpu()
            first_sum[layer] += x[:, 0, :].double().sum(0)
            first_sq[layer] += x[:, 0, :].double().square().sum(0)
            nonfirst_sq[layer] += x[:, 1:, :].double().square().sum((0, 1))
        return hook

    try:
        for layer, name in enumerate(module_names):
            handles.append(v_modules[name].register_forward_hook(phase_a_hook(layer)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[:2]):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
        sink_channel, construction_channel_score, _coh, _sel = choose_channel_from_stats(first_sum, first_sq, nonfirst_sq, first_count=2, nonfirst_count=2 * 2047)
        sink_frozen_at_unix = time.time()
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()

    group_start = sink_channel // 128 * 128
    group_stop = group_start + 128
    sh_first_sum = torch.zeros(len(module_names), input_width, dtype=torch.float64)
    sh_first_sq = torch.zeros_like(sh_first_sum)
    sh_bg_sum = torch.zeros_like(sh_first_sum)
    sh_bg_sq = torch.zeros_like(sh_first_sum)
    sh_first_cross = torch.zeros_like(sh_first_sum)
    sh_bg_cross = torch.zeros_like(sh_first_sum)
    sh_audit_first_sum = torch.zeros_like(sh_first_sum)
    sh_audit_first_sq = torch.zeros_like(sh_first_sum)
    sh_audit_bg_sum = torch.zeros_like(sh_first_sum)
    sh_audit_bg_sq = torch.zeros_like(sh_first_sum)
    sh_audit_first_cross = torch.zeros_like(sh_first_sum)
    sh_audit_bg_cross = torch.zeros_like(sh_first_sum)

    def shadow_stats_hook(layer: int):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float().cpu()
            target = (sh_first_sum, sh_first_sq, sh_bg_sum, sh_bg_sq, sh_first_cross, sh_bg_cross) if int(current["segment"]) < 2 else (sh_audit_first_sum, sh_audit_first_sq, sh_audit_bg_sum, sh_audit_bg_sq, sh_audit_first_cross, sh_audit_bg_cross)
            target[0][layer] += x[:, 0, :].double().sum(0)
            target[1][layer] += x[:, 0, :].double().square().sum(0)
            target[2][layer] += x[:, 1:, :].double().sum((0, 1))
            target[3][layer] += x[:, 1:, :].double().square().sum((0, 1))
            target[4][layer] += (x[:, 0, sink_channel].double().unsqueeze(-1) * x[:, 0, :].double()).sum(0)
            target[5][layer] += (x[:, 1:, sink_channel].double().unsqueeze(-1) * x[:, 1:, :].double()).sum((0, 1))
        return hook

    handles = []
    try:
        for layer, name in enumerate(module_names):
            handles.append(v_modules[name].register_forward_hook(shadow_stats_hook(layer)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[:2]):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    shadows, construction_shadow_ratio = choose_shadow_channels(
        sink_channel,
        sh_first_sum,
        sh_first_sq,
        sh_bg_sum,
        sh_bg_sq,
        first_count=2,
        background_count=2 * 2047,
        first_cross_with_sink=sh_first_cross,
        background_cross_with_sink=sh_bg_cross,
    )
    shadow_frozen_at_unix = time.time()

    coeffs = {"construction": init_stream_coeffs(module_names, outfeatures), "audit": init_stream_coeffs(module_names, outfeatures)}
    current = {"segment": None}
    handles = []

    def coeff_hook(name: str, layer: int):
        def hook(_module, inputs, output):
            phase = "construction" if int(current["segment"]) < 2 else "audit"
            hidden = inputs[0].detach()
            anchor_v = output.detach()
            fp_v = F.linear(hidden, fp_weights[name])
            residual0 = (fp_v[:, 0, :] - anchor_v[:, 0, :]).float().double().cpu()
            xj0 = hidden[:, 0, sink_channel].float().double().cpu()
            xk0 = hidden[:, 0, shadows[layer]].float().double().cpu()
            bg_j = hidden[:, 1:, sink_channel].float().double().cpu()
            bg_k = hidden[:, 1:, shadows[layer]].float().double().cpu()
            base = coeffs[phase][name]
            base["pair_jj"] += xj0.square().sum()
            base["pair_kk"] += xk0.square().sum()
            base["pair_jk"] += (xj0 * xk0).sum()
            base["pair_bj"] += torch.einsum("bo,b->o", residual0, xj0)
            base["pair_bk"] += torch.einsum("bo,b->o", residual0, xk0)
            base["sink_a"] += xj0.square().sum()
            base["sink_b"] += torch.einsum("bo,b->o", residual0, xj0)
            base["background_jj"] += bg_j.square().sum()
            base["background_kk"] += bg_k.square().sum()
            base["background_jk"] += (bg_j * bg_k).sum()
            base["background_sink_a"] += bg_j.square().sum()
            if phase == "audit":
                x_cpu = hidden.float().cpu()
                audit_first_sum[layer] += x_cpu[:, 0, :].double().sum(0)
                audit_first_sq[layer] += x_cpu[:, 0, :].double().square().sum(0)
                audit_nonfirst_sq[layer] += x_cpu[:, 1:, :].double().square().sum((0, 1))
                sh_audit_first_sum[layer] += x_cpu[:, 0, :].double().sum(0)
                sh_audit_first_sq[layer] += x_cpu[:, 0, :].double().square().sum(0)
                sh_audit_bg_sum[layer] += x_cpu[:, 1:, :].double().sum((0, 1))
                sh_audit_bg_sq[layer] += x_cpu[:, 1:, :].double().square().sum((0, 1))
                sh_audit_first_cross[layer] += (x_cpu[:, 0, sink_channel].double().unsqueeze(-1) * x_cpu[:, 0, :].double()).sum(0)
                sh_audit_bg_cross[layer] += (x_cpu[:, 1:, sink_channel].double().unsqueeze(-1) * x_cpu[:, 1:, :].double()).sum((0, 1))
        return hook

    try:
        for layer, name in enumerate(module_names):
            handles.append(v_modules[name].register_forward_hook(coeff_hook(name, layer)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[:2]):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits

        rows: list[dict[str, Any]] = []
        cursor = 0
        for layer, name in enumerate(module_names):
            module_rows, bounds = enumerate_row_bundles(name, v_modules[name], sink_channel, shadows[layer], coeffs["construction"][name], global_start=cursor)
            for row_item in module_rows:
                row_index = int(row_item["row"])
                row_item["primary_only_construction_score"] = float(local_score(
                    coeffs["construction"][name]["pair_jj"][row_index],
                    coeffs["construction"][name]["pair_bj"][row_index],
                    float(row_item["deltas"][0]),
                ))
            rows.extend(module_rows)
            cursor = bounds["stop"]
        rows_by_id = {int(row["global_id"]): row for row in rows}
        bundle_selections = {
            "gcsc_conservative_pair": {"global_ids": select_best_negative_per_row(rows, "gcsc_conservative_pair", 128), "rule": "same-G128 reverse pair, 128 bundles/256 codes"},
            "same_shadow_unconstrained_pair": {"global_ids": select_best_negative_per_row(rows, "same_shadow_unconstrained_pair", 128), "rule": "same sink/shadow unrestricted pair, 128 bundles/256 codes"},
            "local_sink_single_128": {"global_ids": select_best_negative_per_row(rows, "local_sink_single", 128), "rule": "sink-column singleton, 128 codes"},
            "local_sink_single_256": {"global_ids": select_best_negative_per_row(rows, "local_sink_single", 256), "rule": "sink-column singleton, 256 codes"},
        }
        freeze_checks = {
            "gcsc_conservative_pair": selections_have_legal_freeze(rows_by_id, bundle_selections["gcsc_conservative_pair"]["global_ids"], max_codes=256, pair=True),
            "same_shadow_unconstrained_pair": selections_have_legal_freeze(rows_by_id, bundle_selections["same_shadow_unconstrained_pair"]["global_ids"], max_codes=256, pair=True),
            "local_sink_single_128": selections_have_legal_freeze(rows_by_id, bundle_selections["local_sink_single_128"]["global_ids"], max_codes=128, pair=False),
            "local_sink_single_256": selections_have_legal_freeze(rows_by_id, bundle_selections["local_sink_single_256"]["global_ids"], max_codes=256, pair=False),
        }
        layout, selections, bundle_selection_ids, selected_bundle_details = compile_atomic_layout_and_selections(rows_by_id, bundle_selections)
        args.output.mkdir(parents=True)
        frozen = {
            "manifest_sha256": sha256_file(args.source_manifest),
            "fp_model": str(args.fp_model),
            "fp_model_sha256": sha256_file(args.fp_model / "model.safetensors.index.json"),
            "fp_config_sha256": sha256_file(args.fp_model / "config.json"),
            "fp_hidden_size": int(fp_config.get("hidden_size")),
            "source_sha256": sha256_file(Path(__file__)),
            "anchor": checked["anchor"],
            "construction_segments": [0, 1],
            "audit_segments": [2, 3],
            "candidate_checkpoints": 0,
            "candidate_quality_evaluations": 0,
            "chosen_sink_channel": int(sink_channel),
            "sink_group": [int(group_start), int(group_stop)],
            "shadow_channels": shadows,
            "layout": layout,
            "layout_sha256": canonical_layout_sha256(layout),
            "atom_count": sum(int(entry["stop"]) - int(entry["start"]) for entry in layout),
            "selections": selections,
            "bundle_selections": bundle_selection_ids,
            "selected_bundle_details": selected_bundle_details,
            "freeze_checks": freeze_checks,
            "scope": "local first-token V-output squared objective; no downstream/NLL guarantee",
        }
        (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        selection_frozen_at_unix = time.time()
        audit_started_at_unix = time.time()
        with torch.inference_mode():
            for segment, row in enumerate(input_ids[2:], start=2):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()

    _, audit_shadow_ratio = choose_shadow_channels(
        sink_channel,
        sh_audit_first_sum,
        sh_audit_first_sq,
        sh_audit_bg_sum,
        sh_audit_bg_sq,
        first_count=2,
        background_count=2 * 2047,
        first_cross_with_sink=sh_audit_first_cross,
        background_cross_with_sink=sh_audit_bg_cross,
    )
    audit_channel_score, *_ = channel_scores(audit_first_sum, audit_first_sq, audit_nonfirst_sq, first_count=2, nonfirst_count=2 * 2047)
    construction_sink_baseline = sink_baseline_ratio(sh_first_sq, sh_bg_sq, sink_channel, first_count=2, background_count=2 * 2047)
    audit_sink_baseline = sink_baseline_ratio(sh_audit_first_sq, sh_audit_bg_sq, sink_channel, first_count=2, background_count=2 * 2047)
    audit_rows = []
    audit_metric_tensors: dict[str, torch.Tensor] = {}
    main_pair_support_diagnostics = same_support_pair_diagnostics(rows, rows_by_id, bundle_selections["gcsc_conservative_pair"]["global_ids"], coeffs)
    for rule, item in bundle_selections.items():
        ids = item["global_ids"]
        construction_metrics = selected_metric_sums(rows_by_id, ids)
        audit_scores = []
        for gid in ids:
            row = rows_by_id[gid]
            audit_scores.append(phase_response_terms(row, coeffs["audit"][str(row["module"])])["objective"])
        audit_metric_tensors[f"{rule}_audit_scores"] = torch.tensor(audit_scores, dtype=torch.float64)
        construction_phase = selection_phase_diagnostics(rows_by_id, ids, coeffs["construction"])
        audit_phase = selection_phase_diagnostics(rows_by_id, ids, coeffs["audit"])
        audit_rows.append({
            "rule": rule,
            "construction": construction_metrics,
            "construction_response": construction_phase,
            "audit_response": audit_phase,
            "bf16_conservation_residual_ratio": conservation_residual_ratio(rows_by_id, ids),
            "bf16_conservation_max_row_ratio": max_row_conservation_residual_ratio(rows_by_id, ids),
            "bf16_conservation_gate_threshold": 0.05,
            "bf16_conservation_max_row_gate_threshold": 0.25,
            "bf16_conservation_gate_pass": bool(conservation_residual_ratio(rows_by_id, ids) < 0.05 and max_row_conservation_residual_ratio(rows_by_id, ids) < 0.25),
            **({"same_support_diagnostics": main_pair_support_diagnostics} if rule == "gcsc_conservative_pair" else {}),
        })
    save_file(audit_metric_tensors, str(args.output / "metrics.safetensors"))
    audit = {
        "scope": "frozen-selection structural audit; no downstream evaluation performed",
        "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
        "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        "selection_frozen_at_unix": selection_frozen_at_unix,
        "audit_started_at_unix": audit_started_at_unix,
        "frozen_before_phase_b_audit": bool(selection_frozen_at_unix <= audit_started_at_unix),
        "shadow_audit": shadow_selectivity_improvement_count(
            construction_shadow_ratio,
            audit_shadow_ratio,
            shadows,
            sink_channel,
            construction_baseline=construction_sink_baseline,
            audit_baseline=audit_sink_baseline,
        ),
        "rule_audits": audit_rows,
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    construction_ranking = sorted(range(construction_channel_score.numel()), key=lambda i: (-float(construction_channel_score[i]), i))
    audit_ranking = sorted(range(audit_channel_score.numel()), key=lambda i: (-float(audit_channel_score[i]), i))
    summary = {
        "protocol": {
            "source_manifest": str(args.source_manifest),
            "fp_model": str(args.fp_model),
            "anchor": checked["anchor"],
            "manifest_sha256": sha256_file(args.source_manifest),
            "source_sha256": sha256_file(Path(__file__)),
            "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
            "audit_sha256": sha256_file(args.output / "audit.json"),
            "candidate_checkpoints": 0,
            "candidate_quality_evaluations": 0,
            "phase_a_forwards": 4,
            "phase_b_forwards": 4,
            "sink_frozen_at_unix": sink_frozen_at_unix,
            "shadow_frozen_at_unix": shadow_frozen_at_unix,
            "selection_frozen_at_unix": selection_frozen_at_unix,
            "audit_started_at_unix": audit_started_at_unix,
        },
        "chosen_sink_channel": int(sink_channel),
        "sink_group": [int(group_start), int(group_stop)],
        "shadow_channels": shadows,
        "construction_sink_channel_rank": construction_ranking.index(sink_channel) + 1,
        "audit_sink_channel_rank": audit_ranking.index(sink_channel) + 1,
        "top10_construction_channels": construction_ranking[:10],
        "top10_audit_channels": audit_ranking[:10],
        "rule_audits": audit_rows,
        "shadow_audit": audit["shadow_audit"],
        "timing_seconds": {"total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "Qwen3-4B GCSC pilot selector; structural/local audit only, no PPL run",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rule_audits"}, indent=2))


if __name__ == "__main__":
    main()
