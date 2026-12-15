#!/usr/bin/env python3
"""Run pure CPU PCQR-V13 suffix-JVP Gate-B synthetic validation."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    build_gauss_newton_pair_selection,
    build_pair_gate_manifest,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v13_suffix_jvp import (
    CLAIM_BOUNDARY,
    build_suffix_jvp_certificate,
    default_toy_suffix_parameters,
    manifest_hash_from_parts,
    tensor_to_rows,
    tensors_to_probability_rows,
    toy_model_hash,
    toy_suffix_forward,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"suffix-jvp-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"suffix-jvp-runner-fold-{index}".encode()).hexdigest() for index in range(3))
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_v13_suffix_jvp_gate_b")
SOURCE_BINDING_LABEL = "pcqr_v13_suffix_jvp_gate_b_source_manifest_v1"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_code_output_root(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    code_root = Path("code").resolve()
    if resolved != code_root and code_root not in resolved.parents:
        raise ValueError(f"--output-dir must resolve under {code_root}")
    return resolved


def _timestamp_dir(output_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    target = output_root / stamp
    target.mkdir(parents=True, exist_ok=False)
    return target


def _hidden() -> torch.Tensor:
    return torch.tensor([[0.2, -0.1, 0.3, 0.5], [-0.4, 0.1, 0.0, 0.2]], dtype=torch.float64)


def _tangent(scale: float = 1.0) -> torch.Tensor:
    return scale * torch.tensor([[0.05, -0.02, 0.01, 0.04], [-0.03, 0.02, 0.06, -0.01]], dtype=torch.float64)


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"suffix-route-{name}"), projected_step_hash=_sha(f"suffix-step-{name}"))
        for name in MODULES
    )


def _all_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((lhs, rhs) for left, lhs in enumerate(MODULES) for rhs in MODULES[left + 1 :])


def _additive_control_selection(gn_certificate: Any) -> tuple[tuple[str, str], float]:
    eligible = []
    for pair in gn_certificate.pair_universe:
        if not pair.first_order_eligible:
            continue
        fold_scores = [
            fold.first_order_delta + fold.lhs_self_energy + fold.rhs_self_energy
            for fold in pair.fold_scores
        ]
        mean_score = math.fsum(fold_scores) / len(fold_scores)
        eligible.append((mean_score, pair.pair_modules))
    if not eligible:
        raise RuntimeError("additive control has no eligible pair")
    score, pair_modules = min(eligible, key=lambda item: (item[0], item[1]))
    return pair_modules, score


def _folds_from_responses(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    probability_rows: tuple[tuple[float, ...], ...],
    response_rows_by_module: dict[str, tuple[tuple[float, ...], ...]],
    terminal_by_module: dict[str, float],
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows = []
        for fold in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    probability_rows=probability_rows,
                    response_rows=response_rows_by_module[route.module_name],
                    reconstruction_first_order_delta=999.0,
                    terminal_first_order_delta=terminal_by_module[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _run_validation(source_hashes: dict[str, str]) -> dict[str, Any]:
    start = time.perf_counter()
    params = default_toy_suffix_parameters()
    model_hash = toy_model_hash(params)
    source_manifest_hash = _canonical_hash(source_hashes)
    source_hash = manifest_hash_from_parts(
        {
            "binding": SOURCE_BINDING_LABEL,
            "claim": CLAIM_BOUNDARY,
            "source_manifest_hash": source_manifest_hash,
        }
    )
    suffix_fn = lambda hidden: toy_suffix_forward(params, hidden)
    logits_a, response_a, certificate_a = build_suffix_jvp_certificate(
        suffix_fn,
        primal_hidden=_hidden(),
        tangent=_tangent(1.0),
        source_hash=source_hash,
        model_hash=model_hash,
    )
    logits_b, response_b, certificate_b = build_suffix_jvp_certificate(
        suffix_fn,
        primal_hidden=_hidden(),
        tangent=-_tangent(1.0),
        source_hash=source_hash,
        model_hash=model_hash,
    )
    hook_source_hash = manifest_hash_from_parts(
        {
            "binding": SOURCE_BINDING_LABEL,
            "hook": "residual_stream_tangent_injection",
            "source_manifest_hash": source_manifest_hash,
        }
    )
    _hook_logits, _hook_response, hook_certificate = build_suffix_jvp_certificate(
        suffix_fn,
        primal_hidden=_hidden(),
        tangent=torch.tensor([[0.01, -0.03, 0.02, 0.00], [0.04, 0.00, -0.02, 0.01]], dtype=torch.float64),
        source_hash=hook_source_hash,
        model_hash=model_hash,
    )
    if not torch.equal(logits_a, logits_b):
        raise RuntimeError("opposite tangents should share primal logits in the deterministic toy suffix")
    probability_rows = tensors_to_probability_rows(logits_a)
    routes = _routes()
    manifest = build_pair_gate_manifest(module_order=MODULES, eligible_pairs=_all_pairs(), source_manifest_hash=_sha("suffix-first-order-gate"))
    zero_rows = tuple(tuple(0.0 for _ in row) for row in probability_rows)
    response_rows = {name: zero_rows for name in MODULES}
    response_rows["m0"] = tensor_to_rows(response_a)
    response_rows["m1"] = tensor_to_rows(response_b)
    terminal = {name: -0.02 for name in MODULES}
    # The additive self-energy control prefers the zero-response pair m2/m3.
    # The genuine negative cross term between opposite suffix JVPs cancels the
    # two self energies and changes the GNPIR decision to m0/m1.
    terminal.update({"m0": -0.02005, "m1": -0.02005})
    folds = _folds_from_responses(routes, probability_rows=probability_rows, response_rows_by_module=response_rows, terminal_by_module=terminal)
    route_hash = route_identity_universe_hash(routes)
    response_manifest_hash = fold_response_manifest_hash(folds)
    gn_certificate = build_gauss_newton_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        pair_gate_manifest=manifest,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_manifest_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=manifest.manifest_hash,
    )
    pair_m0_m1 = next(pair for pair in gn_certificate.pair_universe if pair.pair_modules == ("m0", "m1"))
    if pair_m0_m1.fold_scores[0].cross_bilinear >= 0:
        raise RuntimeError("expected opposite suffix-JVP responses to produce a negative GN cross term")
    additive_pair, additive_score = _additive_control_selection(gn_certificate)
    if additive_pair != ("m2", "m3"):
        raise RuntimeError(f"unexpected additive-control pair: {additive_pair}")
    if gn_certificate.selected_pair is None or gn_certificate.selected_pair.pair_modules != ("m0", "m1"):
        raise RuntimeError("real suffix-JVP cross term did not change the selected pair to m0/m1")
    wall = time.perf_counter() - start
    return {
        "claim_boundary": CLAIM_BOUNDARY,
        "gate_scope": "CPU float64 source/algebra validation; not a real-model quality result",
        "wall_seconds": wall,
        "certificates": {
            "suffix_jvp_a": dataclasses.asdict(certificate_a),
            "suffix_jvp_b": dataclasses.asdict(certificate_b),
            "hook_scalar_injection": dataclasses.asdict(hook_certificate),
            "gn_pair_selection": dataclasses.asdict(gn_certificate),
        },
        "hashes": {
            "source_hash": source_hash,
            "hook_source_hash": hook_source_hash,
            "model_hash": model_hash,
            "source_manifest_hash": source_manifest_hash,
            "route_identity_universe_hash": route_hash,
            "fold_response_manifest_hash": response_manifest_hash,
            "pair_gate_manifest_hash": manifest.manifest_hash,
        },
        "costs": {
            "gpu_calls": 0,
            "checkpoint_bytes": 0,
            "pretrained_model_calls": 0,
            "materialization_calls": 0,
            "suffix_jvp_calls": certificate_a.jvp_calls + certificate_b.jvp_calls + hook_certificate.jvp_calls,
            "suffix_forward_calls": certificate_a.forward_calls + certificate_b.forward_calls + hook_certificate.forward_calls,
            "suffix_function_invocations": (
                certificate_a.jvp_calls
                + certificate_b.jvp_calls
                + hook_certificate.jvp_calls
                + certificate_a.forward_calls
                + certificate_b.forward_calls
                + hook_certificate.forward_calls
            ),
            "memory_bytes_approx": certificate_a.memory_bytes_approx + certificate_b.memory_bytes_approx + hook_certificate.memory_bytes_approx,
        },
        "probability_rows": probability_rows,
        "gn_pair_m0_m1_mean_surrogate": pair_m0_m1.mean_gn_surrogate,
        "gn_pair_m0_m1_cross_bilinear_fold0": pair_m0_m1.fold_scores[0].cross_bilinear,
        "additive_control_selected_pair": additive_pair,
        "additive_control_selected_score": additive_score,
        "gnpir_selected_pair": gn_certificate.selected_pair.pair_modules,
        "selection_changed_by_cross_term": additive_pair != gn_certificate.selected_pair.pair_modules,
    }


def _build_result() -> dict[str, Any]:
    source_paths = {
        "runner": Path(__file__).resolve(),
        "suffix_jvp": Path(__file__).resolve().with_name("pcqr_v13_suffix_jvp.py"),
        "gnpir_router": Path(__file__).resolve().with_name("pcqr_v13_gauss_newton_pair_router.py"),
    }
    source_hashes = {name: _source_sha256(path) for name, path in source_paths.items()}
    result = {
        "runner": "pcqr_v13_suffix_jvp_gate_b_cpu_synthetic",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_hashes": source_hashes,
        "source_manifest_hash": _canonical_hash(source_hashes),
        "result": _run_validation(source_hashes),
        "self_hash": "",
    }
    result["self_hash"] = _canonical_hash(result)
    return result


def _write_result(result: dict[str, Any], output_root: Path) -> Path:
    target_dir = _timestamp_dir(output_root)
    result_path = target_dir / "result.json"
    result_path.write_bytes(_canonical_json_bytes(result) + b"\n")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure CPU PCQR-V13 suffix-JVP Gate-B validation.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root; must resolve under code/.")
    args = parser.parse_args()
    output_root = _ensure_code_output_root(args.output_dir)
    result = _build_result()
    path = _write_result(result, output_root)
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
