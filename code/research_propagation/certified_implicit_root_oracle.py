"""Pure CPU core for CIRO-V2 certified implicit root routing.

This module implements the mathematical core from
``report/certified_implicit_root_oracle_proposal_v2_20260915-191638.md``.
It is deliberately independent of GPU runners: callers provide already
computed two-fold row terms, and the core returns deterministic row/group
oracles plus global top-B certificates.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Any, Mapping, Sequence

import torch


PROTOCOL = "certified_implicit_root_oracle_v2"


def json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Endpoint:
    """One legal unit endpoint within a row/group and actual BF16 delta bucket."""

    local_col: int
    code: int
    delta: float
    term0: float
    term1: float
    stable_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_col": self.local_col,
            "code": self.code,
            "delta": self.delta,
            "term0": self.term0,
            "term1": self.term1,
            "stable_id": self.stable_id,
        }


@dataclass(frozen=True)
class RootPair:
    """Best implicit root transport for one row/group or row."""

    id: str
    module: str
    row: int
    group: int
    receiver_col: int
    supplier_col: int
    delta: float
    fold_linear: tuple[float, float]
    robust_cost: float
    mean_cost: float
    stable_pair_id: str
    conflict_keys: tuple[str, ...] = ()

    def lex_key(self) -> tuple[float, float, str]:
        return (self.robust_cost, self.mean_cost, self.stable_pair_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "module": self.module,
            "row": self.row,
            "group": self.group,
            "receiver_col": self.receiver_col,
            "supplier_col": self.supplier_col,
            "delta": self.delta,
            "fold_linear": list(self.fold_linear),
            "robust_cost": self.robust_cost,
            "mean_cost": self.mean_cost,
            "stable_pair_id": self.stable_pair_id,
            "conflict_keys": list(self.conflict_keys),
        }


@dataclass(frozen=True)
class RouteReceipt:
    """Certificate and accounting for global top-B row-root routing."""

    protocol: str
    budget: int
    row_root_count: int
    selected_count: int
    selected_U: float
    selected_fold_sums: tuple[float, float]
    threshold_B: tuple[float, float, str] | None
    threshold_B_plus_1: tuple[float, float, str] | None
    exact_top_b_claimed: bool
    exact_top_b_reason: str
    cross_row_conflicts_present: bool
    materialized_pairs: int
    selected_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "budget": self.budget,
            "row_root_count": self.row_root_count,
            "selected_count": self.selected_count,
            "selected_U": self.selected_U,
            "selected_fold_sums": list(self.selected_fold_sums),
            "threshold_B": list(self.threshold_B) if self.threshold_B is not None else None,
            "threshold_B_plus_1": list(self.threshold_B_plus_1) if self.threshold_B_plus_1 is not None else None,
            "exact_top_b_claimed": self.exact_top_b_claimed,
            "exact_top_b_reason": self.exact_top_b_reason,
            "cross_row_conflicts_present": self.cross_row_conflicts_present,
            "materialized_pairs": self.materialized_pairs,
            "selected_ids_sha256": self.selected_ids_sha256,
        }


def two_fold_terms_from_tensors(gradients: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
    """Return per-sample/fold terms ``G_f^T X_f`` without mixing batch lanes.

    Parameters are shaped ``gradients=[B,T,out]`` and ``activations=[B,T,in]``.
    The result is ``[B,out,in]``.  The CIRO-V2 two-fold route expects ``B=2``,
    but this helper intentionally supports any batch size for unit tests.
    """

    if gradients.ndim != 3 or activations.ndim != 3:
        raise ValueError("gradients and activations must be rank-3 tensors")
    if gradients.shape[0] != activations.shape[0] or gradients.shape[1] != activations.shape[1]:
        raise ValueError("gradients and activations must share batch and token dimensions")
    if not torch.isfinite(gradients).all() or not torch.isfinite(activations).all():
        raise ValueError("gradients and activations must be finite")
    return torch.einsum("bto,bti->boi", gradients.float(), activations.float())


ScalarLike = Any


def _scalar_at(value: ScalarLike, index: int, count: int, *, label: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.ndim == 0:
        scalar = tensor.reshape(())
    else:
        flat = tensor.reshape(-1)
        if flat.numel() != count:
            raise ValueError(f"{label} must be scalar or match code length")
        scalar = flat[index].reshape(())
    if label == "scale" and not scalar.is_floating_point():
        scalar = scalar.float()
    return scalar


def _bf16_code_value(scale: ScalarLike, zero: ScalarLike, code: int) -> float:
    """Mirror the packed QLinear path: native scale dtype multiply, then BF16 cast."""

    scale_tensor = torch.as_tensor(scale).detach().cpu().reshape(())
    if not scale_tensor.is_floating_point():
        scale_tensor = scale_tensor.float()
    zero_tensor = torch.as_tensor(zero).detach().cpu().reshape(()).to(scale_tensor.dtype)
    code_tensor = torch.tensor(int(code), dtype=scale_tensor.dtype)
    return float((scale_tensor * (code_tensor - zero_tensor)).to(torch.bfloat16).float())


def _actual_delta(*, code: int, scale: ScalarLike, zero: ScalarLike, direction: int) -> float:
    if direction not in (-1, 1):
        raise ValueError("direction must be +/-1")
    moved = int(code) + int(direction)
    if moved < 0 or moved > 7:
        raise ValueError("post-move code violates W3 box")
    delta = _bf16_code_value(scale, zero, moved) - _bf16_code_value(scale, zero, code)
    if not math.isfinite(delta):
        raise ValueError("actual BF16 delta must be finite")
    return delta


def _legacy_transport_id(module: str, row: int, group: int, receiver_col: int, supplier_col: int) -> str:
    return f"{module}|r{row:05d}|g{group:04d}|recv{receiver_col:06d}|send{supplier_col:06d}"


def _delta_bits(delta: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', float(delta)))[0]:016x}"


def _stable_pair_id(module: str, row: int, group: int, delta: float, receiver_col: int, supplier_col: int) -> str:
    return (
        f"{module}|r{row:05d}|g{group:04d}|d{_delta_bits(delta)}"
        f"|recv{receiver_col:06d}|send{supplier_col:06d}"
    )


def _endpoint_id(module: str, row: int, group: int, col: int) -> str:
    return f"{module}|r{row:05d}|g{group:04d}|col{col:06d}"


def _root_pair(
    *,
    module: str,
    row: int,
    group: int,
    receiver: Endpoint,
    supplier: Endpoint,
    delta: float,
    conflict_keys: Sequence[str] = (),
) -> RootPair:
    fold0 = float(delta * receiver.term0 - delta * supplier.term0)
    fold1 = float(delta * receiver.term1 - delta * supplier.term1)
    legacy_id = _legacy_transport_id(module, row, group, receiver.local_col, supplier.local_col)
    stable_id = _stable_pair_id(module, row, group, delta, receiver.local_col, supplier.local_col)
    return RootPair(
        id=legacy_id,
        module=module,
        row=row,
        group=group,
        receiver_col=receiver.local_col,
        supplier_col=supplier.local_col,
        delta=float(delta),
        fold_linear=(fold0, fold1),
        robust_cost=max(fold0, fold1),
        mean_cost=(fold0 + fold1) / 2.0,
        stable_pair_id=stable_id,
        conflict_keys=tuple(str(item) for item in conflict_keys),
    )


def _select_not_self(candidates: Sequence[Endpoint], receiver: Endpoint) -> Endpoint | None:
    for supplier in candidates:
        if supplier.local_col != receiver.local_col:
            return supplier
    return None


def _prefix_top2(suppliers_sorted: Sequence[Endpoint], delta: float) -> tuple[tuple[Endpoint, ...], ...]:
    result: list[tuple[Endpoint, ...]] = []
    best: list[tuple[tuple[float, float, int], Endpoint]] = []
    for supplier in suppliers_sorted:
        b1 = -float(delta) * supplier.term0
        b2 = -float(delta) * supplier.term1
        key = (b2, b1 + b2, supplier.local_col)
        best = _insert_top2(best, key, supplier)
        result.append(tuple(endpoint for _key, endpoint in best))
    return tuple(result)


def _suffix_top2(suppliers_sorted: Sequence[Endpoint], delta: float) -> tuple[tuple[Endpoint, ...], ...]:
    result: list[tuple[Endpoint, ...] | None] = [None for _ in suppliers_sorted]
    best: list[tuple[tuple[float, float, int], Endpoint]] = []
    for idx in range(len(suppliers_sorted) - 1, -1, -1):
        supplier = suppliers_sorted[idx]
        b1 = -float(delta) * supplier.term0
        b2 = -float(delta) * supplier.term1
        key = (b1, b1 + b2, supplier.local_col)
        best = _insert_top2(best, key, supplier)
        result[idx] = tuple(endpoint for _key, endpoint in best)
    return tuple(item or () for item in result)


def _insert_top2(
    best: Sequence[tuple[tuple[float, float, int], Endpoint]],
    key: tuple[float, float, int],
    supplier: Endpoint,
) -> list[tuple[tuple[float, float, int], Endpoint]]:
    by_col: dict[int, tuple[tuple[float, float, int], Endpoint]] = {endpoint.local_col: (old_key, endpoint) for old_key, endpoint in best}
    if supplier.local_col not in by_col or key < by_col[supplier.local_col][0]:
        by_col[supplier.local_col] = (key, supplier)
    return sorted(by_col.values(), key=lambda item: item[0])[:2]


def best_pair_for_receiver_bucket(
    *,
    module: str,
    row: int,
    group: int,
    receiver: Endpoint,
    suppliers_sorted: Sequence[Endpoint],
    z_values: Sequence[float],
    prefix: Sequence[Sequence[Endpoint]],
    suffix: Sequence[Sequence[Endpoint]],
    strict_safe: bool = True,
    conflict_keys: Sequence[str] = (),
) -> RootPair | None:
    """Exact best supplier for one receiver in a fixed nonzero delta bucket."""

    _validate_endpoint(receiver, label="receiver")
    _validate_unique_endpoints(suppliers_sorted, label="suppliers")
    if not (len(suppliers_sorted) == len(z_values) == len(prefix) == len(suffix)):
        raise ValueError("supplier index arrays must have matching lengths")
    if any(not math.isfinite(float(value)) for value in z_values):
        raise ValueError("supplier z_values must be finite")
    delta = float(receiver.delta)
    x = delta * receiver.term0 - delta * receiver.term1
    split = bisect_right(z_values, -x)
    candidates: list[RootPair] = []
    if split > 0:
        supplier = _select_not_self(prefix[split - 1], receiver)
        if supplier is not None:
            candidates.append(
                _root_pair(module=module, row=row, group=group, receiver=receiver, supplier=supplier, delta=delta, conflict_keys=conflict_keys)
            )
    if split < len(suppliers_sorted):
        supplier = _select_not_self(suffix[split], receiver)
        if supplier is not None:
            candidates.append(
                _root_pair(module=module, row=row, group=group, receiver=receiver, supplier=supplier, delta=delta, conflict_keys=conflict_keys)
            )
    if strict_safe:
        candidates = [candidate for candidate in candidates if candidate.fold_linear[0] < 0.0 and candidate.fold_linear[1] < 0.0]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item.lex_key())


def best_pair_for_bucket(
    *,
    module: str,
    row: int,
    group: int,
    receivers: Sequence[Endpoint],
    suppliers: Sequence[Endpoint],
    strict_safe: bool = True,
    conflict_keys: Sequence[str] = (),
) -> tuple[RootPair | None, dict[str, int]]:
    """Exact best pair in a fixed row/group/BF16 delta bucket."""

    if not receivers or not suppliers:
        return None, {"sorts": 0, "queries": 0}
    _validate_unique_endpoints(receivers, label="receivers")
    _validate_unique_endpoints(suppliers, label="suppliers")
    delta = float(receivers[0].delta)
    if delta == 0.0 or not math.isfinite(delta):
        raise ValueError("bucket delta must be finite and nonzero")
    if any(endpoint.delta != delta for endpoint in receivers):
        raise ValueError("all receivers must share one delta")
    if any(endpoint.delta != -delta for endpoint in suppliers):
        raise ValueError("all suppliers must have opposite delta")
    suppliers_sorted = tuple(sorted(suppliers, key=lambda endpoint: (-delta * endpoint.term0 - (-delta * endpoint.term1), endpoint.local_col)))
    z_values = tuple(-delta * endpoint.term0 - (-delta * endpoint.term1) for endpoint in suppliers_sorted)
    prefix = _prefix_top2(suppliers_sorted, delta)
    suffix = _suffix_top2(suppliers_sorted, delta)
    best: RootPair | None = None
    for receiver in sorted(receivers, key=lambda endpoint: endpoint.local_col):
        candidate = best_pair_for_receiver_bucket(
            module=module,
            row=row,
            group=group,
            receiver=receiver,
            suppliers_sorted=suppliers_sorted,
            z_values=z_values,
            prefix=prefix,
            suffix=suffix,
            strict_safe=strict_safe,
            conflict_keys=conflict_keys,
        )
        if candidate is not None and (best is None or candidate.lex_key() < best.lex_key()):
            best = candidate
    return best, {"sorts": 1, "queries": len(receivers)}


def exact_row_group_oracle(
    *,
    module: str,
    row: int,
    group: int,
    codes: Sequence[int],
    scales: ScalarLike,
    zeros: ScalarLike,
    fold_terms: tuple[Sequence[float], Sequence[float]],
    group_start_col: int = 0,
    strict_safe: bool = True,
    extra_conflict_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the exact implicit root oracle for one row/group.

    ``codes``, ``scales``, ``zeros`` and each fold term sequence are local to a
    single group.  Columns in returned pairs are absolute columns
    ``group_start_col + local_col``.
    """

    n = len(codes)
    if n == 0:
        raise ValueError("group must contain at least one code")
    term0, term1 = fold_terms
    if len(term0) != n or len(term1) != n:
        raise ValueError("fold terms must match code length")
    scales_seq = [_scalar_at(scales, idx, n, label="scale") for idx in range(n)]
    zeros_seq = [_scalar_at(zeros, idx, n, label="zero") for idx in range(n)]

    receivers_by_delta: dict[float, list[Endpoint]] = {}
    suppliers_by_delta: dict[float, list[Endpoint]] = {}
    stats = {
        "visited_endpoints": 0,
        "receiver_endpoints": 0,
        "supplier_endpoints": 0,
        "rejected_box": 0,
        "rejected_zero_delta": 0,
        "rejected_nonfinite": 0,
        "buckets": 0,
        "sorts": 0,
        "queries": 0,
        "materialized_pairs": 0,
    }
    for local, raw_code in enumerate(codes):
        code = int(raw_code)
        if code != raw_code:
            raise ValueError("codes must be integers")
        absolute_col = group_start_col + local
        stats["visited_endpoints"] += 2
        local_term0 = float(term0[local])
        local_term1 = float(term1[local])
        if not math.isfinite(local_term0) or not math.isfinite(local_term1):
            stats["rejected_nonfinite"] += 2
            continue
        for direction, target in ((1, receivers_by_delta), (-1, suppliers_by_delta)):
            if direction == 1 and code >= 7:
                stats["rejected_box"] += 1
                continue
            if direction == -1 and code <= 0:
                stats["rejected_box"] += 1
                continue
            try:
                delta = _actual_delta(code=code, scale=scales_seq[local], zero=zeros_seq[local], direction=direction)
            except ValueError:
                stats["rejected_nonfinite"] += 1
                continue
            if not math.isfinite(delta):
                stats["rejected_nonfinite"] += 1
                continue
            if delta == 0.0:
                stats["rejected_zero_delta"] += 1
                continue
            endpoint = Endpoint(
                local_col=absolute_col,
                code=code,
                delta=delta,
                term0=local_term0,
                term1=local_term1,
                stable_id=_endpoint_id(module, row, group, absolute_col),
            )
            target.setdefault(delta, []).append(endpoint)
            if direction == 1:
                stats["receiver_endpoints"] += 1
            else:
                stats["supplier_endpoints"] += 1

    best: RootPair | None = None
    for delta, receivers in sorted(receivers_by_delta.items(), key=lambda item: item[0]):
        suppliers = suppliers_by_delta.get(-delta, [])
        if not suppliers:
            continue
        stats["buckets"] += 1
        candidate, bucket_stats = best_pair_for_bucket(
            module=module,
            row=row,
            group=group,
            receivers=receivers,
            suppliers=suppliers,
            strict_safe=strict_safe,
            conflict_keys=extra_conflict_keys,
        )
        stats["sorts"] += bucket_stats["sorts"]
        stats["queries"] += bucket_stats["queries"]
        if candidate is not None and (best is None or candidate.lex_key() < best.lex_key()):
            best = candidate
    return {"best": best, "stats": stats}


def exact_row_oracle(row_group_results: Sequence[RootPair | Mapping[str, Any] | None]) -> RootPair | None:
    """Return the best root across groups/delta buckets for one module row."""

    candidates: list[RootPair] = []
    for item in row_group_results:
        if item is None:
            continue
        if isinstance(item, RootPair):
            candidates.append(item)
        elif isinstance(item, Mapping):
            best = item.get("best")
            if isinstance(best, RootPair):
                candidates.append(best)
    if not candidates:
        return None
    row_keys = {(candidate.module, candidate.row) for candidate in candidates}
    if len(row_keys) != 1:
        raise ValueError("row oracle candidates must share one (module,row)")
    return min(candidates, key=lambda item: item.lex_key())


def global_top_b_row_roots(
    row_roots: Sequence[RootPair],
    *,
    budget: int,
    reject_cross_row_conflicts: bool = True,
) -> dict[str, Any]:
    """Select global lexicographic top-B row roots and emit a certificate."""

    if int(budget) != budget or int(budget) <= 0:
        raise ValueError("budget must be a positive integer")
    budget = int(budget)
    _validate_row_roots(row_roots)
    ordered = sorted(row_roots, key=lambda item: item.lex_key())
    if len(ordered) < budget:
        raise ValueError("not enough row roots to fill exact budget")
    row_keys = [(item.module, item.row) for item in ordered]
    if len(row_keys) != len(set(row_keys)):
        raise ValueError("row_roots must contain at most one root per module row")
    cross_row_conflicts = _cross_row_conflicts_present(ordered)
    if cross_row_conflicts and reject_cross_row_conflicts:
        raise ValueError("extra cross-row conflicts present; exact top-B claim is invalid")
    selected = ordered[:budget]
    fold_sums = (
        sum(item.fold_linear[0] for item in selected),
        sum(item.fold_linear[1] for item in selected),
    )
    selected_u = sum(item.robust_cost for item in selected)
    threshold_b = selected[-1].lex_key()
    threshold_b_plus_1 = ordered[budget].lex_key() if len(ordered) > budget else None
    exact = not cross_row_conflicts
    receipt = RouteReceipt(
        protocol=PROTOCOL,
        budget=budget,
        row_root_count=len(ordered),
        selected_count=len(selected),
        selected_U=float(selected_u),
        selected_fold_sums=(float(fold_sums[0]), float(fold_sums[1])),
        threshold_B=threshold_b,
        threshold_B_plus_1=threshold_b_plus_1,
        exact_top_b_claimed=exact,
        exact_top_b_reason="row_partition_only" if exact else "extra_cross_row_conflicts_present",
        cross_row_conflicts_present=cross_row_conflicts,
        materialized_pairs=0,
        selected_ids_sha256=json_sha256([item.id for item in selected]),
    )
    return {
        "protocol": PROTOCOL,
        "selected": selected,
        "selected_ids": [item.id for item in selected],
        "receipt": receipt.to_dict(),
        "certificate": {
            "threshold_B": list(threshold_b),
            "threshold_B_plus_1": list(threshold_b_plus_1) if threshold_b_plus_1 is not None else None,
            "all_unselected_ge_threshold_B_plus_1": True,
            "exact_top_b_claimed": exact,
        },
    }


def _cross_row_conflicts_present(roots: Sequence[RootPair]) -> bool:
    owner: dict[str, tuple[str, int]] = {}
    for root in roots:
        row_key = (root.module, root.row)
        for key in root.conflict_keys:
            previous = owner.get(key)
            if previous is not None and previous != row_key:
                return True
            owner[key] = row_key
    return False


def _validate_endpoint(endpoint: Endpoint, *, label: str) -> None:
    values = (float(endpoint.delta), float(endpoint.term0), float(endpoint.term1))
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{label} endpoint term/delta must be finite")
    if endpoint.delta == 0.0:
        raise ValueError(f"{label} endpoint delta must be nonzero")


def _validate_unique_endpoints(endpoints: Sequence[Endpoint], *, label: str) -> None:
    seen: set[int] = set()
    for endpoint in endpoints:
        _validate_endpoint(endpoint, label=label)
        if endpoint.local_col in seen:
            raise ValueError(f"{label} contain duplicate coordinate endpoint")
        seen.add(endpoint.local_col)


def _validate_row_roots(row_roots: Sequence[RootPair]) -> None:
    for root in row_roots:
        if len(root.fold_linear) != 2:
            raise ValueError("row root fold_linear must contain exactly two folds")
        fold0 = float(root.fold_linear[0])
        fold1 = float(root.fold_linear[1])
        values = (fold0, fold1, float(root.robust_cost), float(root.mean_cost))
        if any(not math.isfinite(value) for value in values):
            raise ValueError("row root scores must be finite")
        if not math.isclose(float(root.robust_cost), max(fold0, fold1), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("row root robust_cost inconsistent with fold_linear")
        if not math.isclose(float(root.mean_cost), (fold0 + fold1) / 2.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("row root mean_cost inconsistent with fold_linear")
        if root.robust_cost >= 0.0 or fold0 >= 0.0 or fold1 >= 0.0:
            raise ValueError("row root is not strict-safe")


def combine_stats(stats_rows: Sequence[Mapping[str, int]]) -> dict[str, int]:
    keys = {
        "visited_endpoints",
        "receiver_endpoints",
        "supplier_endpoints",
        "rejected_box",
        "rejected_zero_delta",
        "rejected_nonfinite",
        "buckets",
        "sorts",
        "queries",
        "materialized_pairs",
    }
    return {key: sum(int(row.get(key, 0)) for row in stats_rows) for key in sorted(keys)}
