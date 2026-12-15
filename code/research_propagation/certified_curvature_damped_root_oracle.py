"""CPU exact oracle for curvature-damped CIRO roots.

This is a local surrogate oracle only.  It majorizes a per-module injected
response with user-supplied nonnegative endpoint energies and betas; it does not
claim a Transformer NLL certificate.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from research_propagation.certified_implicit_root_oracle import (
    _actual_delta,
    _legacy_transport_id,
    _scalar_at,
    _stable_pair_id,
    json_sha256,
)


PROTOCOL = "certified_curvature_damped_root_oracle_v1"


@dataclass(frozen=True)
class CurvatureEndpoint:
    local_col: int
    code: int
    delta: float
    term0: float
    term1: float
    energy0: float
    energy1: float


@dataclass(frozen=True)
class CurvatureRootPair:
    id: str
    module: str
    row: int
    group: int
    receiver_col: int
    supplier_col: int
    delta: float
    fold_linear: tuple[float, float]
    fold_quadratic_energy: tuple[float, float]
    fold_penalty: tuple[float, float]
    fold_majorized: tuple[float, float]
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
            "fold_quadratic_energy": list(self.fold_quadratic_energy),
            "fold_penalty": list(self.fold_penalty),
            "fold_majorized": list(self.fold_majorized),
            "robust_cost": self.robust_cost,
            "mean_cost": self.mean_cost,
            "stable_pair_id": self.stable_pair_id,
            "conflict_keys": list(self.conflict_keys),
        }


@dataclass(frozen=True)
class CurvatureRouteReceipt:
    """Accounting for exact top-B row roots under the local majorizer."""

    protocol: str
    budget: int
    row_root_count: int
    selected_count: int
    selected_U_majorized: float
    selected_majorized_fold_sums: tuple[float, float]
    selected_linear_fold_sums: tuple[float, float]
    selected_quadratic_energy_fold_sums: tuple[float, float]
    selected_penalty_fold_sums: tuple[float, float]
    threshold_B: tuple[float, float, str] | None
    threshold_B_plus_1: tuple[float, float, str] | None
    exact_top_b_claimed: bool
    exact_top_b_reason: str
    cross_row_conflicts_present: bool
    local_curvature_surrogate_only: bool
    transformer_nll_certificate: bool
    materialized_pairs: int
    selected_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "budget": self.budget,
            "row_root_count": self.row_root_count,
            "selected_count": self.selected_count,
            "selected_U_majorized": self.selected_U_majorized,
            "selected_majorized_fold_sums": list(self.selected_majorized_fold_sums),
            "selected_linear_fold_sums": list(self.selected_linear_fold_sums),
            "selected_quadratic_energy_fold_sums": list(self.selected_quadratic_energy_fold_sums),
            "selected_penalty_fold_sums": list(self.selected_penalty_fold_sums),
            "threshold_B": list(self.threshold_B) if self.threshold_B is not None else None,
            "threshold_B_plus_1": list(self.threshold_B_plus_1) if self.threshold_B_plus_1 is not None else None,
            "exact_top_b_claimed": self.exact_top_b_claimed,
            "exact_top_b_reason": self.exact_top_b_reason,
            "cross_row_conflicts_present": self.cross_row_conflicts_present,
            "local_curvature_surrogate_only": self.local_curvature_surrogate_only,
            "transformer_nll_certificate": self.transformer_nll_certificate,
            "materialized_pairs": self.materialized_pairs,
            "selected_ids_sha256": self.selected_ids_sha256,
        }


def _validate_inputs(
    *,
    codes: Sequence[int],
    fold_terms: tuple[Sequence[float], Sequence[float]],
    fold_energies: tuple[Sequence[float], Sequence[float]],
    betas: tuple[float, float],
) -> None:
    n = len(codes)
    if n == 0:
        raise ValueError("group must contain at least one code")
    if len(fold_terms) != 2 or len(fold_energies) != 2 or len(betas) != 2:
        raise ValueError("exactly two folds are required")
    if any(len(row) != n for row in (*fold_terms, *fold_energies)):
        raise ValueError("fold terms and energies must match code length")
    for raw_code in codes:
        code = int(raw_code)
        if code != raw_code or code < 0 or code > 7:
            raise ValueError("codes must be W3 integers in [0, 7]")
    for beta in betas:
        if not math.isfinite(float(beta)) or float(beta) < 0.0:
            raise ValueError("betas must be finite nonnegative")
    for value in (*fold_terms[0], *fold_terms[1]):
        if not math.isfinite(float(value)):
            raise ValueError("fold_terms must be finite")
    for value in (*fold_energies[0], *fold_energies[1]):
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError("fold_energies must be finite nonnegative")


def _a_values(endpoint: CurvatureEndpoint, delta: float, betas: tuple[float, float]) -> tuple[float, float]:
    d2 = float(delta) * float(delta)
    return (
        float(delta) * endpoint.term0 + float(betas[0]) * d2 * endpoint.energy0,
        float(delta) * endpoint.term1 + float(betas[1]) * d2 * endpoint.energy1,
    )


def _b_values(endpoint: CurvatureEndpoint, delta: float, betas: tuple[float, float]) -> tuple[float, float]:
    d2 = float(delta) * float(delta)
    return (
        -float(delta) * endpoint.term0 + float(betas[0]) * d2 * endpoint.energy0,
        -float(delta) * endpoint.term1 + float(betas[1]) * d2 * endpoint.energy1,
    )


def _root_pair(
    *,
    module: str,
    row: int,
    group: int,
    receiver: CurvatureEndpoint,
    supplier: CurvatureEndpoint,
    delta: float,
    betas: tuple[float, float],
    conflict_keys: Sequence[str] = (),
) -> CurvatureRootPair:
    linear0 = float(delta) * (receiver.term0 - supplier.term0)
    linear1 = float(delta) * (receiver.term1 - supplier.term1)
    d2 = float(delta) * float(delta)
    quadratic0 = d2 * (receiver.energy0 + supplier.energy0)
    quadratic1 = d2 * (receiver.energy1 + supplier.energy1)
    penalty0 = float(betas[0]) * quadratic0
    penalty1 = float(betas[1]) * quadratic1
    major0 = linear0 + penalty0
    major1 = linear1 + penalty1
    stable_id = _stable_pair_id(module, row, group, delta, receiver.local_col, supplier.local_col)
    return CurvatureRootPair(
        id=_legacy_transport_id(module, row, group, receiver.local_col, supplier.local_col),
        module=module,
        row=row,
        group=group,
        receiver_col=receiver.local_col,
        supplier_col=supplier.local_col,
        delta=float(delta),
        fold_linear=(linear0, linear1),
        fold_quadratic_energy=(quadratic0, quadratic1),
        fold_penalty=(penalty0, penalty1),
        fold_majorized=(major0, major1),
        robust_cost=max(major0, major1),
        mean_cost=(major0 + major1) / 2.0,
        stable_pair_id=stable_id,
        conflict_keys=tuple(str(item) for item in conflict_keys),
    )


def _insert_top2(
    best: Sequence[tuple[tuple[float, float, int], CurvatureEndpoint]],
    key: tuple[float, float, int],
    supplier: CurvatureEndpoint,
) -> list[tuple[tuple[float, float, int], CurvatureEndpoint]]:
    by_col: dict[int, tuple[tuple[float, float, int], CurvatureEndpoint]] = {
        endpoint.local_col: (old_key, endpoint) for old_key, endpoint in best
    }
    if supplier.local_col not in by_col or key < by_col[supplier.local_col][0]:
        by_col[supplier.local_col] = (key, supplier)
    return sorted(by_col.values(), key=lambda item: item[0])[:2]


def _prefix_top2(
    suppliers_sorted: Sequence[CurvatureEndpoint],
    delta: float,
    betas: tuple[float, float],
) -> tuple[tuple[CurvatureEndpoint, ...], ...]:
    result = []
    best: list[tuple[tuple[float, float, int], CurvatureEndpoint]] = []
    for supplier in suppliers_sorted:
        b0, b1 = _b_values(supplier, delta, betas)
        best = _insert_top2(best, (b1, b0 + b1, supplier.local_col), supplier)
        result.append(tuple(endpoint for _key, endpoint in best))
    return tuple(result)


def _suffix_top2(
    suppliers_sorted: Sequence[CurvatureEndpoint],
    delta: float,
    betas: tuple[float, float],
) -> tuple[tuple[CurvatureEndpoint, ...], ...]:
    result: list[tuple[CurvatureEndpoint, ...] | None] = [None for _ in suppliers_sorted]
    best: list[tuple[tuple[float, float, int], CurvatureEndpoint]] = []
    for index in range(len(suppliers_sorted) - 1, -1, -1):
        supplier = suppliers_sorted[index]
        b0, b1 = _b_values(supplier, delta, betas)
        best = _insert_top2(best, (b0, b0 + b1, supplier.local_col), supplier)
        result[index] = tuple(endpoint for _key, endpoint in best)
    return tuple(item or () for item in result)


def _select_not_self(candidates: Sequence[CurvatureEndpoint], receiver: CurvatureEndpoint) -> CurvatureEndpoint | None:
    for supplier in candidates:
        if supplier.local_col != receiver.local_col:
            return supplier
    return None


def _validate_bucket_endpoints(endpoints: Sequence[CurvatureEndpoint], *, label: str) -> None:
    seen: set[int] = set()
    for endpoint in endpoints:
        if endpoint.local_col < 0 or endpoint.local_col in seen:
            raise ValueError(f"{label} endpoint columns must be unique nonnegative integers")
        seen.add(endpoint.local_col)
        values = (endpoint.delta, endpoint.term0, endpoint.term1, endpoint.energy0, endpoint.energy1)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError(f"{label} endpoints must be finite")
        if endpoint.energy0 < 0.0 or endpoint.energy1 < 0.0:
            raise ValueError(f"{label} endpoint energies must be nonnegative")


def best_curvature_pair_for_bucket(
    *,
    module: str,
    row: int,
    group: int,
    receivers: Sequence[CurvatureEndpoint],
    suppliers: Sequence[CurvatureEndpoint],
    betas: tuple[float, float],
    strict_safe: bool = True,
    conflict_keys: Sequence[str] = (),
) -> tuple[CurvatureRootPair | None, dict[str, int]]:
    if not receivers or not suppliers:
        return None, {"sorts": 0, "queries": 0}
    _validate_bucket_endpoints(receivers, label="receiver")
    _validate_bucket_endpoints(suppliers, label="supplier")
    delta = float(receivers[0].delta)
    if delta == 0.0 or not math.isfinite(delta):
        raise ValueError("bucket delta must be finite and nonzero")
    if any(endpoint.delta != delta for endpoint in receivers):
        raise ValueError("all receivers must share one delta")
    if any(endpoint.delta != -delta for endpoint in suppliers):
        raise ValueError("all suppliers must have opposite delta")
    suppliers_sorted = tuple(
        sorted(
            suppliers,
            key=lambda endpoint: (
                _b_values(endpoint, delta, betas)[0] - _b_values(endpoint, delta, betas)[1],
                endpoint.local_col,
            ),
        )
    )
    z_values = tuple(_b_values(endpoint, delta, betas)[0] - _b_values(endpoint, delta, betas)[1] for endpoint in suppliers_sorted)
    prefix = _prefix_top2(suppliers_sorted, delta, betas)
    suffix = _suffix_top2(suppliers_sorted, delta, betas)
    best: CurvatureRootPair | None = None
    for receiver in sorted(receivers, key=lambda endpoint: endpoint.local_col):
        a0, a1 = _a_values(receiver, delta, betas)
        split = bisect_right(z_values, -(a0 - a1))
        candidates = []
        if split > 0:
            supplier = _select_not_self(prefix[split - 1], receiver)
            if supplier is not None:
                candidates.append(
                    _root_pair(
                        module=module,
                        row=row,
                        group=group,
                        receiver=receiver,
                        supplier=supplier,
                        delta=delta,
                        betas=betas,
                        conflict_keys=conflict_keys,
                    )
                )
        if split < len(suppliers_sorted):
            supplier = _select_not_self(suffix[split], receiver)
            if supplier is not None:
                candidates.append(
                    _root_pair(
                        module=module,
                        row=row,
                        group=group,
                        receiver=receiver,
                        supplier=supplier,
                        delta=delta,
                        betas=betas,
                        conflict_keys=conflict_keys,
                    )
                )
        if strict_safe:
            candidates = [candidate for candidate in candidates if candidate.fold_majorized[0] < 0.0 and candidate.fold_majorized[1] < 0.0]
        for candidate in candidates:
            if best is None or candidate.lex_key() < best.lex_key():
                best = candidate
    return best, {"sorts": 1, "queries": len(receivers)}


def exact_curvature_row_group_oracle(
    *,
    module: str,
    row: int,
    group: int,
    codes: Sequence[int],
    scales: Any,
    zeros: Any,
    fold_terms: tuple[Sequence[float], Sequence[float]],
    fold_energies: tuple[Sequence[float], Sequence[float]],
    betas: tuple[float, float],
    group_start_col: int = 0,
    strict_safe: bool = True,
    extra_conflict_keys: Sequence[str] = (),
) -> dict[str, Any]:
    _validate_inputs(codes=codes, fold_terms=fold_terms, fold_energies=fold_energies, betas=betas)
    n = len(codes)
    scale_seq = [_scalar_at(scales, index, n, label="scale") for index in range(n)]
    zero_seq = [_scalar_at(zeros, index, n, label="zero") for index in range(n)]
    receivers_by_delta: dict[float, list[CurvatureEndpoint]] = {}
    suppliers_by_delta: dict[float, list[CurvatureEndpoint]] = {}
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
        absolute_col = group_start_col + local
        stats["visited_endpoints"] += 2
        for direction, target in ((1, receivers_by_delta), (-1, suppliers_by_delta)):
            if direction == 1 and code >= 7:
                stats["rejected_box"] += 1
                continue
            if direction == -1 and code <= 0:
                stats["rejected_box"] += 1
                continue
            try:
                delta = _actual_delta(code=code, scale=scale_seq[local], zero=zero_seq[local], direction=direction)
            except ValueError:
                stats["rejected_nonfinite"] += 1
                continue
            if not math.isfinite(delta):
                stats["rejected_nonfinite"] += 1
                continue
            if delta == 0.0:
                stats["rejected_zero_delta"] += 1
                continue
            endpoint = CurvatureEndpoint(
                local_col=absolute_col,
                code=code,
                delta=delta,
                term0=float(fold_terms[0][local]),
                term1=float(fold_terms[1][local]),
                energy0=float(fold_energies[0][local]),
                energy1=float(fold_energies[1][local]),
            )
            target.setdefault(delta, []).append(endpoint)
            if direction == 1:
                stats["receiver_endpoints"] += 1
            else:
                stats["supplier_endpoints"] += 1
    best: CurvatureRootPair | None = None
    for delta, receivers in sorted(receivers_by_delta.items(), key=lambda item: item[0]):
        suppliers = suppliers_by_delta.get(-delta, [])
        if not suppliers:
            continue
        stats["buckets"] += 1
        candidate, bucket_stats = best_curvature_pair_for_bucket(
            module=module,
            row=row,
            group=group,
            receivers=receivers,
            suppliers=suppliers,
            betas=(float(betas[0]), float(betas[1])),
            strict_safe=strict_safe,
            conflict_keys=extra_conflict_keys,
        )
        stats["sorts"] += bucket_stats["sorts"]
        stats["queries"] += bucket_stats["queries"]
        if candidate is not None and (best is None or candidate.lex_key() < best.lex_key()):
            best = candidate
    return {"protocol": PROTOCOL, "best": best, "stats": stats}


def exact_curvature_row_oracle(
    row_group_results: Sequence[CurvatureRootPair | Mapping[str, Any] | None],
) -> CurvatureRootPair | None:
    """Return the exact minimum-majorizer root across groups of one row."""

    candidates: list[CurvatureRootPair] = []
    for item in row_group_results:
        if item is None:
            continue
        if isinstance(item, CurvatureRootPair):
            candidates.append(item)
        elif isinstance(item, Mapping):
            best = item.get("best")
            if isinstance(best, CurvatureRootPair):
                candidates.append(best)
    if not candidates:
        return None
    row_keys = {(candidate.module, candidate.row) for candidate in candidates}
    if len(row_keys) != 1:
        raise ValueError("row oracle candidates must share one (module,row)")
    return min(candidates, key=lambda item: item.lex_key())


def _validate_curvature_row_roots(row_roots: Sequence[CurvatureRootPair]) -> None:
    for root in row_roots:
        if (
            len(root.fold_linear) != 2
            or len(root.fold_quadratic_energy) != 2
            or len(root.fold_penalty) != 2
            or len(root.fold_majorized) != 2
        ):
            raise ValueError("row root score tuples must contain exactly two folds")
        linear = tuple(float(value) for value in root.fold_linear)
        quadratic = tuple(float(value) for value in root.fold_quadratic_energy)
        penalty = tuple(float(value) for value in root.fold_penalty)
        majorized = tuple(float(value) for value in root.fold_majorized)
        values = (*linear, *quadratic, *penalty, *majorized, float(root.robust_cost), float(root.mean_cost))
        if any(not math.isfinite(value) for value in values):
            raise ValueError("row root scores must be finite")
        if any(value < 0.0 for value in quadratic) or any(value < 0.0 for value in penalty):
            raise ValueError("row root quadratic energies and penalties must be nonnegative")
        for fold in range(2):
            if not math.isclose(majorized[fold], linear[fold] + penalty[fold], rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("row root fold_majorized inconsistent with linear plus penalty")
        if not math.isclose(float(root.robust_cost), max(majorized), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("row root robust_cost inconsistent with fold_majorized")
        if not math.isclose(float(root.mean_cost), sum(majorized) / 2.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("row root mean_cost inconsistent with fold_majorized")
        if root.robust_cost >= 0.0 or majorized[0] >= 0.0 or majorized[1] >= 0.0:
            raise ValueError("row root is not strict-safe under the local majorizer")


def _curvature_cross_row_conflicts_present(roots: Sequence[CurvatureRootPair]) -> bool:
    owner: dict[str, tuple[str, int]] = {}
    for root in roots:
        row_key = (root.module, root.row)
        for key in root.conflict_keys:
            previous = owner.get(key)
            if previous is not None and previous != row_key:
                return True
            owner[key] = row_key
    return False


def global_top_b_curvature_roots(
    row_roots: Sequence[CurvatureRootPair],
    *,
    budget: int,
    reject_cross_row_conflicts: bool = True,
) -> dict[str, Any]:
    """Select exact top-B row roots under the separable local majorizer.

    Exactness covers the stated row-partitioned surrogate problem only.  The
    receipt deliberately denies a certificate for the deployed Transformer
    NLL, which still requires held-out measurement.
    """

    if int(budget) != budget or int(budget) <= 0:
        raise ValueError("budget must be a positive integer")
    budget = int(budget)
    _validate_curvature_row_roots(row_roots)
    ordered = sorted(row_roots, key=lambda item: item.lex_key())
    if len(ordered) < budget:
        raise ValueError("not enough row roots to fill exact budget")
    row_keys = [(item.module, item.row) for item in ordered]
    if len(row_keys) != len(set(row_keys)):
        raise ValueError("row_roots must contain at most one root per module row")
    cross_row_conflicts = _curvature_cross_row_conflicts_present(ordered)
    if cross_row_conflicts and reject_cross_row_conflicts:
        raise ValueError("extra cross-row conflicts present; exact top-B claim is invalid")

    selected = ordered[:budget]

    def fold_sums(attribute: str) -> tuple[float, float]:
        tuples = [getattr(item, attribute) for item in selected]
        return (float(sum(item[0] for item in tuples)), float(sum(item[1] for item in tuples)))

    majorized_sums = fold_sums("fold_majorized")
    linear_sums = fold_sums("fold_linear")
    quadratic_sums = fold_sums("fold_quadratic_energy")
    penalty_sums = fold_sums("fold_penalty")
    for fold in range(2):
        if not math.isclose(
            majorized_sums[fold],
            linear_sums[fold] + penalty_sums[fold],
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise RuntimeError("aggregate majorized accounting is inconsistent")
    threshold_b = selected[-1].lex_key()
    threshold_b_plus_1 = ordered[budget].lex_key() if len(ordered) > budget else None
    exact = not cross_row_conflicts
    receipt = CurvatureRouteReceipt(
        protocol=PROTOCOL,
        budget=budget,
        row_root_count=len(ordered),
        selected_count=len(selected),
        selected_U_majorized=float(sum(item.robust_cost for item in selected)),
        selected_majorized_fold_sums=majorized_sums,
        selected_linear_fold_sums=linear_sums,
        selected_quadratic_energy_fold_sums=quadratic_sums,
        selected_penalty_fold_sums=penalty_sums,
        threshold_B=threshold_b,
        threshold_B_plus_1=threshold_b_plus_1,
        exact_top_b_claimed=exact,
        exact_top_b_reason="row_partitioned_local_majorizer_only" if exact else "extra_cross_row_conflicts_present",
        cross_row_conflicts_present=cross_row_conflicts,
        local_curvature_surrogate_only=True,
        transformer_nll_certificate=False,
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
            "local_curvature_surrogate_only": True,
            "transformer_nll_certificate": False,
        },
    }
