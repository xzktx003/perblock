from __future__ import annotations

"""CPU-only V17-to-V23 profile adapter for PCQR screening.

The adapter deliberately accepts only replayable V17 profile objects
(`FoldGroup` plus `FoldCertificate`).  A V17 Gate-B receipt that stores only
hashes/summaries is not enough to reconstruct V23's factorized source arrays;
callers must fail closed instead of fabricating the missing profile table.
"""

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldCertificate,
    FoldGroup,
    FoldSelection,
    PhysicalEvent,
    build_local_prefixes,
    certificate_from_mapping,
    validate_fold_certificate,
)
from research_propagation.pcqr_v21_prefix_exact_candidate_free_screening import (  # type: ignore[import-untyped]
    FrozenIncumbent,
    canonical_event_support_digest,
    canonical_scale_state_digest,
    source_problem_hash_from_inputs,
)
from research_propagation.pcqr_v23_gap_safe_option_acquisition import (  # type: ignore[import-untyped]
    GapSafeOptionAcquisitionCertificate,
    solve_gap_safe_option_acquisition,
)


ADAPTER_VERSION = "pcqr_v23_v17_real_stats_adapter_v1"
_ABSENT_DEV_COST = 1.0
_FACTOR_DIAG = 2.0


@dataclass(frozen=True)
class V23SourceFromV17:
    version: str
    source_kwargs: Mapping[str, npt.NDArray[Any]]
    frozen_incumbent: FrozenIncumbent
    source_problem_hash: str
    group_count: int
    coordinate_count: int
    raw_v17_event_count: int
    raw_v23_option_upper_count: int
    source_hash: str


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode("utf-8")).hexdigest()


def _event_sort_key(event: PhysicalEvent) -> tuple[float, str, int, int]:
    return (float(event.dev_cost), event.event_id, int(event.code_index), int(event.direction))


def _group_id_to_index(groups: Sequence[FoldGroup]) -> dict[str, int]:
    return {group.group_id: index for index, group in enumerate(groups)}


def _selected_state_and_prefix(
    groups: Sequence[FoldGroup],
    selection: FoldSelection,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    group_index = _group_id_to_index(groups)
    selected = np.zeros((len(groups), 2), dtype=np.bool_)
    prefix = np.zeros((len(groups), 2), dtype=np.int64)
    selected_events = set(selection.event_ids)
    scaled_groups = set(selection.scale_group_ids)
    for group in groups:
        index = group_index[group.group_id]
        state = 1 if group.group_id in scaled_groups else 0
        selected[index, state] = True
        events = tuple(sorted(group.on_events if state else group.off_events, key=_event_sort_key))
        count = 0
        for event in events:
            if event.event_id not in selected_events:
                break
            count += 1
        if set(event.event_id for event in events[:count]) != (selected_events & set(event.event_id for event in events)):
            raise ValueError("V17 incumbent/selection is not representable as a per-lane prefix")
        prefix[index, state] = count
    return selected, prefix


def _cost_parameters(*, off_cost: float, on_cost: float, direction: int) -> tuple[float, float]:
    """Return target/cross values reproducing off/on action costs.

    V21/V23 action cost is
        0.5*d + (-d*target + cross*state_residual[state]) * direction
    with d=2, residual[off]=0, residual[on]=1.
    """

    if direction not in (-1, 1):
        raise ValueError("event direction must be -1 or +1")
    target = (_FACTOR_DIAG / 2.0 - off_cost) / (_FACTOR_DIAG * direction)
    cross = (on_cost - off_cost) / direction
    return float(target), float(cross)


def _write_event_cost(
    *,
    diag: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    cross: npt.NDArray[np.float64],
    legal_minus: npt.NDArray[np.bool_],
    legal_plus: npt.NDArray[np.bool_],
    group_index: int,
    coordinate_index: int,
    direction: int,
    off_cost: float,
    on_cost: float,
) -> None:
    diag[group_index, coordinate_index] = _FACTOR_DIAG
    target_value, cross_value = _cost_parameters(off_cost=off_cost, on_cost=on_cost, direction=direction)
    target[group_index, coordinate_index] = target_value
    cross[group_index, coordinate_index] = cross_value
    if direction < 0:
        legal_minus[group_index, coordinate_index] = True
    else:
        legal_plus[group_index, coordinate_index] = True


def build_v23_source_from_v17_groups(
    groups: Sequence[FoldGroup],
    *,
    fold_certificate: FoldCertificate | Mapping[str, Any],
    use_selection: str = "incumbent",
) -> V23SourceFromV17:
    """Embed a replayable V17 profile table into V23's factorized source form.

    This is an exact profile-table adapter for the V17 construction used by the
    real-statistics path, where every physical event is already a negative
    development-cost code move.  It is not a decompiler for hash-only receipts.
    """

    if use_selection not in {"incumbent", "selected"}:
        raise ValueError("use_selection must be 'incumbent' or 'selected'")
    observed = certificate_from_mapping(fold_certificate) if isinstance(fold_certificate, Mapping) else fold_certificate
    validate_fold_certificate(observed, groups)
    validated = tuple(groups)
    if not validated:
        raise ValueError("groups must be non-empty")
    event_counts = [len(group.off_events) + len(group.on_events) for group in validated]
    coordinate_count = max(1, max(event_counts))
    group_count = len(validated)

    scale_dev = np.zeros((group_count, 2), dtype=np.float64)
    scale_audit = np.zeros((group_count, 2), dtype=np.float64)
    dev_diag = np.full((group_count, coordinate_count), _FACTOR_DIAG, dtype=np.float64)
    audit_diag = np.full((group_count, coordinate_count), _FACTOR_DIAG, dtype=np.float64)
    dev_target = np.zeros((group_count, coordinate_count), dtype=np.float64)
    audit_target = np.zeros((group_count, coordinate_count), dtype=np.float64)
    dev_cross = np.zeros((group_count, coordinate_count), dtype=np.float64)
    audit_cross = np.zeros((group_count, coordinate_count), dtype=np.float64)
    dev_state_residual = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (group_count, 1))
    audit_state_residual = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (group_count, 1))
    legal_minus = np.zeros((group_count, coordinate_count), dtype=np.bool_)
    legal_plus = np.zeros((group_count, coordinate_count), dtype=np.bool_)
    event_order_keys = np.full((group_count, 2, coordinate_count), -1, dtype=np.int64)

    order = 0
    raw_event_count = 0
    for group_index, group in enumerate(validated):
        scale_dev[group_index, 1] = float(group.scale_dev_cost)
        scale_audit[group_index, 1] = float(group.scale_audit_cost)
        coordinate = 0
        for state_index, events in ((0, group.off_events), (1, group.on_events)):
            for event in sorted(events, key=_event_sort_key):
                if not math.isfinite(float(event.dev_cost)) or not math.isfinite(float(event.audit_cost)):
                    raise ValueError("V17 event costs must be finite")
                if float(event.dev_cost) >= 0.0:
                    raise ValueError("V23 profile adapter requires negative-dev V17 events")
                direction = int(event.direction)
                off_dev = float(event.dev_cost) if state_index == 0 else _ABSENT_DEV_COST
                on_dev = float(event.dev_cost) if state_index == 1 else _ABSENT_DEV_COST
                off_audit = float(event.audit_cost) if state_index == 0 else _ABSENT_DEV_COST
                on_audit = float(event.audit_cost) if state_index == 1 else _ABSENT_DEV_COST
                _write_event_cost(
                    diag=dev_diag,
                    target=dev_target,
                    cross=dev_cross,
                    legal_minus=legal_minus,
                    legal_plus=legal_plus,
                    group_index=group_index,
                    coordinate_index=coordinate,
                    direction=direction,
                    off_cost=off_dev,
                    on_cost=on_dev,
                )
                _write_event_cost(
                    diag=audit_diag,
                    target=audit_target,
                    cross=audit_cross,
                    legal_minus=legal_minus,
                    legal_plus=legal_plus,
                    group_index=group_index,
                    coordinate_index=coordinate,
                    direction=direction,
                    off_cost=off_audit,
                    on_cost=on_audit,
                )
                event_order_keys[group_index, state_index, coordinate] = order
                order += 1
                coordinate += 1
                raw_event_count += 1
    for index in np.ndindex(event_order_keys.shape):
        if event_order_keys[index] < 0:
            event_order_keys[index] = order
            order += 1

    source_kwargs: dict[str, npt.NDArray[Any]] = {
        "scale_dev_costs": scale_dev,
        "scale_audit_costs": scale_audit,
        "dev_diag": dev_diag,
        "dev_target": dev_target,
        "dev_cross": dev_cross,
        "audit_diag": audit_diag,
        "audit_target": audit_target,
        "audit_cross": audit_cross,
        "dev_state_residual": dev_state_residual,
        "audit_state_residual": audit_state_residual,
        "legal_minus": legal_minus,
        "legal_plus": legal_plus,
        "event_order_keys": event_order_keys,
    }
    selection = observed.incumbent if use_selection == "incumbent" else observed.selected
    selected_state_mask, incumbent_prefix_len = _selected_state_and_prefix(validated, selection)
    source_problem_hash = source_problem_hash_from_inputs(
        **source_kwargs,
        code_budget=observed.code_budget,
        scale_budget=observed.scale_budget,
        audit_threshold=observed.audit_threshold,
    )
    frozen = FrozenIncumbent(
        selection_hash=selection.selection_hash,
        projected_step_hash=selection.selection_hash,
        event_support_digest=canonical_event_support_digest(incumbent_prefix_len),
        scale_state_digest=canonical_scale_state_digest(selected_state_mask),
        source_problem_hash=source_problem_hash,
        audit_threshold=float(observed.audit_threshold),
        incumbent_dev_cost=float(selection.dev_cost),
        incumbent_audit_cost=float(selection.audit_cost),
        incumbent_prefix_len=tuple(tuple(int(x) for x in row) for row in incumbent_prefix_len.tolist()),
        selected_state_mask=tuple(tuple(bool(x) for x in row) for row in selected_state_mask.tolist()),
    )
    return V23SourceFromV17(
        version=ADAPTER_VERSION,
        source_kwargs=source_kwargs,
        frozen_incumbent=frozen,
        source_problem_hash=source_problem_hash,
        group_count=group_count,
        coordinate_count=coordinate_count,
        raw_v17_event_count=raw_event_count,
        raw_v23_option_upper_count=2 * group_count * (min(observed.code_budget, coordinate_count) + 1),
        source_hash=_sha256_json(
            {
                "version": ADAPTER_VERSION,
                "fold_certificate_hash": observed.certificate_hash,
                "source_problem_hash": source_problem_hash,
                "groups": [dataclasses.asdict(group) for group in validated],
            }
        ),
    )


def solve_v23_from_v17_groups(
    groups: Sequence[FoldGroup],
    *,
    fold_certificate: FoldCertificate | Mapping[str, Any],
    dual_grid: Sequence[Sequence[float]],
    improvement_epsilon: float = 1e-12,
    chunk_group_size: int = 64,
    use_selection: str = "incumbent",
) -> tuple[V23SourceFromV17, GapSafeOptionAcquisitionCertificate]:
    source = build_v23_source_from_v17_groups(
        groups,
        fold_certificate=fold_certificate,
        use_selection=use_selection,
    )
    cert = solve_gap_safe_option_acquisition(
        **source.source_kwargs,
        code_budget=int(fold_certificate["code_budget"] if isinstance(fold_certificate, Mapping) else fold_certificate.code_budget),
        scale_budget=int(fold_certificate["scale_budget"] if isinstance(fold_certificate, Mapping) else fold_certificate.scale_budget),
        audit_threshold=float(
            fold_certificate["audit_threshold"] if isinstance(fold_certificate, Mapping) else fold_certificate.audit_threshold
        ),
        frozen_incumbent=source.frozen_incumbent,
        dual_grid=dual_grid,
        improvement_epsilon=improvement_epsilon,
        chunk_group_size=chunk_group_size,
    )
    return source, cert


def inspect_v17_receipt_for_v23_replayability(result: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a fail-closed replayability verdict for a V17 Gate-B JSON receipt."""

    records = result.get("module_records")
    has_records = isinstance(records, list)
    missing = [
        "module_records[*].replayable_v17_groups",
        "module_records[*].replayable_v17_fold_certificate",
        "module_records[*].v23_factorized_source_arrays",
    ]
    if has_records:
        replayable = all(
            isinstance(record, Mapping)
            and (
                ("replayable_v17_groups" in record and "replayable_v17_fold_certificate" in record)
                or "v23_factorized_source_arrays" in record
            )
            for record in records
        )
    else:
        replayable = False
    return {
        "adapter_version": ADAPTER_VERSION,
        "status": "replayable" if replayable else "blocked_missing_replayable_v17_profile_source",
        "can_generate_honest_real_stat_counts": bool(replayable),
        "claim_boundary": (
            "Hash-only V17 statistics receipts bind real runs but do not contain the per-group prefix/event cost table "
            "or V23 factorized arrays. V23 screening can be run only from replayable FoldGroup/FoldCertificate objects "
            "or an explicitly persisted V23 source table."
        ),
        "missing_if_blocked": [] if replayable else missing,
        "module_record_count": len(records) if has_records else 0,
    }


def inspect_v17_receipt_file(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("V17 receipt must be a JSON object")
    verdict = dict(inspect_v17_receipt_for_v23_replayability(payload))
    verdict["input_path"] = str(path)
    return verdict
