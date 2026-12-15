"""Code-Pressure Response Sketch utilities for W3/G128 prescreening.

CPS is a low-cost *train-fold only* block prescreener.  It builds fixed,
deterministic sparse code-event bundles from deployed W3 codes and FP residuals,
then scores each bundle by its response to cached layer inputs and anchor output
cotangents.  The core deliberately avoids constructing dense ``G.T @ X`` weight
gradients, optimizer states, candidates, wrappers, VJP quantizers, or
checkpoints.

The sketch is an approximation for deployment-time triage.  It audits legal
integer-code moves and sketch coverage, but it is not a quality guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Iterable, Sequence

import torch

W3_QMIN = 0
W3_QMAX = 7
DEFAULT_GROUP_SIZE = 128
METHOD = "RAUBA-CPS-code-pressure-response-sketch-gate0"


def _as_cpu_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.detach().cpu()


def _validate_codes(codes: torch.Tensor, *, qmin: int = W3_QMIN, qmax: int = W3_QMAX) -> None:
    if codes.ndim != 2:
        raise ValueError("codes must be a matrix [out_features, in_features]")
    if codes.numel() and ((codes < qmin).any() or (codes > qmax).any()):
        raise ValueError(f"codes must stay inside [{qmin}, {qmax}]")


def expand_group_values(
    values: Any,
    *,
    out_features: int,
    in_features: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Expand scalar or per-row/group tensors to ``[out_features, in_features]``.

    Accepted per-group orientations are ``[out, groups]`` and ``[groups, out]``.
    Ambiguous square tensors use ``[out, groups]``.  This mirrors the audit
    convention used by the existing W3/G128 code repair utilities.
    """

    if group_size <= 0 or in_features % group_size:
        raise ValueError("in_features must be divisible by a positive group_size")
    groups = in_features // group_size
    tensor = _as_cpu_tensor(values, dtype=torch.float32)
    if tensor.numel() == 1:
        expanded = torch.full((out_features, in_features), float(tensor.item()), dtype=torch.float32)
    elif tensor.shape == (out_features, in_features):
        expanded = tensor.contiguous()
    elif tensor.shape == (out_features, groups):
        expanded = tensor.repeat_interleave(group_size, dim=1)
    elif tensor.shape == (groups, out_features):
        expanded = tensor.t().contiguous().repeat_interleave(group_size, dim=1)
    else:
        raise ValueError(
            "values must be scalar, [out_features, in_features], [out_features, groups], "
            "or [groups, out_features]"
        )
    if not torch.isfinite(expanded).all():
        raise ValueError("expanded group values must be finite")
    return expanded


@dataclass(frozen=True)
class CodeEvent:
    """One legal residual-directed adjacent-code move."""

    row: int
    column: int
    group: int
    delta_code: int
    delta_weight: float
    diagonal_reconstruction_gain: float
    base_priority: float
    hash_key: int


@dataclass(frozen=True)
class EventBundle:
    """A fixed deterministic sparse sketch bundle."""

    bundle_id: int
    events: tuple[CodeEvent, ...]
    hash_seed: int
    event_budget: int
    row_group_budget: int

    @property
    def edited_codes(self) -> int:
        return len(self.events)


def _stable_hash_int(*parts: object, digest_size: int = 8) -> int:
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=digest_size).digest(), "big", signed=False)


def _unit_hash(*parts: object) -> float:
    # Map the stable 64-bit hash into (0, 1].  The +1 avoids divide-by-zero in
    # weighted hash priorities while keeping deterministic tie behavior.
    return (_stable_hash_int(*parts) + 1) / float(2**64)


def _weighted_hash_sort_key(
    event: CodeEvent, *, bundle_id: int, hash_seed: int
) -> tuple[float, int, int, int, int]:
    """Sort by deterministic weighted hash, not by residual gain alone."""

    bundle_hash = _stable_hash_int(hash_seed, bundle_id, event.row, event.group, event.column, event.delta_code)
    unit = (bundle_hash + 1) / float(2**64)
    pressure = event.base_priority / unit
    # Descending hash-pressure, then coordinates.  Residual gain determines
    # event direction and weight, but bundle membership is not a pure residual
    # ranking; different bundle ids cover different quantiles of legal events.
    return (-pressure, bundle_hash, event.row, event.column, event.delta_code)


def _residual_only_sort_key(event: CodeEvent) -> tuple[float, int, int, int, int]:
    return (-event.base_priority, event.hash_key, event.row, event.column, event.delta_code)


def _random_legal_sort_key(event: CodeEvent, *, bundle_id: int, hash_seed: int) -> tuple[int, int, int, int]:
    return (
        _stable_hash_int(hash_seed, "random-legal", bundle_id, event.row, event.group, event.column, event.delta_code),
        event.row,
        event.column,
        event.delta_code,
    )


def residual_directed_events(
    codes: Any,
    scales: Any,
    zeros: Any,
    fp_weight: Any,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
    input_energy: Any | None = None,
    hash_seed: int = 0,
) -> list[CodeEvent]:
    """Enumerate legal adjacent W3 events that reduce FP reconstruction error.

    The deployed anchor weight is ``scale * (code - zero)`` and a legal adjacent
    code event has ``delta_code in {-1, +1}`` with the edited code remaining in
    ``[qmin, qmax]``.  The selected direction is the legal adjacent move with
    the largest positive diagonal reconstruction gain.  No test/heldout signal
    is read here.
    """

    code_tensor = _as_cpu_tensor(codes, dtype=torch.int16)
    _validate_codes(code_tensor, qmin=qmin, qmax=qmax)
    out_features, in_features = code_tensor.shape
    scale_grid = expand_group_values(
        scales, out_features=out_features, in_features=in_features, group_size=group_size
    )
    zero_grid = expand_group_values(
        zeros, out_features=out_features, in_features=in_features, group_size=group_size
    )
    fp = _as_cpu_tensor(fp_weight, dtype=torch.float32)
    if fp.shape != code_tensor.shape:
        raise ValueError("fp_weight must match codes")
    if not torch.isfinite(fp).all():
        raise ValueError("fp_weight must be finite")
    if input_energy is None:
        energy = torch.ones(in_features, dtype=torch.float32)
    else:
        energy = _as_cpu_tensor(input_energy, dtype=torch.float32).flatten()
        if energy.numel() != in_features or not torch.isfinite(energy).all() or (energy < 0).any():
            raise ValueError("input_energy must be finite nonnegative with length in_features")

    anchor_weight = scale_grid * (code_tensor.float() - zero_grid)
    residual = anchor_weight - fp
    events: list[CodeEvent] = []
    groups = in_features // group_size
    if groups <= 0:
        raise ValueError("codes must contain at least one group")

    for row in range(out_features):
        for column in range(in_features):
            current = int(code_tensor[row, column].item())
            best: tuple[float, int, float] | None = None
            for delta_code in (-1, 1):
                edited = current + delta_code
                if edited < qmin or edited > qmax:
                    continue
                delta_weight = float(scale_grid[row, column].item() * delta_code)
                before = float(residual[row, column].item() ** 2)
                after = float((residual[row, column].item() + delta_weight) ** 2)
                diagonal_gain = (before - after) * float(energy[column].item())
                if diagonal_gain <= 0:
                    continue
                candidate = (diagonal_gain, delta_code, delta_weight)
                if best is None or candidate[0] > best[0] or (
                    candidate[0] == best[0] and abs(candidate[1]) < abs(best[1])
                ):
                    best = candidate
            if best is None:
                continue
            group = column // group_size
            diagonal_gain, delta_code, delta_weight = best
            priority_hash = _stable_hash_int(hash_seed, row, group, column, delta_code)
            events.append(
                CodeEvent(
                    row=row,
                    column=column,
                    group=group,
                    delta_code=int(delta_code),
                    delta_weight=float(delta_weight),
                    diagonal_reconstruction_gain=float(diagonal_gain),
                    base_priority=float(diagonal_gain),
                    hash_key=priority_hash,
                )
            )
    events.sort(key=lambda event: (-event.base_priority, event.hash_key, event.row, event.column, event.delta_code))
    return events


def residual_directed_topk_events(
    codes: Any,
    scales: Any,
    zeros: Any,
    fp_weight: Any,
    *,
    max_events: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
    input_energy: Any | None = None,
    hash_seed: int = 0,
    row_chunk_size: int = 256,
    overselect_per_chunk: int | None = None,
) -> list[CodeEvent]:
    """Vectorized bounded residual event extraction for real modules.

    This is the production-oriented alternative to ``residual_directed_events``:
    it scans rows in torch chunks, computes legal ±1 reconstruction gains in
    tensor form, and keeps only a bounded top-k event pool for downstream sketch
    construction.  It avoids a Python loop over every parameter coordinate.
    """

    if max_events < 0:
        raise ValueError("max_events must be nonnegative")
    if max_events == 0:
        return []
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")

    code_tensor = torch.as_tensor(codes).detach()
    if not torch.is_floating_point(code_tensor):
        code_tensor = code_tensor.to(dtype=torch.int16)
    else:
        code_tensor = code_tensor.round().to(dtype=torch.int16)
    _validate_codes(code_tensor.cpu(), qmin=qmin, qmax=qmax)
    if code_tensor.ndim != 2:
        raise ValueError("codes must be a matrix [out_features, in_features]")
    device = code_tensor.device
    out_features, in_features = code_tensor.shape
    scale_grid = expand_group_values(
        scales, out_features=out_features, in_features=in_features, group_size=group_size
    ).to(device=device)
    zero_grid = expand_group_values(
        zeros, out_features=out_features, in_features=in_features, group_size=group_size
    ).to(device=device)
    fp = torch.as_tensor(fp_weight, device=device, dtype=torch.float32).detach()
    if fp.shape != code_tensor.shape or not torch.isfinite(fp).all():
        raise ValueError("fp_weight must be finite and match codes")
    if input_energy is None:
        energy = torch.ones(in_features, device=device, dtype=torch.float32)
    else:
        energy = torch.as_tensor(input_energy, device=device, dtype=torch.float32).detach().flatten()
        if energy.numel() != in_features or not torch.isfinite(energy).all() or (energy < 0).any():
            raise ValueError("input_energy must be finite nonnegative with length in_features")

    per_chunk = overselect_per_chunk or max(max_events, 1)
    chunk_rows: list[torch.Tensor] = []
    chunk_cols: list[torch.Tensor] = []
    chunk_delta_codes: list[torch.Tensor] = []
    chunk_delta_weights: list[torch.Tensor] = []
    chunk_gains: list[torch.Tensor] = []
    columns = torch.arange(in_features, device=device)
    for row_start in range(0, out_features, row_chunk_size):
        row_stop = min(out_features, row_start + row_chunk_size)
        row_codes = code_tensor[row_start:row_stop].float()
        row_scales = scale_grid[row_start:row_stop]
        row_zeros = zero_grid[row_start:row_stop]
        row_fp = fp[row_start:row_stop]
        residual = row_scales * (row_codes - row_zeros) - row_fp
        minus_delta = -row_scales
        plus_delta = row_scales
        minus_gain = (residual.square() - (residual + minus_delta).square()) * energy.reshape(1, -1)
        plus_gain = (residual.square() - (residual + plus_delta).square()) * energy.reshape(1, -1)
        minus_legal = code_tensor[row_start:row_stop] > qmin
        plus_legal = code_tensor[row_start:row_stop] < qmax
        minus_gain = torch.where(minus_legal, minus_gain, torch.full_like(minus_gain, -torch.inf))
        plus_gain = torch.where(plus_legal, plus_gain, torch.full_like(plus_gain, -torch.inf))
        take_plus = plus_gain > minus_gain
        best_gain = torch.where(take_plus, plus_gain, minus_gain)
        best_delta_code = torch.where(take_plus, torch.ones_like(code_tensor[row_start:row_stop]), -torch.ones_like(code_tensor[row_start:row_stop]))
        best_delta_weight = torch.where(take_plus, plus_delta, minus_delta)
        valid = best_gain > 0
        if not valid.any():
            continue
        flat_gain = best_gain.flatten()
        valid_flat = valid.flatten()
        valid_indices = torch.nonzero(valid_flat, as_tuple=False).flatten()
        take = min(per_chunk, int(valid_indices.numel()))
        local_scores, local_order = torch.topk(flat_gain[valid_indices], k=take, largest=True, sorted=True)
        flat_indices = valid_indices[local_order]
        local_rows = flat_indices // in_features
        local_cols = flat_indices % in_features
        chunk_rows.append(local_rows + row_start)
        chunk_cols.append(local_cols)
        chunk_delta_codes.append(best_delta_code.flatten()[flat_indices].to(torch.int16))
        chunk_delta_weights.append(best_delta_weight.flatten()[flat_indices])
        chunk_gains.append(local_scores)

    if not chunk_gains:
        return []
    gains = torch.cat(chunk_gains)
    rows = torch.cat(chunk_rows)
    cols = torch.cat(chunk_cols)
    delta_codes = torch.cat(chunk_delta_codes)
    delta_weights = torch.cat(chunk_delta_weights)
    take = min(max_events, int(gains.numel()))
    top_scores, order = torch.topk(gains, k=take, largest=True, sorted=True)
    rows = rows[order].detach().cpu()
    cols = cols[order].detach().cpu()
    delta_codes = delta_codes[order].detach().cpu()
    delta_weights = delta_weights[order].detach().cpu()
    top_scores = top_scores.detach().cpu()

    events = []
    for i in range(take):
        row = int(rows[i].item())
        column = int(cols[i].item())
        delta_code = int(delta_codes[i].item())
        group = column // group_size
        hash_key = _stable_hash_int(hash_seed, row, group, column, delta_code)
        events.append(
            CodeEvent(
                row=row,
                column=column,
                group=group,
                delta_code=delta_code,
                delta_weight=float(delta_weights[i].item()),
                diagonal_reconstruction_gain=float(top_scores[i].item()),
                base_priority=float(top_scores[i].item()),
                hash_key=hash_key,
            )
        )
    events.sort(key=_residual_only_sort_key)
    return events


def build_hash_event_bundles(
    events: Sequence[CodeEvent],
    *,
    sketch_count: int,
    event_budget: int,
    row_group_budget: int = 1,
    hash_seed: int = 0,
) -> list[EventBundle]:
    """Build deterministic sparse event bundles under row/group code budgets.

    Each bundle uses a different deterministic weighted-hash priority over the
    same residual-directed legal event universe.  The row/group budget prevents
    a sketch from concentrating all edits in one output row and quantization
    group.  This is intentionally not a residual-only top-k.
    """

    if sketch_count <= 0:
        raise ValueError("sketch_count must be positive")
    if event_budget < 0:
        raise ValueError("event_budget must be nonnegative")
    if row_group_budget <= 0:
        raise ValueError("row_group_budget must be positive")

    bundles: list[EventBundle] = []
    for bundle_id in range(sketch_count):
        selected: list[CodeEvent] = []
        row_group_counts: dict[tuple[int, int], int] = {}
        for event in sorted(
            events,
            key=lambda item: _weighted_hash_sort_key(item, bundle_id=bundle_id, hash_seed=hash_seed),
        ):
            key = (event.row, event.group)
            if row_group_counts.get(key, 0) >= row_group_budget:
                continue
            selected.append(event)
            row_group_counts[key] = row_group_counts.get(key, 0) + 1
            if len(selected) >= event_budget:
                break
        bundles.append(
            EventBundle(
                bundle_id=bundle_id,
                events=tuple(selected),
                hash_seed=hash_seed,
                event_budget=event_budget,
                row_group_budget=row_group_budget,
            )
        )
    return bundles


def _select_under_row_group_budget(
    events: Sequence[CodeEvent],
    *,
    event_budget: int,
    row_group_budget: int,
    key,
    bundle_id: int,
    hash_seed: int,
) -> EventBundle:
    if event_budget < 0 or row_group_budget <= 0:
        raise ValueError("invalid event or row/group budget")
    selected: list[CodeEvent] = []
    row_group_counts: dict[tuple[int, int], int] = {}
    ordered_events = list(events) if key is None else sorted(events, key=key)
    for event in ordered_events:
        row_group = (event.row, event.group)
        if row_group_counts.get(row_group, 0) >= row_group_budget:
            continue
        selected.append(event)
        row_group_counts[row_group] = row_group_counts.get(row_group, 0) + 1
        if len(selected) >= event_budget:
            break
    return EventBundle(
        bundle_id=bundle_id,
        events=tuple(selected),
        hash_seed=hash_seed,
        event_budget=event_budget,
        row_group_budget=row_group_budget,
    )


def build_residual_only_control_bundle(
    events: Sequence[CodeEvent],
    *,
    event_budget: int,
    row_group_budget: int = 1,
    hash_seed: int = 0,
) -> EventBundle:
    """Control: deterministic top residual-reconstruction events only."""

    return _select_under_row_group_budget(
        events,
        event_budget=event_budget,
        row_group_budget=row_group_budget,
        key=_residual_only_sort_key,
        bundle_id=-1,
        hash_seed=hash_seed,
    )


def build_random_legal_control_bundle(
    events: Sequence[CodeEvent],
    *,
    event_budget: int,
    row_group_budget: int = 1,
    hash_seed: int = 0,
    bundle_id: int = -2,
) -> EventBundle:
    """Control: deterministic hash-only legal event subset."""

    return _select_under_row_group_budget(
        events,
        event_budget=event_budget,
        row_group_budget=row_group_budget,
        key=lambda event: _random_legal_sort_key(event, bundle_id=bundle_id, hash_seed=hash_seed),
        bundle_id=bundle_id,
        hash_seed=hash_seed,
    )


def sparse_linear_response(inputs: Any, events: Iterable[CodeEvent], *, out_features: int) -> torch.Tensor:
    """Compute ``inputs @ ΔW.T`` for sparse code events without materializing ΔW."""

    x = _as_cpu_tensor(inputs, dtype=torch.float32)
    if x.ndim != 2:
        raise ValueError("inputs must be [tokens, in_features]")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    response = torch.zeros((x.shape[0], out_features), dtype=torch.float32)
    for event in events:
        if event.row < 0 or event.row >= out_features:
            raise ValueError("event row is outside response width")
        if event.column < 0 or event.column >= x.shape[1]:
            raise ValueError("event column is outside input width")
        response[:, event.row] += x[:, event.column] * float(event.delta_weight)
    return response


def response_inner_product(inputs: Any, cotangents: Any, events: Iterable[CodeEvent]) -> float:
    """Return ``<cotangents, inputs @ ΔW.T>`` via sparse responses only."""

    x = _as_cpu_tensor(inputs, dtype=torch.float32)
    g = _as_cpu_tensor(cotangents, dtype=torch.float32)
    if x.ndim != 2 or g.ndim != 2 or x.shape[0] != g.shape[0]:
        raise ValueError("inputs and cotangents must be token-aligned matrices")
    total = 0.0
    for event in events:
        if event.column < 0 or event.column >= x.shape[1] or event.row < 0 or event.row >= g.shape[1]:
            raise ValueError("event coordinate is outside input/cotangent shapes")
        total += float((x[:, event.column] * g[:, event.row]).sum().item()) * float(event.delta_weight)
    return float(total)


def response_inner_product_vectorized(
    inputs: Any,
    cotangents: Any,
    events: Sequence[CodeEvent],
    *,
    event_chunk_size: int = 2048,
) -> float:
    """Vectorized chunked ``<G, X @ ΔW.T>`` for bounded event sketches."""

    if event_chunk_size <= 0:
        raise ValueError("event_chunk_size must be positive")
    x = torch.as_tensor(inputs, dtype=torch.float32).detach()
    g = torch.as_tensor(cotangents, dtype=torch.float32, device=x.device).detach()
    if x.ndim != 2 or g.ndim != 2 or x.shape[0] != g.shape[0]:
        raise ValueError("inputs and cotangents must be token-aligned matrices")
    if not events:
        return 0.0
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, len(events), event_chunk_size):
        chunk = events[start : start + event_chunk_size]
        rows = torch.tensor([event.row for event in chunk], device=x.device, dtype=torch.long)
        cols = torch.tensor([event.column for event in chunk], device=x.device, dtype=torch.long)
        delta = torch.tensor([event.delta_weight for event in chunk], device=x.device, dtype=torch.float32)
        if (cols < 0).any() or (cols >= x.shape[1]).any() or (rows < 0).any() or (rows >= g.shape[1]).any():
            raise ValueError("event coordinate is outside input/cotangent shapes")
        total = total + ((x.index_select(1, cols) * g.index_select(1, rows)).sum(dim=0) * delta).double().sum()
    return float(total.item())


def per_event_task_gains(inputs: Any, cotangents: Any, events: Sequence[CodeEvent]) -> list[float]:
    """Score each event independently by first-order task gain."""

    x = _as_cpu_tensor(inputs, dtype=torch.float32)
    g = _as_cpu_tensor(cotangents, dtype=torch.float32)
    if x.ndim != 2 or g.ndim != 2 or x.shape[0] != g.shape[0]:
        raise ValueError("inputs and cotangents must be token-aligned matrices")
    gains: list[float] = []
    for event in events:
        if event.column < 0 or event.column >= x.shape[1] or event.row < 0 or event.row >= g.shape[1]:
            raise ValueError("event coordinate is outside input/cotangent shapes")
        loss_change = float((x[:, event.column] * g[:, event.row]).sum().item()) * float(event.delta_weight)
        gains.append(-loss_change)
    return gains


def build_task_only_control_bundle(
    inputs: Any,
    cotangents: Any,
    events: Sequence[CodeEvent],
    *,
    event_budget: int,
    row_group_budget: int = 1,
    hash_seed: int = 0,
) -> EventBundle:
    """Control: same legal event universe, ranked only by task response."""

    gains = per_event_task_gains(inputs, cotangents, events)
    keyed = list(zip(events, gains, strict=True))
    keyed.sort(key=lambda item: (-item[1], item[0].hash_key, item[0].row, item[0].column, item[0].delta_code))
    ordered = [event for event, gain in keyed if gain > 0]
    return _select_under_row_group_budget(
        ordered,
        event_budget=event_budget,
        row_group_budget=row_group_budget,
        key=None,
        bundle_id=-3,
        hash_seed=hash_seed,
    )


def build_dense_subset_oracle_control_bundle(
    inputs: Any,
    cotangents: Any,
    events: Sequence[CodeEvent],
    *,
    event_budget: int,
    row_group_budget: int = 1,
    hash_seed: int = 0,
    reconstruction_weight: float = 1.0,
) -> EventBundle:
    """CPU audit oracle: rank legal events by task plus diagonal gain.

    This materializes no model candidate and should be used only as a small
    subset diagnostic/control.  It is an oracle over the enumerated legal event
    universe, not an end-to-end quality label.
    """

    gains = per_event_task_gains(inputs, cotangents, events)
    keyed = [
        (event, gain + reconstruction_weight * event.diagonal_reconstruction_gain)
        for event, gain in zip(events, gains, strict=True)
    ]
    keyed.sort(key=lambda item: (-item[1], item[0].hash_key, item[0].row, item[0].column, item[0].delta_code))
    ordered = [event for event, gain in keyed if gain > 0]
    return _select_under_row_group_budget(
        ordered,
        event_budget=event_budget,
        row_group_budget=row_group_budget,
        key=None,
        bundle_id=-4,
        hash_seed=hash_seed,
    )


@dataclass(frozen=True)
class BundleScore:
    bundle_id: int
    task_gain: float
    diagonal_reconstruction_gain: float
    total_gain: float
    edited_codes: int


def score_bundle(
    inputs: Any,
    cotangents: Any,
    bundle: EventBundle,
    *,
    reconstruction_weight: float = 1.0,
    event_chunk_size: int = 2048,
) -> BundleScore:
    """Score one bundle with first-order task gain plus diagonal repair gain."""

    if not math.isfinite(float(reconstruction_weight)) or reconstruction_weight < 0:
        raise ValueError("reconstruction_weight must be finite and nonnegative")
    loss_change = response_inner_product_vectorized(
        inputs, cotangents, bundle.events, event_chunk_size=event_chunk_size
    )
    task_gain = -loss_change
    diagonal_gain = sum(event.diagonal_reconstruction_gain for event in bundle.events)
    total_gain = task_gain + reconstruction_weight * diagonal_gain
    return BundleScore(
        bundle_id=bundle.bundle_id,
        task_gain=float(task_gain),
        diagonal_reconstruction_gain=float(diagonal_gain),
        total_gain=float(total_gain),
        edited_codes=len(bundle.events),
    )


@dataclass(frozen=True)
class RobustBlockScore:
    block: int
    score: float
    mean_gain: float
    standard_error: float
    best_bundle_id: int
    edited_codes: int
    folds: int


def aggregate_bundle_folds(
    block: int,
    fold_scores: Sequence[BundleScore],
    *,
    standard_error_weight: float = 1.0,
) -> RobustBlockScore:
    """Aggregate frozen train-fold scores by mean minus standard error."""

    if not fold_scores:
        raise ValueError("at least one fold score is required")
    if standard_error_weight < 0:
        raise ValueError("standard_error_weight must be nonnegative")
    gains = torch.tensor([score.total_gain for score in fold_scores], dtype=torch.float64)
    if not torch.isfinite(gains).all():
        raise ValueError("fold scores must be finite")
    mean_gain = float(gains.mean().item())
    standard_error = float((gains.std(unbiased=True) / math.sqrt(gains.numel())).item()) if gains.numel() > 1 else 0.0
    best = max(fold_scores, key=lambda item: (item.total_gain, -item.bundle_id))
    edited_codes = int(round(sum(item.edited_codes for item in fold_scores) / len(fold_scores)))
    return RobustBlockScore(
        block=int(block),
        score=float(mean_gain - standard_error_weight * standard_error),
        mean_gain=mean_gain,
        standard_error=standard_error,
        best_bundle_id=int(best.bundle_id),
        edited_codes=edited_codes,
        folds=len(fold_scores),
    )


def bundle_coverage_audit(events: Sequence[CodeEvent], bundles: Sequence[EventBundle]) -> dict[str, Any]:
    """Summarize deterministic sketch coverage and concentration."""

    universe = {(event.row, event.column, event.delta_code) for event in events}
    selected = {
        (event.row, event.column, event.delta_code)
        for bundle in bundles
        for event in bundle.events
    }
    row_groups = {
        (event.row, event.group)
        for bundle in bundles
        for event in bundle.events
    }
    return {
        "eligible_events": len(universe),
        "sketch_count": len(bundles),
        "events_selected_across_sketches": len(selected),
        "coverage_ratio": (len(selected) / len(universe)) if universe else 0.0,
        "active_row_groups": len(row_groups),
        "bundle_event_counts": [len(bundle.events) for bundle in bundles],
        "deterministic_hash": "blake2b(row,group,column,delta,bundle,seed)",
    }


def dense_delta_from_events(events: Iterable[CodeEvent], *, shape: tuple[int, int]) -> torch.Tensor:
    """Testing/audit helper: materialize sparse events as a dense ΔW matrix."""

    out_features, in_features = shape
    delta = torch.zeros(shape, dtype=torch.float32)
    for event in events:
        if not (0 <= event.row < out_features and 0 <= event.column < in_features):
            raise ValueError("event outside dense delta shape")
        delta[event.row, event.column] += float(event.delta_weight)
    return delta
