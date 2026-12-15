"""Deterministic balanced grouping from multi-layer quantization-risk profiles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


EXPECTED_CONTEXTS = ("bf16_source", "w3_anchor")


def build_context_risk_profiles(
    weight_column_max_abs: Mapping[str, np.ndarray],
    activation_rms_by_context: Mapping[str, Mapping[str, np.ndarray]],
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, list[str]]:
    """Build robust-normalized views from weight range and state-specific activations.

    Each profile column corresponds to one (projection, quantization context) view.
    The square-root activation factor follows from multiplying weight-error amplitude
    by activation RMS in the diagonal response approximation.
    """
    if tuple(activation_rms_by_context.keys()) != EXPECTED_CONTEXTS:
        raise ValueError(f"context states must be ordered as {EXPECTED_CONTEXTS}")
    projection_names = list(weight_column_max_abs)
    if not projection_names:
        raise ValueError("at least one residual input projection is required")

    first = np.asarray(weight_column_max_abs[projection_names[0]], dtype=np.float64)
    if first.ndim != 1 or first.size == 0:
        raise ValueError("weight column statistics must be non-empty one-dimensional arrays")
    hidden_size = first.size
    raw_views: list[np.ndarray] = []
    view_names: list[str] = []

    for context in EXPECTED_CONTEXTS:
        context_activations = activation_rms_by_context[context]
        if set(context_activations) != set(projection_names):
            raise ValueError(f"projection names do not match for context {context}")
        for name in projection_names:
            weight_range = np.asarray(weight_column_max_abs[name], dtype=np.float64)
            activation_rms = np.asarray(context_activations[name], dtype=np.float64)
            if (
                weight_range.shape != (hidden_size,)
                or activation_rms.shape != (hidden_size,)
                or not np.isfinite(weight_range).all()
                or not np.isfinite(activation_rms).all()
                or np.any(weight_range < 0)
                or np.any(activation_rms < 0)
            ):
                raise ValueError(f"invalid per-channel statistics for {name}/{context}")
            raw_views.append(np.log(np.maximum(weight_range, eps)) + 0.5 * np.log(np.maximum(activation_rms, eps)))
            view_names.append(f"{context}:{name}")

    raw = np.stack(raw_views, axis=1)
    medians = np.median(raw, axis=0, keepdims=True)
    deviations = np.abs(raw - medians)
    mads = np.median(deviations, axis=0, keepdims=True)
    safe_scales = np.maximum(mads, 1e-6)
    profiles = (raw - medians) / safe_scales
    if not np.isfinite(profiles).all():
        raise ValueError("normalized risk profiles contain non-finite values")
    return profiles.astype(np.float64, copy=False), view_names


def _labels_from_order(order: np.ndarray, group_size: int) -> np.ndarray:
    labels = np.empty(order.size, dtype=np.int64)
    for group, begin in enumerate(range(0, order.size, group_size)):
        labels[order[begin : begin + group_size]] = group
    return labels


def _balanced_greedy_assignment(distances: np.ndarray, group_size: int) -> np.ndarray:
    """Assign each channel once and fill each group exactly using sorted low-cost edges."""
    channel_count, group_count = distances.shape
    if channel_count != group_count * group_size:
        raise ValueError("channel count must equal group count times capacity")

    channels = np.repeat(np.arange(channel_count, dtype=np.int64), group_count)
    groups = np.tile(np.arange(group_count, dtype=np.int64), channel_count)
    costs = distances.reshape(-1)
    edges = np.lexsort((groups, channels, costs))

    labels = np.full(channel_count, -1, dtype=np.int64)
    counts = np.zeros(group_count, dtype=np.int64)
    assigned = 0
    for edge in edges:
        channel = channels[edge]
        group = groups[edge]
        if labels[channel] >= 0 or counts[group] >= group_size:
            continue
        labels[channel] = group
        counts[group] += 1
        assigned += 1
        if assigned == channel_count:
            break
    if assigned != channel_count or np.any(counts != group_size):
        raise RuntimeError("balanced assignment did not fill every group exactly")
    return labels


def _centers(features: np.ndarray, labels: np.ndarray, group_count: int) -> np.ndarray:
    return np.stack(
        [features[labels == group].mean(axis=0) for group in range(group_count)],
        axis=0,
    )


def _within_group_objective(
    features: np.ndarray,
    labels: np.ndarray,
    group_count: int,
) -> float:
    centers = _centers(features, labels, group_count)
    residuals = features - centers[labels]
    return float(np.square(residuals).sum())


def _canonical_labels(labels: np.ndarray, features: np.ndarray) -> np.ndarray:
    group_count = int(labels.max()) + 1
    mean_profile = features.mean(axis=1)
    groups = list(range(group_count))
    groups.sort(
        key=lambda group: (
            float(mean_profile[labels == group].mean()),
            int(np.flatnonzero(labels == group).min()),
        )
    )
    remap = np.empty(group_count, dtype=np.int64)
    for new_label, old_label in enumerate(groups):
        remap[old_label] = new_label
    return remap[labels]


def _pca_order(features: np.ndarray) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    component = eigenvectors[:, int(np.argmax(eigenvalues))]
    pivot = int(np.argmax(np.abs(component)))
    if component[pivot] < 0:
        component = -component
    scores = centered @ component
    return np.argsort(scores, kind="stable")


def balanced_profile_order(
    profiles: np.ndarray,
    *,
    group_size: int = 128,
    max_iterations: int = 30,
    improvement_tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Cluster full per-channel profiles into equal-size groups deterministically.

    A scalar-mean grouping and a first-principal-component grouping are fixed,
    non-random initializations. The one with lower within-group multi-view
    squared deviation is refined by capacity-constrained balanced Lloyd steps.
    """
    features = np.asarray(profiles, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0 or not np.isfinite(features).all():
        raise ValueError("profiles must be a non-empty finite 2D matrix")
    channel_count, view_count = features.shape
    if group_size <= 0 or channel_count % group_size:
        raise ValueError("channel count must be divisible by a positive group size")
    group_count = channel_count // group_size

    scalar_scores = features.mean(axis=1)
    scalar_order = np.argsort(scalar_scores, kind="stable")
    scalar_labels = _labels_from_order(scalar_order, group_size)
    scalar_objective = _within_group_objective(features, scalar_labels, group_count)

    pc_order = _pca_order(features)
    pc_labels = _labels_from_order(pc_order, group_size)
    pc_objective = _within_group_objective(features, pc_labels, group_count)
    if pc_objective + improvement_tolerance < scalar_objective:
        labels = pc_labels
        initial_name = "first_principal_component"
        initial_objective = pc_objective
    else:
        labels = scalar_labels
        initial_name = "mean_profile"
        initial_objective = scalar_objective

    objective = _within_group_objective(features, labels, group_count)
    accepted_iterations = 0
    for _ in range(max_iterations):
        centers = _centers(features, labels, group_count)
        squared_norms = np.square(features).sum(axis=1, keepdims=True)
        center_norms = np.square(centers).sum(axis=1, keepdims=True).T
        distances = np.maximum(squared_norms + center_norms - 2.0 * features @ centers.T, 0.0)
        proposed = _balanced_greedy_assignment(distances, group_size)
        proposed_objective = _within_group_objective(features, proposed, group_count)
        if proposed_objective + improvement_tolerance >= objective:
            break
        labels = proposed
        objective = proposed_objective
        accepted_iterations += 1

    labels = _canonical_labels(labels, features)
    canonical_order: list[int] = []
    group_mean_scores: list[float] = []
    for group in range(group_count):
        members = np.flatnonzero(labels == group)
        member_order = members[np.argsort(scalar_scores[members], kind="stable")]
        canonical_order.extend(int(channel) for channel in member_order)
        group_mean_scores.append(float(scalar_scores[members].mean()))

    order = np.asarray(canonical_order, dtype=np.int64)
    canonical_objective = _within_group_objective(features, labels, group_count)
    scalar_labels_canonical = _canonical_labels(scalar_labels, features)
    changed_fraction = float(np.mean(labels != scalar_labels_canonical))
    metadata = {
        "channel_count": channel_count,
        "view_count": view_count,
        "group_size": group_size,
        "group_count": group_count,
        "initialization": initial_name,
        "initial_within_group_objective": initial_objective,
        "final_within_group_objective": canonical_objective,
        "scalar_mean_within_group_objective": scalar_objective,
        "pca_within_group_objective": pc_objective,
        "accepted_lloyd_iterations": accepted_iterations,
        "changed_group_assignment_fraction_vs_scalar_mean": changed_fraction,
        "group_mean_scalar_profile_scores": group_mean_scores,
        "deterministic": True,
    }
    return order, labels, metadata
