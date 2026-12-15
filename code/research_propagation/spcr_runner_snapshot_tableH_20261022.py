"""Real in-process single-GPU AFS-CBA runner.

This file is deliberately not a wrapper around the historical four-fold probe.
It loads the source and anchor once, captures four fixed source reconstruction
records, constructs each candidate block once, and then scores validation folds
one at a time against the same in-memory candidate object.  Candidate-level
decisions and AC-FS-CBA certificates are emitted after each validation-prefix
update.  The default policy stops at a certificate; ``--fixed-budget`` instead
evaluates a pre-frozen queue budget as a set and freezes all validation-gated
accepted blocks when that budget is exhausted.

In the default policy, an already accepted validation incumbent may also
trigger a pre-candidate dominance check. A middle queue item is skipped before
construction when its calibrated net-benefit upper bound cannot beat the
incumbent LCB; later queue items remain eligible. This non-prefix rule is
disabled for ``--fixed-budget`` and ``--audit-full-queue`` so those modes keep
their explicit accounting semantics.

``--dry-run`` only writes the queue/prefix plan.  ``--execute`` is required for
CUDA/model work.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Protocol, Sequence

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.replay_adaptive_fold_fs_cba import (  # noqa: E402
    _certificate_summary,
    _decision,
    _normalise_schedule,
    _ordered_fold_rows,
    _prefix_probe,
)
from research_propagation.run_anchor_calibrated_fs_cba_tcapsynth import (  # noqa: E402
    _assert_train_proxy_probe,
)
from research_propagation.select_anchor_calibrated_fs_cba import build_certificate  # noqa: E402
from research_propagation.select_fs_cba_policy import (  # noqa: E402
    _assert_train_selector,
    _finite,
    _sha256,
)


METHOD = "RAUBA-AFS-CBA-interruptible-in-process-v1"
DEFAULT_SOURCE_FOLD_COUNT = 4
VALIDATION_FOLD_COUNT = 4
REQUIRED_SEQLEN = 2048


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_keys(keys: Sequence[str]) -> str:
    payload = "\n".join(sorted(str(key) for key in keys)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, payload: dict[str, Any], *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_fold_csv(value: str) -> list[int]:
    try:
        folds = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("fold list must be comma-separated integers") from exc
    if not folds:
        raise ValueError("fold list must be non-empty")
    if folds != sorted(set(folds)):
        raise ValueError("fold list must be ascending without duplicates")
    return folds


def _gradient_norm(gradients: Sequence[Any]) -> float:
    return math.sqrt(
        sum(
            float(gradient.detach().float().square().sum())
            for gradient in gradients
            if gradient is not None
        )
    )


def _combine_reconstruction_and_suffix_gradients(
    *,
    reconstruction_gradients: Sequence[Any],
    suffix_gradients: Sequence[Any] | None,
    candidate_objective: str,
    suffix_linear_weight: float,
    suffix_norm_matching: bool,
) -> tuple[tuple[Any | None, ...], float | None, float, float | None]:
    if candidate_objective not in {"joint", "suffix_only"}:
        raise ValueError("candidate_objective must be 'joint' or 'suffix_only'")
    if suffix_gradients is None:
        if candidate_objective == "suffix_only":
            raise ValueError("suffix_only objective requires suffix gradients")
        return tuple(reconstruction_gradients), None, _gradient_norm(reconstruction_gradients), None
    if len(reconstruction_gradients) != len(suffix_gradients):
        raise ValueError("gradient sequences must have identical lengths")
    primary_norm = _gradient_norm(reconstruction_gradients)
    suffix_norm = _gradient_norm(suffix_gradients)
    if candidate_objective == "suffix_only":
        scale = suffix_linear_weight if suffix_linear_weight > 0.0 else 1.0
        return (
            tuple(
                None if suffix_gradient is None else scale * suffix_gradient
                for suffix_gradient in suffix_gradients
            ),
            scale,
            primary_norm,
            suffix_norm,
        )
    if suffix_norm_matching:
        scale = 0.0 if suffix_norm <= 1e-20 else suffix_linear_weight * primary_norm / suffix_norm
    else:
        scale = suffix_linear_weight
    import torch

    return (
        tuple(
            None
            if source_gradient is None and suffix_gradient is None
            else (
                (torch.zeros_like(suffix_gradient) if source_gradient is None else source_gradient)
                + scale
                * (
                    torch.zeros_like(source_gradient)
                    if suffix_gradient is None
                    else suffix_gradient
                )
            )
            for source_gradient, suffix_gradient in zip(reconstruction_gradients, suffix_gradients)
        ),
        scale,
        primary_norm,
        suffix_norm,
    )


def _queue(selector: dict[str, Any], candidate_limit: int | None) -> list[int]:
    _assert_train_selector(selector)
    queue = [int(block) for block in selector["ordered_acquisition_queue"]]
    if candidate_limit is not None:
        if candidate_limit <= 0:
            raise ValueError("candidate-limit must be positive")
        queue = queue[:candidate_limit]
    if not queue:
        raise ValueError("candidate queue is empty")
    return queue


def build_plan(
    *,
    selector: dict[str, Any],
    source: Path,
    anchor: Path,
    run_dir: Path,
    validation_schedule: Sequence[int],
    min_folds: int,
    source_fold_count: int = DEFAULT_SOURCE_FOLD_COUNT,
    candidate_limit: int | None = None,
    lane: str = "afs_cba_interruptible",
    audit_full_queue: bool = False,
    fixed_budget: bool = False,
    dominance_calibration_mode: str = "reuse_observed",
    dominance_calibration_folds: Sequence[int] | None = None,
    dominance_decision_folds: Sequence[int] | None = None,
    unified_crossfit_selection: bool = False,
    anchor_proximal_weight: float = 0.0,
    suffix_linear_weight: float = 0.0,
    data_role_manifest: Path | None = None,
    qdq_displacement_ratio: float = 0.10,
    anchor_representation: str = "packed",
    candidate_symmetric: bool = True,
    suffix_norm_matching: bool = True,
    candidate_objective: str = "joint",
    qdq_projection: bool = True,
    reconstruction_context: str = "source",
) -> dict[str, Any]:
    queue = _queue(selector, candidate_limit)
    schedule = _normalise_schedule(
        validation_schedule,
        max_folds=VALIDATION_FOLD_COUNT,
        min_folds=min_folds,
    )
    if dominance_calibration_mode not in {"reuse_observed", "cross_fold"}:
        raise ValueError("dominance calibration mode must be 'reuse_observed' or 'cross_fold'")
    if dominance_calibration_mode == "cross_fold":
        if not dominance_calibration_folds or not dominance_decision_folds:
            raise ValueError("cross_fold mode requires calibration and decision folds")
        if set(dominance_calibration_folds) & set(dominance_decision_folds):
            raise ValueError("calibration and decision folds must be disjoint")
    if unified_crossfit_selection and dominance_calibration_mode != "cross_fold":
        raise ValueError("unified cross-fit selection requires cross_fold dominance mode")
    _finite(anchor_proximal_weight, "anchor_proximal_weight")
    if anchor_proximal_weight < 0.0:
        raise ValueError("anchor_proximal_weight must be non-negative")
    _finite(suffix_linear_weight, "suffix_linear_weight")
    if suffix_linear_weight < 0.0:
        raise ValueError("suffix_linear_weight must be non-negative")
    if source_fold_count not in {2, 4, 8, 16}:
        raise ValueError("source_fold_count must be one of 2, 4, 8, 16")
    _finite(qdq_displacement_ratio, "qdq_displacement_ratio")
    if qdq_displacement_ratio <= 0.0:
        raise ValueError("qdq_displacement_ratio must be positive")
    if anchor_representation not in {"packed", "dense_qdq"}:
        raise ValueError("anchor_representation must be 'packed' or 'dense_qdq'")
    if candidate_objective not in {"joint", "suffix_only"}:
        raise ValueError("candidate_objective must be 'joint' or 'suffix_only'")
    if reconstruction_context not in {"source", "anchor"}:
        raise ValueError("reconstruction_context must be 'source' or 'anchor'")
    return {
        "method": METHOD,
        "lane": lane,
        "runner_kind": "single_process_single_gpu",
        "subprocess_probe_used": False,
        "offline_prefix_replay": False,
        "source": str(source),
        "anchor": str(anchor),
        "run_dir": str(run_dir),
        "frozen_candidate_blocks": queue,
        "selection_frozen_before_validation": True,
        "selection_frozen_before_quality": True,
        "candidate_source_fold_count": int(source_fold_count),
        "candidate_task_gradient_fold_count": VALIDATION_FOLD_COUNT,
        "fixed_source_records": True,
        "data_role_manifest": None if data_role_manifest is None else str(data_role_manifest),
        "data_role_manifest_sha256": (
            None
            if data_role_manifest is None or not data_role_manifest.exists()
            else _sha256(data_role_manifest)
        ),
        "data_role_protocol": (
            "legacy_concatenated_prefix_windows"
            if data_role_manifest is None
            else "document_disjoint_role_manifest"
        ),
        "legacy_selector_provenance": True,
        "selector_queue_provenance": "historical_selector_queue_not_rebuilt_from_data_role_manifest",
        "qdq_displacement_ratio": float(qdq_displacement_ratio),
        "anchor_representation": anchor_representation,
        "candidate_symmetric": bool(candidate_symmetric),
        "suffix_norm_matching": bool(suffix_norm_matching),
        "candidate_objective": candidate_objective,
        "qdq_projection": bool(qdq_projection),
        "reconstruction_context": reconstruction_context,
        "candidate_constructed_once_per_block": True,
        "candidate_reused_across_prefixes": True,
        "audit_full_queue": bool(audit_full_queue),
        "fixed_budget": bool(fixed_budget),
        "pre_candidate_dominance_enabled": not bool(audit_full_queue or fixed_budget),
        "dominance_calibration_mode": dominance_calibration_mode,
        "dominance_calibration_folds": (
            None
            if dominance_calibration_folds is None
            else [int(fold) for fold in dominance_calibration_folds]
        ),
        "dominance_decision_folds": (
            None
            if dominance_decision_folds is None
            else [int(fold) for fold in dominance_decision_folds]
        ),
        "unified_crossfit_selection": bool(unified_crossfit_selection),
        "anchor_proximal_weight": float(anchor_proximal_weight),
        "suffix_linear_weight": float(suffix_linear_weight),
        # Bonferroni budget for repeated pre-candidate certificates.  The
        # frozen queue is the maximum number of candidate-level tests the
        # deployment policy can issue, including blocks later skipped.
        "dominance_familywise_test_budget": len(queue),
        "validation_scoring_schedule": schedule,
        "min_folds": int(min_folds),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "steps": [
            {
                "candidate_index": index,
                "block": block,
                "construct_candidate_once": True,
                "candidate_source_fold_count": int(source_fold_count),
                "candidate_task_gradient_fold_count": VALIDATION_FOLD_COUNT,
                "score_validation_prefixes": schedule,
                "candidate_reused_across_prefixes": True,
            }
            for index, block in enumerate(queue)
        ],
    }


def freeze_manifest(
    *,
    plan: dict[str, Any],
    train_selector: Path,
    selector_probe: Path | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": METHOD,
        "source": plan["source"],
        "anchor": plan["anchor"],
        "train_selector": str(train_selector.resolve()),
        "train_selector_sha256": _sha256(train_selector),
        "frozen_candidate_blocks": plan["frozen_candidate_blocks"],
        "selection_frozen_before_validation": True,
        "selection_frozen_before_quality": True,
        "candidate_source_fold_count": int(plan.get("candidate_source_fold_count", DEFAULT_SOURCE_FOLD_COUNT)),
        "candidate_task_gradient_fold_count": plan.get(
            "candidate_task_gradient_fold_count", VALIDATION_FOLD_COUNT
        ),
        "fixed_source_records": True,
        "data_role_manifest": plan.get("data_role_manifest"),
        "data_role_manifest_sha256": plan.get("data_role_manifest_sha256"),
        "data_role_protocol": plan.get(
            "data_role_protocol", "legacy_concatenated_prefix_windows"
        ),
        "legacy_selector_provenance": bool(plan.get("legacy_selector_provenance", True)),
        "selector_queue_provenance": plan.get(
            "selector_queue_provenance",
            "historical_selector_queue_not_rebuilt_from_data_role_manifest",
        ),
        "qdq_displacement_ratio": float(plan.get("qdq_displacement_ratio", 0.10)),
        "anchor_representation": plan.get("anchor_representation", "packed"),
        "candidate_symmetric": bool(plan.get("candidate_symmetric", True)),
        "suffix_norm_matching": bool(plan.get("suffix_norm_matching", True)),
        "candidate_objective": plan.get("candidate_objective", "joint"),
        "qdq_projection": bool(plan.get("qdq_projection", True)),
        "reconstruction_context": plan.get("reconstruction_context", "source"),
        "candidate_reused_across_prefixes": True,
        "audit_full_queue": bool(plan.get("audit_full_queue", False)),
        "fixed_budget": bool(plan.get("fixed_budget", False)),
        "pre_candidate_dominance_enabled": bool(
            plan.get("pre_candidate_dominance_enabled", False)
        ),
        "dominance_calibration_mode": plan.get(
            "dominance_calibration_mode", "reuse_observed"
        ),
        "dominance_calibration_folds": plan.get("dominance_calibration_folds"),
        "dominance_decision_folds": plan.get("dominance_decision_folds"),
        "unified_crossfit_selection": bool(plan.get("unified_crossfit_selection", False)),
        "dominance_familywise_test_budget": plan.get(
            "dominance_familywise_test_budget"
        ),
        "anchor_proximal_weight": float(plan.get("anchor_proximal_weight", 0.0)),
        "suffix_linear_weight": float(plan.get("suffix_linear_weight", 0.0)),
        "accepted_set_frozen": False,
        "accepted_blocks": [],
        "candidate_skip_certificate": None,
        "skipped_before_construction": [],
        "candidate_exists_at_freeze": False,
        "deployable_checkpoint_exists_at_freeze": False,
        "candidate_materialized_after_freeze": False,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "cost": {
            "model_loads": 0,
            "model_load_seconds": 0.0,
            "source_context_seconds": 0.0,
            "anchor_context_seconds": 0.0,
            "source_context_capture_folds": 0,
            "anchor_context_capture_folds": 0,
            "candidate_constructions": 0,
            "candidate_construction_seconds": 0.0,
            "candidate_optimizer_steps": 0,
            "validation_fold_scores": 0,
            "validation_score_seconds": 0.0,
            "quality_cost_seconds": 0.0,
        },
        "frozen_at_unix": time.time(),
    }
    if selector_probe is not None:
        payload["selector_probe"] = str(selector_probe.resolve())
        payload["selector_probe_sha256"] = _sha256(selector_probe)
    return payload


def freeze_accepted_set(
    manifest: dict[str, Any],
    *,
    accepted_blocks: Sequence[int],
    certificate_path: Path,
    reason: str,
) -> dict[str, Any]:
    accepted = [int(block) for block in accepted_blocks]
    if manifest.get("accepted_set_frozen") is True:
        if [int(block) for block in manifest.get("accepted_blocks", [])] != accepted:
            raise ValueError("accepted set is already frozen and cannot be changed")
        return dict(manifest)
    result = dict(manifest)
    result["accepted_blocks"] = accepted
    result["accepted_set_frozen"] = True
    result["accepted_set_frozen_at_unix"] = time.time()
    result["accepted_set_freeze_reason"] = reason
    result["certificate"] = str(certificate_path.resolve())
    if certificate_path.exists():
        result["certificate_sha256"] = _sha256(certificate_path)
    return result


class Candidate(Protocol):
    block: int
    construction_cost: dict[str, Any]

    def score_fold(self, fold_index: int) -> dict[str, Any]:
        """Score exactly one validation fold using the already-built candidate."""

    def close(self) -> None:
        """Release candidate resources."""


class CandidateBackend(Protocol):
    cost: dict[str, Any]

    def setup(self) -> None:
        """Load models and capture fixed source/anchor records."""

    def construct_candidate(self, block: int) -> Candidate:
        """Construct one candidate object exactly once."""

    def close(self) -> None:
        """Release backend resources."""


def _mean_probe_seconds(rows_by_block: dict[int, list[dict[str, Any]]], elapsed: float) -> float:
    return max(1e-12, elapsed / max(1, len(rows_by_block)))


def _validation_probe_from_rows(rows_by_block: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    max_fold = max((int(row["fold"]) for rows in rows_by_block.values() for row in rows), default=-1)
    records: list[dict[str, Any]] = []
    for fold in range(max_fold + 1):
        blocks = [
            dict(row)
            for rows in rows_by_block.values()
            for row in rows
            if int(row["fold"]) == fold
        ]
        if blocks:
            records.append({"segment": fold, "blocks": blocks})
    return {
        "method": f"{METHOD}-prefix-validation-rows",
        "dataset": "wikitext/wikitext-2-raw-v1:validation",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "records": records,
        "cost": {"elapsed_seconds": 1.0},
    }


def _selector_with_queue(selector: Mapping[str, Any], queue: Sequence[int]) -> dict[str, Any]:
    """Return a train selector view whose queue is the active unskipped queue."""

    active_queue = [int(block) for block in queue]
    if active_queue != list(dict.fromkeys(active_queue)):
        raise ValueError("active selector queue contains duplicate blocks")
    result = dict(selector)
    result["ordered_acquisition_queue"] = active_queue
    return result


def _build_certificate_for_prefix(
    *,
    selector: dict[str, Any],
    rows_by_block: dict[int, list[dict[str, Any]]],
    observed_blocks: Sequence[int],
    fold_limits: dict[int, int],
    confidence_z: float,
    threshold: float,
    safety_margin_cap: float,
    alpha: float,
    cost_per_candidate_seconds: float,
    cost_penalty: float,
    max_relative_ppl_degradation: float | None,
    proxy_gate_mode: str,
    calibration_folds: Sequence[int] | None = None,
    decision_folds: Sequence[int] | None = None,
    familywise_test_budget: int | None = None,
) -> dict[str, Any]:
    prefix_probe = _prefix_probe(
        _validation_probe_from_rows(rows_by_block),
        rows_by_block,
        observed_blocks,
        fold_limits,
    )
    return build_certificate(
        selector,
        prefix_probe,
        alpha=alpha,
        confidence_z=confidence_z,
        min_validation_gain=threshold,
        safety_margin_cap=safety_margin_cap,
        cost_per_candidate_seconds=cost_per_candidate_seconds,
        cost_penalty=cost_penalty,
        max_relative_ppl_degradation=max_relative_ppl_degradation,
        observed_blocks=observed_blocks,
        proxy_gate_mode=proxy_gate_mode,
        calibration_folds=calibration_folds,
        decision_folds=decision_folds,
        familywise_test_budget=familywise_test_budget,
    )


def _future_unskipped_blocks(
    plan: Mapping[str, Any],
    *,
    after_step_index: int,
    skipped: set[int],
) -> list[int]:
    return [
        int(step["block"])
        for step in plan["steps"][after_step_index + 1 :]
        if int(step["block"]) not in skipped
    ]


def _active_selector_for_certificate(
    selector: dict[str, Any],
    *,
    observed_blocks: Sequence[int],
    plan: Mapping[str, Any],
    step_index: int,
    skipped: set[int],
    audit_full_queue: bool,
    fixed_budget: bool,
) -> dict[str, Any]:
    if audit_full_queue or fixed_budget or not skipped:
        return selector
    return _selector_with_queue(
        selector,
        [*observed_blocks, *_future_unskipped_blocks(plan, after_step_index=step_index, skipped=skipped)],
    )


def _pre_candidate_dominance_trace(
    *,
    selector: dict[str, Any],
    rows_by_block: dict[int, list[dict[str, Any]]],
    observed_blocks: Sequence[int],
    block: int,
    started: float,
    confidence_z: float,
    threshold: float,
    safety_margin_cap: float,
    alpha: float,
    cost_penalty: float,
    max_relative_ppl_degradation: float | None,
    proxy_gate_mode: str,
    dominance_calibration_mode: str,
    calibration_folds: Sequence[int] | None,
    decision_folds: Sequence[int] | None,
    familywise_test_budget: int | None,
) -> dict[str, Any] | None:
    """Try to exclude one candidate before materialising it.

    The existing FS-CBA certificate deliberately requires observed blocks to
    be a queue prefix.  To keep that audit property while allowing a middle
    candidate to be skipped, this function builds a temporary queue view:
    ``observed_blocks + [block]``.  If that one unobserved block is excluded
    by the same calibrated proxy/cost bound, the caller may skip it and later
    continue with subsequent blocks using a new active queue view.
    """

    if not observed_blocks:
        return None
    if any(int(item) not in rows_by_block for item in observed_blocks):
        return None
    active_selector = _selector_with_queue(selector, [*observed_blocks, int(block)])
    fold_limits = {int(observed): len(rows_by_block[int(observed)]) for observed in observed_blocks}
    if dominance_calibration_mode not in {"reuse_observed", "cross_fold"}:
        raise ValueError("unsupported dominance calibration mode")
    certificate_calibration_folds = None
    certificate_decision_folds = None
    if dominance_calibration_mode == "cross_fold":
        certificate_calibration_folds = (
            None if calibration_folds is None else [int(fold) for fold in calibration_folds]
        )
        certificate_decision_folds = (
            None if decision_folds is None else [int(fold) for fold in decision_folds]
        )
        if not certificate_calibration_folds or not certificate_decision_folds:
            return {
                "block": int(block),
                "skip": False,
                "reason": "cross_fold_insufficient_folds",
                "candidate_constructed": False,
                "quality_metrics_read": False,
                "heldout_or_test_read": False,
                "independent_calibration": True,
                "calibration_reuses_incumbent_validation_folds": False,
            }
        calibration_set = set(certificate_calibration_folds)
        decision_set = set(certificate_decision_folds)
        for observed_block in observed_blocks:
            available_folds = {
                int(row.get("fold"))
                for row in rows_by_block[int(observed_block)]
                if "fold" in row
            }
            if not calibration_set <= available_folds or not decision_set <= available_folds:
                return {
                    "block": int(block),
                    "skip": False,
                    "reason": "cross_fold_insufficient_folds",
                    "candidate_constructed": False,
                    "quality_metrics_read": False,
                    "heldout_or_test_read": False,
                    "independent_calibration": True,
                    "calibration_reuses_incumbent_validation_folds": False,
                }
    try:
        certificate = _build_certificate_for_prefix(
            selector=active_selector,
            rows_by_block=rows_by_block,
            observed_blocks=observed_blocks,
            fold_limits=fold_limits,
            confidence_z=confidence_z,
            threshold=threshold,
            safety_margin_cap=safety_margin_cap,
            alpha=alpha,
            cost_per_candidate_seconds=_mean_probe_seconds(
                rows_by_block,
                time.perf_counter() - started,
            ),
            cost_penalty=cost_penalty,
            max_relative_ppl_degradation=max_relative_ppl_degradation,
            proxy_gate_mode=proxy_gate_mode,
            calibration_folds=certificate_calibration_folds,
            decision_folds=certificate_decision_folds,
            familywise_test_budget=familywise_test_budget,
        )
    except ValueError as exc:
        return {
            "block": int(block),
            "skip": False,
            "reason": "dominance_certificate_unavailable",
            "error": str(exc),
            "candidate_constructed": False,
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
            "independent_calibration": dominance_calibration_mode == "cross_fold",
            "calibration_reuses_incumbent_validation_folds": dominance_calibration_mode
            != "cross_fold",
        }
    bounds = [
        dict(bound)
        for bound in certificate.get("remaining_block_bounds", [])
        if isinstance(bound, Mapping) and int(bound.get("block", -1)) == int(block)
    ]
    bound = bounds[0] if bounds else {}
    observed_summaries = certificate.get("observed_summaries", [])
    accepted_lcbs = [
        float(summary["validation_lcb"])
        for summary in observed_summaries
        if isinstance(summary, Mapping) and bool(summary.get("accepted"))
    ]
    accepted_lcb = max(accepted_lcbs, default=None)
    dominance_margin = max(0.0, float(safety_margin_cap))
    dominance_threshold = (
        None if accepted_lcb is None else accepted_lcb - dominance_margin
    )
    net_benefit_upper = (
        None
        if not bound
        else float(bound.get("net_benefit_upper_bound", float("inf")))
    )
    # Unlike the older prefix stop, this is an incumbent-dominance test: a
    # candidate may be skipped even when its net upper bound is still positive,
    # provided it cannot beat the best already accepted block.  This is the
    # mechanism that permits a middle block to be skipped while a later block
    # remains eligible for construction.
    skip = bool(
        accepted_lcb is not None
        and net_benefit_upper is not None
        and net_benefit_upper <= dominance_threshold
    )
    return {
        "block": int(block),
        "skip": skip,
        "reason": (
            "pre_candidate_dominance_excluded"
            if skip
            else "pre_candidate_dominance_not_excluded"
        ),
        "active_queue": [*map(int, observed_blocks), int(block)],
        "observed_validation_blocks": [int(item) for item in observed_blocks],
        "candidate_bound": bound,
        "accepted_lcb": accepted_lcb,
        "dominance_margin": dominance_margin,
        "dominance_threshold": dominance_threshold,
        "net_benefit_upper_bound": net_benefit_upper,
        # The current production certificate intentionally reuses the
        # incumbent's validation folds for anchor calibration.  Exposing this
        # explicitly prevents downstream reports from implying independent
        # calibration when only a sensitivity replay was run.
        "independent_calibration": dominance_calibration_mode == "cross_fold",
        "calibration_reuses_incumbent_validation_folds": dominance_calibration_mode
        != "cross_fold",
        "calibration_mode": dominance_calibration_mode,
        "calibration_folds": certificate.get("calibration_folds"),
        "decision_folds": certificate.get("decision_folds"),
        "familywise_test_budget": certificate.get("familywise_test_budget"),
        "alpha_spending_scope": certificate.get("alpha_spending_scope"),
        "certificate": _certificate_summary(certificate),
        "candidate_constructed": False,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
    }


def _augment_stop_certificate_with_pre_skips(
    certificate: Mapping[str, Any],
    *,
    skipped_before_construction: Sequence[int],
    dominance_traces: Sequence[Mapping[str, Any]],
    original_queue: Sequence[int],
) -> dict[str, Any]:
    """Attach non-prefix pre-candidate skips to a deployable stop certificate."""

    skipped = [int(block) for block in skipped_before_construction]
    if not skipped:
        return dict(certificate)
    skipped_bounds = []
    for trace in dominance_traces:
        if not bool(trace.get("skip")) or not isinstance(trace.get("candidate_bound"), Mapping):
            continue
        bound = dict(trace["candidate_bound"])
        bound["excluded_by_certificate"] = True
        bound["pre_candidate_dominance_excluded"] = True
        bound["accepted_lcb"] = trace.get("accepted_lcb")
        bound["dominance_margin"] = trace.get("dominance_margin")
        bound["dominance_threshold"] = trace.get("dominance_threshold")
        bound["independent_calibration"] = bool(trace.get("independent_calibration"))
        bound["calibration_reuses_incumbent_validation_folds"] = bool(
            trace.get("calibration_reuses_incumbent_validation_folds")
        )
        # Keep the split attached to every skipped bound, rather than only at
        # the aggregate certificate level.  This makes each exclusion
        # independently auditable when several non-prefix blocks are skipped.
        bound["calibration_folds"] = trace.get("calibration_folds")
        bound["decision_folds"] = trace.get("decision_folds")
        bound["familywise_test_budget"] = trace.get("familywise_test_budget")
        bound["alpha_spending_scope"] = trace.get("alpha_spending_scope")
        skipped_bounds.append(bound)
    existing_bounds = [
        dict(bound)
        for bound in certificate.get("remaining_block_bounds", [])
        if isinstance(bound, Mapping) and int(bound.get("block", -1)) not in set(skipped)
    ]
    payload = dict(certificate)
    payload["remaining_block_bounds"] = [*skipped_bounds, *existing_bounds]
    payload["frozen_queue"] = [int(block) for block in original_queue]
    payload["effective_frozen_queue"] = [
        int(block) for block in certificate.get("frozen_queue", [])
    ]
    payload["original_frozen_queue"] = [int(block) for block in original_queue]
    payload["skipped_before_construction"] = skipped
    payload["pre_candidate_dominance_traces"] = [dict(trace) for trace in dominance_traces]
    nested = dict(payload.get("certificate", {}))
    cross_fold_traces = [
        trace
        for trace in dominance_traces
        if bool(trace.get("skip")) and bool(trace.get("independent_calibration"))
    ]
    reused_traces = [
        trace
        for trace in dominance_traces
        if bool(trace.get("skip"))
        and bool(trace.get("calibration_reuses_incumbent_validation_folds"))
    ]
    if cross_fold_traces and not reused_traces:
        payload["calibration_mode"] = "fixed_cross_fold"
        payload["calibration_folds"] = cross_fold_traces[0].get("calibration_folds")
        payload["decision_folds"] = cross_fold_traces[0].get("decision_folds")
        payload["familywise_test_budget"] = cross_fold_traces[0].get(
            "familywise_test_budget"
        )
        payload["alpha_spending_scope"] = cross_fold_traces[0].get(
            "alpha_spending_scope"
        )
        payload["independent_calibration"] = True
        payload["calibration_reuses_incumbent_validation_folds"] = False
        nested["calibration_mode"] = "fixed_cross_fold"
        nested["calibration_folds"] = cross_fold_traces[0].get("calibration_folds")
        nested["decision_folds"] = cross_fold_traces[0].get("decision_folds")
        nested["familywise_test_budget"] = cross_fold_traces[0].get(
            "familywise_test_budget"
        )
        nested["alpha_spending_scope"] = cross_fold_traces[0].get(
            "alpha_spending_scope"
        )
        nested["independent_calibration"] = True
        nested["calibration_reuses_incumbent_validation_folds"] = False
    elif cross_fold_traces and reused_traces:
        payload["calibration_mode"] = "mixed"
        payload["independent_calibration"] = False
        payload["calibration_reuses_incumbent_validation_folds"] = True
        nested["calibration_mode"] = "mixed"
        nested["independent_calibration"] = False
        nested["calibration_reuses_incumbent_validation_folds"] = True
    nested["certificate_basis"] = "pre_candidate_incumbent_dominance"
    nested["pre_candidate_dominance_enabled"] = True
    nested["pre_candidate_dominance_skipped_blocks"] = skipped
    nested["all_remaining_blocks_excluded"] = True
    if nested.get("stop"):
        nested["reason"] = "pre_candidate_dominance_and_validation_stop"
    else:
        nested["stop"] = True
        nested["reason"] = "pre_candidate_dominance_queue_exhausted"
    payload["certificate"] = nested
    return payload


def _annotate_selection_certificate(
    certificate: Mapping[str, Any],
    *,
    unified_crossfit_selection: bool,
    decision_folds: Sequence[int] | None,
    familywise_test_budget: int | None,
) -> dict[str, Any]:
    """Record which folds controlled candidate acceptance.

    The historical runner accepts a candidate from the full validation
    prefix, while the cross-fold dominance certificate uses a disjoint
    calibration/decision split.  In unified mode, acceptance is evaluated
    only on the pre-registered decision folds as well, so the proxy
    calibration rows cannot silently influence either side of the selection
    gate.  This is a split-selection protocol, not an unconditional
    held-out guarantee.
    """

    payload = dict(certificate)
    selection_mode = (
        "unified_crossfit_selection"
        if unified_crossfit_selection
        else "legacy_full_prefix_acceptance"
    )
    folds = None if decision_folds is None else [int(fold) for fold in decision_folds]
    payload["selection_mode"] = selection_mode
    payload["selection_decision_folds"] = folds
    payload["selection_folds_disjoint_from_calibration"] = bool(
        unified_crossfit_selection
    )
    payload["selection_familywise_test_budget"] = (
        familywise_test_budget if unified_crossfit_selection else None
    )
    nested = dict(payload.get("certificate", {}))
    nested["selection_mode"] = selection_mode
    nested["selection_decision_folds"] = folds
    nested["selection_folds_disjoint_from_calibration"] = bool(
        unified_crossfit_selection
    )
    nested["selection_familywise_test_budget"] = (
        familywise_test_budget if unified_crossfit_selection else None
    )
    payload["certificate"] = nested
    return payload


def _null_anchor_stop_certificate(
    certificate: Mapping[str, Any],
    *,
    observed_blocks: Sequence[int],
    queue: Sequence[int],
) -> dict[str, Any]:
    """Turn an exhausted all-rejected queue into a deployable null-arm stop.

    The unmodified runner treated ``accepted_blocks=[]`` as no certificate,
    even when every frozen candidate had been constructed and rejected.  The
    anchor is a valid zero-change arm, so an exhausted all-rejected queue can
    safely freeze the empty replacement set and materialize the anchor.  This
    fallback is deliberately unavailable while unobserved candidates remain.
    """

    payload = dict(certificate)
    payload["accepted_blocks"] = []
    payload["rejected_blocks"] = [int(block) for block in observed_blocks]
    payload["frozen_queue"] = [int(block) for block in queue]
    payload["observed_validation_blocks"] = [int(block) for block in observed_blocks]
    nested = dict(payload.get("certificate", {}))
    nested.update(
        {
            "stop": True,
            "reason": "null_anchor_fallback_after_full_queue",
            "all_remaining_blocks_excluded": True,
            "statistical_stop_without_cost_penalty": True,
            "stop_depends_on_cost_penalty": False,
            "max_unobserved_net_benefit_upper_bound": None,
            "max_unobserved_benefit_upper_bound": None,
            "certificate_basis": "null_anchor_safe_fallback",
            "null_anchor_fallback": True,
        }
    )
    payload["certificate"] = nested
    payload["null_anchor_fallback"] = True
    payload["interpretation"] = (
        "Every frozen candidate was constructed and rejected by the validation gate; "
        "the empty accepted set freezes the unchanged anchor as a safe null arm."
    )
    return payload


def _candidate_skip_certificate(stop_certificate: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Materialise an auditable certificate for candidates skipped before construction.

    The certificate is intentionally weaker than a held-out quality guarantee:
    it records that every skipped block had non-positive *net* benefit upper
    bound after the calibrated proxy and candidate-cost penalty were applied.
    Keeping this separate from the deployment stop certificate makes the
    conditional assumption and the raw (pre-cost) benefit bound explicit.
    """

    if not isinstance(stop_certificate, Mapping):
        return None
    bounds = stop_certificate.get("remaining_block_bounds")
    if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes)):
        return None
    skipped = [
        dict(bound)
        for bound in bounds
        if isinstance(bound, Mapping)
        and bool(
            bound.get("excluded_by_certificate")
            or bound.get("pre_candidate_dominance_excluded")
        )
    ]
    if not skipped:
        return None
    certificate = stop_certificate.get("certificate", {})
    if not isinstance(certificate, Mapping):
        certificate = {}
    uses_dominance = any(
        bool(bound.get("pre_candidate_dominance_excluded")) for bound in skipped
    )
    familywise_test_budget = certificate.get("familywise_test_budget")
    if familywise_test_budget is None:
        familywise_test_budget = skipped[0].get("familywise_test_budget")
    alpha_spending_scope = certificate.get("alpha_spending_scope")
    if alpha_spending_scope is None:
        alpha_spending_scope = skipped[0].get("alpha_spending_scope")
    return {
        # Keep the historical method identifier stable for downstream parsers,
        # while exposing the stronger non-prefix variant explicitly.  This
        # avoids mislabelling a zero-cost dominance certificate as an ordinary
        # cost-penalty early stop.
        "method": "RAUBA-cost-regularized-candidate-skip-v1",
        "certificate_variant": (
            "pre_candidate_incumbent_dominance-v1"
            if uses_dominance
            else "net_benefit_cost_regularized-v1"
        ),
        "certificate_type": (
            "conditional_incumbent_dominance_upper_bound"
            if uses_dominance
            else "conditional_net_benefit_upper_bound"
        ),
        "skipped_blocks": [int(bound["block"]) for bound in skipped],
        "remaining_bounds": skipped,
        "familywise_test_budget": familywise_test_budget,
        "alpha_spending_scope": alpha_spending_scope,
        "observed_validation_blocks": [
            int(block) for block in stop_certificate.get("observed_validation_blocks", [])
        ],
        "frozen_queue": [int(block) for block in stop_certificate.get("frozen_queue", [])],
        "stop_reason": certificate.get("reason"),
        "all_remaining_blocks_excluded": bool(certificate.get("all_remaining_blocks_excluded")),
        "raw_benefit_upper_bound_positive": any(
            float(bound.get("benefit_upper_bound", 0.0)) > float(certificate.get("threshold", 0.0))
            for bound in skipped
        ),
        "net_benefit_upper_bound_non_positive": all(
            float(bound.get("net_benefit_upper_bound", 0.0))
            <= float(certificate.get("threshold", 0.0))
            for bound in skipped
        ),
        "pre_candidate_dominance_used": uses_dominance,
        "dominance_upper_bound_not_better_than_incumbent": all(
            bound.get("accepted_lcb") is not None
            and float(bound.get("net_benefit_upper_bound", float("inf")))
            <= float(bound.get("dominance_threshold", float("inf")))
            for bound in skipped
        ),
        "proxy_gate_mode": certificate.get("proxy_gate_mode"),
        "signed_gate_is_assumption_conditional": bool(
            certificate.get("signed_gate_is_assumption_conditional")
        ),
        "cost_model": dict(stop_certificate.get("cost_model", {})),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "selection_frozen_before_quality": True,
        "independent_calibration": any(
            bool(bound.get("independent_calibration")) for bound in skipped
        ),
        "calibration_reuses_incumbent_validation_folds": any(
            bool(bound.get("calibration_reuses_incumbent_validation_folds"))
            for bound in skipped
        ),
        "interpretation": (
            "Skipped candidates are excluded only under the calibrated proxy and cost model; "
            "this is not an unconditional held-out quality guarantee."
        ),
    }


def run_in_process(
    *,
    selector: dict[str, Any],
    backend: CandidateBackend,
    plan: dict[str, Any],
    confidence_z: float = 1.0,
    threshold: float = 0.0,
    safety_margin_cap: float = 0.0,
    alpha: float = 0.10,
    cost_penalty: float = 0.0,
    max_relative_ppl_degradation: float | None = 0.01,
    proxy_gate_mode: str = "signed_mean",
    audit_full_queue: bool = False,
    fixed_budget: bool = False,
    dominance_calibration_mode: str = "reuse_observed",
    dominance_calibration_folds: Sequence[int] | None = None,
    dominance_decision_folds: Sequence[int] | None = None,
    unified_crossfit_selection: bool = False,
) -> dict[str, Any]:
    """Run the true interruptible loop in one process.

    The backend is responsible for real model work.  Tests pass a fake backend
    to verify control flow without CUDA.  The production backend below uses the
    same lower-level primitives as ``probe_tcap_suffix_counterfactual`` but does
    not call that probe's CLI or subprocess.
    """

    _assert_train_selector(selector)
    if dominance_calibration_mode not in {"reuse_observed", "cross_fold"}:
        raise ValueError("dominance calibration mode must be 'reuse_observed' or 'cross_fold'")
    if dominance_calibration_mode == "cross_fold":
        if not dominance_calibration_folds or not dominance_decision_folds:
            raise ValueError("cross_fold mode requires calibration and decision folds")
        if set(dominance_calibration_folds) & set(dominance_decision_folds):
            raise ValueError("calibration and decision folds must be disjoint")
    if unified_crossfit_selection and dominance_calibration_mode != "cross_fold":
        raise ValueError("unified cross-fit selection requires cross_fold dominance mode")
    if unified_crossfit_selection and not dominance_decision_folds:
        raise ValueError("unified cross-fit selection requires decision folds")
    schedule = [int(value) for value in plan["validation_scoring_schedule"]]
    min_folds = int(plan.get("min_folds", min(schedule)))
    if min_folds < 2 or min_folds > VALIDATION_FOLD_COUNT:
        raise ValueError("plan min_folds must lie in [2, 4]")
    familywise_test_budget = (
        int(plan.get("dominance_familywise_test_budget", len(plan["steps"])))
        if dominance_calibration_mode == "cross_fold"
        else None
    )
    rows_by_block: dict[int, list[dict[str, Any]]] = {}
    observed_blocks: list[int] = []
    traces: list[dict[str, Any]] = []
    started = time.perf_counter()
    accepted_blocks: list[int] = []
    packed_by_block: dict[int, dict[str, Any]] = {}
    stop_certificate: dict[str, Any] | None = None
    skipped_before_construction: list[int] = []
    dominance_traces: list[dict[str, Any]] = []
    skipped_set: set[int] = set()
    backend.setup()
    try:
        for step_index, step in enumerate(plan["steps"]):
            block = int(step["block"])
            pending_dominance_trace: dict[str, Any] | None = None
            if not audit_full_queue and not fixed_budget:
                dominance_trace = _pre_candidate_dominance_trace(
                    selector=selector,
                    rows_by_block=rows_by_block,
                    observed_blocks=observed_blocks,
                    block=block,
                    started=started,
                    confidence_z=confidence_z,
                    threshold=threshold,
                    safety_margin_cap=safety_margin_cap,
                    alpha=alpha,
                    cost_penalty=cost_penalty,
                    max_relative_ppl_degradation=max_relative_ppl_degradation,
                    proxy_gate_mode=proxy_gate_mode,
                    dominance_calibration_mode=dominance_calibration_mode,
                    calibration_folds=dominance_calibration_folds,
                    decision_folds=dominance_decision_folds,
                    familywise_test_budget=familywise_test_budget,
                )
                if dominance_trace is not None:
                    dominance_traces.append(dominance_trace)
                    if dominance_trace["skip"]:
                        skipped_before_construction.append(block)
                        skipped_set.add(block)
                        traces.append(
                            {
                                "block": block,
                                "candidate_constructed_once": False,
                                "candidate_reused_across_prefixes": False,
                                "candidate_source_fold_count": 0,
                                "steps": [],
                                "status": "skipped_before_construction",
                                "validation_fold_count": 0,
                                "dominance_trace": dominance_trace,
                            }
                        )
                        continue
                    # Retain a non-skipping trace on the candidate record as
                    # well; this makes insufficient cross-fold evidence and
                    # ordinary dominance misses auditable after construction.
                    pending_dominance_trace = dominance_trace
            candidate = backend.construct_candidate(block)
            observed_blocks.append(block)
            rows_by_block[block] = []
            block_trace: dict[str, Any] = {
                "block": block,
                "candidate_constructed_once": True,
                "candidate_reused_across_prefixes": True,
                "candidate_source_fold_count": int(
                    plan.get("candidate_source_fold_count", DEFAULT_SOURCE_FOLD_COUNT)
                ),
                "steps": [],
            }
            if pending_dominance_trace is not None:
                block_trace["dominance_trace"] = pending_dominance_trace
            try:
                for fold_count in schedule:
                    while len(rows_by_block[block]) < fold_count:
                        fold_index = len(rows_by_block[block])
                        score_started = time.perf_counter()
                        row = candidate.score_fold(fold_index)
                        if hasattr(backend, "cost"):
                            backend.cost["validation_score_seconds"] = float(
                                backend.cost.get("validation_score_seconds", 0.0)
                            ) + (time.perf_counter() - score_started)
                        if hasattr(backend, "cost"):
                            backend.cost["validation_fold_scores"] = int(
                                backend.cost.get("validation_fold_scores", 0)
                            ) + 1
                        row = {**row, "block": block, "fold": fold_index}
                        rows_by_block[block].append(row)
                    ordered_rows = _ordered_fold_rows(rows_by_block[block], block=block)
                    values = [float(row["nll_gain"]) for row in ordered_rows[:fold_count]]
                    selection_rows = ordered_rows[:fold_count]
                    selection_fold_count = len(values)
                    if unified_crossfit_selection:
                        decision_set = {int(fold) for fold in dominance_decision_folds or []}
                        selection_rows = [
                            row
                            for row in ordered_rows[:fold_count]
                            if int(row.get("fold", row.get("segment", -1))) in decision_set
                        ]
                        selection_fold_count = len(selection_rows)
                        selection_ready = decision_set <= {
                            int(row.get("fold", row.get("segment", -1)))
                            for row in selection_rows
                        }
                        if not selection_ready:
                            decision = {
                                "decision": "continue",
                                "reason": "unified_crossfit_selection_folds_not_reached",
                                "fold_count": selection_fold_count,
                            }
                        else:
                            decision = _decision(
                                [float(row["nll_gain"]) for row in selection_rows],
                                min_folds=len(decision_set),
                                confidence_z=confidence_z,
                                threshold=threshold,
                                safety_margin_cap=safety_margin_cap,
                                rows=selection_rows,
                            )
                    else:
                        decision = _decision(
                            values,
                            min_folds=min_folds,
                            confidence_z=confidence_z,
                            threshold=threshold,
                            safety_margin_cap=safety_margin_cap,
                            rows=ordered_rows,
                        )
                    fold_limits = {
                        observed: len(rows_by_block[observed])
                        for observed in observed_blocks[:-1]
                    }
                    fold_limits[block] = fold_count
                    certificate = None
                    if fold_count >= min_folds:
                        certificate = _build_certificate_for_prefix(
                            selector=_active_selector_for_certificate(
                                selector,
                                observed_blocks=observed_blocks,
                                plan=plan,
                                step_index=step_index,
                                skipped=skipped_set,
                                audit_full_queue=audit_full_queue,
                                fixed_budget=fixed_budget,
                            ),
                            rows_by_block=rows_by_block,
                            observed_blocks=observed_blocks,
                            fold_limits=fold_limits,
                            confidence_z=confidence_z,
                            threshold=threshold,
                            safety_margin_cap=safety_margin_cap,
                            alpha=alpha,
                            cost_per_candidate_seconds=_mean_probe_seconds(
                                rows_by_block,
                                time.perf_counter() - started,
                            ),
                            cost_penalty=cost_penalty,
                            max_relative_ppl_degradation=max_relative_ppl_degradation,
                            proxy_gate_mode=proxy_gate_mode,
                            familywise_test_budget=familywise_test_budget,
                        )
                    step_payload = {
                        **decision,
                        "validation_fold_count": fold_count,
                        "selection_fold_count": selection_fold_count,
                        "selection_folds": (
                            None
                            if not unified_crossfit_selection
                            else [int(fold) for fold in dominance_decision_folds or []]
                        ),
                        "candidate_level_decision": decision["decision"],
                        "candidate_reused_across_prefixes": True,
                        "certificate": (
                            None if certificate is None else _certificate_summary(certificate)
                        ),
                    }
                    block_trace["steps"].append(step_payload)
                    if certificate is not None and certificate["certificate"]["stop"]:
                        # The production policy stops here.  The explicit
                        # audit mode deliberately continues to the next
                        # frozen queue item so that a component ablation can
                        # measure which candidates would have been built.
                        # It never produces a deployable checkpoint and must
                        # not be interpreted as the deployment policy.
                        if audit_full_queue:
                            if decision["decision"] == "accept":
                                pack = getattr(candidate, "pack", None)
                                if callable(pack) and block not in packed_by_block:
                                    packed_by_block[block] = pack()
                            block_trace["status"] = "certificate_stop_audit_continue"
                            block_trace["validation_fold_count"] = fold_count
                            break
                        if fixed_budget:
                            # A fixed-budget policy intentionally evaluates
                            # every item in its frozen budget.  A local
                            # certificate for the current prefix is recorded
                            # but cannot shrink that already-paid budget;
                            # otherwise the mode would silently become the
                            # historical adaptive early-stop policy.  If the
                            # current candidate has not reached a terminal
                            # validation decision yet, finish its schedule
                            # before moving to the next budget item.
                            if decision["decision"] == "continue" and fold_count < schedule[-1]:
                                continue
                            if step_index < len(plan["steps"]) - 1:
                                if decision["decision"] == "accept":
                                    if block not in accepted_blocks:
                                        accepted_blocks.append(block)
                                    pack = getattr(candidate, "pack", None)
                                    if callable(pack) and block not in packed_by_block:
                                        packed_by_block[block] = pack()
                                block_trace["status"] = "fixed_budget_certificate_continue"
                                block_trace["validation_fold_count"] = fold_count
                                break
                        if fixed_budget and certificate["certificate"].get("reason") == "validation_acceptance_and_queue_exhausted":
                            certificate = dict(certificate)
                            certificate["certificate"] = {
                                **certificate["certificate"],
                                "reason": "fixed_budget_queue_exhausted",
                                "fixed_budget": True,
                            }
                        stop_certificate = _augment_stop_certificate_with_pre_skips(
                            certificate,
                            skipped_before_construction=skipped_before_construction,
                            dominance_traces=dominance_traces,
                            original_queue=[int(step["block"]) for step in plan["steps"]],
                        )
                        accepted_blocks = [int(value) for value in certificate["accepted_blocks"]]
                        if block in accepted_blocks:
                            pack = getattr(candidate, "pack", None)
                            if callable(pack) and block not in packed_by_block:
                                packed_by_block[block] = pack()
                        block_trace["status"] = "certificate_stop"
                        block_trace["validation_fold_count"] = fold_count
                        break
                    if decision["decision"] in {"accept", "reject"}:
                        if decision["decision"] == "accept":
                            if fixed_budget and block not in accepted_blocks:
                                accepted_blocks.append(block)
                            pack = getattr(candidate, "pack", None)
                            if callable(pack) and block not in packed_by_block:
                                packed_by_block[block] = pack()
                        block_trace["status"] = decision["decision"]
                        block_trace["validation_fold_count"] = fold_count
                        break
                if "status" not in block_trace:
                    block_trace["status"] = "continue"
                    block_trace["validation_fold_count"] = len(rows_by_block[block])
                traces.append(block_trace)
            finally:
                candidate.close()
            if stop_certificate is not None:
                break
    finally:
        backend.close()

    if (
        stop_certificate is None
        and not fixed_budget
        and not audit_full_queue
        and skipped_before_construction
        and observed_blocks
    ):
        # All remaining queue items were rejected before construction.  Close
        # the certificate against the active (observed-only) queue so the
        # accepted set can be frozen instead of returning a false
        # ``no_certificate_stop`` merely because the Python loop exhausted.
        fold_limits = {block: len(rows_by_block[block]) for block in observed_blocks}
        exhausted = _build_certificate_for_prefix(
            selector=_selector_with_queue(selector, observed_blocks),
            rows_by_block=rows_by_block,
            observed_blocks=observed_blocks,
            fold_limits=fold_limits,
            confidence_z=confidence_z,
            threshold=threshold,
            safety_margin_cap=safety_margin_cap,
            alpha=alpha,
            cost_per_candidate_seconds=_mean_probe_seconds(
                rows_by_block,
                time.perf_counter() - started,
            ),
            cost_penalty=cost_penalty,
            max_relative_ppl_degradation=max_relative_ppl_degradation,
            proxy_gate_mode=proxy_gate_mode,
            familywise_test_budget=familywise_test_budget,
        )
        if exhausted["accepted_blocks"]:
            stop_certificate = _augment_stop_certificate_with_pre_skips(
                exhausted,
                skipped_before_construction=skipped_before_construction,
                dominance_traces=dominance_traces,
                original_queue=[int(step["block"]) for step in plan["steps"]],
            )
            accepted_blocks = [int(block) for block in exhausted["accepted_blocks"]]

    if fixed_budget and stop_certificate is None and observed_blocks:
        # A fixed-budget policy evaluates the frozen queue prefix as a set,
        # rather than stopping after the first locally certifiable prefix.
        # Queue exhaustion is an explicit, auditable stopping rule; it is not
        # the historical audit_full_queue mode, which never emits a deployable
        # checkpoint.  The accepted set is still determined only from the
        # validation-fold gates, before any held-out quality read.
        fold_limits = {block: len(rows_by_block[block]) for block in observed_blocks}
        exhausted = _build_certificate_for_prefix(
            selector=selector,
            rows_by_block=rows_by_block,
            observed_blocks=observed_blocks,
            fold_limits=fold_limits,
            confidence_z=confidence_z,
            threshold=threshold,
            safety_margin_cap=safety_margin_cap,
            alpha=alpha,
            cost_per_candidate_seconds=_mean_probe_seconds(
                rows_by_block,
                time.perf_counter() - started,
            ),
            cost_penalty=cost_penalty,
            max_relative_ppl_degradation=max_relative_ppl_degradation,
            proxy_gate_mode=proxy_gate_mode,
            familywise_test_budget=familywise_test_budget,
        )
        if exhausted["accepted_blocks"]:
            accepted_blocks = [int(block) for block in exhausted["accepted_blocks"]]
            exhausted_certificate = dict(exhausted)
            exhausted_certificate["certificate"] = {
                **exhausted["certificate"],
                "stop": True,
                "reason": "fixed_budget_queue_exhausted",
                "fixed_budget": True,
            }
            stop_certificate = exhausted_certificate

    queue_blocks = [int(step["block"]) for step in plan["steps"]]
    all_queue_accounted = len(observed_blocks) + len(skipped_before_construction) >= len(
        queue_blocks
    )
    if (
        stop_certificate is None
        and unified_crossfit_selection
        and not audit_full_queue
        and not fixed_budget
        and not accepted_blocks
        and observed_blocks
        and all_queue_accounted
    ):
        fold_limits = {block: len(rows_by_block[block]) for block in observed_blocks}
        exhausted = _build_certificate_for_prefix(
            # The full frozen queue may contain non-prefix blocks that were
            # already excluded before construction.  Rebuild the certificate
            # on the active observed queue so the prefix invariant remains
            # true even for an all-rejected run with earlier skips.
            selector=_selector_with_queue(selector, observed_blocks),
            rows_by_block=rows_by_block,
            observed_blocks=observed_blocks,
            fold_limits=fold_limits,
            confidence_z=confidence_z,
            threshold=threshold,
            safety_margin_cap=safety_margin_cap,
            alpha=alpha,
            cost_per_candidate_seconds=_mean_probe_seconds(
                rows_by_block,
                time.perf_counter() - started,
            ),
            cost_penalty=cost_penalty,
            max_relative_ppl_degradation=max_relative_ppl_degradation,
            proxy_gate_mode=proxy_gate_mode,
            familywise_test_budget=familywise_test_budget,
        )
        if skipped_before_construction:
            exhausted = _augment_stop_certificate_with_pre_skips(
                exhausted,
                skipped_before_construction=skipped_before_construction,
                dominance_traces=dominance_traces,
                original_queue=queue_blocks,
            )
        stop_certificate = _null_anchor_stop_certificate(
            exhausted,
            observed_blocks=observed_blocks,
            queue=queue_blocks,
        )

    if stop_certificate is not None:
        stop_certificate = _annotate_selection_certificate(
            stop_certificate,
            unified_crossfit_selection=unified_crossfit_selection,
            decision_folds=dominance_decision_folds,
            familywise_test_budget=familywise_test_budget,
        )

    candidate_skip_certificate = _candidate_skip_certificate(stop_certificate)
    return {
        "method": METHOD,
        "status": "certificate_ready" if stop_certificate is not None else "no_certificate_stop",
        "accepted_blocks": accepted_blocks,
        "accepted_set_frozen": stop_certificate is not None,
        "candidate_level_traces": traces,
        "candidate_reused_across_prefixes": True,
        "selection_frozen_before_quality": True,
        "stop_certificate": stop_certificate,
        "candidate_skip_certificate": candidate_skip_certificate,
        "skipped_before_construction": skipped_before_construction,
        "pre_candidate_dominance_traces": dominance_traces,
        "dominance_calibration_mode": dominance_calibration_mode,
        "dominance_calibration_folds": (
            None
            if dominance_calibration_folds is None
            else [int(fold) for fold in dominance_calibration_folds]
        ),
        "dominance_decision_folds": (
            None
            if dominance_decision_folds is None
            else [int(fold) for fold in dominance_decision_folds]
        ),
        "dominance_familywise_test_budget": familywise_test_budget,
        "dominance_alpha_spending_scope": (
            "explicit_test_budget" if familywise_test_budget is not None else None
        ),
        "unified_crossfit_selection": bool(unified_crossfit_selection),
        "selection_decision_folds": (
            None
            if dominance_decision_folds is None
            else [int(fold) for fold in dominance_decision_folds]
        ),
        "selection_folds_disjoint_from_calibration": bool(
            unified_crossfit_selection
        ),
        "null_anchor_fallback": bool(
            stop_certificate is not None
            and stop_certificate.get("null_anchor_fallback", False)
        ),
        "observed_blocks": observed_blocks,
        "records": _validation_probe_from_rows(rows_by_block)["records"],
        "cost": {
            **backend.cost,
            "elapsed_seconds": time.perf_counter() - started,
            "quality_cost_seconds": 0.0,
        },
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "audit_full_queue": bool(audit_full_queue),
        "fixed_budget": bool(fixed_budget),
        "_candidate_packed_tensors": packed_by_block,
    }


class RealCandidate:
    def __init__(
        self,
        *,
        block: int,
        candidate_block: Any,
        anchor: Any,
        anchor_records: Sequence[dict[str, Any]],
        task_inputs: Sequence[Any],
        anchor_nlls: Sequence[float],
        device: Any,
        shared: dict[str, Any],
        anchor_root: Path,
        anchor_representation: str,
        bits: int,
        group_size: int,
        candidate_symmetric: bool,
    ) -> None:
        self.block = block
        self._candidate_block = candidate_block
        self._anchor = anchor
        self._anchor_records = anchor_records
        self._task_inputs = task_inputs
        self._anchor_nlls = anchor_nlls
        self._device = device
        self.construction_cost = shared
        self._shared = shared
        self._anchor_root = anchor_root
        self._anchor_representation = anchor_representation
        self._bits = int(bits)
        self._group_size = int(group_size)
        self._candidate_symmetric = bool(candidate_symmetric)

    def score_fold(self, fold_index: int) -> dict[str, Any]:
        from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: WPS433
            _as_hidden,
            suffix_counterfactual_nll,
            tree_detach_to,
        )

        if fold_index < 0 or fold_index >= len(self._anchor_records):
            raise ValueError("validation fold index outside captured validation folds")
        import torch

        with torch.no_grad():
            anchor_record = self._anchor_records[fold_index]
            task_input = self._task_inputs[fold_index].to(self._device)
            anchor_args = tree_detach_to(anchor_record["args"], self._device)
            anchor_kwargs = tree_detach_to(anchor_record["kwargs"], self._device)
            replacement = _as_hidden(self._candidate_block(*anchor_args, **anchor_kwargs)).detach()
            anchor_nll = float(self._anchor_nlls[fold_index])
            counterfactual_nll = suffix_counterfactual_nll(
                self._anchor,
                block_index=self.block,
                replacement_hidden=replacement,
                input_ids=task_input,
                layer_kwargs=anchor_kwargs,
            )
        return {
            "anchor_nll": anchor_nll,
            "counterfactual_nll": counterfactual_nll,
            "nll_gain": anchor_nll - counterfactual_nll,
            "linearized_suffix": False,
            **self._shared,
        }

    def pack(self) -> dict[str, Any]:
        """Pack the frozen candidate without rebuilding or updating it."""

        from research_propagation.tcap_synth_export import pack_wrapped_block_tensors

        if self._anchor_representation == "dense_qdq":
            from research_propagation.spcr_dense_anchor import export_dense_wrapped_block_tensors

            return export_dense_wrapped_block_tensors(
                self._candidate_block,
                self.block,
                anchor_root=self._anchor_root,
                expected_bits=self._bits,
                expected_group_size=self._group_size,
                expected_sym=self._candidate_symmetric,
            )
        if self._anchor_representation != "packed":
            raise ValueError(f"unsupported anchor representation: {self._anchor_representation}")
        return pack_wrapped_block_tensors(self._candidate_block, self.block)

    def close(self) -> None:
        self._candidate_block.to("cpu")
        del self._candidate_block
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class RealGpuBackend:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cost: dict[str, Any] = {
            "model": str(args.source),
            "source": str(args.source),
            "anchor": str(args.anchor),
            "model_loads": 0,
            "model_load_seconds": 0.0,
            "source_context_seconds": 0.0,
            "anchor_context_seconds": 0.0,
            "source_context_capture_folds": 0,
            "anchor_context_capture_folds": 0,
            "candidate_constructions": 0,
            "candidate_construction_seconds": 0.0,
            "validation_fold_scores": 0,
            "validation_score_seconds": 0.0,
            "quality_cost_seconds": 0.0,
        }
        self.source_model = None
        self.anchor = None
        self.source_contexts: list[dict[int, dict[str, Any]]] = []
        self.anchor_source_contexts: list[dict[int, dict[str, Any]]] = []
        self.anchor_contexts: list[dict[int, dict[str, Any]]] = []
        self.anchor_nlls: list[float] = []
        self.task_inputs: list[Any] = []
        self.device = None
        self.depth = 0

    def setup(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from research_propagation.probe_tcap_suffix_counterfactual import (
            _decoder_layers,
            _load_token_segments,
            _load_wikitext_segments,
            capture_layer_contexts,
            capture_layer_contexts_with_gradients,
            first_cosine_lr,
            require_exactly_one_visible_gpu,
            sha256_tensor,
        )
        from research_propagation.select_counterfactual_blocks import load_checkpoint
        from research_propagation.data_role_manifest import (
            assert_tokenizer_matches,
            load_manifest,
            tokens_for_role,
        )

        visible = require_exactly_one_visible_gpu()
        self.cost["visible_gpu"] = visible
        self.device = torch.device("cuda:0")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)
        torch.cuda.reset_peak_memory_stats()
        tokenizer = AutoTokenizer.from_pretrained(
            self.args.source,
            trust_remote_code=self.args.trust_remote_code,
        )
        if self.args.data_role_manifest is None:
            source_segments = _load_token_segments(
                tokenizer,
                dataset_name=self.args.source_dataset,
                split=self.args.source_split,
                segments=self.args.source_fold_count,
                seqlen=self.args.seqlen,
            )
            task_args = argparse.Namespace(
                task_dataset=self.args.task_dataset,
                task_config=self.args.task_config,
                task_split=self.args.task_split,
                segments=VALIDATION_FOLD_COUNT,
                seqlen=self.args.seqlen,
            )
            task_segments = _load_wikitext_segments(tokenizer, task_args)
            self.cost["data_role_protocol"] = "legacy_concatenated_prefix_windows"
            self.cost["legacy_selector_provenance"] = True
        else:
            role_manifest = load_manifest(
                self.args.data_role_manifest,
                required_roles=("source_reconstruction", "task_gradient"),
            )
            assert_tokenizer_matches(role_manifest, self.args.source)
            source_segments = torch.tensor(
                tokens_for_role(role_manifest, "source_reconstruction"),
                dtype=torch.long,
            )
            task_segments = torch.tensor(
                tokens_for_role(role_manifest, "task_gradient"),
                dtype=torch.long,
            )
            if source_segments.shape[0] != int(self.args.source_fold_count):
                raise ValueError(
                    "data role manifest source_reconstruction window count "
                    "does not match --source-fold-count"
                )
            if task_segments.shape[0] != VALIDATION_FOLD_COUNT:
                raise ValueError(
                    f"data role manifest task_gradient must contain {VALIDATION_FOLD_COUNT} windows"
                )
            self.cost["data_role_manifest"] = str(self.args.data_role_manifest.resolve())
            self.cost["data_role_protocol"] = "document_disjoint_role_manifest"
            self.cost["legacy_selector_provenance"] = True
            self.cost["selector_queue_provenance"] = (
                "historical_selector_queue_not_rebuilt_from_data_role_manifest"
            )
        self.cost["source_segments_sha256"] = sha256_tensor(source_segments)
        self.cost["validation_segments_sha256"] = sha256_tensor(task_segments)
        model_started = time.perf_counter()
        self.source_model = AutoModelForCausalLM.from_pretrained(
            self.args.source,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=self.args.trust_remote_code,
        ).eval()
        self.source_model.to(self.device)
        self.cost["model_loads"] += 1
        self.cost["model_load_seconds"] += time.perf_counter() - model_started
        source_context_started = time.perf_counter()
        for fold in range(int(self.args.source_fold_count)):
            _, records = capture_layer_contexts(
                self.source_model,
                source_segments[fold : fold + 1].to(self.device),
            )
            self.source_contexts.append(records)
        self.cost["source_context_capture_folds"] = int(self.args.source_fold_count)
        self.cost["source_context_seconds"] = time.perf_counter() - source_context_started
        # Keep the full-precision source model off the GPU while the anchor and
        # one candidate are resident. Candidate blocks are copied from CPU.
        self.source_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        anchor_load_started = time.perf_counter()
        self.anchor, _ = load_checkpoint(
            self.args.anchor,
            loader="transformers",
            dtype=torch.bfloat16,
            device=self.device,
            gptq_backend="torch",
        )
        self.anchor.eval()
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.cost["model_loads"] += 1
        self.cost["model_load_seconds"] += time.perf_counter() - anchor_load_started
        self.depth = len(_decoder_layers(self.anchor))
        if len(_decoder_layers(self.source_model)) != self.depth:
            raise ValueError("source and anchor decoder depths differ")
        if self.args.reconstruction_context == "anchor" or float(self.args.anchor_proximal_weight) > 0.0:
            anchor_source_context_started = time.perf_counter()
            for fold in range(int(self.args.source_fold_count)):
                _, records = capture_layer_contexts(
                    self.anchor,
                    source_segments[fold : fold + 1].to(self.device),
                )
                self.anchor_source_contexts.append(records)
            self.cost["anchor_source_context_capture_folds"] = int(self.args.source_fold_count)
            self.cost["anchor_source_context_seconds"] = time.perf_counter() - anchor_source_context_started
        self.task_inputs = [task_segments[fold : fold + 1] for fold in range(VALIDATION_FOLD_COUNT)]
        anchor_context_started = time.perf_counter()
        for fold in range(VALIDATION_FOLD_COUNT):
            capture = (
                capture_layer_contexts_with_gradients
                if float(self.args.suffix_linear_weight) > 0.0
                or self.args.candidate_objective == "suffix_only"
                else capture_layer_contexts
            )
            anchor_nll, records = capture(
                self.anchor,
                task_segments[fold : fold + 1].to(self.device),
            )
            self.anchor_nlls.append(anchor_nll)
            self.anchor_contexts.append(records)
        self.cost["anchor_context_capture_folds"] = VALIDATION_FOLD_COUNT
        self.cost["anchor_context_seconds"] = time.perf_counter() - anchor_context_started
        self.first_middle_lr = first_cosine_lr(peak_lr=self.args.middle_lr, horizon=self.args.lr_horizon)
        self.first_last_lr = first_cosine_lr(peak_lr=self.args.last_lr, horizon=self.args.lr_horizon)

    def construct_candidate(self, block: int) -> RealCandidate:
        construction_started = time.perf_counter()
        import torch
        from auto_round.alg_ext import wrapper_block_v2
        from research_propagation.probe_tcap_suffix_counterfactual import (
            DEFAULT_HUBER_DELTA,
            QDQ_GRID_STEPS,
            QDQ_SAMPLE_COUNT,
            _as_hidden,
            _attach_imatrix,
            _average_linear_imatrix,
            average_reconstruction_gradients,
            average_anchor_proximal_gradients,
            average_suffix_linear_gradients,
            block_one_step_lr,
            configure_w3_linears,
            mean_reconstruction_loss,
            project_wrapped_block_qdq,
            tree_detach_to,
            trainable_quantizer_entries,
        )

        if self.source_model is None or self.anchor is None or self.device is None:
            raise RuntimeError("backend.setup() must run before construct_candidate")
        torch.manual_seed(42 + int(block))
        torch.cuda.manual_seed_all(42 + int(block))
        source_layers = self.source_model.model.layers
        candidate_block = deepcopy(source_layers[block]).to(self.device).eval()
        for parameter in candidate_block.parameters():
            parameter.requires_grad_(False)
        if self.args.reconstruction_context == "anchor":
            if not self.anchor_source_contexts:
                raise RuntimeError("anchor reconstruction context was requested but not captured")
            source_records = []
            with torch.no_grad():
                for records in self.anchor_source_contexts:
                    record = records[block]
                    anchor_args = tree_detach_to(record["args"], self.device)
                    anchor_kwargs = tree_detach_to(record["kwargs"], self.device)
                    source_output = _as_hidden(candidate_block(*anchor_args, **anchor_kwargs)).detach().to("cpu")
                    source_records.append(
                        {
                            "args": tree_detach_to(record["args"], "cpu"),
                            "kwargs": tree_detach_to(record["kwargs"], "cpu"),
                            "output": source_output,
                        }
                    )
            reconstruction_context_records = [records[block] for records in self.anchor_source_contexts]
        else:
            source_records = [records[block] for records in self.source_contexts]
            reconstruction_context_records = source_records
        imatrix = _average_linear_imatrix(candidate_block, reconstruction_context_records, device=self.device)
        imatrix_count = _attach_imatrix(candidate_block, imatrix)
        linear_count = configure_w3_linears(
            candidate_block,
            bits=self.args.bits,
            group_size=self.args.group_size,
        )
        wrapper_block_v2(
            candidate_block,
            enable_minmax_tuning=True,
            enable_norm_bias_tuning=False,
            enable_torch_compile=False,
            device=self.device,
        )
        entries = trainable_quantizer_entries(candidate_block)
        if not entries:
            raise RuntimeError("AutoRound wrapper exposed no trainable quantizer variables")
        parameters = tuple(entry[2] for entry in entries)
        optimizer_steps = int(self.args.optimizer_steps)
        if optimizer_steps > 1 and (
            float(self.args.anchor_proximal_weight) != 0.0
            or float(self.args.suffix_linear_weight) != 0.0
        ):
            raise ValueError("multi-step Table H candidates require source-only reconstruction")
        gradients, before = average_reconstruction_gradients(
            candidate_block,
            source_records,
            parameters,
            device=self.device,
        )
        anchor_proximal_weight = float(self.args.anchor_proximal_weight)
        anchor_proximal_before = None
        if anchor_proximal_weight > 0.0:
            anchor_gradients, anchor_proximal_before = average_anchor_proximal_gradients(
                candidate_block,
                [records[block] for records in self.anchor_source_contexts],
                parameters,
                device=self.device,
            )
            gradients = tuple(
                None
                if source_gradient is None and anchor_gradient is None
                else (
                    (torch.zeros_like(anchor_gradient) if source_gradient is None else source_gradient)
                    + anchor_proximal_weight
                    * (
                        torch.zeros_like(source_gradient)
                        if anchor_gradient is None
                        else anchor_gradient
                    )
                )
                for source_gradient, anchor_gradient in zip(gradients, anchor_gradients)
            )
        suffix_linear_weight = float(self.args.suffix_linear_weight)
        suffix_linear_before = None
        suffix_gradient_scale = None
        suffix_gradient_norm = None
        reconstruction_gradient_norm = _gradient_norm(gradients)
        if suffix_linear_weight > 0.0 or self.args.candidate_objective == "suffix_only":
            suffix_gradients, suffix_linear_before = average_suffix_linear_gradients(
                candidate_block,
                [records[block] for records in self.anchor_contexts],
                parameters,
                device=self.device,
            )
            gradients, suffix_gradient_scale, reconstruction_gradient_norm, suffix_gradient_norm = (
                _combine_reconstruction_and_suffix_gradients(
                    reconstruction_gradients=gradients,
                    suffix_gradients=suffix_gradients,
                    candidate_objective=self.args.candidate_objective,
                    suffix_linear_weight=suffix_linear_weight,
                    suffix_norm_matching=bool(self.args.suffix_norm_matching),
                )
            )
        lr = block_one_step_lr(
            block,
            depth=self.depth,
            middle_lr=self.first_middle_lr,
            last_lr=self.first_last_lr,
        )
        reconstruction_loss_before_steps = [before]
        for step_index in range(optimizer_steps):
            if step_index > 0:
                gradients, step_before = average_reconstruction_gradients(
                    candidate_block,
                    source_records,
                    parameters,
                    device=self.device,
                )
                reconstruction_loss_before_steps.append(step_before)
            with torch.no_grad():
                for (_name, _group, parameter), gradient in zip(entries, gradients):
                    if gradient is not None:
                        parameter.add_(torch.sign(gradient), alpha=-lr)
        qdq_ratio = float(self.args.qdq_displacement_ratio) if self.args.qdq_projection else 1e30
        if self.args.candidate_symmetric:
            qdq = project_wrapped_block_qdq(
                candidate_block,
                ratio=qdq_ratio,
                sample_count=QDQ_SAMPLE_COUNT,
                grid_steps=QDQ_GRID_STEPS,
            )
            qdq_operator = "symmetric_project_wrapped_block_qdq"
            qdq_sampling = "legacy_stratified_weight_sampler"
        else:
            from research_propagation.spcr_dense_anchor import project_actual_wrapper_qdq_displacement_budget

            qdq = []
            for module_name, module in candidate_block.named_modules():
                params = getattr(module, "params", None)
                if not isinstance(params, dict) or "value" not in params:
                    continue
                result = project_actual_wrapper_qdq_displacement_budget(
                    module,
                    max_displacement_ratio=qdq_ratio,
                    sample_count=QDQ_SAMPLE_COUNT,
                    grid_steps=QDQ_GRID_STEPS,
                )
                qdq.append(
                    {
                        "module": module_name,
                        "alpha": float(result.alpha),
                        "candidate_ratio": float(result.candidate_ratio),
                        "projected_ratio": float(result.projected_ratio),
                        "sampled_weights": int(result.sampled_weights),
                        "projected": bool(result.projected),
                    }
                )
            qdq_operator = "actual_wrapper_qdq_displacement_budget"
            qdq_sampling = "deterministic_uniform_coverage_actual_operator"
        after = mean_reconstruction_loss(candidate_block, source_records, device=self.device)
        projected_ratios = [float(row["projected_ratio"]) for row in qdq]
        shared = {
            "reconstruction_loss_before_step": before,
            "reconstruction_loss_before_steps": reconstruction_loss_before_steps,
            "reconstruction_loss_after_step": after,
            "first_lr": lr,
            "learning_rate_policy": "fixed_first_step_lr_for_all_source_only_updates",
            "optimizer": "SignSGD",
            "optimizer_steps": optimizer_steps,
            "anchor_proximal_weight": anchor_proximal_weight,
            "anchor_proximal_objective": (
                "mean_smooth_l1(candidate(anchor_hidden), anchor_output)"
                if anchor_proximal_weight > 0.0
                else None
            ),
            "anchor_proximal_loss_before_step": anchor_proximal_before,
            "suffix_linear_weight": suffix_linear_weight,
            "suffix_norm_matching": bool(self.args.suffix_norm_matching),
            "candidate_objective": self.args.candidate_objective,
            "suffix_linear_objective": (
                "mean_anchor_suffix_cotangent_dot_candidate_delta"
                if suffix_linear_weight > 0.0 or self.args.candidate_objective == "suffix_only"
                else None
            ),
            "suffix_linear_objective_before_step": suffix_linear_before,
            "suffix_gradient_norm_matching_scale": suffix_gradient_scale,
            "reconstruction_gradient_norm": reconstruction_gradient_norm,
            "suffix_gradient_norm": suffix_gradient_norm,
            "reconstruction_context": self.args.reconstruction_context,
            "reconstruction_context_dataset": (
                "source_dataset_anchor_prefix_inputs"
                if self.args.reconstruction_context == "anchor"
                else "source_dataset_source_prefix_inputs"
            ),
            "shared_candidate_across_folds": True,
            "candidate_reused_across_prefixes": True,
            "averaged_gradient_segments": int(self.args.source_fold_count),
            "huber_delta": DEFAULT_HUBER_DELTA,
            "qdq_displacement_ratio": float(self.args.qdq_displacement_ratio),
            "qdq_projection_enabled": bool(self.args.qdq_projection),
            "qdq_displacement_ratio_effective": qdq_ratio,
            "qdq_operator": qdq_operator,
            "qdq_sampling": qdq_sampling,
            "candidate_symmetric": bool(self.args.candidate_symmetric),
            "qdq_projection_calls": len(qdq),
            "qdq_projected_calls": sum(int(item["projected"]) for item in qdq),
            "qdq_mean_projected_ratio": (
                sum(projected_ratios) / len(projected_ratios) if projected_ratios else 0.0
            ),
            "linear_count": linear_count,
            "imatrix_linear_count": imatrix_count,
            "rounding_parameter_numel": sum(
                parameter.numel() for _name, group, parameter in entries if group == "rounding"
            ),
            "scale_parameter_numel": sum(
                parameter.numel() for _name, group, parameter in entries if group == "scale"
            ),
            "qdq": qdq,
        }
        self.cost["candidate_constructions"] += 1
        self.cost["candidate_optimizer_steps"] += optimizer_steps
        self.cost["candidate_construction_seconds"] += time.perf_counter() - construction_started
        return RealCandidate(
            block=block,
            candidate_block=candidate_block,
            anchor=self.anchor,
            anchor_records=[records[block] for records in self.anchor_contexts],
            task_inputs=self.task_inputs,
            anchor_nlls=self.anchor_nlls,
            device=self.device,
            shared=shared,
            anchor_root=self.args.anchor,
            anchor_representation=self.args.anchor_representation,
            bits=self.args.bits,
            group_size=self.args.group_size,
            candidate_symmetric=self.args.candidate_symmetric,
        )

    def close(self) -> None:
        if self.source_model is not None:
            self.source_model.to("cpu")
        if self.anchor is not None:
            self.anchor.to("cpu")
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                self.cost["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                self.cost["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--train-selector", type=Path, required=True)
    parser.add_argument("--selector-probe", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lane", default="afs_cba_interruptible")
    parser.add_argument("--validation-folds", default="1,2,3,4")
    parser.add_argument("--min-folds", type=int, default=2)
    parser.add_argument("--candidate-limit", type=int)
    parser.add_argument(
        "--audit-full-queue",
        action="store_true",
        help=(
            "construct every frozen queue item for a train/validation cost ablation; "
            "never use this mode as the deployment policy"
        ),
    )
    parser.add_argument(
        "--fixed-budget",
        action="store_true",
        help=(
            "evaluate the frozen queue as a fixed candidate budget and freeze "
            "the validation-gated accepted set when the budget is exhausted"
        ),
    )
    parser.add_argument("--seqlen", type=int, default=REQUIRED_SEQLEN)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--source-dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--source-fold-count", type=int, default=DEFAULT_SOURCE_FOLD_COUNT, choices=(2, 4, 8, 16))
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="validation")
    parser.add_argument(
        "--data-role-manifest",
        type=Path,
        help=(
            "Document-disjoint token-window manifest. When set, construction "
            "uses source_reconstruction windows and task gradients use "
            "task_gradient windows instead of legacy concatenated prefixes."
        ),
    )
    parser.add_argument("--middle-lr", type=float, default=0.02)
    parser.add_argument("--last-lr", type=float, default=0.01)
    parser.add_argument("--lr-horizon", type=int, default=50)
    parser.add_argument(
        "--optimizer-steps",
        type=int,
        choices=(1, 2),
        default=1,
        help="fixed-rate SignSGD updates per candidate; multi-step mode is source-only",
    )
    parser.add_argument(
        "--anchor-proximal-weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the train-only anchor-output proximal gradient added to "
            "the source reconstruction gradient. Zero preserves the historical "
            "one-step candidate generator."
        ),
    )
    parser.add_argument(
        "--suffix-linear-weight",
        type=float,
        default=0.0,
        help=(
            "Relative weight of the train-only first-order suffix-NLL gradient. "
            "The auxiliary gradient is norm-matched to source reconstruction "
            "before combination; zero preserves the historical generator."
        ),
    )
    parser.add_argument("--suffix-norm-matching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--candidate-objective", choices=("joint", "suffix_only"), default="joint")
    parser.add_argument("--qdq-projection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reconstruction-context", choices=("source", "anchor"), default="source")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--qdq-displacement-ratio", type=float, default=0.10)
    parser.add_argument("--anchor-representation", choices=("packed", "dense_qdq"), default="packed")
    parser.add_argument(
        "--candidate-symmetric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expected symmetry of candidate wrapped quantizers; default preserves W3 symmetric packed path.",
    )
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--confidence-z", type=float, default=1.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--safety-margin-cap", type=float, default=0.0)
    parser.add_argument("--cost-penalty", type=float, default=0.0)
    parser.add_argument("--max-relative-ppl-degradation", type=float, default=0.01)
    parser.add_argument(
        "--proxy-gate-mode",
        choices=("signed_mean", "conservative_ucb"),
        default="signed_mean",
    )
    parser.add_argument(
        "--dominance-calibration-mode",
        choices=("reuse_observed", "cross_fold"),
        default="reuse_observed",
        help=(
            "calibrate dominance on the incumbent folds (default) or use a fixed, "
            "disjoint calibration/decision fold split"
        ),
    )
    parser.add_argument("--dominance-calibration-folds")
    parser.add_argument("--dominance-decision-folds")
    parser.add_argument(
        "--unified-crossfit-selection",
        action="store_true",
        help=(
            "evaluate candidate acceptance only on the pre-registered decision folds; "
            "requires --dominance-calibration-mode cross_fold"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def _validate_numeric_args(args: argparse.Namespace) -> None:
    if args.seqlen != REQUIRED_SEQLEN:
        raise ValueError("AFS-CBA runner requires seqlen 2048")
    if args.task_split != "validation":
        raise ValueError("AFS-CBA runner must score the validation split")
    if min(args.bits, args.group_size, args.min_folds) <= 0:
        raise ValueError("bits, group-size, and min-folds must be positive")
    if args.min_folds < 2 or args.min_folds > VALIDATION_FOLD_COUNT:
        raise ValueError("min-folds must lie in [2, 4]")
    for value, name in (
        (args.alpha, "alpha"),
        (args.confidence_z, "confidence_z"),
        (args.min_validation_gain, "min_validation_gain"),
        (args.safety_margin_cap, "safety_margin_cap"),
        (args.cost_penalty, "cost_penalty"),
        (args.max_relative_ppl_degradation, "max_relative_ppl_degradation"),
        (args.anchor_proximal_weight, "anchor_proximal_weight"),
        (args.suffix_linear_weight, "suffix_linear_weight"),
        (args.qdq_displacement_ratio, "qdq_displacement_ratio"),
    ):
        _finite(value, name)
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if args.confidence_z < 0.0:
        raise ValueError("confidence-z must be non-negative")
    if args.anchor_proximal_weight < 0.0:
        raise ValueError("anchor-proximal-weight must be non-negative")
    if args.suffix_linear_weight < 0.0:
        raise ValueError("suffix-linear-weight must be non-negative")
    if args.qdq_displacement_ratio <= 0.0:
        raise ValueError("qdq-displacement-ratio must be positive")


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.dry_run and args.execute:
        raise SystemExit("--dry-run and --execute are mutually exclusive")
    if not args.dry_run and not args.execute:
        raise SystemExit("refusing to run without --dry-run or explicit --execute")
    _validate_numeric_args(args)
    calibration_folds = (
        None
        if args.dominance_calibration_folds is None
        else parse_fold_csv(args.dominance_calibration_folds)
    )
    decision_folds = (
        None
        if args.dominance_decision_folds is None
        else parse_fold_csv(args.dominance_decision_folds)
    )
    if args.dominance_calibration_mode == "cross_fold" and (
        calibration_folds is None or decision_folds is None
    ):
        raise SystemExit(
            "cross_fold dominance requires --dominance-calibration-folds and "
            "--dominance-decision-folds"
        )
    if args.unified_crossfit_selection and args.dominance_calibration_mode != "cross_fold":
        raise SystemExit(
            "--unified-crossfit-selection requires --dominance-calibration-mode cross_fold"
        )
    if args.audit_full_queue and args.fixed_budget:
        raise SystemExit("--audit-full-queue and --fixed-budget are mutually exclusive")
    for path in (args.source / "config.json", args.anchor / "config.json", args.train_selector):
        if not path.exists():
            raise SystemExit(f"missing required input: {path}")
    if args.data_role_manifest is not None and not args.data_role_manifest.exists():
        raise SystemExit(f"missing required input: {args.data_role_manifest}")
    if args.data_role_manifest is not None:
        from research_propagation.data_role_manifest import assert_tokenizer_matches, load_manifest

        role_manifest = load_manifest(args.data_role_manifest)
        assert_tokenizer_matches(role_manifest, args.source)
    if args.run_dir.exists() and args.execute:
        raise SystemExit(f"refusing to reuse {args.run_dir}")
    selector = _load(args.train_selector)
    if args.selector_probe is not None:
        _assert_train_proxy_probe(_load(args.selector_probe))
    plan = build_plan(
        selector=selector,
        source=args.source,
        anchor=args.anchor,
        run_dir=args.run_dir,
        validation_schedule=parse_fold_csv(args.validation_folds),
        min_folds=args.min_folds,
        source_fold_count=args.source_fold_count,
        candidate_limit=args.candidate_limit,
        lane=args.lane,
        audit_full_queue=args.audit_full_queue,
        fixed_budget=args.fixed_budget,
        dominance_calibration_mode=args.dominance_calibration_mode,
        dominance_calibration_folds=calibration_folds,
        dominance_decision_folds=decision_folds,
        unified_crossfit_selection=args.unified_crossfit_selection,
        anchor_proximal_weight=args.anchor_proximal_weight,
        suffix_linear_weight=args.suffix_linear_weight,
        data_role_manifest=args.data_role_manifest,
        qdq_displacement_ratio=args.qdq_displacement_ratio,
        anchor_representation=args.anchor_representation,
        candidate_symmetric=args.candidate_symmetric,
        suffix_norm_matching=args.suffix_norm_matching,
        candidate_objective=args.candidate_objective,
        qdq_projection=args.qdq_projection,
        reconstruction_context=args.reconstruction_context,
    )
    if args.dry_run:
        output = args.run_dir / "dry_run_plan.json"
        _write_json(output, plan)
        print(json.dumps({"status": "dry_run_plan_written", "plan": str(output)}, ensure_ascii=False))
        return
    # Fail before creating any freeze/result artifact if the one-card contract
    # is not currently satisfiable.  The backend repeats this check immediately
    # before model loading as a race-safe guard.
    from research_propagation.probe_tcap_suffix_counterfactual import (
        require_exactly_one_visible_gpu,
    )

    visible_gpu = require_exactly_one_visible_gpu()
    freeze_path = args.run_dir / "frozen" / "freeze_manifest.json"
    manifest = freeze_manifest(plan=plan, train_selector=args.train_selector, selector_probe=args.selector_probe)
    manifest["preflight"] = {"status": "passed", "visible_gpu": visible_gpu}
    _write_json(freeze_path, manifest)
    result = run_in_process(
        selector=selector,
        backend=RealGpuBackend(args),
        plan=plan,
        confidence_z=args.confidence_z,
        threshold=args.min_validation_gain,
        safety_margin_cap=args.safety_margin_cap,
        alpha=args.alpha,
        cost_penalty=args.cost_penalty,
        max_relative_ppl_degradation=args.max_relative_ppl_degradation,
        proxy_gate_mode=args.proxy_gate_mode,
        audit_full_queue=args.audit_full_queue,
        fixed_budget=args.fixed_budget,
        dominance_calibration_mode=args.dominance_calibration_mode,
        dominance_calibration_folds=calibration_folds,
        dominance_decision_folds=decision_folds,
        unified_crossfit_selection=args.unified_crossfit_selection,
    )
    packed_by_block = result.pop("_candidate_packed_tensors", {})
    exact_dir = args.run_dir / "exact" / args.lane
    exact_dir.mkdir(parents=True, exist_ok=True)
    materialized_info: dict[str, Any] | None = None
    if result["accepted_set_frozen"]:
        certificate_path = args.run_dir / "frozen" / "stop_certificate.json"
        _write_json(certificate_path, result["stop_certificate"])
        manifest = freeze_accepted_set(
            manifest,
            accepted_blocks=result["accepted_blocks"],
            certificate_path=certificate_path,
            reason=(
                "fixed_budget_queue_exhaustion_certificate"
                if args.fixed_budget and result.get("stop_certificate", {}).get("certificate", {}).get("fixed_budget")
                else "afs_cba_stop_certificate"
            ),
        )
        packed: dict[str, Any] = {}
        for block in result["accepted_blocks"]:
            block_tensors = packed_by_block.get(int(block))
            if not isinstance(block_tensors, dict):
                raise RuntimeError(f"missing packed tensors for accepted block {block}")
            for key, tensor in block_tensors.items():
                if key in packed:
                    raise RuntimeError(f"duplicate packed tensor key: {key}")
                packed[key] = tensor
        if args.anchor_representation == "dense_qdq":
            from research_propagation.spcr_dense_anchor import materialize_dense_patched_anchor

            materialized_info = materialize_dense_patched_anchor(
                args.anchor,
                exact_dir / "combined",
                packed,
            )
        else:
            from research_propagation.tcap_synth_export import materialize_patched_anchor

            materialized_info = materialize_patched_anchor(
                args.anchor,
                exact_dir / "combined",
                packed,
            )
        output_root = Path(materialized_info["output"])
        materialized_info["anchor_representation"] = args.anchor_representation
        materialized_info["packed_tensor_count"] = len(packed)
        materialized_info["packed_tensor_keys_sha256"] = _sha256_keys(list(packed))
        materialized_info["patch_shard_sha256"] = _sha256_file(
            output_root / str(materialized_info["patch_shard"])
        )
        materialized_info["index_sha256"] = _sha256_file(
            output_root / str(materialized_info["index"])
        )
        result["materialized_blocks"] = [int(block) for block in result["accepted_blocks"]]
        result["materialized_candidate_model"] = materialized_info
        manifest["candidate_exists_at_freeze"] = False
        manifest["deployable_checkpoint_exists_at_freeze"] = False
        manifest["candidate_materialized_after_freeze"] = True
        manifest["materialization_audit"] = {
            "packed_tensor_count": materialized_info["packed_tensor_count"],
            "packed_tensor_keys_sha256": materialized_info["packed_tensor_keys_sha256"],
            "patch_shard_sha256": materialized_info["patch_shard_sha256"],
            "index_sha256": materialized_info["index_sha256"],
            "output": materialized_info["output"],
        }
    else:
        result["materialized_blocks"] = []
        result["materialized_candidate_model"] = None
    manifest["cost"] = {**manifest["cost"], **result["cost"]}
    manifest["candidate_skip_certificate"] = result.get("candidate_skip_certificate")
    manifest["null_anchor_fallback"] = bool(result.get("null_anchor_fallback", False))
    manifest["selection_decision_folds"] = result.get("selection_decision_folds")
    manifest["selection_folds_disjoint_from_calibration"] = bool(
        result.get("selection_folds_disjoint_from_calibration", False)
    )
    manifest["skipped_before_construction"] = result.get("skipped_before_construction", [])
    manifest["pre_candidate_dominance_traces"] = result.get(
        "pre_candidate_dominance_traces", []
    )
    _write_json(freeze_path, manifest, overwrite=True)
    result["freeze_manifest"] = str(freeze_path.resolve())
    probe_payload = {
        "method": METHOD,
        "dataset": "wikitext/wikitext-2-raw-v1:validation",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "records": result.get("records", []),
        "materialized_candidate_model": (
            None if materialized_info is None else materialized_info["output"]
        ),
        "cost": result["cost"],
        "configuration": {
            "probed_blocks": result.get("observed_blocks", []),
            "candidate_source_fold_count": int(args.source_fold_count),
            "candidate_task_gradient_fold_count": VALIDATION_FOLD_COUNT,
            "data_role_manifest": (
                None if args.data_role_manifest is None else str(args.data_role_manifest.resolve())
            ),
            "data_role_protocol": (
                "legacy_concatenated_prefix_windows"
                if args.data_role_manifest is None
                else "document_disjoint_role_manifest"
            ),
            "legacy_selector_provenance": True,
            "selector_queue_provenance": (
                "historical_selector_queue_not_rebuilt_from_data_role_manifest"
            ),
            "qdq_displacement_ratio": float(args.qdq_displacement_ratio),
            "anchor_representation": args.anchor_representation,
            "candidate_symmetric": bool(args.candidate_symmetric),
            "suffix_norm_matching": bool(args.suffix_norm_matching),
            "candidate_objective_mode": args.candidate_objective,
            "qdq_projection": bool(args.qdq_projection),
            "reconstruction_context": args.reconstruction_context,
            "validation_scoring_schedule": plan["validation_scoring_schedule"],
            "anchor_proximal_weight": float(args.anchor_proximal_weight),
            "suffix_linear_weight": float(args.suffix_linear_weight),
            "candidate_objective": (
                "suffix_linear_only"
                if args.candidate_objective == "suffix_only"
                else
                "source_reconstruction_plus_anchor_proximal_plus_suffix_linear"
                if args.anchor_proximal_weight > 0.0 and args.suffix_linear_weight > 0.0
                else "source_reconstruction_plus_anchor_output_proximal"
                if args.anchor_proximal_weight > 0.0
                else "source_reconstruction_plus_suffix_linear"
                if args.suffix_linear_weight > 0.0
                else "source_reconstruction_only"
            ),
            "selection_frozen_before_quality": True,
            "adaptive_acquisition": {
                "enabled": True,
                "ordered_queue": plan["frozen_candidate_blocks"],
                "observed_blocks": result.get("observed_blocks", []),
                "early_stop": bool(result["accepted_set_frozen"]),
                "audit_full_queue": bool(args.audit_full_queue),
                "fixed_budget": bool(args.fixed_budget),
                "candidate_skip_certificate": result.get("candidate_skip_certificate"),
                "pre_candidate_dominance_enabled": bool(
                    not (args.audit_full_queue or args.fixed_budget)
                ),
                "skipped_before_construction": result.get(
                    "skipped_before_construction", []
                ),
                "pre_candidate_dominance_traces": result.get(
                    "pre_candidate_dominance_traces", []
                ),
            },
        },
        "audit": {
            "selected_candidate_materialized": bool(materialized_info),
            "model_checkpoint_written": bool(materialized_info),
            "deployable_candidate_training_steps": 0,
            "ephemeral_optimizer_steps": int(result["cost"].get("candidate_constructions", 0)),
            "materialized_blocks": result.get("materialized_blocks", []),
            "materialization_audit": (
                None if materialized_info is None else {
                    "packed_tensor_count": materialized_info["packed_tensor_count"],
                    "packed_tensor_keys_sha256": materialized_info["packed_tensor_keys_sha256"],
                    "patch_shard_sha256": materialized_info["patch_shard_sha256"],
                    "index_sha256": materialized_info["index_sha256"],
                }
            ),
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
        },
    }
    _write_json(exact_dir / "probe.json", probe_payload)
    source_summary = {
        "method": METHOD,
        "selector_method": selector.get("method"),
        "exact_selected_blocks": result.get("accepted_blocks", []),
        "materialized_blocks": result.get("materialized_blocks", []),
        "materialized_candidate_model": materialized_info,
        "materialization_audit": (
            None if materialized_info is None else {
                "packed_tensor_count": materialized_info["packed_tensor_count"],
                "packed_tensor_keys_sha256": materialized_info["packed_tensor_keys_sha256"],
                "patch_shard_sha256": materialized_info["patch_shard_sha256"],
                "index_sha256": materialized_info["index_sha256"],
            }
        ),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "selection_frozen_before_quality": True,
        "candidate_source_fold_count": int(args.source_fold_count),
        "candidate_task_gradient_fold_count": VALIDATION_FOLD_COUNT,
        "data_role_manifest": (
            None if args.data_role_manifest is None else str(args.data_role_manifest.resolve())
        ),
        "data_role_protocol": (
            "legacy_concatenated_prefix_windows"
            if args.data_role_manifest is None
            else "document_disjoint_role_manifest"
        ),
        "legacy_selector_provenance": True,
        "selector_queue_provenance": (
            "historical_selector_queue_not_rebuilt_from_data_role_manifest"
        ),
        "qdq_displacement_ratio": float(args.qdq_displacement_ratio),
        "anchor_representation": args.anchor_representation,
        "candidate_symmetric": bool(args.candidate_symmetric),
        "suffix_norm_matching": bool(args.suffix_norm_matching),
        "candidate_objective": args.candidate_objective,
        "qdq_projection": bool(args.qdq_projection),
        "reconstruction_context": args.reconstruction_context,
        "candidate_exists_at_freeze": False,
        "status": result["status"],
        "audit_full_queue": bool(args.audit_full_queue),
        "fixed_budget": bool(args.fixed_budget),
        "pre_candidate_dominance_enabled": bool(
            not (args.audit_full_queue or args.fixed_budget)
        ),
        "skipped_before_construction": result.get("skipped_before_construction", []),
    }
    _write_json(exact_dir / "result_summary.json", source_summary)
    _write_json(args.run_dir / "result_summary.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
