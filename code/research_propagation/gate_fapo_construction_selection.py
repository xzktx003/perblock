"""Pure CPU construction replay/freeze gate for CIRO-V6 FAPO selections.

This module does not apply qweight edits, load models, touch held-out data, or
write checkpoints.  It validates an already-computed ``FAPOSelectionResult`` and
decides which selection payload a runner may later freeze, using an injected
construction replay callable only when FAPO changed S0.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from numbers import Integral
import json
import math
import time
from typing import Any

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.foldwise_activation_position_overlap import FAPOSelectionResult


PROTOCOL = "ciro_v6_fapo_construction_replay_freeze_gate_cpu_v1"
FOLDS = 2
DEFAULT_CONSTRUCTION_NLL_TOL = 1e-4
FLOAT_TOL = 1e-12


@dataclass(frozen=True)
class FAPOConstructionGateResult:
    """Official freeze payload plus audit receipt for the CPU gate."""

    official_selected: tuple[CurvatureRootPair, ...]
    artifact_payload: dict[str, Any]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "official_selected": [root.to_dict() for root in self.official_selected],
            "artifact_payload": self.artifact_payload,
            "receipt": self.receipt,
        }


def gate_fapo_construction_selection(
    *,
    selection: FAPOSelectionResult,
    pool_roots: Sequence[CurvatureRootPair],
    s0_construction_nll: Sequence[float],
    signature_receipt: Mapping[str, Any],
    replay_selected_once: Callable[[Sequence[CurvatureRootPair]], Mapping[str, Any]],
    construction_nll_tolerance: float = DEFAULT_CONSTRUCTION_NLL_TOL,
    frozen_pool_receipt: Mapping[str, Any] | None = None,
) -> FAPOConstructionGateResult:
    """Gate a FAPO selection against trusted construction S0 replay NLL.

    Changed selections are accepted only when exactly one injected replay
    returns finite two-fold NLL no worse than ``S0 + construction_nll_tolerance``
    on both folds.  Replay exceptions and failed qweight restore receipts are
    hard failures, not fallbacks.
    """

    started = time.perf_counter()
    tol = _validate_tolerance(construction_nll_tolerance)
    s0_nll = _validate_twofold_floats(s0_construction_nll, "s0_construction_nll")
    _validate_signature_receipt(signature_receipt)
    pool = tuple(pool_roots)
    _validate_pool(pool)
    _validate_selection(selection, pool, frozen_pool_receipt=frozen_pool_receipt)

    s0_ids = _stable_ids(selection.s0)
    selected_ids = _stable_ids(selection.selected)
    changed = selected_ids != s0_ids
    replay_forward_passes = 0
    replay_receipt: Mapping[str, Any] | None = None
    sstar_nll: tuple[float, float] | None = None
    qweight_restore: Mapping[str, Any] | None = None

    if not changed:
        official = tuple(selection.s0)
        official_source = "s0_nochange"
        accepted = False
        fallback = False
        reason = "selection_unchanged_no_replay"
    else:
        replay_forward_passes = 1
        try:
            replay_receipt = replay_selected_once(tuple(selection.selected))
        except Exception as exc:
            raise RuntimeError("FAPO construction replay failed; refusing fallback masking") from exc
        _validate_replay_binding(replay_receipt, selection.selected)
        sstar_nll = _validate_twofold_floats(replay_receipt.get("per_fold_nll"), "replay per_fold_nll")
        qweight_restore = _extract_restore_receipt(replay_receipt)
        if qweight_restore.get("verified_equal") is not True:
            raise RuntimeError("FAPO construction replay did not verify qweight restore")
        accepted = all(sstar_nll[fold] <= s0_nll[fold] + tol for fold in range(FOLDS))
        if accepted:
            official = tuple(selection.selected)
            official_source = "fapo_replay_accepted"
            fallback = False
            reason = "sstar_construction_nll_within_s0_tolerance"
        else:
            official = tuple(selection.s0)
            official_source = "s0_fallback"
            fallback = True
            reason = "sstar_construction_nll_regressed"

    pool_hash = roots_sha256(pool)
    s0_hash = roots_sha256(selection.s0)
    selected_hash = roots_sha256(selection.selected)
    official_hash = roots_sha256(official)
    pool_canonical_hash = roots_canonical_sha256(pool)
    s0_canonical_hash = roots_canonical_sha256(selection.s0)
    selected_canonical_hash = roots_canonical_sha256(selection.selected)
    official_canonical_hash = roots_canonical_sha256(official)
    receipt = {
        "protocol": PROTOCOL,
        "candidate_models": 0,
        "candidate_checkpoints": 0,
        "checkpoints0": True,
        "heldout": False,
        "signature_forward_passes": int(signature_receipt["forward_passes"]),
        "signature_backward_passes": int(signature_receipt["backward_passes"]),
        "signature_execution_mode": signature_receipt["execution_mode"],
        "signature_batch2_used": bool(signature_receipt["batch2_used"]),
        "replay_forward_passes": replay_forward_passes,
        "s0_construction_nll": list(s0_nll),
        "sstar_construction_nll": list(sstar_nll) if sstar_nll is not None else None,
        "construction_nll_tolerance": tol,
        "changed_from_s0": changed,
        "fapo_replay_accepted": bool(accepted),
        "fallback_triggered": bool(fallback),
        "accepted_reason": reason if accepted else None,
        "fallback_reason": reason if fallback else None,
        "nochange_reason": reason if not changed else None,
        "official_source": official_source,
        "official_stable_pair_ids": list(_stable_ids(official)),
        "pool_roots_sha256": pool_hash,
        "s0_roots_sha256": s0_hash,
        "sstar_roots_sha256": selected_hash,
        "official_roots_sha256": official_hash,
        "pool_roots_canonical_sha256": pool_canonical_hash,
        "s0_roots_canonical_sha256": s0_canonical_hash,
        "sstar_roots_canonical_sha256": selected_canonical_hash,
        "official_roots_canonical_sha256": official_canonical_hash,
        "selection_receipt_validated": True,
        "qweight_restore": dict(qweight_restore) if qweight_restore is not None else None,
        "qweight_restore_verified_equal": None if qweight_restore is None else qweight_restore.get("verified_equal") is True,
        "peak_memory_placeholder": None,
        "peak_memory_not_measured": True,
        "artifact_writer_deferred_to_runner": True,
        "failure_artifact_deferred_to_runner": True,
        "timing_seconds": time.perf_counter() - started,
    }
    artifact_payload = {
        "protocol": PROTOCOL,
        "official_source": official_source,
        "official_selected": [root.to_dict() for root in official],
        "official_stable_pair_ids": list(_stable_ids(official)),
        "pool_roots_sha256": pool_hash,
        "s0_roots_sha256": s0_hash,
        "sstar_roots_sha256": selected_hash,
        "official_roots_sha256": official_hash,
        "pool_roots_canonical_sha256": pool_canonical_hash,
        "s0_roots_canonical_sha256": s0_canonical_hash,
        "sstar_roots_canonical_sha256": selected_canonical_hash,
        "official_roots_canonical_sha256": official_canonical_hash,
        "receipt": receipt,
        "heldout": False,
        "candidate_models": 0,
        "candidate_checkpoints": 0,
        "checkpoints0": True,
    }
    return FAPOConstructionGateResult(official_selected=tuple(official), artifact_payload=artifact_payload, receipt=receipt)


def roots_sha256(roots: Sequence[CurvatureRootPair]) -> str:
    payload = [root.to_dict() for root in roots]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def roots_canonical_sha256(roots: Sequence[CurvatureRootPair]) -> str:
    payload = [root.to_dict() for root in sorted(roots, key=lambda item: item.stable_pair_id)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate_tolerance(value: float) -> float:
    tol = float(value)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("construction_nll_tolerance must be finite nonnegative")
    return tol


def _validate_twofold_floats(values: Any, label: str) -> tuple[float, float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != FOLDS:
        raise ValueError(f"{label} must contain exactly two folds")
    result = (float(values[0]), float(values[1]))
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} values must be finite")
    return result


def _validate_signature_receipt(receipt: Mapping[str, Any]) -> None:
    if receipt.get("execution_mode") != "serial_twofold":
        raise ValueError("signature receipt must use serial_twofold execution_mode")
    if int(receipt.get("forward_passes", -1)) != 2 or int(receipt.get("backward_passes", -1)) != 2:
        raise ValueError("signature receipt must have forward_passes=2 and backward_passes=2")
    if bool(receipt.get("batch2_used", True)):
        raise ValueError("signature receipt must have batch2_used=false")


def _validate_pool(pool_roots: Sequence[CurvatureRootPair]) -> None:
    if not pool_roots:
        raise ValueError("pool_roots must be nonempty")
    stable_ids: set[str] = set()
    for root in pool_roots:
        if root.stable_pair_id in stable_ids:
            raise ValueError(f"duplicate pool stable_pair_id: {root.stable_pair_id}")
        stable_ids.add(root.stable_pair_id)


def _validate_selection(
    selection: FAPOSelectionResult,
    pool_roots: Sequence[CurvatureRootPair],
    *,
    frozen_pool_receipt: Mapping[str, Any] | None,
) -> None:
    receipt = selection.receipt
    pool_ids = set(_stable_ids(pool_roots))
    s0_ids = _stable_ids(selection.s0)
    selected_ids = _stable_ids(selection.selected)
    if len(selection.s0) == 0 or len(selection.selected) == 0 or len(selection.s0) != len(selection.selected):
        raise ValueError("selection S0 and S* must have equal positive lengths")
    _validate_unique_stable_ids(s0_ids, "S0")
    _validate_unique_stable_ids(selected_ids, "S*")
    if not set(s0_ids).issubset(pool_ids) or not set(selected_ids).issubset(pool_ids):
        raise ValueError("selection S0/S* roots must come from pool_roots")
    budget = _expect_int(receipt, "budget")
    s0_count = _expect_int(receipt, "s0_count")
    selected_count = _expect_int(receipt, "selected_count")
    if budget != len(selection.s0) or s0_count != len(selection.s0) or selected_count != len(selection.selected):
        raise ValueError("selection receipt budget/s0_count/selected_count mismatch")
    _expect_list(receipt, "s0_ids", [root.id for root in selection.s0])
    _expect_list(receipt, "selected_ids", [root.id for root in selection.selected])
    _expect_list(receipt, "s0_stable_pair_ids", list(s0_ids))
    _expect_list(receipt, "selected_stable_pair_ids", list(selected_ids))
    _expect_float_pair(receipt, "s0_q", selection.s0_q)
    _expect_float_pair(receipt, "selected_q", selection.selected_q)
    _expect_float_pair(receipt, "s0_overlap", selection.s0_overlap)
    _expect_float_pair(receipt, "selected_overlap", selection.selected_overlap)
    if int(receipt.get("swap_count", -1)) != len(selection.swaps):
        raise ValueError("selection receipt swap_count mismatch")
    if receipt.get("swaps") != [swap.to_dict() for swap in selection.swaps]:
        raise ValueError("selection receipt swaps mismatch")
    changed = s0_ids != selected_ids
    if changed and len(selection.swaps) < 1:
        raise ValueError("changed FAPO selection must include at least one swap")
    if not changed and len(selection.swaps) != 0:
        raise ValueError("unchanged FAPO selection must have zero swaps")
    _validate_swap_chain(selection)
    expected_pool_hash = _expected_hash(receipt, frozen_pool_receipt, "pool_roots_canonical_sha256")
    expected_s0_hash = _expected_hash(receipt, frozen_pool_receipt, "s0_roots_canonical_sha256")
    if expected_pool_hash != roots_canonical_sha256(pool_roots):
        raise ValueError("selection receipt pool_roots_canonical_sha256 mismatch")
    if expected_s0_hash != roots_canonical_sha256(selection.s0):
        raise ValueError("selection receipt s0_roots_canonical_sha256 mismatch")


def _validate_unique_stable_ids(stable_ids: Sequence[str], label: str) -> None:
    if len(set(stable_ids)) != len(stable_ids):
        raise ValueError(f"duplicate {label} stable_pair_id")


def _validate_swap_chain(selection: FAPOSelectionResult) -> None:
    current = set(_stable_ids(selection.s0))
    selected = set(_stable_ids(selection.selected))
    roots_by_stable_id = {root.stable_pair_id: root for root in (*selection.s0, *selection.selected)}
    for index, swap in enumerate(selection.swaps, start=1):
        if int(swap.step) != index:
            raise ValueError("FAPO swap steps must be consecutive")
        if swap.out_stable_pair_id not in current:
            raise ValueError("FAPO swap out id is not in current selected set")
        if swap.in_stable_pair_id in current:
            raise ValueError("FAPO swap in id is already in current selected set")
        out_root = roots_by_stable_id.get(swap.out_stable_pair_id)
        in_root = roots_by_stable_id.get(swap.in_stable_pair_id)
        if out_root is None or out_root.id != swap.out_id:
            raise ValueError("FAPO swap out_id does not match out_stable_pair_id root id")
        if in_root is None or in_root.id != swap.in_id:
            raise ValueError("FAPO swap in_id does not match in_stable_pair_id root id")
        current.remove(swap.out_stable_pair_id)
        current.add(swap.in_stable_pair_id)
    if current != selected:
        raise ValueError("FAPO swap chain final set does not match selected")


def _expected_hash(
    selection_receipt: Mapping[str, Any],
    frozen_pool_receipt: Mapping[str, Any] | None,
    key: str,
) -> str:
    selection_value = selection_receipt.get(key)
    frozen_value = None if frozen_pool_receipt is None else frozen_pool_receipt.get(key)
    if selection_value is not None and frozen_value is not None and selection_value != frozen_value:
        raise ValueError(f"conflicting {key} between selection and frozen pool receipts")
    value = selection_value if selection_value is not None else frozen_value
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing required {key}")
    return value


def _expect_list(receipt: Mapping[str, Any], key: str, expected: list[str]) -> None:
    if receipt.get(key) != expected:
        raise ValueError(f"selection receipt {key} mismatch")


def _expect_int(receipt: Mapping[str, Any], key: str) -> int:
    if key not in receipt:
        raise ValueError(f"selection receipt {key} missing")
    raw = receipt[key]
    if isinstance(raw, bool) or isinstance(raw, str):
        raise ValueError(f"selection receipt {key} must be an integer")
    if isinstance(raw, Integral):
        value = int(raw)
    elif isinstance(raw, float) and raw.is_integer():
        value = int(raw)
    else:
        raise ValueError(f"selection receipt {key} must be an integer")
    if value < 0:
        raise ValueError(f"selection receipt {key} must be nonnegative")
    return value


def _expect_float_pair(receipt: Mapping[str, Any], key: str, expected: tuple[float, float]) -> None:
    actual = _validate_twofold_floats(receipt.get(key), f"selection receipt {key}")
    if any(abs(actual[fold] - float(expected[fold])) > FLOAT_TOL for fold in range(FOLDS)):
        raise ValueError(f"selection receipt {key} mismatch")


def _extract_restore_receipt(replay_receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    restore = replay_receipt.get("restore_receipt")
    if restore is None:
        restore = replay_receipt.get("qweight_restore")
    if not isinstance(restore, Mapping):
        raise ValueError("replay receipt must include restore_receipt mapping")
    return restore


def _validate_replay_binding(replay_receipt: Mapping[str, Any], selected: Sequence[CurvatureRootPair]) -> None:
    expected_ids = list(_stable_ids(selected))
    if replay_receipt.get("selected_stable_pair_ids") != expected_ids:
        raise ValueError("replay receipt selected_stable_pair_ids mismatch")
    if replay_receipt.get("selected_roots_sha256") != roots_sha256(selected):
        raise ValueError("replay receipt selected_roots_sha256 mismatch")


def _stable_ids(roots: Sequence[CurvatureRootPair]) -> tuple[str, ...]:
    return tuple(root.stable_pair_id for root in roots)
