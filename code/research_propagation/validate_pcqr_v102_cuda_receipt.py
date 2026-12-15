#!/usr/bin/env python3
"""Validate the frozen PCQR-V10.2 single-module CUDA receipt.

This validator separates three claims that must not be conflated:

1. the receipt and its frozen inputs are internally authentic;
2. the pre-registered transaction executed with the promised counts and
   restoration postconditions; and
3. the construction transaction returned a non-zero commit.

Even a valid non-zero commit does not authorize a held-out quality or SOTA
claim.  It only authorizes freezing a separate held-out evaluation protocol.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


VALIDATOR_VERSION = "pcqr_v102_cuda_receipt_validator_v1"
ALLOWED_STATUSES = {"nonzero_commit", "rollback", "zero", "reject", "hard_fail"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

FROZEN_SOURCE_PATHS = {
    "runner": Path("code/research_propagation/run_pcqr_v102_single_module.py"),
    "core": Path("code/research_propagation/pareto_code_proximal_refinement.py"),
    "runner_test": Path("code/research_propagation/tests/test_run_pcqr_v102_single_module.py"),
    "v10_spec": Path("report/pcqr_v10_bicardinality_quantizer_transaction_proposal_20260916-035235.md"),
    "v101_spec": Path("report/pcqr_v101_scale_invariant_trust_contract_proposal_20260916-042201.md"),
    "v102_spec": Path("report/pcqr_v102_certificate_and_scale_invariance_closure_proposal_20260916-044056.md"),
    "v3_preflight_file": Path(
        "code/research_propagation/results/pcqr_v102_single_module_cpu_preflight_v3_20260916-052658/preflight_result.json"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: dict[str, Any]) -> str:
    body = {key: value for key, value in payload.items() if key != "selfhash"}
    encoded = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def raw_tensor_sha256(*, shape: list[int], dtype: str, raw: bytes) -> str:
    header = f"{tuple(shape)}|{dtype}|".encode("utf-8")
    return hashlib.sha256(header + raw).hexdigest()


def write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


class _Audit:
    def __init__(self) -> None:
        self.checks: dict[str, bool] = {}
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def check(self, name: str, condition: bool, message: str) -> bool:
        passed = bool(condition)
        self.checks[name] = self.checks.get(name, True) and passed
        if not passed:
            self.errors.append(message)
        return passed

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _exact_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _same_scalar(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return lhs is rhs
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        return float(lhs) == float(rhs)
    return str(lhs) == str(rhs)


def _validate_frozen_config(audit: _Audit, protocol: dict[str, Any], receipt: dict[str, Any]) -> None:
    frozen = _dict(protocol.get("configuration"))
    observed = _dict(receipt.get("protocol"))
    mappings = {
        "max_code_flips": "max_code_flips",
        "max_code_flip_fraction": "max_flip_fraction",
        "max_scale_groups": "max_scale_groups",
        "max_scale_fraction": "max_scale_fraction",
        "scale_alpha": "scale_alpha",
        "initial_trust_radius": "initial_trust_radius",
        "max_abs_log_scale_step": "max_abs_log_scale_step",
        "damping": "damping",
        "abs_norm_eps": "abs_norm_eps",
        "rel_norm_eps": "rel_norm_eps",
        "step_response_ratio": "step_response_ratio",
        "anchor_response_ratio": "anchor_response_ratio",
        "terminal_nll_tolerance": "nll_tolerance",
        "rho_accept": "rho_accept",
        "rho_high": "rho_high",
        "min_pred_magnitude": "min_pred_magnitude",
        "bias_atol": "bias_atol",
        "bias_rtol": "bias_rtol",
        "kernel_audit_atol": "kernel_audit_atol",
        "kernel_audit_rtol": "kernel_audit_rtol",
    }
    for frozen_key, observed_key in mappings.items():
        audit.check(
            "frozen_config_matches",
            frozen_key in frozen
            and observed_key in observed
            and _same_scalar(frozen[frozen_key], observed[observed_key]),
            f"frozen configuration mismatch: {frozen_key} -> {observed_key}",
        )
    for observed_key in ("step_code_flip_ratio", "anchor_code_flip_ratio"):
        audit.check(
            "frozen_config_matches",
            observed_key in observed
            and _same_scalar(observed[observed_key], frozen.get("max_code_flip_fraction")),
            f"{observed_key} does not equal the frozen code-fraction gate",
        )
    top_level = {
        "anchor_model_dir": "anchor_model_dir",
        "fp_model_dir": "fp_model_dir",
        "construction_manifest": "manifest_path",
        "target_module": "target_module",
        "physical_gpu": "physical_gpu",
    }
    for frozen_key, observed_key in top_level.items():
        audit.check(
            "frozen_config_matches",
            frozen_key in protocol
            and observed_key in observed
            and _same_scalar(protocol[frozen_key], observed[observed_key]),
            f"frozen top-level configuration mismatch: {frozen_key} -> {observed_key}",
        )


def _validate_sources(
    audit: _Audit,
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    *,
    repo_root: Path,
    verify_current_sources: bool,
) -> dict[str, str]:
    expected = _dict(protocol.get("source_sha256"))
    observed = _dict(receipt.get("source_hashes"))
    receipt_mapping = {"runner": "runner", "core": "core", "runner_test": "test"}
    for frozen_key, receipt_key in receipt_mapping.items():
        audit.check(
            "receipt_sources_match_frozen",
            SHA256_RE.fullmatch(str(expected.get(frozen_key, ""))) is not None
            and observed.get(receipt_key) == expected.get(frozen_key),
            f"receipt source hash mismatch: {frozen_key} -> {receipt_key}",
        )

    actual: dict[str, str] = {}
    if verify_current_sources:
        for key, relative in FROZEN_SOURCE_PATHS.items():
            path = repo_root / relative
            if not path.is_file():
                audit.check("current_sources_match_frozen", False, f"frozen source is missing: {relative}")
                continue
            actual[key] = sha256_file(path)
            audit.check(
                "current_sources_match_frozen",
                actual[key] == expected.get(key),
                f"current source hash differs from frozen protocol: {relative}",
            )
        preflight_path = repo_root / FROZEN_SOURCE_PATHS["v3_preflight_file"]
        if preflight_path.is_file():
            preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            audit.check(
                "preflight_selfhash_matches_frozen",
                preflight.get("selfhash") == expected.get("v3_preflight_selfhash")
                and canonical_json_hash(preflight) == preflight.get("selfhash"),
                "V3 preflight selfhash does not match the frozen protocol",
            )
    return actual


def _validate_counts(audit: _Audit, protocol: dict[str, Any], receipt: dict[str, Any]) -> dict[str, int]:
    counts_raw = _dict(receipt.get("counts"))
    names = (
        "baseline_forward",
        "replay_forward",
        "full_forward",
        "backward",
        "replay_attempt",
        "true_terminal_calls",
        "proposal_attempt",
        "proposal_returned",
        "materialization",
        "local_kernel_forward",
        "certificate_copy_cpu_bytes",
    )
    counts: dict[str, int] = {}
    for name in names:
        value = _exact_int(counts_raw.get(name))
        audit.check("counts_are_nonnegative_integers", value is not None and value >= 0, f"invalid count: {name}")
        counts[name] = -1 if value is None else value

    contract = _dict(protocol.get("counts_contract"))
    audit.check(
        "front_end_counts_exact",
        counts["baseline_forward"] == contract.get("baseline_forward")
        and counts["backward"] == contract.get("backward")
        and counts["proposal_attempt"] == contract.get("proposal_attempt"),
        "formal transaction did not complete exactly three baseline F/B folds and one proposal attempt",
    )
    audit.check(
        "proposal_count_envelope",
        0 <= counts["proposal_returned"] <= int(contract.get("proposal_returned_max", -1))
        and 0 <= counts["materialization"] <= int(contract.get("trial_materialization_max", -1))
        and counts["proposal_returned"] == counts["materialization"],
        "proposal/materialization counts violate the frozen envelope",
    )
    audit.check(
        "terminal_count_envelope",
        0 <= counts["true_terminal_calls"] <= int(contract.get("true_terminal_calls_max", -1))
        and 0 <= counts["replay_attempt"] <= 1,
        "true-terminal/replay-attempt count violates the frozen envelope",
    )
    replay_expected = int(contract.get("replay_forward_if_called", -1)) if counts["true_terminal_calls"] == 1 else 0
    audit.check(
        "replay_count_exact",
        counts["replay_forward"] == replay_expected,
        "replay forwards must be zero or exactly the three frozen folds",
    )
    audit.check(
        "full_forward_accounting",
        counts["full_forward"] == counts["baseline_forward"] + counts["replay_forward"],
        "full_forward is not baseline_forward + replay_forward",
    )
    expected_local = 1 + int(counts["true_terminal_calls"] == 1)
    audit.check(
        "local_kernel_count_exact",
        counts["local_kernel_forward"] == expected_local,
        "packed local-kernel audit count is inconsistent with the terminal path",
    )
    return counts


def _validate_postconditions(
    audit: _Audit,
    receipt: dict[str, Any],
    *,
    frozen_tracked_hashes: dict[str, str],
) -> None:
    pre_restore = receipt.get("pre_restore_hashes")
    post_restore = receipt.get("post_restore_hashes")
    disk_pre = receipt.get("disk_hashes_pre")
    disk_post = receipt.get("disk_hashes_post")
    audit.check(
        "module_restored",
        receipt.get("restored") is True
        and isinstance(pre_restore, dict)
        and bool(pre_restore)
        and pre_restore == post_restore,
        "module qparameters were not proven restored",
    )
    audit.check(
        "disk_hashes_unchanged",
        receipt.get("disk_hashes_equal") is True
        and isinstance(disk_pre, dict)
        and bool(disk_pre)
        and disk_pre == disk_post,
        "tracked disk hashes were empty or changed",
    )
    audit.check(
        "disk_hashes_match_frozen_preflight",
        bool(frozen_tracked_hashes)
        and disk_pre == frozen_tracked_hashes
        and disk_post == frozen_tracked_hashes,
        "GPU receipt disk hashes do not exactly match the frozen V3 preflight tracked universe",
    )
    artifacts = _dict(receipt.get("artifact_bytes"))
    audit.check(
        "no_candidate_checkpoint",
        artifacts.get("candidate_checkpoint") == 0 and artifacts.get("temporary_checkpoint") == 0,
        "candidate or temporary checkpoint bytes are non-zero",
    )


def _validate_payload(
    audit: _Audit,
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    counts: dict[str, int],
) -> dict[str, Any]:
    payload = receipt.get("exact_transaction_payload")
    expects_payload = counts.get("materialization") == 1
    audit.check(
        "payload_presence_matches_materialization",
        isinstance(payload, dict) if expects_payload else payload is None,
        "exact transaction payload presence does not match materialization count",
    )
    if not isinstance(payload, dict):
        return {}

    codes = _list(payload.get("selected_code_flat_indices"))
    directions = _list(payload.get("selected_code_directions"))
    scales = _list(payload.get("selected_scale_group_indices"))
    config = _dict(protocol.get("configuration"))
    audit.check(
        "payload_sparse_indices_valid",
        len(codes) == len(directions)
        and len(codes) <= int(config.get("max_code_flips", -1))
        and len(scales) <= int(config.get("max_scale_groups", -1))
        and len(set(codes)) == len(codes)
        and len(set(scales)) == len(scales)
        and all(isinstance(index, int) and not isinstance(index, bool) and index >= 0 for index in codes + scales)
        and all(direction in (-1, 1) for direction in directions),
        "sparse transaction indices/directions are malformed or exceed frozen budgets",
    )

    shape = payload.get("trial_scales_shape")
    dtype = payload.get("trial_scales_dtype")
    encoding = payload.get("trial_scales_raw_encoding")
    encoded = payload.get("trial_scales_raw_base64")
    dtype_bytes = {"torch.float16": 2, "torch.bfloat16": 2, "torch.float32": 4, "torch.float64": 8}
    raw = b""
    decoded = False
    if isinstance(encoded, str):
        try:
            raw = base64.b64decode(encoded, validate=True)
            decoded = True
        except ValueError:
            decoded = False
    shape_values = (
        [int(size) for size in shape]
        if isinstance(shape, list)
        and bool(shape)
        and all(isinstance(size, int) and not isinstance(size, bool) and size > 0 for size in shape)
        else []
    )
    dtype_value = dtype if isinstance(dtype, str) else ""
    shape_valid = bool(shape_values)
    expected_nbytes = math.prod(shape_values) * dtype_bytes.get(dtype_value, 0) if shape_valid else -1
    encoding_valid = (
        (dtype == "torch.float16" and encoding == "fp16_uint16_little_endian_base64")
        or (dtype == "torch.bfloat16" and encoding == "bf16_uint16_little_endian_base64")
        or (dtype in {"torch.float32", "torch.float64"} and encoding == f"{dtype}_raw_bytes_base64")
    )
    hash_matches = (
        decoded
        and shape_valid
        and dtype_value in dtype_bytes
        and len(raw) == expected_nbytes
        and raw_tensor_sha256(shape=shape_values, dtype=dtype_value, raw=raw)
        == payload.get("trial_scales_tensor_sha256")
    )
    audit.check(
        "payload_scale_bytes_valid",
        encoding_valid and hash_matches,
        "trial scale raw bytes, shape, dtype, encoding, or tensor hash is invalid",
    )
    return payload


def _validate_status_semantics(
    audit: _Audit,
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    counts: dict[str, int],
    payload: dict[str, Any],
) -> None:
    status = receipt.get("status")
    transaction = receipt.get("receipt")
    tx = _dict(transaction)

    if status in {"nonzero_commit", "rollback"}:
        audit.check("terminal_status_has_receipt", bool(tx), f"{status} requires a transaction receipt")
        audit.check(
            "terminal_status_counts",
            counts.get("proposal_returned") == 1
            and counts.get("materialization") == 1
            and counts.get("true_terminal_calls") == 1
            and counts.get("replay_attempt") == 1,
            f"{status} requires exactly one proposal, materialization, and terminal replay",
        )
    elif status in {"zero", "reject"}:
        audit.check(
            "nonterminal_status_counts",
            counts.get("true_terminal_calls") == 0
            and counts.get("replay_attempt") == 0
            and counts.get("replay_forward") == 0,
            f"{status} must not call the true terminal replay",
        )

    if tx:
        audit.check(
            "anchor_hash_invariant",
            tx.get("anchor_hash_before") == tx.get("anchor_hash_after")
            and SHA256_RE.fullmatch(str(tx.get("anchor_hash_before", ""))) is not None,
            "transaction receipt does not preserve the anchor hash",
        )
        audit.check(
            "transaction_payload_hash_links",
            bool(payload)
            and payload.get("source_current_hash") == tx.get("current_hash_before")
            and payload.get("trial_hash") == tx.get("trial_hash")
            and payload.get("certificate_hash") == tx.get("certificate_hash"),
            "transaction receipt hashes do not link to the exact payload",
        )
        audit.check(
            "transaction_terminal_count_link",
            tx.get("true_terminal_calls") == counts.get("true_terminal_calls"),
            "top-level and transaction-receipt true_terminal_calls differ",
        )

    if status == "nonzero_commit":
        trust = _dict(tx.get("trust"))
        config = _dict(protocol.get("configuration"))
        code_count = len(_list(payload.get("selected_code_flat_indices")))
        scale_count = len(_list(payload.get("selected_scale_group_indices")))
        audit.check(
            "nonzero_identity",
            tx.get("kind") == "nonzero"
            and tx.get("success") is True
            and tx.get("rollback") is False
            and receipt.get("failure") is None
            and (code_count > 0 or scale_count > 0)
            and tx.get("current_hash_after") == payload.get("trial_hash"),
            "nonzero_commit does not identify a non-empty committed trial",
        )
        audit.check(
            "nonzero_local_gates",
            _finite(tx.get("reconstruction_delta"))
            and float(tx["reconstruction_delta"]) <= 0
            and _finite(tx.get("hard_terminal_linear_delta"))
            and float(tx["hard_terminal_linear_delta"]) <= 0
            and trust.get("accepted") is True,
            "nonzero_commit did not pass reconstruction, terminal-linear, and trust gates",
        )
        audit.check(
            "nonzero_code_budget",
            trust.get("step_code_flip_count") == code_count
            and trust.get("anchor_code_flip_count") == code_count
            and _finite(trust.get("step_code_flip"))
            and float(trust["step_code_flip"]) <= float(config.get("max_code_flip_fraction", -1))
            and _finite(trust.get("anchor_code_flip"))
            and float(trust["anchor_code_flip"]) <= float(config.get("max_code_flip_fraction", -1)),
            "nonzero_commit violates or does not account for the frozen code budget",
        )
        audit.check(
            "nonzero_scale_budget",
            tx.get("changed_scale_groups") == scale_count
            and trust.get("step_changed_scale_count") == scale_count
            and trust.get("anchor_changed_scale_count") == scale_count
            and scale_count <= int(config.get("max_scale_groups", -1))
            and _finite(trust.get("step_changed_scale_fraction"))
            and float(trust["step_changed_scale_fraction"]) <= float(config.get("max_scale_fraction", -1))
            and _finite(trust.get("anchor_changed_scale_fraction"))
            and float(trust["anchor_changed_scale_fraction"]) <= float(config.get("max_scale_fraction", -1))
            and _finite(trust.get("step_max_abs_log_scale_drift"))
            and float(trust["step_max_abs_log_scale_drift"]) <= float(config.get("max_abs_log_scale_step", -1))
            and _finite(trust.get("anchor_max_abs_log_scale_drift"))
            and float(trust["anchor_max_abs_log_scale_drift"]) <= float(config.get("max_abs_log_scale_step", -1)),
            "nonzero_commit violates or does not account for the frozen scale budget",
        )
        start = tx.get("true_terminal_start")
        end = tx.get("true_terminal_end")
        start_value = float(start) if isinstance(start, (int, float)) and not isinstance(start, bool) else math.nan
        end_value = float(end) if isinstance(end, (int, float)) and not isinstance(end, bool) else math.nan
        audit.check(
            "nonzero_terminal_nonincrease",
            math.isfinite(start_value)
            and math.isfinite(end_value)
            and end_value <= start_value + float(config.get("terminal_nll_tolerance", -1)),
            "nonzero_commit worsened construction NLL beyond the frozen tolerance",
        )
        predicted = -float(tx["hard_terminal_linear_delta"]) if _finite(tx.get("hard_terminal_linear_delta")) else math.nan
        if math.isfinite(predicted) and predicted < float(config.get("min_pred_magnitude", -1)):
            audit.check(
                "nonzero_radius_policy",
                tx.get("rho") is None and tx.get("decision") == "commit_no_expand_low_pred",
                "low-prediction commit does not use the frozen no-expand decision",
            )
        else:
            audit.check(
                "nonzero_radius_policy",
                _finite(tx.get("rho"))
                and float(tx["rho"]) >= float(config.get("rho_accept", math.inf))
                and tx.get("decision") in {"commit_keep_radius", "commit_expand_radius"},
                "nonzero commit does not satisfy the frozen rho policy",
            )
    elif status == "rollback" and tx:
        audit.check(
            "rollback_semantics",
            tx.get("kind") == "rollback"
            and tx.get("success") is False
            and tx.get("rollback") is True
            and receipt.get("failure") is None
            and tx.get("current_hash_before") == tx.get("current_hash_after"),
            "rollback status is inconsistent with the transaction receipt",
        )
    elif status == "zero" and tx:
        audit.check(
            "zero_semantics",
            tx.get("kind") == "zero" and tx.get("success") is False,
            "zero status is inconsistent with the transaction receipt",
        )
    elif status == "reject" and tx:
        audit.check(
            "reject_semantics",
            tx.get("kind") in {"reject", "fallback"}
            and tx.get("success") is False
            and tx.get("current_hash_before") == tx.get("current_hash_after"),
            "reject status is inconsistent with the transaction receipt",
        )

    if status in {"zero", "reject"}:
        failure = receipt.get("failure")
        audit.check(
            "negative_status_failure_semantics",
            (bool(tx) and failure is None) or (not tx and isinstance(failure, str) and bool(failure)),
            f"{status} must have either a transaction receipt or an explicit builder failure, but not both",
        )
    if status == "hard_fail":
        audit.check(
            "hard_fail_never_passes_execution_contract",
            False,
            "hard_fail is always an invalid or incomplete formal execution",
        )
        audit.check(
            "hard_fail_has_failure",
            isinstance(receipt.get("failure"), str) and bool(receipt.get("failure")),
            "hard_fail must carry a non-empty failure description",
        )


def _load_frozen_tracked_hashes(audit: _Audit, protocol: dict[str, Any], repo_root: Path) -> dict[str, str]:
    path = repo_root / FROZEN_SOURCE_PATHS["v3_preflight_file"]
    try:
        preflight = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        audit.check("frozen_tracked_hashes_loaded", False, f"cannot load frozen V3 preflight: {exc}")
        return {}
    expected = _dict(protocol.get("source_sha256"))
    audit.check(
        "frozen_tracked_hashes_loaded",
        sha256_file(path) == expected.get("v3_preflight_file")
        and preflight.get("selfhash") == expected.get("v3_preflight_selfhash")
        and canonical_json_hash(preflight) == preflight.get("selfhash"),
        "frozen V3 preflight file or selfhash differs from the protocol",
    )
    hashes = _dict(_dict(preflight.get("hashes")).get("pre"))
    audit.check(
        "frozen_tracked_hashes_loaded",
        bool(hashes)
        and all(isinstance(path_key, str) and SHA256_RE.fullmatch(str(value)) is not None for path_key, value in hashes.items()),
        "frozen V3 preflight has no valid tracked hash universe",
    )
    return {str(key): str(value) for key, value in hashes.items()}


def validate_receipt(
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    *,
    repo_root: Path = Path("."),
    verify_current_sources: bool = True,
    frozen_tracked_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    audit = _Audit()
    audit.check(
        "receipt_selfhash",
        SHA256_RE.fullmatch(str(receipt.get("selfhash", ""))) is not None
        and canonical_json_hash(receipt) == receipt.get("selfhash"),
        "receipt selfhash is missing or invalid",
    )
    audit.check(
        "runner_version",
        receipt.get("runner") == protocol.get("runner_version"),
        "receipt runner version differs from the frozen protocol",
    )
    audit.check(
        "top_level_target_module",
        receipt.get("target_module") == protocol.get("target_module"),
        "receipt top-level target module differs from the frozen protocol",
    )
    audit.check(
        "status_allowed",
        receipt.get("status") in ALLOWED_STATUSES
        and receipt.get("status") in set(_list(protocol.get("allowed_statuses"))),
        "receipt status is not allowed by the frozen protocol",
    )
    _validate_frozen_config(audit, protocol, receipt)
    actual_sources = _validate_sources(
        audit,
        protocol,
        receipt,
        repo_root=repo_root,
        verify_current_sources=verify_current_sources,
    )
    counts = _validate_counts(audit, protocol, receipt)
    if frozen_tracked_hashes is None:
        frozen_tracked_hashes = _load_frozen_tracked_hashes(audit, protocol, repo_root)
    _validate_postconditions(audit, receipt, frozen_tracked_hashes=frozen_tracked_hashes)
    payload = _validate_payload(audit, protocol, receipt, counts)
    _validate_status_semantics(audit, protocol, receipt, counts, payload)

    status = str(receipt.get("status"))
    method_outcome = "construction_nonzero_commit" if status == "nonzero_commit" else "informative_negative_result"
    if status == "hard_fail":
        method_outcome = "invalid_or_incomplete_execution"
    audit.warn("GPU-idle-at-launch is an external precondition and must be supported by a separate pre-run evidence file.")
    audit.warn("A nonzero construction commit is not held-out quality evidence and does not establish SOTA or publication readiness.")
    passed = not audit.errors
    return {
        "validator": VALIDATOR_VERSION,
        "receipt_status": status,
        "receipt_integrity_and_execution_contract_passed": passed,
        "method_outcome": method_outcome,
        "heldout_evaluation_authorized": passed and status == "nonzero_commit",
        "heldout_quality_claim_allowed": False,
        "checks": audit.checks,
        "errors": audit.errors,
        "warnings": audit.warnings,
        "counts": counts,
        "source_sha256_current": actual_sources,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--skip-current-source-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    result = validate_receipt(
        protocol,
        receipt,
        repo_root=args.repo_root,
        verify_current_sources=not args.skip_current_source_check,
    )
    result["protocol_path"] = str(args.protocol)
    result["protocol_file_sha256"] = sha256_file(args.protocol)
    result["receipt_path"] = str(args.receipt)
    result["receipt_file_sha256"] = sha256_file(args.receipt)
    write_json_exclusive(args.output, result)
    print(json.dumps({"passed": result["receipt_integrity_and_execution_contract_passed"], "output": str(args.output)}))
    return 0 if result["receipt_integrity_and_execution_contract_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
