"""Prepare sealed ASRE confirmation inputs for logical segments 26--31.

The workflow is deliberately two stage:

* ``prepare-freeze`` writes only construction 26/27 and calibration 28/29 plus
  a manifest containing a deterministic sealed audit30/31 specification.  It
  must not create, open, hash, or shape-check the audit tensor.
* ``materialize-audit`` is allowed to create audit 30/31 only after an immutable
  cross-model peer gate proves both local freezes passed and binds the current
  frozen-selection and manifest hashes.

This module is CPU-only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file


PROTOCOL = "anchor_safe_reached_exchange_confirmation_inputs"
PEER_GATE_PROTOCOL = "asre_crossmodel_peer_gate"
PROTOCOL_REPORT = "report/anchor_safe_reached_exchange_confirmation_protocol_20260915-091602.md"
DATASET = "wikitext/wikitext-2-raw-v1 test"
DATASET_FINGERPRINT = "wikitext-2-raw-v1:test:double-newline-join:add_special_tokens_false:offset0"
CONSTRUCTION_LOGICAL_SEGMENTS = (26, 27)
CALIBRATION_LOGICAL_SEGMENTS = (28, 29)
AUDIT_LOGICAL_SEGMENTS = (30, 31)
SEQLEN = 2048
FREEZE_MIN_ROWS = max(CALIBRATION_LOGICAL_SEGMENTS) + 1
AUDIT_SOURCE_ROWS = max(AUDIT_LOGICAL_SEGMENTS) + 1
MIN_ROWS = AUDIT_SOURCE_ROWS
K_GRID = (0, 1, 2, 4, 8, 16)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def source_hashes() -> dict[str, str]:
    return {
        "preparer_source_sha256": sha256_file(Path(__file__)),
        "selector_source_sha256": sha256_file(Path(__file__).with_name("select_anchor_safe_reached_confirmation_aqct.py")),
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
    }


def _read_input_ids(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("source safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.long, torch.int64, torch.int32):
        raise ValueError("source input_ids must be integer typed")
    return ids.long().cpu().contiguous()


def validate_source_input_ids(input_ids: torch.Tensor, *, min_rows: int = AUDIT_SOURCE_ROWS) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] < min_rows or input_ids.shape[1] != SEQLEN:
        raise ValueError(f"ASRE source input_ids must have shape [at least {min_rows}, {SEQLEN}]")


def load_source_input_ids(path: Path) -> torch.Tensor:
    ids = _read_input_ids(path)
    validate_source_input_ids(ids, min_rows=AUDIT_SOURCE_ROWS)
    return ids


def load_freeze_source_input_ids(path: Path) -> torch.Tensor:
    ids = _read_input_ids(path)
    validate_source_input_ids(ids, min_rows=FREEZE_MIN_ROWS)
    return ids


def split_freeze_segments(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    if input_ids.ndim != 2 or tuple(input_ids.shape) != (FREEZE_MIN_ROWS, SEQLEN):
        raise ValueError(f"ASRE freeze input_ids must have exact shape [{FREEZE_MIN_ROWS}, {SEQLEN}]")
    return {
        "construction": input_ids[list(CONSTRUCTION_LOGICAL_SEGMENTS)].clone().contiguous(),
        "calibration": input_ids[list(CALIBRATION_LOGICAL_SEGMENTS)].clone().contiguous(),
    }


def audit_slice(input_ids: torch.Tensor) -> torch.Tensor:
    validate_source_input_ids(input_ids, min_rows=AUDIT_SOURCE_ROWS)
    return input_ids[list(AUDIT_LOGICAL_SEGMENTS)].clone().contiguous()


def tokenization_spec(anchor: str, *, source_rows: int) -> dict[str, Any]:
    return {
        "anchor_tokenizer": anchor,
        "tokenizer_name_or_path": anchor,
        "use_fast": True,
        "join_separator": "\n\n",
        "add_special_tokens": False,
        "token_offset": 0,
        "source_rows": source_rows,
        "seqlen": SEQLEN,
    }


def tokenize_wikitext_test(anchor: str, *, rows: int = AUDIT_SOURCE_ROWS) -> torch.Tensor:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(anchor, use_fast=True)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].long()
    needed = rows * SEQLEN
    if encoded.numel() < needed:
        raise ValueError("WikiText test tokenization produced insufficient tokens")
    return encoded[:needed].reshape(rows, SEQLEN).contiguous()


def _split_section(path: Path, segments: tuple[int, int], tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "path": str(path),
        "logical_segments": list(segments),
        "shape": list(tensor.shape),
        "file_sha256": sha256_file(path),
        "input_ids_tensor_sha256": tensor_sha256(tensor),
    }


def write_failure_artifact(
    output: Path,
    *,
    phase: str,
    exception: BaseException,
    audit_accessed: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": phase,
        "created_at": utc_now(),
        "exception_type": type(exception).__name__,
        "exception": str(exception),
        "audit_accessed": bool(audit_accessed),
    }
    if extra:
        payload.update(dict(extra))
    write_json(output / f"failure_{phase}.json", payload)


def write_freeze_manifest(*, input_ids: torch.Tensor, output: Path, anchor: str, source: str) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    splits = split_freeze_segments(input_ids)
    construction_path = output / "construction_26_27.safetensors"
    calibration_path = output / "calibration_28_29.safetensors"
    audit_path = output / "audit_30_31.safetensors"
    receipt_path = output / "audit_30_31_receipt.json"
    if audit_path.exists() or receipt_path.exists():
        raise FileExistsError("sealed audit output already exists")
    save_file({"input_ids": splits["construction"]}, str(construction_path))
    save_file({"input_ids": splits["calibration"]}, str(calibration_path))
    manifest = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "dataset": DATASET,
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "source": source,
        "anchor_tokenizer": anchor,
        "seqlen": SEQLEN,
        "minimum_source_rows": FREEZE_MIN_ROWS,
        "freeze_source_rows": FREEZE_MIN_ROWS,
        "audit_source_rows": AUDIT_SOURCE_ROWS,
        "continuous_token_stream": True,
        "physical_separation": True,
        "k_grid": list(K_GRID),
        "tokenization": tokenization_spec(anchor, source_rows=FREEZE_MIN_ROWS),
        "freeze_tokenization": tokenization_spec(anchor, source_rows=FREEZE_MIN_ROWS),
        "audit_tokenization": tokenization_spec(anchor, source_rows=AUDIT_SOURCE_ROWS),
        **source_hashes(),
        "construction": _split_section(construction_path, CONSTRUCTION_LOGICAL_SEGMENTS, splits["construction"]),
        "calibration": _split_section(calibration_path, CALIBRATION_LOGICAL_SEGMENTS, splits["calibration"]),
        "sealed_audit": {
            "status": "sealed_not_materialized",
            "path": str(audit_path),
            "receipt_path": str(receipt_path),
            "audit_result_target": str(output / "audit.json"),
            "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
            "shape": [2, SEQLEN],
            "dataset": DATASET,
            "dataset_fingerprint": DATASET_FINGERPRINT,
            "tokenization": tokenization_spec(anchor, source_rows=AUDIT_SOURCE_ROWS),
        },
    }
    manifest_path = output / "asre_confirmation_manifest.json"
    write_json(manifest_path, manifest)
    return manifest


def validate_freeze_manifest(path: Path, *, anchor: str | None = None, verify_non_audit_files: bool = False) -> dict[str, Any]:
    manifest = read_json(path)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("ASRE confirmation manifest protocol mismatch")
    if manifest.get("protocol_report") != PROTOCOL_REPORT:
        raise ValueError("ASRE confirmation manifest protocol report mismatch")
    if manifest.get("dataset") != DATASET or manifest.get("dataset_fingerprint") != DATASET_FINGERPRINT:
        raise ValueError("ASRE confirmation manifest dataset mismatch")
    if int(manifest.get("seqlen", -1)) != SEQLEN or int(manifest.get("minimum_source_rows", -1)) != FREEZE_MIN_ROWS:
        raise ValueError("ASRE confirmation manifest shape metadata mismatch")
    if int(manifest.get("freeze_source_rows", -1)) != FREEZE_MIN_ROWS or int(manifest.get("audit_source_rows", -1)) != AUDIT_SOURCE_ROWS:
        raise ValueError("ASRE confirmation manifest shape metadata mismatch")
    if manifest.get("continuous_token_stream") is not True or manifest.get("physical_separation") is not True:
        raise ValueError("ASRE confirmation manifest must assert stream separation")
    hashes = source_hashes()
    for key, value in hashes.items():
        if manifest.get(key) != value:
            raise ValueError(f"ASRE confirmation manifest {key} mismatch")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("ASRE confirmation manifest anchor/tokenizer mismatch")
    expected = {
        "construction": (list(CONSTRUCTION_LOGICAL_SEGMENTS), [2, SEQLEN]),
        "calibration": (list(CALIBRATION_LOGICAL_SEGMENTS), [2, SEQLEN]),
    }
    for name, (segments, shape) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"ASRE confirmation manifest missing {name}")
        if section.get("logical_segments") != segments or section.get("shape") != shape:
            raise ValueError(f"ASRE confirmation manifest invalid {name} split")
        if not _is_sha256(section.get("file_sha256")) or not _is_sha256(section.get("input_ids_tensor_sha256")):
            raise ValueError(f"ASRE confirmation manifest invalid {name} hashes")
        if verify_non_audit_files:
            split_path = Path(str(section.get("path", "")))
            if not split_path.is_file() or sha256_file(split_path) != section["file_sha256"]:
                raise ValueError(f"ASRE confirmation manifest {name} file hash mismatch")
            tensor = _read_input_ids(split_path)
            if list(tensor.shape) != shape or tensor_sha256(tensor) != section["input_ids_tensor_sha256"]:
                raise ValueError(f"ASRE confirmation manifest {name} tensor hash mismatch")
    sealed = manifest.get("sealed_audit")
    if not isinstance(sealed, dict):
        raise ValueError("ASRE confirmation manifest missing sealed audit spec")
    if sealed.get("logical_segments") != list(AUDIT_LOGICAL_SEGMENTS) or sealed.get("shape") != [2, SEQLEN]:
        raise ValueError("ASRE confirmation manifest invalid sealed audit split")
    if "file_sha256" in sealed or "input_ids_tensor_sha256" in sealed:
        raise ValueError("sealed audit spec must not contain audit file/tensor hashes")
    return manifest


def _path_matches(left: Any, right: Path) -> bool:
    try:
        return Path(str(left)).resolve() == right.resolve()
    except OSError:
        return False


def _frozen_local_gate_passed(payload: Mapping[str, Any]) -> bool:
    gate = payload.get("calibration_gate", payload.get("local_gate"))
    return isinstance(gate, Mapping) and gate.get("passed") is True


def _validate_bound_selector_artifacts(frozen_path: Path, expected_sha: str) -> dict[str, Any]:
    receipt_path = frozen_path.parent / "freeze_receipt.json"
    score_bank_path = frozen_path.parent / "score_bank.json"
    if not _is_sha256(expected_sha) or not frozen_path.is_file() or sha256_file(frozen_path) != expected_sha:
        raise ValueError("crossmodel peer gate frozen selection hash mismatch")
    if not receipt_path.is_file():
        raise ValueError("bound frozen selection missing freeze_receipt.json")
    frozen = read_json(frozen_path)
    receipt = read_json(receipt_path)
    selector_hash = source_hashes()["selector_source_sha256"]
    preparer_hash = source_hashes()["preparer_source_sha256"]
    protocol_hash = source_hashes()["protocol_report_sha256"]
    if frozen.get("protocol") != "anchor_safe_reached_exchange_confirmation" or receipt.get("protocol") != "anchor_safe_reached_exchange_confirmation":
        raise ValueError("bound frozen selection protocol mismatch")
    if receipt.get("frozen_selection_sha256") != expected_sha:
        raise ValueError("bound frozen receipt frozen_selection_sha256 mismatch")
    expected_pairs = {
        "selector_source_hash": selector_hash,
        "preparer_source_hash": preparer_hash,
        "protocol_report_hash": protocol_hash,
    }
    for key, value in expected_pairs.items():
        if frozen.get(key) != value:
            raise ValueError(f"bound frozen selection {key} mismatch")
        if receipt.get(key) != value:
            raise ValueError(f"bound frozen receipt {key} mismatch")
    if not _frozen_local_gate_passed(frozen):
        raise ValueError("bound frozen selection local calibration gate is not PASS")
    if receipt.get("local_gate_passed") != frozen.get("local_gate", {}).get("passed"):
        raise ValueError("bound frozen receipt local gate mismatch")
    if frozen.get("audit_accessed") is not False:
        raise ValueError("bound frozen selection has accessed audit")
    if receipt.get("audit_accessed") != frozen.get("audit_accessed"):
        raise ValueError("bound frozen receipt audit_accessed mismatch")
    if receipt.get("score_bank_sha256") != frozen.get("score_bank_sha256"):
        raise ValueError("bound frozen receipt score bank hash mismatch")
    if not score_bank_path.is_file() or sha256_file(score_bank_path) != frozen.get("score_bank_sha256"):
        raise ValueError("bound frozen score bank hash mismatch")
    return frozen


def validate_crossmodel_peer_gate(path: Path, *, manifest_path: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    gate = read_json(path)
    manifest = validate_freeze_manifest(manifest_path) if manifest is None else manifest
    if gate.get("protocol") != PEER_GATE_PROTOCOL:
        raise ValueError("crossmodel peer gate protocol mismatch")
    if gate.get("passed") is not True:
        raise ValueError("crossmodel peer gate did not pass")
    if gate.get("protocol_report_sha256") != sha256_file(Path(PROTOCOL_REPORT)):
        raise ValueError("crossmodel peer gate protocol report hash mismatch")
    hashes = source_hashes()
    if gate.get("preparer_source_sha256") != hashes["preparer_source_sha256"]:
        raise ValueError("crossmodel peer gate preparer source hash mismatch")
    if gate.get("selector_source_sha256") != hashes["selector_source_sha256"]:
        raise ValueError("crossmodel peer gate selector source hash mismatch")
    if gate.get("k_grid") != list(K_GRID):
        raise ValueError("crossmodel peer gate K grid mismatch")
    if gate.get("splits") != {
        "construction": list(CONSTRUCTION_LOGICAL_SEGMENTS),
        "calibration": list(CALIBRATION_LOGICAL_SEGMENTS),
        "audit": list(AUDIT_LOGICAL_SEGMENTS),
    }:
        raise ValueError("crossmodel peer gate split mismatch")
    models = gate.get("models")
    if not isinstance(models, dict) or set(models) != {"qwen3_4b", "qwen3_8b"}:
        raise ValueError("crossmodel peer gate must bind exactly models.{qwen3_4b,qwen3_8b}")
    manifest_sha = sha256_file(manifest_path)
    sealed = manifest["sealed_audit"]
    current_manifest_matches = 0
    for model_name in ("qwen3_4b", "qwen3_8b"):
        entry = models[model_name]
        if not isinstance(entry, dict):
            raise ValueError("crossmodel peer gate model entry must be a dict")
        if entry.get("local_gate_passed") is not True:
            raise ValueError("crossmodel peer gate local gate failed")
        frozen_path = Path(str(entry.get("frozen_selection")))
        frozen_sha = entry.get("frozen_selection_sha256")
        _validate_bound_selector_artifacts(frozen_path, str(frozen_sha))
        input_manifest_path = Path(str(entry.get("input_manifest")))
        input_manifest_sha = entry.get("input_manifest_sha256")
        if not _is_sha256(input_manifest_sha) or not input_manifest_path.is_file() or sha256_file(input_manifest_path) != input_manifest_sha:
            raise ValueError("crossmodel peer gate input manifest hash mismatch")
        if input_manifest_path.resolve() == manifest_path.resolve():
            current_manifest_matches += 1
            if input_manifest_sha != manifest_sha:
                raise ValueError("crossmodel peer gate does not bind current manifest sha")
            if not _path_matches(entry.get("audit_tensor_target"), Path(str(sealed["path"]))):
                raise ValueError("crossmodel peer gate audit tensor target mismatch")
            if not _path_matches(entry.get("audit_receipt_target"), Path(str(sealed["receipt_path"]))):
                raise ValueError("crossmodel peer gate audit receipt target mismatch")
            if not _path_matches(entry.get("audit_result_target"), Path(str(sealed["audit_result_target"]))):
                raise ValueError("crossmodel peer gate audit result target mismatch")
    if current_manifest_matches != 1:
        raise ValueError("crossmodel peer gate must bind current manifest path exactly once")
    return gate


def preflight_materialize_audit(*, manifest_path: Path, peer_gate: Path) -> dict[str, Any]:
    manifest = validate_freeze_manifest(manifest_path)
    validate_crossmodel_peer_gate(peer_gate, manifest_path=manifest_path, manifest=manifest)
    sealed = manifest["sealed_audit"]
    audit_path = Path(str(sealed["path"]))
    receipt_path = Path(str(sealed["receipt_path"]))
    result_path = Path(str(sealed["audit_result_target"]))
    if audit_path.exists():
        raise FileExistsError(audit_path)
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    if result_path.exists():
        raise FileExistsError(result_path)
    return manifest


def materialize_audit(*, manifest_path: Path, peer_gate: Path, input_ids: torch.Tensor) -> dict[str, Any]:
    manifest = preflight_materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate)
    sealed = manifest["sealed_audit"]
    audit_path = Path(str(sealed["path"]))
    receipt_path = Path(str(sealed["receipt_path"]))
    audit = audit_slice(input_ids)
    save_file({"input_ids": audit}, str(audit_path))
    receipt = {
        "protocol": PROTOCOL,
        "phase": "materialize-audit",
        "created_at": utc_now(),
        "manifest_sha256": sha256_file(manifest_path),
        "peer_gate_sha256": sha256_file(peer_gate),
        "preparer_source_sha256": source_hashes()["preparer_source_sha256"],
        "selector_source_sha256": source_hashes()["selector_source_sha256"],
        "sealed_audit_spec_sha256": json_sha256(manifest["sealed_audit"]),
        "audit_path": str(audit_path),
        "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
        "shape": list(audit.shape),
        "file_sha256": sha256_file(audit_path),
        "input_ids_tensor_sha256": tensor_sha256(audit),
        "audit_materialized": True,
    }
    write_json(receipt_path, receipt)
    return receipt


def command_prepare_freeze(args: argparse.Namespace) -> dict[str, Any]:
    try:
        ids = tokenize_wikitext_test(args.anchor, rows=FREEZE_MIN_ROWS)
        manifest = write_freeze_manifest(
            input_ids=ids,
            output=args.output,
            anchor=args.anchor,
            source="wikitext/wikitext-2-raw-v1:test",
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest
    except Exception as exc:
        write_failure_artifact(args.output, phase="prepare_freeze", exception=exc, extra={"output": str(args.output)})
        raise


def command_materialize_audit(args: argparse.Namespace) -> dict[str, Any]:
    failure_output = Path(args.failure_output) if args.failure_output is not None else Path(args.manifest).parent
    audit_accessed = False
    try:
        manifest = preflight_materialize_audit(manifest_path=args.manifest, peer_gate=args.peer_gate)
        audit_accessed = True
        ids = load_source_input_ids(args.input_ids) if args.input_ids is not None else tokenize_wikitext_test(str(manifest["anchor_tokenizer"]))
        receipt = materialize_audit_after_preflight(manifest=manifest, manifest_path=args.manifest, peer_gate=args.peer_gate, input_ids=ids)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return receipt
    except Exception as exc:
        write_failure_artifact(
            failure_output,
            phase="materialize_audit",
            exception=exc,
            audit_accessed=audit_accessed,
            extra={"manifest": str(args.manifest), "peer_gate": str(args.peer_gate)},
        )
        raise


def materialize_audit_after_preflight(
    *,
    manifest: Mapping[str, Any],
    manifest_path: Path,
    peer_gate: Path,
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    sealed = manifest["sealed_audit"]
    audit_path = Path(str(sealed["path"]))
    receipt_path = Path(str(sealed["receipt_path"]))
    audit = audit_slice(input_ids)
    save_file({"input_ids": audit}, str(audit_path))
    receipt = {
        "protocol": PROTOCOL,
        "phase": "materialize-audit",
        "created_at": utc_now(),
        "manifest_sha256": sha256_file(manifest_path),
        "peer_gate_sha256": sha256_file(peer_gate),
        "preparer_source_sha256": source_hashes()["preparer_source_sha256"],
        "selector_source_sha256": source_hashes()["selector_source_sha256"],
        "sealed_audit_spec_sha256": json_sha256(manifest["sealed_audit"]),
        "audit_path": str(audit_path),
        "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
        "shape": list(audit.shape),
        "file_sha256": sha256_file(audit_path),
        "input_ids_tensor_sha256": tensor_sha256(audit),
        "audit_materialized": True,
    }
    write_json(receipt_path, receipt)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("prepare-freeze")
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--anchor", required=True)
    freeze.set_defaults(func=command_prepare_freeze)
    audit = sub.add_parser("materialize-audit")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--peer-gate", type=Path, required=True)
    audit.add_argument("--input-ids", type=Path, help="safetensors with at least 32 rows of 2048 token ids")
    audit.add_argument("--failure-output", type=Path)
    audit.set_defaults(func=command_materialize_audit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
