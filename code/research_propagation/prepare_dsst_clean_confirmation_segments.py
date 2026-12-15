"""Prepare physically isolated DSST clean-confirmation splits.

Freeze preparation writes only construction32/33 and calibration34/35 from an
exact 36-row source tensor.  Audit36/37 is only materialized after a passing
cross-model peer gate, using an exact 38-row source tensor whose first 36 rows
must match the freeze manifest commitment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from safetensors.torch import load_file, save_file


PROTOCOL = "dsst_clean_confirmation_inputs"
PEER_GATE_PROTOCOL = "dsst_clean_crossmodel_peer_gate"
PROTOCOL_REPORT = "report/dsst_clean_confirmation_protocol_20260915-152548.md"
DATASET = "wikitext/wikitext-2-raw-v1 test"
DATASET_FINGERPRINT = "wikitext-2-raw-v1:test:double-newline-join:add_special_tokens_false:offset0"
SEQLEN = 2048
FREEZE_MIN_ROWS = 36
AUDIT_SOURCE_ROWS = 38
CONSTRUCTION_LOGICAL_SEGMENTS = (32, 33)
CALIBRATION_LOGICAL_SEGMENTS = (34, 35)
AUDIT_LOGICAL_SEGMENTS = (36, 37)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def source_hashes() -> dict[str, str]:
    return {
        "protocol_report_sha256": sha256_file(Path(PROTOCOL_REPORT)),
        "preparer_source_sha256": sha256_file(Path(__file__)),
    }


def load_input_ids(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("source safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.long, torch.int64, torch.int32, torch.int16, torch.int8):
        raise ValueError("source input_ids must use integer dtype")
    return ids.long().cpu().contiguous()


def exact_source_rows_from_file(path: Path, *, rows: int) -> torch.Tensor:
    ids = load_input_ids(path)
    if tuple(ids.shape) != (int(rows), SEQLEN):
        raise ValueError(f"source input_ids must be exactly [{int(rows)}, {SEQLEN}]")
    return ids


def exact_source_rows_from_tokenizer(anchor: str, *, rows: int) -> torch.Tensor:
    ids = tokenize_wikitext_test(anchor, rows=rows)
    if tuple(ids.shape) != (int(rows), SEQLEN):
        raise ValueError(f"tokenized source input_ids must be exactly [{int(rows)}, {SEQLEN}]")
    return ids


def tokenization_spec(anchor: str, *, source_rows: int) -> dict[str, Any]:
    return {
        "anchor_tokenizer": anchor,
        "tokenizer_name_or_path": anchor,
        "use_fast": True,
        "join_separator": "\n\n",
        "add_special_tokens": False,
        "token_offset": 0,
        "source_rows": int(source_rows),
        "seqlen": SEQLEN,
        "dataset": DATASET,
        "dataset_fingerprint": DATASET_FINGERPRINT,
    }


def tokenize_wikitext_test(anchor: str, *, rows: int) -> torch.Tensor:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(anchor, use_fast=True)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].long()
    needed = int(rows) * SEQLEN
    if encoded.numel() < needed:
        raise ValueError("WikiText-2 test tokenization produced insufficient tokens")
    return encoded[:needed].reshape(int(rows), SEQLEN).contiguous()


def write_split(path: Path, input_ids: torch.Tensor) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    save_file({"input_ids": input_ids.long().cpu().contiguous()}, str(path))
    return {
        "path": str(path),
        "shape": list(input_ids.shape),
        "file_sha256": sha256_file(path),
        "input_ids_tensor_sha256": tensor_sha256(input_ids),
    }


def write_freeze_manifest(*, input_ids: torch.Tensor, output: Path, anchor: str, source: str) -> dict[str, Any]:
    if input_ids.dtype not in (torch.long, torch.int64, torch.int32, torch.int16, torch.int8):
        raise ValueError("DSST clean freeze source must use integer dtype")
    ids = input_ids.long().cpu().contiguous()
    if tuple(ids.shape) != (FREEZE_MIN_ROWS, SEQLEN):
        raise ValueError(f"DSST clean freeze source must be exactly [{FREEZE_MIN_ROWS}, {SEQLEN}]")
    output.mkdir(parents=True, exist_ok=False)
    construction = ids[32:34]
    calibration = ids[34:36]
    construction_path = output / "construction_32_33.safetensors"
    calibration_path = output / "calibration_34_35.safetensors"
    manifest = {
        "protocol": PROTOCOL,
        "protocol_report": PROTOCOL_REPORT,
        "created_at": utc_now(),
        "dataset": DATASET,
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "seqlen": SEQLEN,
        "source": source,
        "anchor_tokenizer": anchor,
        "physical_separation": True,
        "continuous_token_stream": True,
        "freeze_prefix_rows": FREEZE_MIN_ROWS,
        "audit_source_rows": AUDIT_SOURCE_ROWS,
        "freeze_prefix_input_ids_tensor_sha256": tensor_sha256(ids[:FREEZE_MIN_ROWS]),
        "freeze_tokenization": tokenization_spec(anchor, source_rows=FREEZE_MIN_ROWS),
        "audit_tokenization": tokenization_spec(anchor, source_rows=AUDIT_SOURCE_ROWS),
        "construction": {
            **write_split(construction_path, construction),
            "logical_segments": list(CONSTRUCTION_LOGICAL_SEGMENTS),
        },
        "calibration": {
            **write_split(calibration_path, calibration),
            "logical_segments": list(CALIBRATION_LOGICAL_SEGMENTS),
        },
        "sealed_audit": {
            "status": "sealed_not_materialized",
            "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
            "shape": [2, SEQLEN],
            "path": str(output / "audit_36_37.safetensors"),
            "receipt_path": str(output / "audit_36_37_receipt.json"),
            "audit_result_target": str(output / "audit.json"),
            "dataset": DATASET,
            "dataset_fingerprint": DATASET_FINGERPRINT,
            "tokenization": tokenization_spec(anchor, source_rows=AUDIT_SOURCE_ROWS),
        },
        **source_hashes(),
    }
    write_json(output / "dsst_clean_manifest.json", manifest)
    return manifest


def validate_freeze_manifest(path: Path, *, anchor: str | None = None, verify_non_audit_files: bool = False) -> dict[str, Any]:
    manifest = read_json(path)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("DSST clean manifest protocol mismatch")
    if manifest.get("protocol_report") != PROTOCOL_REPORT:
        raise ValueError("DSST clean manifest protocol report mismatch")
    if manifest.get("dataset") != DATASET or manifest.get("dataset_fingerprint") != DATASET_FINGERPRINT:
        raise ValueError("DSST clean manifest dataset/fingerprint mismatch")
    if manifest.get("continuous_token_stream") is not True or manifest.get("physical_separation") is not True:
        raise ValueError("DSST clean manifest must assert continuous physical separation")
    if int(manifest.get("seqlen", -1)) != SEQLEN:
        raise ValueError("DSST clean manifest seqlen mismatch")
    if int(manifest.get("freeze_prefix_rows", -1)) != FREEZE_MIN_ROWS or int(manifest.get("audit_source_rows", -1)) != AUDIT_SOURCE_ROWS:
        raise ValueError("DSST clean manifest source rows mismatch")
    if not is_sha256_hex(manifest.get("freeze_prefix_input_ids_tensor_sha256")):
        raise ValueError("DSST clean manifest freeze prefix hash must be sha256 hex")
    if anchor is not None and manifest.get("anchor_tokenizer") != anchor:
        raise ValueError("DSST clean manifest anchor/tokenizer mismatch")
    if manifest.get("freeze_tokenization") != tokenization_spec(manifest["anchor_tokenizer"], source_rows=FREEZE_MIN_ROWS):
        raise ValueError("DSST clean freeze tokenization spec mismatch")
    if manifest.get("audit_tokenization") != tokenization_spec(manifest["anchor_tokenizer"], source_rows=AUDIT_SOURCE_ROWS):
        raise ValueError("DSST clean audit tokenization spec mismatch")
    for key, value in source_hashes().items():
        if manifest.get(key) != value:
            raise ValueError(f"DSST clean manifest {key} mismatch")
    sealed = manifest.get("sealed_audit")
    if not isinstance(sealed, Mapping):
        raise ValueError("DSST clean manifest missing sealed_audit")
    expected = {
        "construction": (CONSTRUCTION_LOGICAL_SEGMENTS, [2, SEQLEN]),
        "calibration": (CALIBRATION_LOGICAL_SEGMENTS, [2, SEQLEN]),
    }
    for name, (segments, shape) in expected.items():
        section = manifest.get(name)
        if not isinstance(section, Mapping):
            raise ValueError(f"DSST clean manifest missing {name}")
        if tuple(section.get("logical_segments", ())) != tuple(segments) or list(section.get("shape", [])) != shape:
            raise ValueError(f"DSST clean manifest {name} logical rows/shape mismatch")
        for key in ("path", "file_sha256", "input_ids_tensor_sha256"):
            if key not in section:
                raise ValueError(f"DSST clean manifest {name} missing {key}")
        if not is_sha256_hex(section["file_sha256"]) or not is_sha256_hex(section["input_ids_tensor_sha256"]):
            raise ValueError(f"DSST clean manifest {name} hash schema mismatch")
        if verify_non_audit_files:
            split_path = Path(str(section["path"]))
            if sha256_file(split_path) != section["file_sha256"]:
                raise ValueError(f"DSST clean manifest {name} file hash mismatch")
            ids = load_input_ids(split_path)
            if list(ids.shape) != shape or tensor_sha256(ids) != section["input_ids_tensor_sha256"]:
                raise ValueError(f"DSST clean manifest {name} tensor hash mismatch")
    for forbidden in ("file_sha256", "input_ids_tensor_sha256"):
        if forbidden in sealed:
            raise ValueError("sealed audit must not contain audit hashes before materialization")
    if sealed.get("status") != "sealed_not_materialized":
        raise ValueError("sealed audit status mismatch")
    if tuple(sealed.get("logical_segments", ())) != tuple(AUDIT_LOGICAL_SEGMENTS) or list(sealed.get("shape", [])) != [2, SEQLEN]:
        raise ValueError("DSST clean sealed audit logical rows/shape mismatch")
    if sealed.get("dataset") != DATASET or sealed.get("dataset_fingerprint") != DATASET_FINGERPRINT:
        raise ValueError("DSST clean sealed audit dataset/fingerprint mismatch")
    if sealed.get("tokenization") != tokenization_spec(manifest["anchor_tokenizer"], source_rows=AUDIT_SOURCE_ROWS):
        raise ValueError("DSST clean sealed audit tokenization spec mismatch")
    for target in ("path", "receipt_path", "audit_result_target"):
        if target not in sealed:
            raise ValueError(f"sealed audit missing {target}")
    return manifest


def validate_crossmodel_peer_gate(path: Path, *, manifest_path: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    gate = read_json(path)
    if gate.get("protocol") != PEER_GATE_PROTOCOL or gate.get("passed") is not True:
        raise ValueError("DSST clean peer gate not passed")
    current = dict(manifest or validate_freeze_manifest(manifest_path))
    manifest_sha = sha256_file(manifest_path)
    models = gate.get("models")
    if not isinstance(models, Mapping):
        raise ValueError("DSST clean peer gate missing models")
    matching = [row for row in models.values() if row.get("input_manifest_sha256") == manifest_sha]
    if len(matching) != 1:
        raise ValueError("DSST clean peer gate does not bind this manifest")
    row = matching[0]
    sealed = current["sealed_audit"]
    expected = {
        "audit_tensor_target": sealed["path"],
        "audit_receipt_target": sealed["receipt_path"],
        "audit_result_target": sealed["audit_result_target"],
    }
    for key, value in expected.items():
        if Path(str(row.get(key, ""))).resolve() != Path(str(value)).resolve():
            raise ValueError(f"DSST clean peer gate {key} mismatch")
    return gate


def write_failure(
    manifest_path: Path,
    phase: str,
    exc: BaseException,
    *,
    peer_gate: Path | None = None,
    started_at: float | None = None,
) -> None:
    target = manifest_path.parent / f"{phase}.failure.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    write_json(
        target,
        {
            "protocol": PROTOCOL,
            "phase": phase,
            "created_at": utc_now(),
            "exception": repr(exc),
            "wall_time_seconds": None if started_at is None else time.perf_counter() - started_at,
            "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
            "peer_gate_sha256": sha256_file(peer_gate) if peer_gate is not None and peer_gate.exists() else None,
            **source_hashes(),
        },
    )


def preflight_materialize_audit(*, manifest_path: Path, peer_gate: Path) -> dict[str, Any]:
    manifest = validate_freeze_manifest(manifest_path)
    validate_crossmodel_peer_gate(peer_gate, manifest_path=manifest_path, manifest=manifest)
    sealed = manifest["sealed_audit"]
    for key in ("path", "receipt_path", "audit_result_target"):
        if Path(str(sealed[key])).exists():
            raise ValueError(f"sealed audit target already exists: {sealed[key]}")
    return manifest


def materialize_audit_after_preflight(
    *,
    manifest: Mapping[str, Any],
    manifest_path: Path,
    peer_gate: Path,
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    if input_ids.dtype not in (torch.long, torch.int64, torch.int32, torch.int16, torch.int8):
        raise ValueError("DSST clean audit source must use integer dtype")
    ids = input_ids.long().cpu().contiguous()
    if tuple(ids.shape) != (AUDIT_SOURCE_ROWS, SEQLEN):
        raise ValueError(f"DSST clean audit source must be exactly [{AUDIT_SOURCE_ROWS}, {SEQLEN}]")
    if tensor_sha256(ids[:FREEZE_MIN_ROWS]) != manifest.get("freeze_prefix_input_ids_tensor_sha256"):
        raise ValueError("audit source first 36 rows do not match freeze prefix")
    sealed = manifest["sealed_audit"]
    for key in ("path", "receipt_path", "audit_result_target"):
        if Path(str(sealed[key])).exists():
            raise ValueError(f"sealed audit target already exists: {sealed[key]}")
    audit = ids[36:38]
    audit_path = Path(str(sealed["path"]))
    split = write_split(audit_path, audit)
    receipt = {
        "protocol": PROTOCOL,
        "phase": "materialize-audit",
        "created_at": utc_now(),
        "manifest_sha256": sha256_file(manifest_path),
        "peer_gate_sha256": sha256_file(peer_gate),
        "audit_path": str(audit_path),
        "logical_segments": list(AUDIT_LOGICAL_SEGMENTS),
        "sealed_audit_spec_sha256": json_sha256(sealed),
        **split,
        **source_hashes(),
    }
    write_json(Path(str(sealed["receipt_path"])), receipt)
    return receipt


def materialize_audit_from_loader(
    *,
    manifest_path: Path,
    peer_gate: Path,
    load_source: Callable[[Mapping[str, Any]], torch.Tensor],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        manifest = preflight_materialize_audit(manifest_path=manifest_path, peer_gate=peer_gate)
        input_ids = load_source(manifest)
        return materialize_audit_after_preflight(
            manifest=manifest,
            manifest_path=manifest_path,
            peer_gate=peer_gate,
            input_ids=input_ids,
        )
    except Exception as exc:
        write_failure(manifest_path, "materialize-audit", exc, peer_gate=peer_gate, started_at=started)
        raise


def materialize_audit(*, manifest_path: Path, peer_gate: Path, input_ids: torch.Tensor) -> dict[str, Any]:
    return materialize_audit_from_loader(
        manifest_path=manifest_path,
        peer_gate=peer_gate,
        load_source=lambda _manifest: input_ids,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("prepare-freeze")
    freeze.add_argument("--input-ids", type=Path)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--anchor", required=True)
    freeze.add_argument("--source", default="wikitext2-test")
    audit = sub.add_parser("materialize-audit")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--peer-gate", type=Path, required=True)
    audit.add_argument("--input-ids", type=Path)
    audit.add_argument("--anchor")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare-freeze":
        ids = (
            exact_source_rows_from_file(args.input_ids, rows=FREEZE_MIN_ROWS)
            if args.input_ids is not None
            else exact_source_rows_from_tokenizer(args.anchor, rows=FREEZE_MIN_ROWS)
        )
        manifest = write_freeze_manifest(
            input_ids=ids,
            output=args.output,
            anchor=args.anchor,
            source=args.source,
        )
        print(json.dumps({"manifest": str(args.output / "dsst_clean_manifest.json"), "sealed_audit": manifest["sealed_audit"]}, indent=2))
    else:
        def loader(manifest: Mapping[str, Any]) -> torch.Tensor:
            anchor = args.anchor or str(manifest["anchor_tokenizer"])
            if anchor != manifest["anchor_tokenizer"]:
                raise ValueError("materialize audit anchor/tokenizer mismatch")
            if args.input_ids is not None:
                return exact_source_rows_from_file(args.input_ids, rows=AUDIT_SOURCE_ROWS)
            return exact_source_rows_from_tokenizer(anchor, rows=AUDIT_SOURCE_ROWS)

        receipt = materialize_audit_from_loader(
            manifest_path=args.manifest,
            peer_gate=args.peer_gate,
            load_source=loader,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
