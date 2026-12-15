from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import RootPair
import research_propagation.benchmark_ciro_rmq_oracle as rmq


REAL_TORCH_DEVICE = torch.device


def _root(row: int, group: int = 0) -> RootPair:
    recv = group * rmq.GROUP_SIZE
    send = recv + 1
    return RootPair(
        id=f"{rmq.FIXED_MODULE}|r{row:05d}|g{group:04d}|recv{recv:06d}|send{send:06d}",
        module=rmq.FIXED_MODULE,
        row=row,
        group=group,
        receiver_col=recv,
        supplier_col=send,
        delta=1.0,
        fold_linear=(-1.0, -1.0),
        robust_cost=-1.0,
        mean_cost=-1.0,
        stable_pair_id=f"{rmq.FIXED_MODULE}|r{row:05d}|g{group:04d}|d3ff0000000000000|recv{recv:06d}|send{send:06d}",
    )


def _fake_quant_state(rows: int = rmq.FIXED_ROW_CHUNK, groups: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes = torch.full((rows, groups * rmq.GROUP_SIZE), 2, dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    zeros = torch.zeros((rows, groups), dtype=torch.long)
    scales = torch.ones((rows, groups), dtype=torch.float32)
    return codes, zeros, scales


def _patch_common(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    index = tmp_path / "model.safetensors.index.json"
    shard = tmp_path / "model-00001-of-00001.safetensors"
    index.write_text("{}", encoding="utf-8")
    shard.write_bytes(b"fake-shard")
    protocol = tmp_path / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")
    codes, zeros, scales = _fake_quant_state()
    monkeypatch.setattr(rmq, "expected_hash_gate", lambda **_kwargs: {"helper_sha256": "helper", "rmq_core_sha256": "rmq"})
    monkeypatch.setattr(rmq, "load_quant_state", lambda _model_dir, _module: (codes, zeros, scales, index, shard))
    monkeypatch.setattr(rmq.torch, "device", lambda _name: REAL_TORCH_DEVICE("cpu"))
    monkeypatch.setattr(rmq.helper, "require_single_cuda2", lambda: {"physical_device": "2", "logical_device": "cuda:0"})
    monkeypatch.setattr(rmq.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(rmq.torch.cuda, "reset_peak_memory_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rmq.torch.cuda, "memory_allocated", lambda *_args, **_kwargs: 10)
    monkeypatch.setattr(rmq.torch.cuda, "memory_reserved", lambda *_args, **_kwargs: 20)
    monkeypatch.setattr(rmq.torch.cuda, "max_memory_allocated", lambda *_args, **_kwargs: 110)
    monkeypatch.setattr(rmq.torch.cuda, "max_memory_reserved", lambda *_args, **_kwargs: 220)
    monkeypatch.setattr(rmq.torch.cuda, "synchronize", lambda *_args, **_kwargs: None)


def _args(tmp_path: Path, *, preflight_only: bool = False) -> argparse.Namespace:
    protocol = tmp_path / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")
    return argparse.Namespace(
        model_dir=tmp_path,
        output=tmp_path / "result.json",
        protocol=protocol,
        expected_protocol_sha256="protocol",
        expected_runner_sha256="runner",
        expected_rmq_core_sha256="rmq",
        expected_old_shared_core_sha256="old",
        expected_canonical_core_sha256="canonical",
        expected_loader_sha256="loader",
        expected_helper_sha256="helper",
        expected_model_index_sha256="index",
        expected_shard_sha256="shard",
        preflight_only=preflight_only,
    )


def test_hash_mismatch_writes_failure_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_gate(**_kwargs):
        raise ValueError("benchmark helper sha256 mismatch")

    monkeypatch.setattr(rmq, "expected_hash_gate", bad_gate)
    args = _args(tmp_path)
    with pytest.raises(ValueError, match="helper sha256"):
        rmq.run_benchmark(args)
    failures = sorted(tmp_path.glob("result.json.failure-*.json"))
    assert len(failures) == 1
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["protocol"] == rmq.PROTOCOL
    assert payload["phase"] == "preflight"
    assert payload["audit_not_accessed"] is True


def test_preflight_only_writes_no_cuda_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_common(monkeypatch, tmp_path)

    def forbidden_cuda():
        raise AssertionError("CUDA gate must not run in preflight-only")

    monkeypatch.setattr(rmq.helper, "require_single_cuda2", forbidden_cuda)
    args = _args(tmp_path, preflight_only=True)
    result = rmq.run_benchmark(args)
    written = json.loads(args.output.read_text(encoding="utf-8"))
    assert result["status"] == "preflight_passed"
    assert written["cuda_accessed"] is False
    assert written["materialized_pairs0"] is True
    assert written["model_not_loaded"] is True
    assert written["audit_not_accessed"] is True


def test_success_schema_uses_rmq_oracle_and_helper_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_common(monkeypatch, tmp_path)
    walls = iter([9.0, 3.0, 1.0, 2.0])

    def fake_run_once(**_kwargs):
        return ({"stats": {"materialized_pairs": 0, "rmq_levels": 8, "tensor_sort_calls": 7}}, next(walls))

    def fake_oracle(**kwargs):
        rows = int(kwargs["codes"].shape[0])
        return {
            "row_roots": [_root(row) for row in range(rows)],
            "stats": {"materialized_pairs": 0, "rmq_levels": 8, "tensor_sort_calls": 7},
        }

    monkeypatch.setattr(rmq, "run_once", fake_run_once)
    monkeypatch.setattr(rmq, "batched_w3_g128_row_chunk_oracle_rmq", fake_oracle)
    monkeypatch.setattr(rmq.helper, "cpu_exact_rows", lambda **_kwargs: [_root(0), _root(1)])
    args = _args(tmp_path)
    result = rmq.run_benchmark(args)
    assert result["status"] == "passed"
    assert result["median_wall_seconds"] == 2.0
    assert result["warmup"]["wall_seconds"] == 9.0
    assert result["warmup"]["not_in_median"] is True
    assert result["oracle_stats"]["rmq_levels"] == 8
    assert result["hashes"]["helper_sha256"] == "helper"
    assert result["materialized_pairs0"] is True
    assert result["not_scientific_result"] is True
    assert result["exactness"]["strict_safe_true"]["passed"] is True
    assert result["exactness"]["strict_safe_false"]["passed"] is True


def test_no_overwrite_refuses_before_work(tmp_path: Path) -> None:
    args = _args(tmp_path)
    args.output.write_text("exists", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rmq.run_benchmark(args)


def test_parser_contract() -> None:
    help_text = rmq.build_parser().format_help()
    assert "--expected-helper-sha256" in help_text
    assert "--expected-rmq-core-sha256" in help_text
    assert "--expected-old-shared-core-sha256" in help_text
    assert "--preflight-only" in help_text
    assert "--module" not in help_text
    assert "--row-chunk" not in help_text
