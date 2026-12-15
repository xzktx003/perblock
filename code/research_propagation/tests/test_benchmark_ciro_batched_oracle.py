from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from research_propagation.certified_implicit_root_oracle import RootPair
import research_propagation.benchmark_ciro_batched_oracle as bench


REAL_TORCH_DEVICE = torch.device


def _root(row: int, group: int = 0) -> RootPair:
    recv = group * bench.GROUP_SIZE
    send = recv + 1
    return RootPair(
        id=f"{bench.FIXED_MODULE}|r{row:05d}|g{group:04d}|recv{recv:06d}|send{send:06d}",
        module=bench.FIXED_MODULE,
        row=row,
        group=group,
        receiver_col=recv,
        supplier_col=send,
        delta=1.0,
        fold_linear=(-1.0, -1.0),
        robust_cost=-1.0,
        mean_cost=-1.0,
        stable_pair_id=f"{bench.FIXED_MODULE}|r{row:05d}|g{group:04d}|d3ff0000000000000|recv{recv:06d}|send{send:06d}",
    )


def _fake_quant_state(rows: int = bench.FIXED_ROW_CHUNK, groups: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes = torch.full((rows, groups * bench.GROUP_SIZE), 2, dtype=torch.long)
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
    codes, zeros, scales = _fake_quant_state()
    monkeypatch.setattr(bench, "require_single_cuda2", lambda: {"physical_device": "2", "logical_device": "cuda:0"})
    monkeypatch.setattr(
        bench,
        "expected_hash_gate",
        lambda **_kwargs: {
            "core_path": "core.py",
            "core_sha256": "core",
            "model_index_path": str(index),
            "model_index_sha256": "index",
            "shard_path": str(shard),
            "shard_sha256": "shard",
        },
    )
    monkeypatch.setattr(bench, "load_quant_state", lambda _model_dir, _module: (codes, zeros, scales, index, shard))
    monkeypatch.setattr(bench.torch, "device", lambda _name: REAL_TORCH_DEVICE("cpu"))
    monkeypatch.setattr(bench.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bench.torch.cuda, "reset_peak_memory_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bench.torch.cuda, "memory_allocated", lambda *_args, **_kwargs: 10)
    monkeypatch.setattr(bench.torch.cuda, "memory_reserved", lambda *_args, **_kwargs: 20)
    monkeypatch.setattr(bench.torch.cuda, "max_memory_allocated", lambda *_args, **_kwargs: 110)
    monkeypatch.setattr(bench.torch.cuda, "max_memory_reserved", lambda *_args, **_kwargs: 220)
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda *_args, **_kwargs: None)


def test_no_overwrite_refuses_before_work(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    output.write_text("exists", encoding="utf-8")
    args = argparse.Namespace(
        model_dir=tmp_path,
        output=output,
        protocol=tmp_path / "protocol.md",
        expected_protocol_sha256="protocol",
        expected_runner_sha256="runner",
        expected_core_sha256="core",
        expected_canonical_core_sha256="canonical",
        expected_loader_sha256="loader",
        expected_model_index_sha256="index",
        expected_shard_sha256="shard",
        preflight_only=False,
    )
    with pytest.raises(FileExistsError):
        bench.run_benchmark(args)


def test_hash_mismatch_writes_failure_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = tmp_path / "model.safetensors.index.json"
    protocol = tmp_path / "protocol.md"
    index.write_text("{}", encoding="utf-8")
    protocol.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(bench, "require_single_cuda2", lambda: {"physical_device": "2"})
    output = tmp_path / "result.json"
    args = argparse.Namespace(
        model_dir=tmp_path,
        output=output,
        protocol=protocol,
        expected_protocol_sha256="protocol",
        expected_runner_sha256="runner",
        expected_core_sha256="wrong",
        expected_canonical_core_sha256="canonical",
        expected_loader_sha256="loader",
        expected_model_index_sha256="index",
        expected_shard_sha256="unused",
        preflight_only=False,
    )
    hashes = {
        "benchmark_ciro_batched_oracle.py": "runner",
        "collect_ciro_full_root_streaming.py": "not-the-expected-core",
        "certified_implicit_root_oracle.py": "canonical",
        "evaluate_ciro_real_geometry_gate.py": "loader",
        "model.safetensors.index.json": "index",
        "protocol.md": "protocol",
    }
    monkeypatch.setattr(bench, "sha256_file", lambda path: hashes.get(path.name, "unused"))
    with pytest.raises(ValueError, match="core source sha256 mismatch"):
        bench.run_benchmark(args)
    failures = sorted(tmp_path.glob("result.json.failure-*.json"))
    assert len(failures) == 1
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["phase"] == "preflight"
    assert payload["audit_not_accessed"] is True


def test_success_schema_and_warmup_not_in_median(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_common(monkeypatch, tmp_path)
    walls = iter([9.0, 3.0, 1.0, 2.0])

    def fake_run_once(**_kwargs):
        return ({"stats": {"materialized_pairs": 0, "tensor_sort_calls": 7}}, next(walls))

    def fake_oracle(**kwargs):
        rows = int(kwargs["codes"].shape[0])
        return {
            "row_roots": [_root(row) for row in range(rows)],
            "stats": {"materialized_pairs": 0, "tensor_sort_calls": 7},
        }

    monkeypatch.setattr(bench, "run_once", fake_run_once)
    monkeypatch.setattr(bench, "batched_w3_g128_row_chunk_oracle", fake_oracle)
    monkeypatch.setattr(bench, "cpu_exact_rows", lambda **_kwargs: [_root(0), _root(1)])
    output = tmp_path / "result.json"
    args = argparse.Namespace(
        model_dir=tmp_path,
        output=output,
        protocol=tmp_path / "protocol.md",
        expected_protocol_sha256="protocol",
        expected_runner_sha256="runner",
        expected_core_sha256="core",
        expected_canonical_core_sha256="canonical",
        expected_loader_sha256="loader",
        expected_model_index_sha256="index",
        expected_shard_sha256="shard",
        preflight_only=False,
    )
    result = bench.run_benchmark(args)
    assert output.exists()
    written = json.loads(output.read_text(encoding="utf-8"))
    assert result["median_wall_seconds"] == 2.0
    assert written["warmup"]["wall_seconds"] == 9.0
    assert written["warmup"]["not_in_median"] is True
    assert written["model_not_loaded"] is True
    assert written["audit_not_accessed"] is True
    assert written["materialized_pairs0"] is True
    assert written["not_scientific_result"] is True
    assert written["geometry"]["module"] == bench.FIXED_MODULE
    assert written["geometry"]["row_start"] == bench.FIXED_ROW_START
    assert written["geometry"]["row_chunk"] == bench.FIXED_ROW_CHUNK
    assert written["exactness"]["strict_safe_true"]["passed"] is True
    assert written["exactness"]["strict_safe_false"]["passed"] is True


def test_cuda_gate_requires_physical_gpu2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        bench.require_single_cuda2()


def test_preflight_only_never_touches_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(bench, "require_single_cuda2", lambda: (_ for _ in ()).throw(AssertionError("CUDA touched")))
    output = tmp_path / "preflight.json"
    args = argparse.Namespace(
        model_dir=tmp_path,
        output=output,
        protocol=tmp_path / "protocol.md",
        expected_protocol_sha256="protocol",
        expected_runner_sha256="runner",
        expected_core_sha256="core",
        expected_canonical_core_sha256="canonical",
        expected_loader_sha256="loader",
        expected_model_index_sha256="index",
        expected_shard_sha256="shard",
        preflight_only=True,
    )
    result = bench.run_benchmark(args)
    assert result["status"] == "preflight_passed"
    assert result["cuda_accessed"] is False
    assert output.exists()


def test_parser_exposes_fixed_hash_contract_only() -> None:
    help_text = bench.build_parser().format_help()
    assert "--expected-core-sha256" in help_text
    assert "--protocol" in help_text
    assert "--expected-protocol-sha256" in help_text
    assert "--expected-runner-sha256" in help_text
    assert "--expected-canonical-core-sha256" in help_text
    assert "--expected-loader-sha256" in help_text
    assert "--preflight-only" in help_text
    assert "--expected-model-index-sha256" in help_text
    assert "--expected-shard-sha256" in help_text
    assert "--row-chunk" not in help_text
    assert "--module" not in help_text
