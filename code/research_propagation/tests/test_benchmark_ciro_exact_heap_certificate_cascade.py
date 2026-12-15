from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from research_propagation import benchmark_ciro_batched_oracle as helper
import research_propagation.benchmark_ciro_exact_heap_certificate_cascade as bench
from research_propagation.collect_ciro_grid_young_rmq import GROUP_SIZE


def _write_model_stub(tmp_path: Path) -> tuple[Path, Path]:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard = model_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"not a real safetensors shard; hash-gate stub only")
    index = model_dir / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "weight_map": {
                    f"{bench.FIXED_MODULE}.qweight": shard.name,
                    f"{bench.FIXED_MODULE}.qzeros": shard.name,
                    f"{bench.FIXED_MODULE}.scales": shard.name,
                }
            }
        ),
        encoding="utf-8",
    )
    return model_dir, shard


def _hash_args(tmp_path: Path, *, output: Path | None = None) -> list[str]:
    model_dir, shard = _write_model_stub(tmp_path)
    protocol = tmp_path / "protocol.md"
    protocol.write_text("# protocol\n", encoding="utf-8")
    runner = Path(bench.__file__)
    sources = bench.source_closure_paths()
    return [
        "--model-dir",
        str(model_dir),
        "--output",
        str(output or (tmp_path / "result.json")),
        "--physical-gpu",
        "0",
        "--protocol",
        str(protocol),
        "--expected-protocol-sha256",
        helper.sha256_file(protocol),
        "--expected-runner-sha256",
        helper.sha256_file(runner),
        "--expected-v7-core-sha256",
        helper.sha256_file(sources["v7_core"]),
        "--expected-v4-core-sha256",
        helper.sha256_file(sources["v4_grid_young_core"]),
        "--expected-streaming-selector-sha256",
        helper.sha256_file(sources["streaming_selector"]),
        "--expected-loader-sha256",
        helper.sha256_file(sources["loader"]),
        "--expected-dependency-sha256",
        helper.sha256_file(sources["dependency_helper"]),
        "--expected-collect-ciro-curvature-rmq-sha256",
        helper.sha256_file(sources["collect_ciro_curvature_rmq"]),
        "--expected-collect-ciro-full-root-streaming-sha256",
        helper.sha256_file(sources["collect_ciro_full_root_streaming"]),
        "--expected-collect-ciro-full-root-rmq-sha256",
        helper.sha256_file(sources["collect_ciro_full_root_rmq"]),
        "--expected-certified-implicit-root-oracle-sha256",
        helper.sha256_file(sources["certified_implicit_root_oracle"]),
        "--expected-select-activation-quotient-code-transport-sha256",
        helper.sha256_file(sources["select_activation_quotient_code_transport"]),
        "--expected-certified-curvature-damped-root-oracle-sha256",
        helper.sha256_file(sources["certified_curvature_damped_root_oracle"]),
        "--expected-anchor-code-repair-sha256",
        helper.sha256_file(sources["anchor_code_repair"]),
        "--expected-compose-gptq-blocks-sha256",
        helper.sha256_file(sources["compose_gptq_blocks"]),
        "--expected-v5-negative-result-sha256",
        helper.sha256_file(sources["v5_negative_result"]),
        "--expected-model-index-sha256",
        helper.sha256_file(model_dir / "model.safetensors.index.json"),
        "--expected-shard-sha256",
        helper.sha256_file(shard),
    ]


def _single_pair_payload(scores: list[float]) -> bench.GeometryPayload:
    rows = len(scores)
    codes = torch.zeros((rows, GROUP_SIZE), dtype=torch.long)
    codes[:, 0] = 3
    codes[:, 1] = 4
    scales = torch.ones((rows, 1), dtype=torch.float16)
    zeros = torch.zeros((rows, 1), dtype=torch.long)
    fold_terms = torch.zeros((2, rows, GROUP_SIZE), dtype=torch.float32)
    for row, score in enumerate(scores):
        fold_terms[:, row, 0] = score
    fold_energies = torch.zeros((2, rows, GROUP_SIZE), dtype=torch.float32)
    return bench.GeometryPayload(codes=codes, scales=scales, zeros=zeros, fold_terms=fold_terms, fold_energies=fold_energies)


def test_preflight_only_does_not_touch_cuda_or_load_quant_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("CUDA/model-load path must not be reached in preflight")

    monkeypatch.setattr(bench, "require_single_physical_gpu", forbidden)
    monkeypatch.setattr(bench, "load_quant_state", forbidden)
    args = bench.build_parser().parse_args([*_hash_args(tmp_path), "--preflight-only"])
    result = bench.run_benchmark(args)
    assert result["status"] == "preflight_passed"
    assert result["cuda_accessed"] is False
    assert result["transformer_model_not_loaded"] is True
    assert result["quant_state_loaded"] is False
    assert result["benchmark_executed"] is False
    assert result["same_geometry_only_method_variable"] is True
    assert result["analytic_terms_not_real_calibration"] is True
    assert Path(args.output).is_file()


def test_physical_gpu_guard_requires_exactly_the_selected_visible_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(bench.torch.cuda, "get_device_name", lambda _index: "test-a100")

    info = bench.require_single_physical_gpu(0)
    assert info == {
        "cuda_visible_devices": "0",
        "torch_cuda_device_count": 1,
        "logical_device": "cuda:0",
        "physical_device": "0",
        "device_name": "test-a100",
    }

    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES must be exactly '2'"):
        bench.require_single_physical_gpu(2)


def test_physical_gpu_guard_rejects_multiple_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match=r"device_count\(\) must be exactly 1"):
        bench.require_single_physical_gpu(0)


def test_source_closure_contains_v7_and_v5_negative_result() -> None:
    sources = bench.source_closure_paths()
    expected = {
        "runner",
        "protocol",
        "v7_core",
        "v4_grid_young_core",
        "streaming_selector",
        "collect_ciro_curvature_rmq",
        "collect_ciro_full_root_streaming",
        "collect_ciro_full_root_rmq",
        "certified_implicit_root_oracle",
        "select_activation_quotient_code_transport",
        "certified_curvature_damped_root_oracle",
        "dependency_helper",
        "loader",
        "anchor_code_repair",
        "compose_gptq_blocks",
        "v5_negative_result",
    }
    assert expected.issubset(sources)
    assert sources["v5_negative_result"].is_file()


def test_hash_mismatch_writes_failure_receipt(tmp_path: Path) -> None:
    argv = _hash_args(tmp_path)
    runner_index = argv.index("--expected-runner-sha256") + 1
    argv[runner_index] = "0" * 64
    args = bench.build_parser().parse_args([*argv, "--preflight-only"])
    with pytest.raises(ValueError, match="runner source"):
        bench.run_benchmark(args)
    failures = sorted(Path(args.output).parent.glob(Path(args.output).name + ".failure-*.json"))
    assert len(failures) == 1
    receipt = json.loads(failures[0].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["phase"] == "preflight"
    assert receipt["cuda_accessed"] is False


def test_source_closure_mismatch_for_v5_negative_result_fails(tmp_path: Path) -> None:
    argv = _hash_args(tmp_path)
    index = argv.index("--expected-v5-negative-result-sha256") + 1
    argv[index] = "f" * 64
    args = bench.build_parser().parse_args([*argv, "--preflight-only"])
    with pytest.raises(ValueError, match="V5 negative result"):
        bench.run_benchmark(args)


def test_failure_receipt_does_not_overwrite_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "already.json"
    output.write_text("keep me\n", encoding="utf-8")
    args = bench.build_parser().parse_args([*_hash_args(tmp_path, output=output), "--preflight-only"])
    with pytest.raises(FileExistsError):
        bench.run_benchmark(args)
    assert output.read_text(encoding="utf-8") == "keep me\n"
    failures = sorted(output.parent.glob(output.name + ".failure-*.json"))
    assert len(failures) == 1


def test_v4_v7_exactness_schema_and_materialization_contract() -> None:
    payload = _single_pair_payload([-10.0, -9.0, -8.0, -7.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    full = bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    v7 = bench.v7_exact_heap_cascade_from_chunks(chunks, budget=2)
    contract = bench.require_exactness(full, v7)
    assert contract["passed"] is True
    assert contract["selected_count"] == 2
    assert full["receipt"]["threshold_B_plus_1"] == v7["receipt"]["threshold_B_plus_1"]
    assert full["receipt"]["materialized_pairs0"] is True
    assert v7["receipt"]["materialized_pairs0"] is True
    assert full["receipt"]["materialized_pair_tensors"] == 0
    assert v7["receipt"]["materialized_pair_tensors"] == 0
    assert full["receipt"]["materialized_models"] == 0
    assert v7["receipt"]["materialized_models"] == 0
    assert v7["receipt"]["max_persistent_root_records"] <= 3


def _fake_benchmark(
    *,
    pruning_ratio: float,
    speedup: float,
    endpoint_reductions: int = 100,
    persistent_roots: int = bench.MAX_PERSISTENT_ROOT_RECORDS,
    selected_count: int = bench.BUDGET,
    v7_values: list[float] | None = None,
) -> dict:
    full_values = [2.1, 2.0, 2.2, 2.05]
    v7_median = 2.075 / speedup
    values = v7_values or [v7_median, v7_median * 0.99, v7_median * 1.01, v7_median]
    return {
        "full_v4_wall_seconds": {"values": full_values},
        "v7_wall_seconds": {"values": values},
        "speedup_full_v4_over_v7_median": speedup,
        "pruning_ratio": pruning_ratio,
        "v7_endpoint_reductions": endpoint_reductions,
        "exactness": {"passed": True, "selected_count": selected_count},
        "full_v4_receipt": {
            "threshold_B": [1.0, 1.0, "a"],
            "threshold_B_plus_1": [2.0, 2.0, "b"],
            "materialized_pairs0": True,
            "materialized_pair_tensors": 0,
            "materialized_models": 0,
        },
        "v7_receipt": {
            "threshold_B": [1.0, 1.0, "a"],
            "threshold_B_plus_1": [2.0, 2.0, "b"],
            "materialized_pairs0": True,
            "materialized_models": 0,
            "materialized_pair_tensors": 0,
            "max_persistent_root_records": persistent_roots,
        },
    }


def test_microbenchmark_gate_zero_slow_endpoint_boundary_and_positive() -> None:
    zero_prune = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.0, speedup=1.2))
    assert zero_prune["status"] == "negative_result"
    assert "pruning_ratio_ge_0.10" in zero_prune["failed_criteria"]

    slowdown = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.2, speedup=1.0))
    assert slowdown["status"] == "negative_result"
    assert "speedup_ge_1.05" in slowdown["failed_criteria"]

    endpoint = bench.evaluate_microbenchmark_gate(
        _fake_benchmark(pruning_ratio=0.2, speedup=1.2, endpoint_reductions=bench.MAX_ENDPOINT_REDUCTIONS + 1)
    )
    assert endpoint["status"] == "negative_result"
    assert "endpoint_reductions_le_5_050_000" in endpoint["failed_criteria"]

    boundary = bench.evaluate_microbenchmark_gate(
        _fake_benchmark(pruning_ratio=0.10, speedup=1.05, endpoint_reductions=bench.MAX_ENDPOINT_REDUCTIONS)
    )
    assert boundary["status"] == "positive_gate"
    assert boundary["failed_criteria"] == []

    positive = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.25, speedup=1.4, endpoint_reductions=500))
    assert positive["status"] == "positive_gate"
    assert positive["positive_authorizes_full_collector_implementation_only"] is True


def test_microbenchmark_gate_memory_contract_timed_finite_and_persistent_root_limit() -> None:
    nonfinite = bench.evaluate_microbenchmark_gate(
        _fake_benchmark(pruning_ratio=0.2, speedup=1.2, v7_values=[1.0, 0.0, 1.1, 1.2])
    )
    assert nonfinite["status"] == "negative_result"
    assert "v7_four_finite_positive_timed_values" in nonfinite["failed_criteria"]

    persistent = bench.evaluate_microbenchmark_gate(
        _fake_benchmark(pruning_ratio=0.2, speedup=1.2, persistent_roots=bench.MAX_PERSISTENT_ROOT_RECORDS + 1)
    )
    assert persistent["status"] == "negative_result"
    assert "persistent_roots_le_129" in persistent["failed_criteria"]

    full_pair_tensors = _fake_benchmark(pruning_ratio=0.2, speedup=1.2)
    full_pair_tensors["full_v4_receipt"]["materialized_pair_tensors"] = 999
    full_bad = bench.evaluate_microbenchmark_gate(full_pair_tensors)
    assert full_bad["status"] == "negative_result"
    assert "full_v4_materialized_pair_tensors0" in full_bad["failed_criteria"]


def test_exactness_perturbation_is_hard_gate() -> None:
    payload = _single_pair_payload([-10.0, -9.0, -8.0, -7.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    full = bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    v7 = bench.v7_exact_heap_cascade_from_chunks(chunks, budget=2)
    v7["selected_ids"] = list(reversed(v7["selected_ids"]))
    contract = bench.exactness_contract(full, v7)
    assert contract["passed"] is False
    with pytest.raises(RuntimeError, match="exactness"):
        bench.require_exactness(full, v7)


def test_underfill_hard_fails_for_missing_b_plus_one_threshold() -> None:
    payload = _single_pair_payload([-3.0, -2.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    with pytest.raises(ValueError, match=r"B\+1|underfill"):
        bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    with pytest.raises(ValueError, match=r"B\+1"):
        bench.v7_exact_heap_cascade_from_chunks(chunks, budget=2)


def test_cli_has_hidden_fixed_geometry(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(["--module", "other"])
    assert bench.FIXED_MODULE == "model.layers.18.mlp.down_proj"
    assert bench.BUDGET == 128
    assert bench.FIXED_ROW_CHUNK == 256
    assert bench.SEQUENTIAL_CHUNK_ROWS == 64
    assert bench.BETAS == (0.02, 0.02)

    argv = _hash_args(tmp_path)
    args = bench.build_parser().parse_args(argv)
    assert args.physical_gpu == 0
    physical_gpu_index = argv.index("--physical-gpu")
    del argv[physical_gpu_index : physical_gpu_index + 2]
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(argv)


def test_sequence_and_per_method_memory_schema_helpers() -> None:
    assert list(bench.WARMUP_SEQUENCE) == ["full_v4", "v7"]
    assert list(bench.TIMED_SEQUENCE) == ["full_v4", "v7", "v7", "full_v4", "full_v4", "v7", "v7", "full_v4"]
    assert bench.TIMED_REPEATS == 4
    per_run = []
    for index, method in enumerate(bench.TIMED_SEQUENCE):
        per_run.append(
            {
                "index": index + 2,
                "phase": "timed",
                "method": method,
                "memory": {
                    "peak_allocated_bytes": 10 + index,
                    "peak_reserved_bytes": 20 + index,
                    "incremental_peak_allocated_bytes": 3 + index,
                    "incremental_peak_reserved_bytes": 4 + index,
                },
            }
        )
    summary = bench._per_method_peak_memory(per_run)
    assert set(summary) == {"full_v4", "v7"}
    assert summary["full_v4"]["max_peak_allocated_bytes"] > 0
    assert summary["v7"]["max_incremental_peak_reserved_bytes"] > 0
