from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from research_propagation import benchmark_ciro_batched_oracle as helper
import research_propagation.benchmark_ciro_witness_pruned_grid_young as bench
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
        "--protocol",
        str(protocol),
        "--expected-protocol-sha256",
        helper.sha256_file(protocol),
        "--expected-runner-sha256",
        helper.sha256_file(runner),
        "--expected-v5-core-sha256",
        helper.sha256_file(sources["v5_core"]),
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

    monkeypatch.setattr(bench.helper, "require_single_cuda2", forbidden)
    monkeypatch.setattr(bench, "load_quant_state", forbidden)
    args = bench.build_parser().parse_args([*_hash_args(tmp_path), "--preflight-only"])
    result = bench.run_benchmark(args)
    assert result["status"] == "preflight_passed"
    assert result["cuda_accessed"] is False
    assert result["transformer_model_not_loaded"] is True
    assert result["quant_state_loaded"] is False
    assert result["benchmark_executed"] is False
    assert Path(args.output).is_file()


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


def test_source_closure_mismatch_for_extra_dependency_fails(tmp_path: Path) -> None:
    argv = _hash_args(tmp_path)
    index = argv.index("--expected-collect-ciro-full-root-rmq-sha256") + 1
    argv[index] = "f" * 64
    args = bench.build_parser().parse_args([*argv, "--preflight-only"])
    with pytest.raises(ValueError, match="collect_ciro_full_root_rmq"):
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


def test_v4_v5_exactness_schema_and_materialization_contract() -> None:
    payload = _single_pair_payload([-10.0, -9.0, -8.0, -1.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    full = bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    v5 = bench.v5_witness_pruned_from_chunks(chunks, budget=2)
    contract = bench.require_exactness(full, v5)
    assert contract["passed"] is True
    assert contract["selected_count"] == 2
    assert full["receipt"]["threshold_B_plus_1"] == v5["receipt"]["threshold_B_plus_1"]
    assert full["receipt"]["materialized_pairs0"] is True
    assert v5["receipt"]["materialized_pairs0"] is True
    assert full["receipt"]["materialized_models"] == 0
    assert v5["receipt"]["materialized_models"] == 0


def _fake_benchmark(*, pruning_ratio: float, speedup: float, selected_count: int = bench.BUDGET) -> dict:
    full_values = [2.1, 2.0, 2.2, 2.05]
    v5_median = 2.075 / speedup
    v5_values = [v5_median, v5_median * 0.99, v5_median * 1.01, v5_median]
    return {
        "full_v4_wall_seconds": {"values": full_values},
        "v5_wall_seconds": {"values": v5_values},
        "speedup_full_v4_over_v5_median": speedup,
        "pruning_ratio": pruning_ratio,
        "exactness": {"passed": True, "selected_count": selected_count},
        "full_v4_receipt": {"materialized_pairs0": True, "materialized_models": 0},
        "v5_receipt": {"materialized_pairs0": True, "materialized_models": 0},
    }


def test_microbenchmark_gate_negative_zero_prune_and_slowdown_boundary_and_positive() -> None:
    zero_prune = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.0, speedup=1.2))
    assert zero_prune["status"] == "negative_result"
    assert "pruning_ratio_ge_0.10" in zero_prune["failed_criteria"]

    slowdown = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.2, speedup=1.0))
    assert slowdown["status"] == "negative_result"
    assert "speedup_ge_1.05" in slowdown["failed_criteria"]

    boundary = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.10, speedup=1.05))
    assert boundary["status"] == "positive_gate"
    assert boundary["failed_criteria"] == []

    positive = bench.evaluate_microbenchmark_gate(_fake_benchmark(pruning_ratio=0.25, speedup=1.4))
    assert positive["status"] == "positive_gate"


def test_exactness_perturbation_is_hard_gate() -> None:
    payload = _single_pair_payload([-10.0, -9.0, -8.0, -1.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    full = bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    v5 = bench.v5_witness_pruned_from_chunks(chunks, budget=2)
    v5["selected_ids"] = list(reversed(v5["selected_ids"]))
    contract = bench.exactness_contract(full, v5)
    assert contract["passed"] is False
    with pytest.raises(RuntimeError, match="exactness"):
        bench.require_exactness(full, v5)


def test_underfill_hard_fails_for_missing_b_plus_one_threshold() -> None:
    payload = _single_pair_payload([-3.0, -2.0])
    chunks = bench.chunk_payload(payload, chunk_rows=2)
    with pytest.raises(ValueError, match=r"B\+1|underfill"):
        bench.full_v4_grid_young_from_chunks(chunks, budget=2)
    with pytest.raises(ValueError, match=r"B\+1"):
        bench.v5_witness_pruned_from_chunks(chunks, budget=2)


def test_cli_has_hidden_fixed_geometry() -> None:
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(["--module", "other"])
    assert bench.FIXED_MODULE == "model.layers.18.mlp.down_proj"
    assert bench.BUDGET == 128
    assert bench.FIXED_ROW_CHUNK == 256
    assert bench.SEQUENTIAL_CHUNK_ROWS == 64


def test_sequence_and_per_method_memory_schema_helpers() -> None:
    assert list(bench.WARMUP_SEQUENCE) == ["full_v4", "v5"]
    assert list(bench.TIMED_SEQUENCE) == ["full_v4", "v5", "v5", "full_v4", "full_v4", "v5", "v5", "full_v4"]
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
    assert set(summary) == {"full_v4", "v5"}
    assert summary["full_v4"]["max_peak_allocated_bytes"] > 0
    assert summary["v5"]["max_incremental_peak_reserved_bytes"] > 0
