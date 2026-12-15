from __future__ import annotations

from research_propagation import run_pcqr_v102_single_module as v102
from research_propagation.pcqr_v103_canonical_support import build_pcqr_v103_pipeline_trial
from research_propagation.run_pcqr_v103_single_module import (
    RUNNER_VERSION,
    _source_paths,
    install_v103_overrides,
    source_hashes,
)


def test_v4_source_manifest_is_complete_and_hashes_real_files() -> None:
    paths = _source_paths()
    assert set(paths) == {
        "runner",
        "base_runner",
        "core",
        "canonicalizer",
        "test",
        "base_test",
        "canonicalizer_test",
    }
    assert all(path.is_file() for path in paths.values())
    hashes = source_hashes()
    assert set(paths).issubset(hashes)
    assert all(len(hashes[name]) == 64 for name in paths)


def test_v4_installs_only_the_versioned_execution_overrides() -> None:
    original_version = v102.RUNNER_VERSION
    original_builder = v102.build_pcqr_v102_pipeline_trial
    original_sources = v102.source_hashes
    original_preflight = v102.run_cpu_preflight
    try:
        install_v103_overrides()
        assert v102.RUNNER_VERSION == RUNNER_VERSION
        assert v102.build_pcqr_v102_pipeline_trial is build_pcqr_v103_pipeline_trial
        assert v102.source_hashes is source_hashes
        from research_propagation.run_pcqr_v103_single_module import run_cpu_preflight

        assert v102.run_cpu_preflight is run_cpu_preflight
    finally:
        v102.RUNNER_VERSION = original_version
        v102.build_pcqr_v102_pipeline_trial = original_builder
        v102.source_hashes = original_sources
        v102.run_cpu_preflight = original_preflight
