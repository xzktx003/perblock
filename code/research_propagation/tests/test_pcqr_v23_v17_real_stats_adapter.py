from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldGroup,
    PhysicalEvent,
    build_local_prefixes,
    solve_fold_certified_projection,
)
from research_propagation.pcqr_v21_prefix_exact_candidate_free_screening import (  # type: ignore[import-untyped]
    _build_profiles,
    _validate_problem,
)
from research_propagation.pcqr_v23_v17_real_stats_adapter import (  # type: ignore[import-untyped]
    build_v23_source_from_v17_groups,
    inspect_v17_receipt_for_v23_replayability,
    solve_v23_from_v17_groups,
)
from research_propagation.run_pcqr_v23_v17_statistics_gate_b import main  # type: ignore[import-untyped]


def _groups() -> tuple[FoldGroup, ...]:
    return (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=-0.08,
            scale_audit_cost=0.04,
            off_events=(
                PhysicalEvent("g0:off:b", 1, -1, -0.30, 0.10),
                PhysicalEvent("g0:off:a", 0, 1, -0.30, 0.20),
            ),
            on_events=(PhysicalEvent("g0:on:a", 2, 1, -0.42, 0.03),),
        ),
        FoldGroup(
            group_id="g1",
            scale_dev_cost=0.03,
            scale_audit_cost=0.01,
            off_events=(PhysicalEvent("g1:off:a", 3, -1, -0.12, -0.02),),
            on_events=(
                PhysicalEvent("g1:on:a", 4, 1, -0.20, 0.06),
                PhysicalEvent("g1:on:b", 5, -1, -0.11, -0.01),
            ),
        ),
    )


def _dual_grid() -> tuple[tuple[float, float, float], ...]:
    return ((0.0, 0.0, 0.0), (0.5, 0.0, 0.5), (1.0, 0.5, 0.0), (1.0, 1.0, 1.0))


def test_v17_groups_embed_as_v23_profiles_without_changing_prefix_costs() -> None:
    groups = _groups()
    fold = solve_fold_certified_projection(groups, code_budget=2, scale_budget=1, audit_epsilon=0.0)
    source = build_v23_source_from_v17_groups(groups, fold_certificate=fold)
    problem = _validate_problem(**source.source_kwargs)
    profiles, _digest, _peak = _build_profiles(problem, code_budget=fold.code_budget, chunk_group_size=2)

    for group_index, group in enumerate(groups):
        v17_options = build_local_prefixes(group, max_code_count=fold.code_budget)
        by_state = {0: [], 1: []}
        for option in v17_options:
            by_state[option.scale_state].append(option)
        for state_index in (0, 1):
            v23 = profiles[group_index][state_index]
            expected = by_state[state_index]
            assert v23.dev_prefix.tolist() == pytest.approx([option.dev_cost for option in expected])
            assert v23.audit_prefix.tolist() == pytest.approx([option.audit_cost for option in expected])


def test_v23_screen_runs_from_replayable_v17_groups_and_keeps_incumbent() -> None:
    groups = _groups()
    fold = solve_fold_certified_projection(groups, code_budget=2, scale_budget=1, audit_epsilon=0.0)
    source, cert = solve_v23_from_v17_groups(
        groups,
        fold_certificate=fold,
        dual_grid=_dual_grid(),
        chunk_group_size=1,
    )
    assert source.group_count == len(groups)
    assert source.raw_v17_event_count == sum(len(group.off_events) + len(group.on_events) for group in groups)
    assert cert.source_problem_hash == source.source_problem_hash
    for group_index, row in enumerate(source.frozen_incumbent.selected_state_mask):
        state_index = 1 if row[1] else 0
        prefix_index = source.frozen_incumbent.incumbent_prefix_len[group_index][state_index]
        assert cert.is_kept_option(group_index, state_index, prefix_index)


def test_adapter_rejects_non_negative_v17_events_instead_of_fabricating_profile() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(PhysicalEvent("bad", 0, 1, 0.01, 0.0),),
        ),
    )
    fold = solve_fold_certified_projection(groups, code_budget=1, scale_budget=0, audit_epsilon=0.0)
    with pytest.raises(ValueError, match="negative-dev"):
        build_v23_source_from_v17_groups(groups, fold_certificate=fold)


def test_receipt_only_v17_result_is_fail_closed_and_cli_writes_verdict(tmp_path: Path) -> None:
    receipt = {
        "mode": "cuda_statistics_gate_b",
        "module_records": [
            {
                "module_name": "model.layers.28.self_attn.q_proj",
                "dev_binding": {"statistics_hash": "a" * 64},
                "method_comparison": {"v17_certificate_hash": "b" * 64},
            }
        ],
    }
    verdict = inspect_v17_receipt_for_v23_replayability(receipt)
    assert verdict["status"] == "blocked_missing_replayable_v17_profile_source"
    assert verdict["can_generate_honest_real_stat_counts"] is False

    input_path = tmp_path / "v17.json"
    output_path = tmp_path / "v23.json"
    input_path.write_text(json.dumps(receipt), encoding="utf-8")
    assert main(["--v17-result", str(input_path), "--output", str(output_path)]) == 2
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["status"] == "blocked_missing_replayable_v17_profile_source"
