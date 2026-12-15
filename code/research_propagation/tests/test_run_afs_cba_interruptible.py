from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.run_afs_cba_interruptible import (  # noqa: E402
    RealGpuBackend,
    build_plan,
    freeze_accepted_set,
    freeze_manifest,
    main,
    parse_fold_csv,
    run_in_process,
)


def _selector(queue: list[int] | None = None) -> dict:
    queue = [3] if queue is None else queue
    return {
        "method": "synthetic-train-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": queue,
        "intervals": {
            str(block): {"proxy_mean": 1.0, "proxy_ucb": 1.1}
            for block in queue
        },
    }


class _FakeCandidate:
    def __init__(self, block: int, gains: list[float]) -> None:
        self.block = block
        self.gains = gains
        self.score_calls: list[int] = []
        self.pack_calls = 0
        self.closed = False

    def score_fold(self, fold_index: int) -> dict:
        self.score_calls.append(fold_index)
        return {
            "anchor_nll": 1.0,
            "counterfactual_nll": 1.0 - self.gains[fold_index],
            "nll_gain": self.gains[fold_index],
        }

    def pack(self) -> dict:
        self.pack_calls += 1
        return {f"fake.{self.block}": f"packed-{self.block}"}

    def close(self) -> None:
        self.closed = True


class _FakeBackend:
    def __init__(self, gains_by_block: dict[int, list[float]]) -> None:
        self.gains_by_block = gains_by_block
        self.candidates: list[_FakeCandidate] = []
        self.cost = {"backend": "fake", "candidate_constructions": 0, "validation_fold_scores": 0}

    def setup(self) -> None:
        self.cost["setup_calls"] = int(self.cost.get("setup_calls", 0)) + 1

    def construct_candidate(self, block: int) -> _FakeCandidate:
        self.cost["candidate_constructions"] += 1
        candidate = _FakeCandidate(block, self.gains_by_block[block])
        self.candidates.append(candidate)
        return candidate

    def close(self) -> None:
        self.cost["close_calls"] = int(self.cost.get("close_calls", 0)) + 1


def test_plan_declares_fixed_source_and_prefix_scoring(tmp_path: Path) -> None:
    plan = build_plan(
        selector=_selector(),
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )

    assert plan["runner_kind"] == "single_process_single_gpu"
    assert plan["subprocess_probe_used"] is False
    assert plan["offline_prefix_replay"] is False
    assert plan["candidate_source_fold_count"] == 4
    assert plan["candidate_constructed_once_per_block"] is True
    assert plan["candidate_reused_across_prefixes"] is True
    assert plan["min_folds"] == 2
    assert plan["steps"][0]["score_validation_prefixes"] == [1, 2, 3, 4]
    assert plan["audit_full_queue"] is False
    assert plan["pre_candidate_dominance_enabled"] is True


def test_real_control_loop_reuses_candidate_and_stops_after_two_folds(tmp_path: Path) -> None:
    selector = _selector()
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )
    backend = _FakeBackend({3: [0.02, 0.02, 0.02, 0.02]})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        threshold=0.0,
        max_relative_ppl_degradation=0.01,
    )

    assert result["status"] == "certificate_ready"
    assert result["accepted_set_frozen"] is True
    assert result["accepted_blocks"] == [3]
    assert result["candidate_reused_across_prefixes"] is True
    assert backend.cost["candidate_constructions"] == 1
    assert backend.candidates[0].score_calls == [0, 1]
    assert backend.candidates[0].pack_calls == 1
    assert backend.candidates[0].closed is True
    assert result["candidate_level_traces"][0]["validation_fold_count"] == 2


def test_rejected_candidate_does_not_pack_and_next_candidate_can_stop(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )
    backend = _FakeBackend({3: [-0.02, -0.02, -0.02, -0.02], 1: [0.03, 0.03, 0.03, 0.03]})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
    )

    assert result["status"] == "certificate_ready"
    assert result["accepted_blocks"] == [1]
    assert [candidate.score_calls for candidate in backend.candidates] == [[0, 1], [0, 1]]
    assert [candidate.pack_calls for candidate in backend.candidates] == [0, 1]


def test_adaptive_stop_emits_explicit_candidate_skip_certificate(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )
    backend = _FakeBackend({3: [0.02, 0.02, 0.02, 0.02], 1: [0.03, 0.03, 0.03, 0.03]})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        # Make the test exercise the conditional cost-regularised skip path
        # explicitly.  The default relative-degradation budget is intentionally
        # permissive for normal acceptance tests and would build block 1 too.
        cost_penalty=1000.0,
        max_relative_ppl_degradation=None,
    )

    skip = result["candidate_skip_certificate"]
    assert result["observed_blocks"] == [3]
    assert result["accepted_blocks"] == [3]
    assert skip is not None
    assert skip["method"] == "RAUBA-cost-regularized-candidate-skip-v1"
    assert skip["skipped_blocks"] == [1]
    assert skip["net_benefit_upper_bound_non_positive"] is True
    assert skip["quality_metrics_read"] is False
    assert skip["heldout_or_test_read"] is False


def test_pre_candidate_dominance_skips_middle_block_and_continues(tmp_path: Path) -> None:
    selector = _selector([3, 1, 2])
    # Block 1 is dominated by the accepted block 3, while block 2 retains a
    # larger calibrated upper bound and must still be constructed.  This is
    # the non-prefix behavior that the historical runner could not express.
    selector["intervals"]["1"] = {"proxy_mean": 0.8, "proxy_ucb": 0.8}
    selector["intervals"]["2"] = {"proxy_mean": 2.0, "proxy_ucb": 2.0}
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )
    backend = _FakeBackend(
        {
            3: [0.02, 0.02, 0.02, 0.02],
            1: [0.001, 0.001, 0.001, 0.001],
            2: [0.04, 0.04, 0.04, 0.04],
        }
    )

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        max_relative_ppl_degradation=0.01,
    )

    assert result["status"] == "certificate_ready"
    assert result["observed_blocks"] == [3, 2]
    assert result["skipped_before_construction"] == [1]
    assert result["accepted_blocks"] == [3, 2]
    assert backend.cost["candidate_constructions"] == 2
    assert [candidate.block for candidate in backend.candidates] == [3, 2]
    assert any(
        trace["block"] == 1 and trace["reason"] == "pre_candidate_dominance_excluded"
        for trace in result["pre_candidate_dominance_traces"]
    )
    assert result["candidate_skip_certificate"]["skipped_blocks"] == [1]
    assert result["candidate_skip_certificate"]["pre_candidate_dominance_used"] is True
    assert result["candidate_skip_certificate"]["independent_calibration"] is False
    assert (
        result["candidate_skip_certificate"][
            "calibration_reuses_incumbent_validation_folds"
        ]
        is True
    )
    assert (
        result["candidate_skip_certificate"]["certificate_variant"]
        == "pre_candidate_incumbent_dominance-v1"
    )
    assert (
        result["candidate_skip_certificate"]["certificate_type"]
        == "conditional_incumbent_dominance_upper_bound"
    )
    assert (
        result["candidate_skip_certificate"][
            "dominance_upper_bound_not_better_than_incumbent"
        ]
        is True
    )


def test_cross_fold_dominance_uses_disjoint_validation_folds(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    selector["intervals"]["1"] = {"proxy_mean": 0.8, "proxy_ucb": 0.8}
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=4,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
    )
    backend = _FakeBackend({3: [0.02, 0.02, 0.02, 0.02], 1: [0.001] * 4})
    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        max_relative_ppl_degradation=0.01,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
    )
    assert result["skipped_before_construction"] == [1]
    assert result["dominance_calibration_mode"] == "cross_fold"
    assert backend.cost["candidate_constructions"] == 1
    trace = result["pre_candidate_dominance_traces"][0]
    assert trace["independent_calibration"] is True
    assert trace["calibration_reuses_incumbent_validation_folds"] is False
    assert result["stop_certificate"]["calibration_mode"] == "fixed_cross_fold"
    assert result["stop_certificate"]["calibration_folds"] == [0, 1]
    assert result["stop_certificate"]["decision_folds"] == [2, 3]
    assert result["stop_certificate"]["familywise_test_budget"] == 2
    assert result["stop_certificate"]["alpha_spending_scope"] == "explicit_test_budget"
    assert result["candidate_skip_certificate"]["familywise_test_budget"] == 2
    assert result["candidate_skip_certificate"]["alpha_spending_scope"] == "explicit_test_budget"
    assert result["stop_certificate"]["independent_calibration"] is True
    assert result["stop_certificate"]["calibration_reuses_incumbent_validation_folds"] is False
    assert result["stop_certificate"]["certificate"]["calibration_mode"] == "fixed_cross_fold"
    assert result["stop_certificate"]["certificate"]["calibration_folds"] == [0, 1]
    assert result["stop_certificate"]["certificate"]["decision_folds"] == [2, 3]
    skipped_bound = next(
        bound
        for bound in result["stop_certificate"]["remaining_block_bounds"]
        if bound["block"] == 1
    )
    assert skipped_bound["calibration_folds"] == [0, 1]
    assert skipped_bound["decision_folds"] == [2, 3]
    assert skipped_bound["familywise_test_budget"] == 2
    assert skipped_bound["alpha_spending_scope"] == "explicit_test_budget"


def test_cross_fold_dominance_keeps_two_fold_case_as_negative(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
    )
    backend = _FakeBackend({3: [0.02] * 4, 1: [0.001] * 4})
    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        max_relative_ppl_degradation=0.0,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
    )
    assert result["skipped_before_construction"] == []
    assert any(
        trace["dominance_trace"]["reason"] == "cross_fold_insufficient_folds"
        for trace in result["candidate_level_traces"]
        if "dominance_trace" in trace
    )
    assert backend.cost["candidate_constructions"] == 2


def test_unified_crossfit_selection_uses_decision_folds_for_acceptance(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    selector["intervals"]["1"] = {"proxy_mean": 0.8, "proxy_ucb": 0.8}
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=4,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
        unified_crossfit_selection=True,
    )
    backend = _FakeBackend({3: [0.02] * 4, 1: [0.001] * 4})
    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        max_relative_ppl_degradation=0.01,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
        unified_crossfit_selection=True,
    )

    assert result["unified_crossfit_selection"] is True
    assert result["accepted_blocks"] == [3]
    assert result["skipped_before_construction"] == [1]
    assert backend.cost["candidate_constructions"] == 1
    trace = next(item for item in result["candidate_level_traces"] if item["block"] == 3)
    assert trace["steps"][-1]["selection_folds"] == [2, 3]
    assert trace["steps"][-1]["selection_fold_count"] == 2
    assert trace["steps"][-1]["mean_gain"] == 0.02
    stop = result["stop_certificate"]
    assert stop["selection_mode"] == "unified_crossfit_selection"
    assert stop["selection_decision_folds"] == [2, 3]
    assert stop["selection_folds_disjoint_from_calibration"] is True
    assert stop["certificate"]["selection_familywise_test_budget"] == 2


def test_unified_crossfit_all_rejected_queue_freezes_null_anchor(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=4,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
        unified_crossfit_selection=True,
    )
    backend = _FakeBackend({3: [-0.02] * 4, 1: [-0.01] * 4})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        dominance_calibration_mode="cross_fold",
        dominance_calibration_folds=[0, 1],
        dominance_decision_folds=[2, 3],
        unified_crossfit_selection=True,
    )

    # Rejecting every candidate is still a valid deployment decision: keep the
    # unchanged anchor instead of returning an unusable no-certificate run.
    assert result["status"] == "certificate_ready"
    assert result["accepted_blocks"] == []
    assert result["accepted_set_frozen"] is True
    assert result["null_anchor_fallback"] is True
    assert result["stop_certificate"]["certificate"]["reason"] == (
        "null_anchor_fallback_after_full_queue"
    )
    assert result["stop_certificate"]["certificate"]["certificate_basis"] == (
        "null_anchor_safe_fallback"
    )
    assert result["observed_blocks"] == [3, 1]
    assert result["skipped_before_construction"] == []
    assert backend.cost["candidate_constructions"] == 2
    assert [candidate.pack_calls for candidate in backend.candidates] == [0, 0]


def test_audit_full_queue_continues_after_deployment_certificate(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
        audit_full_queue=True,
    )
    backend = _FakeBackend({3: [0.02, 0.02, 0.02, 0.02], 1: [0.03, 0.03, 0.03, 0.03]})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        audit_full_queue=True,
    )

    # This is an audit, not deployment: both frozen queue items are built even
    # though the first one would have stopped the production policy.
    assert result["audit_full_queue"] is True
    assert result["accepted_set_frozen"] is False
    assert result["status"] == "no_certificate_stop"
    assert result["observed_blocks"] == [3, 1]
    assert backend.cost["candidate_constructions"] == 2
    assert [candidate.score_calls for candidate in backend.candidates] == [[0, 1], [0, 1]]
    assert [trace["status"] for trace in result["candidate_level_traces"]] == [
        "accept",
        "certificate_stop_audit_continue",
    ]


def test_fixed_budget_freezes_all_validation_accepted_blocks(tmp_path: Path) -> None:
    selector = _selector([3, 1])
    plan = build_plan(
        selector=selector,
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
        fixed_budget=True,
    )
    backend = _FakeBackend({3: [0.02, 0.02, 0.02, 0.02], 1: [0.03, 0.03, 0.03, 0.03]})

    result = run_in_process(
        selector=selector,
        backend=backend,
        plan=plan,
        confidence_z=1.0,
        max_relative_ppl_degradation=0.01,
        fixed_budget=True,
    )

    assert result["status"] == "certificate_ready"
    assert result["accepted_set_frozen"] is True
    assert result["accepted_blocks"] == [3, 1]
    assert result["stop_certificate"]["certificate"]["fixed_budget"] is True
    assert result["stop_certificate"]["certificate"]["reason"] == "fixed_budget_queue_exhausted"
    assert result["fixed_budget"] is True
    assert result["audit_full_queue"] is False
    assert backend.cost["candidate_constructions"] == 2
    assert [candidate.pack_calls for candidate in backend.candidates] == [1, 1]


def test_freeze_accepted_set_is_immutable_after_stop(tmp_path: Path) -> None:
    selector_path = tmp_path / "selector.json"
    selector_path.write_text(json.dumps(_selector()), encoding="utf-8")
    plan = build_plan(
        selector=_selector(),
        source=tmp_path / "source",
        anchor=tmp_path / "anchor",
        run_dir=tmp_path / "run",
        validation_schedule=[1, 2, 3, 4],
        min_folds=2,
    )
    manifest = freeze_manifest(plan=plan, train_selector=selector_path, selector_probe=None)
    certificate_path = tmp_path / "certificate.json"
    certificate_path.write_text(json.dumps({"accepted_blocks": [3]}), encoding="utf-8")

    frozen = freeze_accepted_set(
        manifest,
        accepted_blocks=[3],
        certificate_path=certificate_path,
        reason="unit_test_stop",
    )
    assert frozen["accepted_set_frozen"] is True
    assert frozen["accepted_blocks"] == [3]
    assert freeze_accepted_set(
        frozen,
        accepted_blocks=[3],
        certificate_path=certificate_path,
        reason="same_set",
    )["accepted_blocks"] == [3]
    with pytest.raises(ValueError, match="already frozen"):
        freeze_accepted_set(
            frozen,
            accepted_blocks=[1],
            certificate_path=certificate_path,
            reason="mutation",
        )


def test_real_backend_cost_schema_is_complete(tmp_path: Path) -> None:
    args = type(
        "Args",
        (),
        {"source": tmp_path / "source", "anchor": tmp_path / "anchor"},
    )()
    backend = RealGpuBackend(args)
    for key in (
        "model_load_seconds",
        "source_context_seconds",
        "anchor_context_seconds",
        "candidate_construction_seconds",
        "validation_score_seconds",
        "quality_cost_seconds",
    ):
        assert backend.cost[key] == 0.0


def test_execute_gpu_preflight_happens_before_freeze_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    source.mkdir()
    anchor.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (anchor / "config.json").write_text("{}", encoding="utf-8")
    selector_path = tmp_path / "selector.json"
    selector_path.write_text(json.dumps(_selector()), encoding="utf-8")
    run_dir = tmp_path / "run"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises((RuntimeError, ValueError), match="GPU|visible"):
        main(
            [
                "--source",
                str(source),
                "--anchor",
                str(anchor),
                "--train-selector",
                str(selector_path),
                "--run-dir",
                str(run_dir),
                "--execute",
            ]
        )
    assert not run_dir.exists()


def test_dry_run_cli_writes_no_gpu_plan(tmp_path: Path) -> None:
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    source.mkdir()
    anchor.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (anchor / "config.json").write_text("{}", encoding="utf-8")
    selector_path = tmp_path / "selector.json"
    selector_path.write_text(json.dumps(_selector()), encoding="utf-8")
    run_dir = tmp_path / "run"

    main(
        [
            "--source",
            str(source),
            "--anchor",
            str(anchor),
            "--train-selector",
            str(selector_path),
            "--run-dir",
            str(run_dir),
            "--dry-run",
        ]
    )

    plan = json.loads((run_dir / "dry_run_plan.json").read_text(encoding="utf-8"))
    assert plan["runner_kind"] == "single_process_single_gpu"
    assert plan["offline_prefix_replay"] is False
    assert plan["candidate_source_fold_count"] == 4


def test_cli_requires_explicit_mode(tmp_path: Path) -> None:
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    source.mkdir()
    anchor.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (anchor / "config.json").write_text("{}", encoding="utf-8")
    selector_path = tmp_path / "selector.json"
    selector_path.write_text(json.dumps(_selector()), encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing to run"):
        main(
            [
                "--source",
                str(source),
                "--anchor",
                str(anchor),
                "--train-selector",
                str(selector_path),
                "--run-dir",
                str(tmp_path / "run"),
            ]
        )


def test_fold_csv_rejects_unsorted_or_empty_values() -> None:
    assert parse_fold_csv("1,2,4") == [1, 2, 4]
    with pytest.raises(ValueError, match="non-empty"):
        parse_fold_csv("")
    with pytest.raises(ValueError, match="ascending"):
        parse_fold_csv("2,1")
