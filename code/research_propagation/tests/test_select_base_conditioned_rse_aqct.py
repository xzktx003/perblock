import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import research_propagation.select_base_conditioned_rse_aqct as bcrse
from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.prepare_bcrse_segments import sha256_file as bcrse_preparer_sha256_file
from research_propagation.select_activation_quotient_code_transport import PackedTransport


def transport(id_: str, *, row: int, linear=(999.0, 999.0)) -> PackedTransport:
    return PackedTransport(
        id=id_,
        module="m",
        row=row,
        group=0,
        receiver_col=2 * row,
        supplier_col=2 * row + 1,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.5,
        supplier_delta_bf16=-0.5,
        proposal_score=0.0,
        response_energy=0.0,
        fold_linear=tuple(linear),
        fold_lowrank_features=((0.0,), (0.0,)),
    )


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def make_candidates(tmp_path: Path, count: int = 132) -> tuple[Path, list[PackedTransport]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    candidates = [transport(f"t{i:03d}", row=i) for i in range(count)]
    path = tmp_path / "candidates.json"
    write_json(path, {"candidates": [candidate.to_dict() for candidate in candidates]})
    return path, candidates


def make_input_manifest(tmp_path: Path, *, construction: Path, calibration: Path, audit_hash: str = "a" * 64) -> Path:
    payload = {
        "protocol": bcrse.PROTOCOL,
        "protocol_report": bcrse.PROTOCOL_REPORT,
        "dataset": "wikitext/wikitext-2-raw-v1 test",
        "anchor_tokenizer": "qwen3-4b",
        "seqlen": 2048,
        "continuous_token_stream": True,
        "physical_separation": True,
        "source_sha256": bcrse_preparer_sha256_file(Path(bcrse.__file__).with_name("prepare_bcrse_segments.py")),
        "construction": {
            "path": str(construction),
            "logical_segments": [20, 21],
            "shape": [2, 2048],
            "file_sha256": bcrse.sha256_file(construction),
            "input_ids_tensor_sha256": "b" * 64,
        },
        "calibration": {
            "path": str(calibration),
            "logical_segments": [22, 23],
            "shape": [2, 2048],
            "file_sha256": bcrse.sha256_file(calibration),
            "input_ids_tensor_sha256": "c" * 64,
        },
        "audit": {
            "path": str(tmp_path / "audit.safetensors"),
            "logical_segments": [24, 25],
            "shape": [2, 2048],
            "file_sha256": audit_hash,
            "input_ids_tensor_sha256": "d" * 64,
        },
    }
    return write_json(tmp_path / "input_manifest.json", payload)


AQCT_FROZEN_SHA = "1" * 64


def make_base_selection(tmp_path: Path, label: str = "pex_k0", candidates_path: Path | None = None, anchor: str = "qwen3-4b") -> Path:
    base = tmp_path / "base_selection"
    base.mkdir(parents=True)
    frozen = {
        "anchor": anchor,
        "chosen_label": label,
        "candidates_sha256": bcrse.sha256_file(candidates_path) if candidates_path is not None else "0" * 64,
        "v1_binding": {
            "v1_candidates_sha256": bcrse.sha256_file(candidates_path) if candidates_path is not None else "0" * 64,
            "v1_frozen_selection_sha256": AQCT_FROZEN_SHA,
        },
        "selections": {label: {"transport_ids": [f"t{i:03d}" for i in range(128)]}},
    }
    frozen_path = write_json(base / "frozen_selection.json", frozen)
    write_json(base / "freeze_receipt.json", {"frozen_selection_sha256": bcrse.sha256_file(frozen_path)})
    return base


def make_prior_rse(tmp_path: Path) -> Path:
    prior = tmp_path / "prior_rse"
    prior.mkdir()
    candidate_artifact = write_json(prior / "candidates.json", {"fresh_candidates": [transport(f"t{i:03d}", row=i).to_dict() for i in range(128)]})
    frozen = {
        "fresh_candidates_file_sha256": bcrse.sha256_file(candidate_artifact),
        "selections": {"rse_k16": {"transport_ids": [f"t{i:03d}" for i in range(128)]}},
    }
    frozen_path = write_json(prior / "frozen_selection.json", frozen)
    write_json(prior / "freeze_receipt.json", {"frozen_selection_sha256": bcrse.sha256_file(frozen_path)})
    return prior


def calibration_rows() -> dict:
    rows = {
        "anchor": {"segment_nll": [10.0, 10.0]},
        "base_k0": {"segment_nll": [9.0, 9.0]},
        "prior_rse_k16": {"segment_nll": [8.85, 8.85]},
        "singleton": {"segment_nll": [8.9, 8.9]},
    }
    for k in bcrse.PREFIX_K:
        rows[f"bc_rse_k{k}"] = {"segment_nll": [9.1, 9.1] if k == 0 else [8.8 + 0.01 * k, 8.8 + 0.01 * k]}
        rows[f"stale_bc_k{k}"] = {"segment_nll": [9.05, 9.05] if k == 0 else [8.95 + 0.01 * k, 8.95 + 0.01 * k]}
    rows["bc_rse_k1"] = {"segment_nll": [8.7, 8.7]}
    rows["stale_bc_k1"] = {"segment_nll": [8.95, 8.95]}
    return rows


def score_maps(candidates):
    anchor = {candidate.id: (0.0, 0.0) for candidate in candidates}
    reached = {candidate.id: ((0.0, 0.0) if i < 128 else (-1.0, -1.0)) for i, candidate in enumerate(candidates)}
    return anchor, reached


def score_result(state: str, scores: dict, *, restore_ok: bool = True) -> dict:
    return {
        "scores_by_id": scores,
        "nll": [1.0, 1.0],
        "forward_passes": 2,
        "backward_passes": 2,
        "timing_seconds": 0.01,
        "apply_receipts": ([{"applied": True}] if state == "base" else []),
        "restore_receipt": {"verified_equal": restore_ok},
    }


def aqct_summary_payload(anchor="qwen3-4b", candidates_sha256="0" * 64, total=1.0):
    return {
        "protocol": "activation_quotient_code_transport",
        "anchor": anchor,
        "frozen_selection_sha256": AQCT_FROZEN_SHA,
        "candidates_sha256": candidates_sha256,
        "timing_seconds": {"total_to_freeze": total},
        "counts": {"forward_passes": 5},
    }


def pex_summary_payload(chosen_label="pex_k0", total=2.0):
    return {
        "protocol": "pareto_certified_exchange_aqct",
        "chosen_label": chosen_label,
        "calibration_seconds": 1.0,
        "cpu_selection_seconds": 2.0,
        "total_to_freeze_seconds": total,
        "forward_passes": 9,
        "peak_memory_gib": 11.0,
    }


def test_fixed_base_binding_rejects_wrong_protocol_base(tmp_path):
    wrong = make_base_selection(tmp_path, label="pex_k8")

    with pytest.raises(ValueError, match="protocol fixes inherited base pex_k0"):
        bcrse.load_inherited_base_selection(wrong, anchor="qwen3-4b")


def test_old_candidate_scores_are_ignored_by_bc_path(tmp_path):
    _path, candidates = make_candidates(tmp_path)
    anchor, reached = score_maps(candidates)

    paths = bcrse.build_bc_stale_paths(candidates, base_ids=[f"t{i:03d}" for i in range(128)], anchor_scores_by_id=anchor, reached_scores_by_id=reached)

    assert paths["selections"]["bc_rse_k1"]["transport_ids"][0] == "t128"
    assert paths["bc_path"]["exchange_history"][0]["in_id"] == "t128"


def test_k_selection_and_calibration_gate_pass():
    rows = calibration_rows()
    candidates = [transport(f"t{i:03d}", row=i) for i in range(129)]
    anchor, reached = score_maps(candidates)
    paths = bcrse.build_bc_stale_paths(candidates, base_ids=[f"t{i:03d}" for i in range(128)], anchor_scores_by_id=anchor, reached_scores_by_id=reached)
    chosen_bc = bcrse.choose_best_k(rows, "bc_rse")
    chosen_stale = bcrse.choose_best_k(rows, "stale_bc")

    gate = bcrse.calibration_gate(chosen_bc=chosen_bc, chosen_stale=chosen_stale, calibration=rows, selections=paths["selections"])

    assert chosen_bc["label"] == "bc_rse_k1"
    assert gate["passed"] is True
    assert gate["checks"]["bc_beats_calibrated_stale"] is True


def test_candidate_bank_union_rejects_same_id_geometry_mismatch(tmp_path):
    base = [transport("same", row=0)]
    prior = [transport("same", row=1)]

    with pytest.raises(ValueError, match="geometry mismatch"):
        bcrse.validate_candidate_bank_union(base, prior)


def test_base_candidate_binding_uses_pex_frozen_hash(tmp_path):
    candidates_path, _ = make_candidates(tmp_path / "bank")
    base = make_base_selection(tmp_path, candidates_path=candidates_path)
    inherited = bcrse.load_inherited_base_selection(base, anchor="qwen3-4b")
    bcrse.validate_base_candidate_binding(inherited, candidates_path)
    candidates_path.write_text('{"candidates": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="candidate-bank SHA binding mismatch"):
        bcrse.validate_base_candidate_binding(inherited, candidates_path)


def test_prior_rse_fresh_candidate_artifact_hash_binding(tmp_path):
    prior = make_prior_rse(tmp_path)
    candidate_artifact = write_json(prior / "candidates.json", {"fresh_candidates": [transport("x", row=0).to_dict()]})
    frozen = json.loads((prior / "frozen_selection.json").read_text())
    frozen["fresh_candidates_file_sha256"] = bcrse.sha256_file(candidate_artifact)
    frozen_path = write_json(prior / "frozen_selection.json", frozen)
    write_json(prior / "freeze_receipt.json", {"frozen_selection_sha256": bcrse.sha256_file(frozen_path)})
    bcrse.load_prior_rse_control(prior)
    candidate_artifact.write_text('{"fresh_candidates": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="fresh candidate artifact hash mismatch"):
        bcrse.load_prior_rse_control(prior)


def test_prior_rse_candidates_json_is_mandatory(tmp_path):
    prior = make_prior_rse(tmp_path)
    (prior / "candidates.json").unlink()

    with pytest.raises(FileNotFoundError, match="candidates.json is required"):
        bcrse.load_prior_rse_control(prior)


def test_historical_cost_schema_parsing_for_4b_and_8b(tmp_path):
    candidates_path, _ = make_candidates(tmp_path / "bank")
    inherited4 = bcrse.load_inherited_base_selection(make_base_selection(tmp_path / "base4", candidates_path=candidates_path, anchor="qwen3-4b"), anchor="qwen3-4b")
    inherited8 = bcrse.load_inherited_base_selection(make_base_selection(tmp_path / "base8", label="pex_k8", candidates_path=candidates_path, anchor="qwen3-8b"), anchor="qwen3-8b")
    aqct4 = write_json(tmp_path / "aqct4.json", aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path), 83.6059811953))
    pex4 = write_json(tmp_path / "base4" / "base_selection" / "summary.json", pex_summary_payload("pex_k0", 154.5196324904))
    aqct8 = write_json(tmp_path / "aqct8.json", aqct_summary_payload("qwen3-8b", bcrse.sha256_file(candidates_path), 117.1621240806))
    pex8 = write_json(tmp_path / "base8" / "base_selection" / "summary.json", pex_summary_payload("pex_k8", 168.5171977673))

    assert bcrse.historical_total_to_freeze(
        bcrse.parse_aqct_summary_costs(aqct4, inherited=inherited4, base_candidates=candidates_path),
        bcrse.parse_pex_summary_costs(pex4, base_selection=tmp_path / "base4" / "base_selection", inherited=inherited4),
    ) == pytest.approx(238.1256136857)
    assert bcrse.historical_total_to_freeze(
        bcrse.parse_aqct_summary_costs(aqct8, inherited=inherited8, base_candidates=candidates_path),
        bcrse.parse_pex_summary_costs(pex8, base_selection=tmp_path / "base8" / "base_selection", inherited=inherited8),
    ) == pytest.approx(285.6793218479)


def test_summary_parsers_reject_wrong_protocol_path_and_cost(tmp_path):
    candidates_path, _ = make_candidates(tmp_path / "bank")
    base_selection = make_base_selection(tmp_path, candidates_path=candidates_path)
    inherited = bcrse.load_inherited_base_selection(base_selection, anchor="qwen3-4b")
    bad_aqct = write_json(tmp_path / "bad_aqct.json", {**aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path)), "protocol": "wrong"})
    with pytest.raises(ValueError, match="AQCT summary protocol"):
        bcrse.parse_aqct_summary_costs(bad_aqct, inherited=inherited, base_candidates=candidates_path)
    wrong_path = write_json(tmp_path / "not_summary.json", pex_summary_payload("pex_k0"))
    with pytest.raises(ValueError, match="base_selection/summary.json"):
        bcrse.parse_pex_summary_costs(wrong_path, base_selection=base_selection, inherited=inherited)
    bad_pex = write_json(base_selection / "summary.json", {**pex_summary_payload("pex_k0"), "total_to_freeze_seconds": -1})
    with pytest.raises(ValueError, match="total_to_freeze"):
        bcrse.parse_pex_summary_costs(bad_pex, base_selection=base_selection, inherited=inherited)


def test_summary_parsers_reject_wrong_aqct_bindings_and_pex_label(tmp_path):
    candidates_path, _ = make_candidates(tmp_path / "bank")
    base_selection = make_base_selection(tmp_path, candidates_path=candidates_path)
    inherited = bcrse.load_inherited_base_selection(base_selection, anchor="qwen3-4b")
    wrong_anchor = write_json(tmp_path / "wrong_anchor.json", aqct_summary_payload("qwen3-8b", bcrse.sha256_file(candidates_path)))
    wrong_frozen = write_json(tmp_path / "wrong_frozen.json", {**aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path)), "frozen_selection_sha256": "2" * 64})
    wrong_candidates = write_json(tmp_path / "wrong_candidates.json", aqct_summary_payload("qwen3-4b", "3" * 64))
    wrong_label = write_json(base_selection / "summary.json", pex_summary_payload("pex_k8"))

    with pytest.raises(ValueError, match="anchor mismatch"):
        bcrse.parse_aqct_summary_costs(wrong_anchor, inherited=inherited, base_candidates=candidates_path)
    with pytest.raises(ValueError, match="frozen selection"):
        bcrse.parse_aqct_summary_costs(wrong_frozen, inherited=inherited, base_candidates=candidates_path)
    with pytest.raises(ValueError, match="candidate bank"):
        bcrse.parse_aqct_summary_costs(wrong_candidates, inherited=inherited, base_candidates=candidates_path)
    with pytest.raises(ValueError, match="chosen_label"):
        bcrse.parse_pex_summary_costs(wrong_label, base_selection=base_selection, inherited=inherited)


def test_normalize_score_result_rejects_legacy_mapping_fallback_and_bad_base_receipts():
    with pytest.raises(ValueError, match="missing schema fields"):
        bcrse.normalize_score_result("anchor", {"t000": (0.0, 0.0)})

    complete = score_result("base", {"t000": (0.0, 0.0)})
    complete["apply_receipts"] = []
    with pytest.raises(ValueError, match="nonempty apply_receipts"):
        bcrse.normalize_score_result("base", complete)


class TinyRuntimeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = torch.nn.Identity()
        self.m.infeatures = 32
        self.m.outfeatures = 1
        self.m.register_buffer("qweight", pack_weight_codes(torch.full((1, 32), 4, dtype=torch.long)))

    def forward(self, input_ids, use_cache=False):
        del use_cache
        x = torch.nn.functional.one_hot(input_ids % 32, num_classes=32).float()
        y = self.m(x)
        logits = torch.cat([y[..., :1], torch.zeros((*y.shape[:2], 32), device=y.device)], dim=-1)
        return type("Output", (), {"logits": logits})()


def test_load_runtime_model_unwraps_checkpoint_tuple(monkeypatch):
    model = TinyRuntimeModel()
    monkeypatch.setattr(bcrse, "load_checkpoint", lambda *args, **kwargs: (model, {"meta": True}))

    loaded = bcrse.load_runtime_model("anchor", loader="transformers", device=torch.device("cpu"), gptq_backend="torch")

    assert loaded is model
    assert loaded.training is False


def test_collect_signed_scores_real_fake_model_and_base_restore(tmp_path):
    model = TinyRuntimeModel()
    inputs = torch.arange(2 * 2048, dtype=torch.long).reshape(2, 2048) % 32
    path = tmp_path / "construction.safetensors"
    save_file({"input_ids": inputs}, str(path))
    candidate = PackedTransport(
        id="a",
        module="m",
        row=0,
        group=0,
        receiver_col=0,
        supplier_col=1,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=0.5,
        supplier_delta_bf16=-0.5,
        proposal_score=0.0,
        response_energy=0.0,
        fold_linear=(999.0, 999.0),
        fold_lowrank_features=((0.0,), (0.0,)),
    )
    before = unpack_weight_codes(model.m.qweight).clone()

    anchor_scores = bcrse.collect_signed_scores(
        "anchor",
        candidates=[candidate],
        construction_inputs=path,
        model=model,
        device=torch.device("cpu"),
    )
    base_scores = bcrse.collect_signed_scores(
        "base",
        candidates=[candidate],
        construction_inputs=path,
        model=model,
        device=torch.device("cpu"),
        base_ids=["a"],
    )

    assert set(anchor_scores["scores_by_id"]) == {"a"}
    assert set(base_scores["scores_by_id"]) == {"a"}
    assert len(anchor_scores["scores_by_id"]["a"]) == 2
    assert base_scores["restore_receipt"]["verified_equal"] is True
    assert torch.equal(unpack_weight_codes(model.m.qweight), before)


def test_dedup_physical_forward_counts_same_selection_once():
    selections = {
        "a": {"transport_ids": ["x", "y"]},
        "b": {"transport_ids": ["x", "y"]},
        "c": {"transport_ids": ["z", "y"]},
    }

    counts = bcrse.dedup_physical_forwards(["a", "b", "c"], selections)

    assert counts["logical_selection_evals"] == 3
    assert counts["physical_selection_evals"] == 2
    assert counts["segments_per_eval"] == 2
    assert counts["logical_model_forwards"] == 6
    assert counts["physical_model_forwards"] == 4


def test_freeze_rejects_base_candidate_mismatch_before_runtime_loads(tmp_path, monkeypatch):
    candidates_path, _ = make_candidates(tmp_path / "bank")
    construction = tmp_path / "construction.safetensors"
    calibration = tmp_path / "calibration.safetensors"
    construction.write_bytes(b"construction")
    calibration.write_bytes(b"calibration")
    input_manifest = make_input_manifest(tmp_path, construction=construction, calibration=calibration)
    base_selection = make_base_selection(tmp_path, candidates_path=candidates_path)
    candidates_path.write_text('{"candidates": []}', encoding="utf-8")
    calls = {"load_v1": 0, "model": 0, "split": 0}
    monkeypatch.setattr(bcrse, "load_v1_candidates", lambda *a, **k: calls.__setitem__("load_v1", calls["load_v1"] + 1))
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *a, **k: calls.__setitem__("model", calls["model"] + 1))
    monkeypatch.setattr(bcrse, "load_two_segment_inputs", lambda *a, **k: calls.__setitem__("split", calls["split"] + 1))
    args = type(
        "Args",
        (),
        {
            "anchor": "qwen3-4b",
            "source_manifest": write_json(tmp_path / "source.json", {"source": True}),
            "input_manifest": input_manifest,
            "construction_inputs": construction,
            "calibration_inputs": calibration,
            "base_candidates": candidates_path,
            "base_selection": base_selection,
            "base_aqct_summary": write_json(tmp_path / "aqct.json", aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path), 1.0)),
            "base_pex_summary": write_json(base_selection / "summary.json", pex_summary_payload("pex_k0", 2.0)),
            "prior_rse_selection": make_prior_rse(tmp_path),
            "singleton_responses": tmp_path / "singleton_responses",
            "singleton_selection": tmp_path / "singleton_selection",
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()

    with pytest.raises(ValueError, match="candidate-bank SHA binding mismatch"):
        bcrse.command_freeze(args)
    assert calls == {"load_v1": 0, "model": 0, "split": 0}


def test_freeze_writes_hash_bound_artifacts_and_cost_fields(tmp_path, monkeypatch):
    candidates_path, candidates = make_candidates(tmp_path)
    construction = tmp_path / "construction.safetensors"
    calibration = tmp_path / "calibration.safetensors"
    construction.write_bytes(b"construction")
    calibration.write_bytes(b"calibration")
    source_manifest = write_json(tmp_path / "source.json", {"source": True})
    input_manifest = make_input_manifest(tmp_path, construction=construction, calibration=calibration)
    base_selection = make_base_selection(tmp_path, candidates_path=candidates_path)
    prior = make_prior_rse(tmp_path)
    base_summary = write_json(tmp_path / "base_summary.json", aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path), 83.6059811953))
    pex_summary = write_json(
        base_selection / "summary.json",
        pex_summary_payload("pex_k0", 154.5196324904),
    )
    singleton_responses = tmp_path / "singleton.safetensors"
    singleton_responses.write_bytes(b"singleton")
    singleton_selection = tmp_path / "singleton_selection"
    singleton_selection.mkdir()
    write_json(singleton_selection / "frozen_selection.json", {"singleton": True})
    anchor, reached = score_maps(candidates)

    monkeypatch.setattr(bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(bcrse, "collect_signed_scores", lambda state, **kwargs: score_result(state, anchor if state == "anchor" else reached))
    monkeypatch.setattr(bcrse, "evaluate_named_selections", lambda *args, **kwargs: calibration_rows())
    monkeypatch.setattr(bcrse, "validate_and_commit_singleton_baseline", lambda **kwargs: {"method": "mock", "responses_dir": str(singleton_responses), "selection_dir": str(singleton_selection)})
    monkeypatch.setattr(bcrse, "load_committed_singleton_bank", lambda *args, **kwargs: ({}, {"method": "mock"}))
    monkeypatch.setattr(bcrse, "validate_replay_structure", lambda **kwargs: (True, {"mock": True}))
    monkeypatch.setattr(bcrse.torch.cuda, "max_memory_allocated", lambda: 0)

    args = type(
        "Args",
        (),
        {
            "anchor": "qwen3-4b",
            "source_manifest": source_manifest,
            "input_manifest": input_manifest,
            "construction_inputs": construction,
            "calibration_inputs": calibration,
            "base_candidates": candidates_path,
            "base_selection": base_selection,
            "base_aqct_summary": base_summary,
            "base_pex_summary": pex_summary,
            "prior_rse_selection": prior,
            "singleton_responses": singleton_responses,
            "singleton_selection": singleton_selection,
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()

    frozen = bcrse.command_freeze(args)

    receipt = json.loads((args.output / "freeze_receipt.json").read_text())
    assert frozen["calibration_gate"]["passed"] is True
    assert frozen["counts"]["bc_incremental_forward_passes"] == 2
    assert frozen["counts"]["stale_diagnostic_backward_passes"] == 2
    assert frozen["counts"]["historical_total_to_freeze_seconds"] == pytest.approx(238.1256136857)
    assert frozen["counts"]["calibration_selection_evals"]["segments_per_eval"] == 2
    assert frozen["counts"]["calibration_selection_evals"]["logical_model_forwards"] == 32
    assert frozen["counts"]["calibration_selection_evals"]["physical_model_forwards"] <= 32
    assert frozen["candidate_materializations"] == 0
    assert receipt["score_bank_sha256"] == bcrse.sha256_file(args.output / "score_bank.json")
    assert json.loads((args.output / "score_bank.json").read_text())["old_candidate_scores_ignored"] is True
    assert json.loads((args.output / "score_bank.json").read_text())["base_apply_restore_verified"] is True


def test_freeze_rejects_unverified_base_restore_receipt(tmp_path, monkeypatch):
    candidates_path, candidates = make_candidates(tmp_path / "bank")
    construction = tmp_path / "construction.safetensors"
    calibration = tmp_path / "calibration.safetensors"
    construction.write_bytes(b"construction")
    calibration.write_bytes(b"calibration")
    base_selection = make_base_selection(tmp_path, candidates_path=candidates_path)
    args = type(
        "Args",
        (),
        {
            "anchor": "qwen3-4b",
            "source_manifest": write_json(tmp_path / "source.json", {"source": True}),
            "input_manifest": make_input_manifest(tmp_path, construction=construction, calibration=calibration),
            "construction_inputs": construction,
            "calibration_inputs": calibration,
            "base_candidates": candidates_path,
            "base_selection": base_selection,
            "base_aqct_summary": write_json(tmp_path / "aqct.json", aqct_summary_payload("qwen3-4b", bcrse.sha256_file(candidates_path), 1.0)),
            "base_pex_summary": write_json(base_selection / "summary.json", pex_summary_payload("pex_k0", 2.0)),
            "prior_rse_selection": make_prior_rse(tmp_path),
            "singleton_responses": tmp_path / "singleton_responses",
            "singleton_selection": tmp_path / "singleton_selection",
            "output": tmp_path / "out",
            "loader": "transformers",
            "gptq_backend": "torch",
            "max_cuda_memory_gib": 70.0,
        },
    )()
    anchor, reached = score_maps(candidates)

    def fake_collect(state, **kwargs):
        scores = anchor if state == "anchor" else reached
        return score_result(state, scores, restore_ok=(state == "anchor"))

    monkeypatch.setattr(bcrse, "require_single_cuda", lambda _cap: "cpu")
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(bcrse, "collect_signed_scores", fake_collect)
    monkeypatch.setattr(bcrse, "validate_and_commit_singleton_baseline", lambda **kwargs: {"method": "mock"})

    with pytest.raises(ValueError, match="restore_receipt"):
        bcrse.command_freeze(args)


def make_frozen_selection(tmp_path: Path, *, anchor: str = "qwen3-4b", gate: bool = True) -> Path:
    candidates_path, _candidates = make_candidates(tmp_path / anchor)
    root = tmp_path / f"sel_{anchor}"
    root.mkdir(parents=True)
    score_bank = write_json(root / "score_bank.json", {"scores": True})
    source_manifest = write_json(root / "source.json", {"source": True})
    base_label = "pex_k8" if "8b" in anchor else "pex_k0"
    base_selection = make_base_selection(root, label=base_label, candidates_path=candidates_path, anchor=anchor)
    prior = make_prior_rse(root)
    construction = root / "construction.safetensors"
    calibration = root / "calibration.safetensors"
    construction_ids = torch.arange(2 * 2048, dtype=torch.long).reshape(2, 2048)
    calibration_ids = construction_ids + 100
    save_file({"input_ids": construction_ids}, str(construction))
    save_file({"input_ids": calibration_ids}, str(calibration))
    input_manifest = write_json(
        root / "input.json",
        {
            "protocol": bcrse.PROTOCOL,
            "protocol_report": bcrse.PROTOCOL_REPORT,
            "dataset": "wikitext/wikitext-2-raw-v1 test",
            "anchor_tokenizer": anchor,
            "seqlen": 2048,
            "continuous_token_stream": True,
            "physical_separation": True,
            "source_sha256": bcrse_preparer_sha256_file(Path(bcrse.__file__).with_name("prepare_bcrse_segments.py")),
            "construction": {
                "path": str(construction),
                "logical_segments": [20, 21],
                "shape": [2, 2048],
                "file_sha256": bcrse.sha256_file(construction),
                "input_ids_tensor_sha256": bcrse.tensor_sha256(construction_ids),
            },
            "calibration": {
                "path": str(calibration),
                "logical_segments": [22, 23],
                "shape": [2, 2048],
                "file_sha256": bcrse.sha256_file(calibration),
                "input_ids_tensor_sha256": bcrse.tensor_sha256(calibration_ids),
            },
            "audit": {
                "path": str(root / "audit.safetensors"),
                "logical_segments": [24, 25],
                "shape": [2, 2048],
                "file_sha256": "5" * 64,
                "input_ids_tensor_sha256": "6" * 64,
            },
        },
    )
    base_summary = write_json(root / "base_summary.json", aqct_summary_payload(anchor, bcrse.sha256_file(candidates_path), 1.0))
    pex_summary = write_json(base_selection / "summary.json", pex_summary_payload(base_label, 1.0))
    frozen = {
        "anchor": anchor,
        **bcrse.source_hashes(),
        "source_manifest_sha256": bcrse.sha256_file(source_manifest),
        "source_manifest": str(source_manifest),
        "input_manifest_sha256": bcrse.sha256_file(input_manifest),
        "input_manifest": str(input_manifest),
        "base_candidates": str(candidates_path),
        "base_candidates_sha256": bcrse.sha256_file(candidates_path),
        "base_selection": str(base_selection),
        "base_selection_frozen_sha256": bcrse.sha256_file(base_selection / "frozen_selection.json"),
        "base_selection_receipt_sha256": bcrse.sha256_file(base_selection / "freeze_receipt.json"),
        "construction_inputs": str(construction),
        "construction_inputs_sha256": bcrse.sha256_file(construction),
        "calibration_inputs": str(calibration),
        "calibration_inputs_sha256": bcrse.sha256_file(calibration),
        "prior_rse_selection": str(prior),
        "prior_rse_frozen_sha256": bcrse.sha256_file(prior / "frozen_selection.json"),
        "prior_rse_receipt_sha256": bcrse.sha256_file(prior / "freeze_receipt.json"),
        "prior_rse_candidates": str(prior / "candidates.json"),
        "prior_rse_candidates_sha256": bcrse.sha256_file(prior / "candidates.json"),
        "base_aqct_summary": str(base_summary),
        "base_aqct_summary_sha256": bcrse.sha256_file(base_summary),
        "base_pex_summary": str(pex_summary),
        "base_pex_summary_sha256": bcrse.sha256_file(pex_summary),
        "score_bank_sha256": bcrse.sha256_file(score_bank),
        "expected_audit_inputs_sha256": "5" * 64,
        "expected_audit_input_ids_tensor_sha256": "6" * 64,
        "calibration_gate": {"passed": gate},
        "singleton_baseline_commitment": {"method": "mock"},
        "chosen_bc": {"label": "bc_rse_k1", "k": 1},
        "chosen_stale": {"label": "stale_bc_k1", "k": 1},
        "selections": {
            "base_k0": {"transport_ids": [f"t{i:03d}" for i in range(128)]},
            "bc_rse_k1": {"transport_ids": ["t128", *[f"t{i:03d}" for i in range(1, 128)]]},
            "stale_bc_k1": {"transport_ids": ["t129", *[f"t{i:03d}" for i in range(1, 128)]]},
            "prior_rse_k16": {"transport_ids": [f"t{i:03d}" for i in range(128)]},
        },
    }
    frozen_path = write_json(root / "frozen_selection.json", frozen)
    write_json(root / "freeze_receipt.json", {"frozen_selection_sha256": bcrse.sha256_file(frozen_path), "audit_inputs_loaded": False})
    return root


def test_audit_overwrite_rejects_before_hash_or_model(tmp_path, monkeypatch):
    local = make_frozen_selection(tmp_path, anchor="qwen3-4b")
    peer = make_frozen_selection(tmp_path, anchor="qwen3-8b")
    output = tmp_path / "audit_out"
    output.mkdir()
    (output / "audit.json").write_text("{}")
    monkeypatch.setattr(bcrse, "sha256_file", lambda path: (_ for _ in ()).throw(AssertionError("hash should not run")))

    with pytest.raises(FileExistsError):
        bcrse.preflight_audit(
            anchor="qwen3-4b",
            selection_dir=local,
            peer_selection_dir=peer,
            input_manifest=local / "input.json",
            audit_inputs=local / "audit.safetensors",
            source_manifest=local / "source.json",
            base_candidates=tmp_path / "qwen3-4b" / "candidates.json",
            output=output,
        )


def test_audit_preflight_rejects_peer_gate_before_audit_loader_or_model(tmp_path, monkeypatch):
    local = make_frozen_selection(tmp_path, anchor="qwen3-4b")
    peer = make_frozen_selection(tmp_path, anchor="qwen3-8b", gate=False)
    monkeypatch.setattr(bcrse, "load_audit_inputs", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("audit load forbidden")))
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model load forbidden")))
    monkeypatch.setattr(bcrse, "load_committed_singleton_bank", lambda *args, **kwargs: ({}, {"ok": True}))

    with pytest.raises(ValueError, match="peer calibration gate failed"):
        bcrse.preflight_audit(
            anchor="qwen3-4b",
            selection_dir=local,
            peer_selection_dir=peer,
            input_manifest=local / "input.json",
            audit_inputs=local / "audit.safetensors",
            source_manifest=local / "source.json",
            base_candidates=tmp_path / "qwen3-4b" / "candidates.json",
            output=tmp_path / "audit_out",
        )


def test_audit_preflight_detects_score_artifact_tamper(tmp_path):
    local = make_frozen_selection(tmp_path, anchor="qwen3-4b")
    peer = make_frozen_selection(tmp_path, anchor="qwen3-8b")
    (local / "score_bank.json").write_text('{"tampered": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="score_bank_sha256 hash changed"):
        bcrse.preflight_audit(
            anchor="qwen3-4b",
            selection_dir=local,
            peer_selection_dir=peer,
            input_manifest=local / "input.json",
            audit_inputs=local / "audit.safetensors",
            source_manifest=local / "source.json",
            base_candidates=tmp_path / "qwen3-4b" / "candidates.json",
            output=tmp_path / "audit_out",
        )


def test_audit_preflight_detects_base_candidates_tamper(tmp_path):
    local = make_frozen_selection(tmp_path, anchor="qwen3-4b")
    peer = make_frozen_selection(tmp_path, anchor="qwen3-8b")
    candidates_path = tmp_path / "qwen3-4b" / "candidates.json"
    candidates_path.write_text('{"candidates": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="base candidates hash changed"):
        bcrse.preflight_audit(
            anchor="qwen3-4b",
            selection_dir=local,
            peer_selection_dir=peer,
            input_manifest=local / "input.json",
            audit_inputs=local / "audit.safetensors",
            source_manifest=local / "source.json",
            base_candidates=candidates_path,
            output=tmp_path / "audit_out",
        )


def test_audit_preflight_detects_nonaudit_tensor_tamper_before_audit_load(tmp_path, monkeypatch):
    local = make_frozen_selection(tmp_path, anchor="qwen3-4b")
    peer = make_frozen_selection(tmp_path, anchor="qwen3-8b")
    frozen = json.loads((local / "frozen_selection.json").read_text())
    save_file({"input_ids": torch.zeros((2, 2048), dtype=torch.long)}, frozen["calibration_inputs"])
    calls = {"audit": 0, "model": 0}
    monkeypatch.setattr(bcrse, "load_audit_inputs", lambda *args, **kwargs: calls.__setitem__("audit", calls["audit"] + 1))
    monkeypatch.setattr(bcrse, "load_runtime_model", lambda *args, **kwargs: calls.__setitem__("model", calls["model"] + 1))

    with pytest.raises(ValueError, match="calibration file hash"):
        bcrse.preflight_audit(
            anchor="qwen3-4b",
            selection_dir=local,
            peer_selection_dir=peer,
            input_manifest=local / "input.json",
            audit_inputs=local / "audit.safetensors",
            source_manifest=local / "source.json",
            base_candidates=tmp_path / "qwen3-4b" / "candidates.json",
            output=tmp_path / "audit_out",
        )
    assert calls == {"audit": 0, "model": 0}


def test_audit_gate_uses_frozen_bc_and_stale_labels():
    selections = {
        "base_k0": {"transport_ids": [f"t{i:03d}" for i in range(128)]},
        "bc_rse_k1": {"transport_ids": ["t128", *[f"t{i:03d}" for i in range(1, 128)]]},
        "stale_bc_k1": {"transport_ids": ["t129", *[f"t{i:03d}" for i in range(1, 128)]]},
    }
    rows = {
        "anchor": {"segment_nll": [10.0, 10.0]},
        "base_k0": {"segment_nll": [9.0, 9.0]},
        "bc_rse_k1": {"segment_nll": [8.7, 8.7]},
        "stale_bc_k1": {"segment_nll": [8.8, 8.8]},
        "prior_rse_k16": {"segment_nll": [8.75, 8.75]},
        "singleton": {"segment_nll": [8.8, 8.8]},
    }

    gate = bcrse.audit_gate(chosen_bc_label="bc_rse_k1", chosen_stale_label="stale_bc_k1", audit_rows=rows, selections=selections)

    assert gate["passed"] is True
