import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

import research_propagation.select_reached_state_exchange_aqct as rse
from research_propagation.select_activation_quotient_code_transport import PackedTransport


HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
HEX_E = "e" * 64
HEX_F = "f" * 64


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def transport(
    id_: str,
    *,
    row: int = 0,
    receiver_col: int = 0,
    supplier_col: int = 1,
    linear=(0.0, 0.0),
) -> PackedTransport:
    return PackedTransport(
        id=id_,
        module="m",
        row=row,
        group=row,
        receiver_col=receiver_col,
        supplier_col=supplier_col,
        receiver_direction=1,
        supplier_direction=-1,
        receiver_delta_bf16=1.0,
        supplier_delta_bf16=-1.0,
        proposal_score=-1.0,
        response_energy=1.0,
        fold_linear=tuple(linear),
        fold_lowrank_features=((999.0,), (999.0,)),
    )


def rse_manifest_payload(tmp_path: Path, *, anchor: str = "anchor", audit_path: Path | None = None):
    audit_path = audit_path or (tmp_path / "audit.safetensors")
    return {
        "protocol": rse.PROTOCOL,
        "protocol_report": rse.PROTOCOL_REPORT,
        "dataset": "wikitext/wikitext-2-raw-v1 test",
        "source": "unit",
        "anchor_tokenizer": anchor,
        "seqlen": 2048,
        "continuous_token_stream": True,
        "physical_separation": True,
        "source_sha256": rse.preparer_source_sha256(),
        "proposal": {
            "path": str(tmp_path / "proposal.safetensors"),
            "logical_segments": [13],
            "shape": [1, 2048],
            "file_sha256": HEX_A,
            "input_ids_tensor_sha256": HEX_B,
        },
        "construction": {
            "path": str(tmp_path / "construction.safetensors"),
            "logical_segments": [14, 15],
            "shape": [2, 2048],
            "file_sha256": HEX_C,
            "input_ids_tensor_sha256": HEX_D,
        },
        "calibration": {
            "path": str(tmp_path / "calibration.safetensors"),
            "logical_segments": [16, 17],
            "shape": [2, 2048],
            "file_sha256": HEX_E,
            "input_ids_tensor_sha256": HEX_F,
        },
        "audit": {
            "path": str(audit_path),
            "logical_segments": [18, 19],
            "shape": [2, 2048],
            "file_sha256": HEX_B,
            "input_ids_tensor_sha256": HEX_C,
        },
    }


class TinyHookModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = torch.nn.Identity()
        self.m.qweight = torch.empty(1)
        self.m.infeatures = 2

    def forward(self, input_ids, use_cache=False):
        del use_cache
        x = torch.nn.functional.one_hot(input_ids % 2, num_classes=2).float()
        y = self.m(x)
        logits = torch.cat([y, torch.zeros_like(y[..., :1])], dim=-1)
        return type("Output", (), {"logits": logits})()


def test_linear_collector_works_with_fake_hook_network():
    model = TinyHookModel()
    candidates = [transport("a", row=0), transport("b", row=1)]
    loss, scores, fw, bw = rse.collect_linear_scores_streaming(
        model,
        {"m": model.m},
        candidates,
        (torch.arange(2048, dtype=torch.long) % 2).unsqueeze(0),
        torch.device("cpu"),
    )

    assert loss > 0
    assert fw == 1 and bw == 1
    assert set(scores) == {"a", "b"}
    assert all(torch.isfinite(torch.tensor(value)) for value in scores.values())


def test_linear_collector_uses_module_response_matrix(monkeypatch):
    calls = {"matrix": 0}
    original = rse._module_candidate_response_matrix

    def counted(*args, **kwargs):
        calls["matrix"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(rse, "_module_candidate_response_matrix", counted)
    model = TinyHookModel()
    rse.collect_linear_scores_streaming(
        model,
        {"m": model.m},
        [transport("a", row=0), transport("b", row=1)],
        (torch.arange(2048, dtype=torch.long) % 2).unsqueeze(0),
        torch.device("cpu"),
    )

    assert calls["matrix"] == 1


def test_attach_linear_scores_ignores_old_fold_scores():
    candidate = transport("a", linear=(123.0, 456.0))
    attached = rse.attach_linear_scores([candidate], {"a": (-1.5, -2.5)})[0]

    assert attached.fold_linear == (-1.5, -2.5)
    assert attached.fold_lowrank_features == ((0.0,), (0.0,))


def test_choose_best_prefix_ties_on_smaller_k():
    rows = {
        f"{rse.RSE_LABEL_PREFIX}{k}": {"average_nll": 10.0, "segment_nll": [10.0, 10.0]}
        for k in rse.PREFIX_K
    }
    rows[f"{rse.RSE_LABEL_PREFIX}2"] = {"average_nll": 8.0, "segment_nll": [8.0, 8.0]}
    rows[f"{rse.RSE_LABEL_PREFIX}4"] = {"average_nll": 8.0, "segment_nll": [7.0, 9.0]}

    chosen = rse.choose_best_prefix(rows, rse.RSE_LABEL_PREFIX)

    assert chosen["K"] == 2
    assert chosen["label"] == "rse_k2"


def test_calibration_gate_is_strict_and_componentwise():
    rows = {
        rse.ANCHOR_LABEL: {"average_nll": 10.0, "segment_nll": [10.0, 10.0]},
        rse.LINEAR_LABEL: {"average_nll": 9.0, "segment_nll": [9.0, 9.0]},
        rse.OLD_PEX_LABEL: {"average_nll": 8.8, "segment_nll": [8.8, 8.8]},
        rse.SINGLETON_LABEL: {"average_nll": 8.9, "segment_nll": [8.9, 8.9]},
        "rse_k1": {"average_nll": 8.7, "segment_nll": [8.7, 8.7]},
        "stale_k1": {"average_nll": 8.75, "segment_nll": [8.75, 8.75]},
    }

    ok = rse.calibration_entry_gate(
        rse_choice={"label": "rse_k1", "K": 1, "average_nll": 8.7},
        stale_choice={"label": "stale_k1", "K": 1, "average_nll": 8.75},
        rows=rows,
        structure_ok=True,
        hash_ok=True,
    )
    assert ok["passed"] is True

    fail = rse.calibration_entry_gate(
        rse_choice={"label": "rse_k1", "K": 0, "average_nll": 8.7},
        stale_choice={"label": "stale_k1", "K": 1, "average_nll": 8.75},
        rows=rows,
        structure_ok=True,
        hash_ok=True,
    )
    assert fail["passed"] is False
    assert fail["checks"]["rse_k_positive"] is False


def fresh_artifact(anchor: str, candidates=None):
    candidates = candidates or [transport("a")]
    return {
        "protocol": rse.PROTOCOL,
        "anchor": anchor,
        "fresh_candidates": [candidate.to_dict() for candidate in candidates],
        "anchor_scores_by_id": {candidate.id: [0.0, 0.0] for candidate in candidates},
        "reached_scores_by_id": {candidate.id: [0.0, 0.0] for candidate in candidates},
    }


def make_selection_dir(
    tmp_path: Path,
    name: str,
    *,
    anchor="anchor",
    gate=True,
    candidates_path=None,
    old_pex_dir=None,
    fresh_candidates=None,
):
    path = tmp_path / name
    path.mkdir()
    candidates_path = candidates_path or write_json(tmp_path / f"{name}_candidates.json", {"candidates": [transport("a").to_dict()]})
    old_pex_dir = old_pex_dir or make_old_pex_dir(tmp_path, f"{name}_old")
    source_manifest = write_json(path / "source_manifest.json", {"source": name})
    input_manifest = write_json(path / "input_manifest.json", {"input": name})
    candidate_payload = fresh_artifact(anchor, fresh_candidates)
    candidate_artifact = write_json(path / "candidates.json", candidate_payload)
    frozen = {
        "protocol": rse.PROTOCOL,
        "anchor": anchor,
        **rse.source_hashes(),
        "source_manifest_path": str(source_manifest),
        "source_manifest_sha256": rse.sha256_file(source_manifest),
        "input_manifest_path": str(input_manifest),
        "input_manifest_sha256": rse.sha256_file(input_manifest),
        "pex_candidates_path": str(candidates_path),
        "pex_candidates_sha256": rse.sha256_file(candidates_path),
        "fresh_candidates_file_sha256": rse.sha256_file(candidate_artifact),
        "candidate_payload_sha256": rse.json_sha256(candidate_payload),
        "singleton_baseline_commitment": {"unit": name},
        "old_pex_selection_dir": str(old_pex_dir),
        "old_pex_binding": {
            "frozen_selection_sha256": rse.sha256_file(old_pex_dir / "frozen_selection.json"),
            "freeze_receipt_sha256": rse.sha256_file(old_pex_dir / "freeze_receipt.json"),
        },
        "expected_audit18_19_file_sha256": HEX_C,
        "expected_audit18_19_tensor_sha256": HEX_D,
        "calibration_entry_gate": {"passed": gate},
        "audit_inputs_loaded": False,
        "freeze_completed_before_audit": True,
        "selections": {
            rse.LINEAR_LABEL: {"transport_ids": ["a"]},
            rse.OLD_PEX_LABEL: {"transport_ids": ["a"]},
            "rse_k1": {"transport_ids": ["a"]},
            "stale_k1": {"transport_ids": ["a"]},
        },
        "chosen_label": "rse_k1",
        "stale_chosen_label": "stale_k1",
    }
    frozen_path = write_json(path / "frozen_selection.json", frozen)
    write_json(
        path / "freeze_receipt.json",
        {
            "frozen_selection_sha256": rse.sha256_file(frozen_path),
            "audit_inputs_loaded": False,
            "freeze_completed_before_audit": True,
        },
    )
    return path


def make_old_pex_dir(tmp_path: Path, name: str):
    path = tmp_path / name
    path.mkdir()
    frozen = {
        "chosen_label": "pex_k1",
        "selections": {"pex_k1": {"transport_ids": ["a"]}},
    }
    frozen_path = write_json(path / "frozen_selection.json", frozen)
    write_json(path / "freeze_receipt.json", {"frozen_selection_sha256": rse.sha256_file(frozen_path)})
    return path


def test_peer_gate_requires_both_calibration_pass_and_distinct_anchor(tmp_path):
    a = make_selection_dir(tmp_path, "a", anchor="anchor-a")
    b = make_selection_dir(tmp_path, "b", anchor="anchor-b")
    frozen, peer = rse.validate_peer_gate(a, b)
    assert frozen["anchor"] == "anchor-a"
    assert peer["anchor"] == "anchor-b"

    bad = make_selection_dir(tmp_path, "bad", anchor="anchor-c", gate=False)
    with pytest.raises(ValueError, match="peer model calibration gate failed"):
        rse.validate_peer_gate(a, bad)

    same = make_selection_dir(tmp_path, "same", anchor="anchor-a")
    with pytest.raises(ValueError, match="distinct anchors"):
        rse.validate_peer_gate(a, same)


def test_audit_preflight_rejects_before_audit_loader_or_model(tmp_path, monkeypatch):
    selection = make_selection_dir(tmp_path, "sel", anchor="anchor-a", gate=False)
    peer = make_selection_dir(tmp_path, "peer", anchor="anchor-b")
    source = write_json(tmp_path / "source.json", {"x": 1})
    manifest = write_json(tmp_path / "manifest.json", rse_manifest_payload(tmp_path, anchor="anchor-a"))
    candidates = write_json(tmp_path / "candidates.json", {"candidates": [transport("a").to_dict()]})
    calls = {"model": 0, "audit": 0}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(rse.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(rse, "load_checkpoint", lambda *a, **k: calls.__setitem__("model", calls["model"] + 1))
    monkeypatch.setattr(rse, "load_two_segment_inputs", lambda *a, **k: calls.__setitem__("audit", calls["audit"] + 1))

    with pytest.raises(ValueError, match="calibration gate failed"):
        rse.command_audit(
            Namespace(
                anchor="anchor-a",
                selection_dir=selection,
                peer_selection_dir=peer,
                input_manifest=manifest,
                audit_inputs=tmp_path / "audit.safetensors",
                source_manifest=source,
                pex_candidates=candidates,
                output=tmp_path / "audit_out",
                loader="transformers",
                gptq_backend="torch",
                max_cuda_memory_gib=None,
            )
        )

    assert calls == {"model": 0, "audit": 0}
    assert list((tmp_path / "audit_out").glob("failure_audit_*.json"))


def test_manifest_path_and_source_tamper_are_rejected(tmp_path):
    manifest = write_json(tmp_path / "manifest.json", rse_manifest_payload(tmp_path, anchor="anchor"))
    with pytest.raises(ValueError, match="path differs"):
        rse.validate_rse_input_manifest_and_paths(
            manifest,
            anchor="anchor",
            audit_inputs=tmp_path / "other.safetensors",
            verify_supplied_file_hash=False,
        )

    payload = rse_manifest_payload(tmp_path, anchor="anchor")
    payload["source_sha256"] = "0" * 64
    bad = write_json(tmp_path / "bad_manifest.json", payload)
    with pytest.raises(ValueError, match="preparer source hash mismatch"):
        rse.validate_rse_input_manifest_and_paths(bad, anchor="anchor", verify_supplied_file_hash=False)


def _patch_frozen(path: Path, **updates):
    frozen_path = path / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen.update(updates)
    write_json(frozen_path, frozen)
    receipt = json.loads((path / "freeze_receipt.json").read_text(encoding="utf-8"))
    receipt["frozen_selection_sha256"] = rse.sha256_file(frozen_path)
    write_json(path / "freeze_receipt.json", receipt)


def test_audit_source_and_tensor_tamper_are_rejected(tmp_path, monkeypatch):
    audit_file = tmp_path / "audit.safetensors"
    audit_file.write_bytes(b"audit-bytes")
    source = write_json(tmp_path / "source.json", {"x": 1})
    manifest = write_json(tmp_path / "manifest.json", rse_manifest_payload(tmp_path, anchor="anchor-a", audit_path=audit_file))
    candidates = write_json(tmp_path / "candidates.json", {"candidates": [transport("a").to_dict()]})
    selection = make_selection_dir(tmp_path, "sel", anchor="anchor-a", candidates_path=candidates)
    peer = make_selection_dir(tmp_path, "peer", anchor="anchor-b", candidates_path=candidates)
    _patch_frozen(
        selection,
        source_manifest_sha256=rse.sha256_file(source),
        input_manifest_sha256=rse.sha256_file(manifest),
        expected_audit18_19_file_sha256=rse.sha256_file(audit_file),
        expected_audit18_19_tensor_sha256=HEX_D,
    )

    bad_source = write_json(tmp_path / "bad_source.json", {"x": 2})
    with pytest.raises(ValueError, match="source manifest hash mismatch"):
        rse.audit_preflight(
            selection_dir=selection,
            peer_selection_dir=peer,
            input_manifest=manifest,
            source_manifest=bad_source,
            anchor="anchor-a",
            pex_candidates=candidates,
        )

    calls = {"model": 0, "audit": 0}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(rse.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(rse.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(rse, "load_committed_singleton_bank", lambda *a, **k: ({"singleton": torch.tensor([1])}, {"ok": True}))
    monkeypatch.setattr(rse, "load_checkpoint", lambda *a, **k: (calls.__setitem__("model", calls["model"] + 1) or torch.nn.Module(), None))
    monkeypatch.setattr(
        rse,
        "load_two_segment_inputs",
        lambda *a, **k: (calls.__setitem__("audit", calls["audit"] + 1) or torch.zeros((2, 2048), dtype=torch.long)),
    )
    monkeypatch.setattr(rse, "tensor_sha256", lambda _tensor: HEX_E)

    with pytest.raises(ValueError, match="tensor hash mismatch"):
        rse.command_audit(
            Namespace(
                anchor="anchor-a",
                selection_dir=selection,
                peer_selection_dir=peer,
                input_manifest=manifest,
                audit_inputs=audit_file,
                source_manifest=source,
                pex_candidates=candidates,
                output=tmp_path / "audit_tensor_tamper",
                loader="transformers",
                gptq_backend="torch",
                max_cuda_memory_gib=None,
            )
        )

    assert calls == {"model": 0, "audit": 1}


def test_fresh_and_old_candidate_banks_can_be_partly_disjoint_for_evaluation(monkeypatch):
    values = iter([100.0, 10.0, 11.0])
    monkeypatch.setattr(rse, "mean_nll_segments", lambda *a, **k: next(values))
    monkeypatch.setattr(rse, "apply_transport_selection", lambda *a, **k: ({}, [{"applied": True}]))
    monkeypatch.setattr(rse, "restore_transport_selection", lambda *a, **k: {"restored": True})
    fresh = [transport("fresh")]
    old = [transport("old", row=1, receiver_col=2, supplier_col=3)]
    bank = rse.merge_candidate_banks(fresh, old)

    rows, counts = rse.evaluate_unique_transport_sets(
        model=torch.nn.Module(),
        modules={"m": TinyHookModel().m},
        candidates_by_id=bank,
        selections={rse.LINEAR_LABEL: ["fresh"], rse.OLD_PEX_LABEL: ["old"]},
        segments=[torch.tensor([[0, 1]])],
        device=torch.device("cpu"),
    )

    assert set(bank) == {"fresh", "old"}
    assert rows[rse.LINEAR_LABEL]["segment_nll"] == [10.0]
    assert rows[rse.OLD_PEX_LABEL]["segment_nll"] == [11.0]
    assert counts["unique_policy_forward_passes"] == 2


def test_fresh_candidate_payload_tamper_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(rse, "load_committed_singleton_bank", lambda *a, **k: ({}, {"ok": True}))
    source = write_json(tmp_path / "source.json", {"x": 1})
    manifest = write_json(tmp_path / "manifest.json", rse_manifest_payload(tmp_path, anchor="anchor-a"))
    candidates = write_json(tmp_path / "old_candidates.json", {"candidates": [transport("a").to_dict()]})
    selection = make_selection_dir(tmp_path, "sel", anchor="anchor-a", candidates_path=candidates)
    peer = make_selection_dir(tmp_path, "peer", anchor="anchor-b", candidates_path=candidates)
    _patch_frozen(selection, source_manifest_sha256=rse.sha256_file(source), source_manifest_path=str(source), input_manifest_sha256=rse.sha256_file(manifest), input_manifest_path=str(manifest))
    payload = json.loads((selection / "candidates.json").read_text(encoding="utf-8"))
    payload["fresh_candidates"][0]["row"] = 123
    write_json(selection / "candidates.json", payload)

    with pytest.raises(ValueError, match="fresh candidates file hash mismatch"):
        rse.audit_preflight(
            selection_dir=selection,
            peer_selection_dir=peer,
            input_manifest=manifest,
            source_manifest=source,
            anchor="anchor-a",
            pex_candidates=candidates,
        )


def test_peer_singleton_artifact_tamper_blocks_preflight(tmp_path, monkeypatch):
    source = write_json(tmp_path / "source.json", {"x": 1})
    manifest = write_json(tmp_path / "manifest.json", rse_manifest_payload(tmp_path, anchor="anchor-a"))
    candidates = write_json(tmp_path / "old_candidates.json", {"candidates": [transport("a").to_dict()]})
    selection = make_selection_dir(tmp_path, "sel", anchor="anchor-a", candidates_path=candidates)
    peer = make_selection_dir(tmp_path, "peer", anchor="anchor-b", candidates_path=candidates)
    _patch_frozen(selection, source_manifest_sha256=rse.sha256_file(source), source_manifest_path=str(source), input_manifest_sha256=rse.sha256_file(manifest), input_manifest_path=str(manifest))
    calls = {"singleton": 0}

    def fake_singleton(frozen, *, source_manifest):
        calls["singleton"] += 1
        if frozen["anchor"] == "anchor-b":
            raise ValueError("committed singleton artifact hash changed")
        return {}, {"ok": True}

    monkeypatch.setattr(rse, "load_committed_singleton_bank", fake_singleton)

    with pytest.raises(ValueError, match="singleton artifact hash changed"):
        rse.audit_preflight(
            selection_dir=selection,
            peer_selection_dir=peer,
            input_manifest=manifest,
            source_manifest=source,
            anchor="anchor-a",
            pex_candidates=candidates,
        )
    assert calls["singleton"] == 2


def test_evaluate_unique_transport_sets_dedups_forward_counts(tmp_path, monkeypatch):
    del tmp_path
    values = iter([100.0, 10.0, 11.0])
    monkeypatch.setattr(rse, "mean_nll_segments", lambda *a, **k: next(values))
    monkeypatch.setattr(rse, "apply_transport_selection", lambda *a, **k: ({}, [{"applied": True}]))
    monkeypatch.setattr(rse, "restore_transport_selection", lambda *a, **k: {"restored": True})
    candidates = {"a": transport("a")}

    rows, counts = rse.evaluate_unique_transport_sets(
        model=torch.nn.Module(),
        modules={"m": TinyHookModel().m},
        candidates_by_id=candidates,
        selections={"x": ["a"], "y": ["a"]},
        segments=[torch.tensor([[0, 1]])],
        device=torch.device("cpu"),
    )

    assert rows["x"]["segment_nll"] == rows["y"]["segment_nll"] == [10.0]
    assert counts["anchor_forward_passes"] == 1
    assert counts["unique_policy_forward_passes"] == 1
    assert counts["logical_policy_forward_passes"] == 2
    assert counts["duplicate_labels"]


def test_write_failure_creates_auditable_artifact(tmp_path):
    path = rse.write_failure(tmp_path, stage="freeze", exc=RuntimeError("boom"))
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["stage"] == "freeze"
    assert "boom" in payload["error"]
    assert payload["full_evaluation_allowed"] is False


def test_audit_refuses_to_overwrite_evidence_before_any_access(tmp_path, monkeypatch):
    target = tmp_path / "existing-audit"
    target.mkdir()
    audit_path = target / "audit.json"
    audit_path.write_text('{"preserved": true}\n', encoding="utf-8")
    calls = {"gpu": 0, "preflight": 0, "audit": 0, "model": 0}

    def mark(name):
        def callback(*_args, **_kwargs):
            calls[name] += 1
            raise AssertionError(f"{name} must not be reached")

        return callback

    monkeypatch.setattr(rse, "require_exactly_one_visible_gpu", mark("gpu"))
    monkeypatch.setattr(rse, "audit_preflight", mark("preflight"))
    monkeypatch.setattr(rse, "sha256_file", mark("audit"))
    monkeypatch.setattr(rse, "load_checkpoint", mark("model"))

    with pytest.raises(FileExistsError, match="audit.json"):
        rse.command_audit(Namespace(output=target, selection_dir=tmp_path / "selection"))

    assert calls == {"gpu": 0, "preflight": 0, "audit": 0, "model": 0}
    assert json.loads(audit_path.read_text(encoding="utf-8")) == {"preserved": True}
