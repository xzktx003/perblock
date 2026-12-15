"""Probe option-margin responses to frozen sparse qweight actions.

This runner is diagnostic only.  It first predicts option-score responses from
one backward pass per frozen multiple-choice option, then audits the same six
diagnostic layers by temporarily applying their legal sparse code edits and
restoring the anchor qweights.  It does not select actions, export checkpoints,
or run full lm_eval.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from safetensors.torch import load_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.option_action_response import continuation_score, sparse_linear_response
from research_propagation.select_counterfactual_blocks import load_checkpoint


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_layer(name: str) -> int:
    parts = name.split(".")
    if len(parts) < 3 or parts[0] != "model" or parts[1] != "layers":
        raise ValueError(f"cannot parse decoder layer from module name {name!r}")
    return int(parts[2])


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    protocol = manifest.get("protocol")
    if not isinstance(protocol, dict) or not protocol.get("anchor"):
        raise ValueError("manifest protocol.anchor is required")
    if protocol.get("task") != "arc_challenge":
        raise ValueError("only the frozen ARC-Challenge option manifest is supported")
    layers = manifest.get("diagnostic_layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("manifest diagnostic_layers must be a nonempty list")
    diagnostic_layers = [int(layer) for layer in layers]
    if len(set(diagnostic_layers)) != len(diagnostic_layers):
        raise ValueError("diagnostic_layers must be unique")
    if any(layer < 0 for layer in diagnostic_layers):
        raise ValueError("diagnostic_layers must be nonnegative")
    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("manifest documents must be a nonempty list")
    seen_ids: set[str] = set()
    max_context = int(protocol.get("max_context", 2048))
    for doc_index, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise ValueError(f"document {doc_index} must be an object")
        doc_id = str(doc.get("id", ""))
        if not doc_id or doc_id in seen_ids:
            raise ValueError("documents must have unique nonempty ids")
        seen_ids.add(doc_id)
        choices = doc.get("choices")
        encoded = doc.get("encoded_options")
        if not isinstance(choices, list) or len(choices) < 2:
            raise ValueError(f"document {doc_id} needs at least two choices")
        if not isinstance(encoded, list) or len(encoded) != len(choices):
            raise ValueError(f"document {doc_id} encoded_options/choices mismatch")
        gold = int(doc.get("gold_index", -1))
        if gold < 0 or gold >= len(choices):
            raise ValueError(f"document {doc_id} gold_index out of range")
        for option_index, option in enumerate(encoded):
            ids = option.get("input_ids")
            context_tokens = int(option.get("context_tokens", -1))
            choice_characters = int(option.get("choice_characters", -1))
            if not isinstance(ids, list) or not all(isinstance(x, int) for x in ids):
                raise ValueError(f"document {doc_id} option {option_index} has invalid input_ids")
            if len(ids) > max_context:
                raise ValueError(f"document {doc_id} option {option_index} exceeds max_context")
            if not 1 <= context_tokens < len(ids):
                raise ValueError(f"document {doc_id} option {option_index} has invalid context_tokens")
            if choice_characters <= 0:
                raise ValueError(f"document {doc_id} option {option_index} has invalid choice_characters")
    return {"anchor": str(protocol["anchor"]), "diagnostic_layers": diagnostic_layers, "documents": documents}


def validate_quant_module(module: torch.nn.Module, *, expected_group_size: int = 128) -> None:
    if getattr(module, "bits", None) != 3 or getattr(module, "group_size", None) != expected_group_size:
        raise ValueError("only W3/G128 sparse qweight actions are supported")
    if hasattr(module, "g_idx"):
        expected = torch.arange(module.infeatures) // expected_group_size
        if not torch.equal(module.g_idx.detach().cpu().long(), expected):
            raise ValueError("unsupported nonstandard group mapping")
    if module.infeatures % expected_group_size != 0:
        raise ValueError("input width must be divisible by group size")


def sparse_action_displacement(
    module: torch.nn.Module,
    indices: torch.Tensor,
    directions: torch.Tensor,
    *,
    expected_group_size: int = 128,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return the actual bf16 dequantized sparse ΔW for a module action bank."""

    validate_quant_module(module, expected_group_size=expected_group_size)
    index = indices.detach().cpu().long().flatten()
    move = directions.detach().cpu().long().flatten()
    if index.numel() != move.numel() or index.numel() == 0:
        raise ValueError("sparse action indices/directions must be nonempty and aligned")
    if index.unique().numel() != index.numel():
        raise ValueError("duplicate sparse action coordinates are not allowed")
    if not ((move == 1) | (move == -1)).all():
        raise ValueError("sparse action directions must be +/-1")
    if int(index.min()) < 0 or int(index.max()) >= module.outfeatures * module.infeatures:
        raise ValueError("sparse action index out of range")
    codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
    if tuple(codes.shape) != (module.outfeatures, module.infeatures):
        raise ValueError("qweight code shape does not match module features")
    rows = torch.div(index, module.infeatures, rounding_mode="floor")
    cols = index.remainder(module.infeatures)
    zeros = _unpack_zero_codes(module.qzeros.detach().cpu(), bits=3, out_features=module.outfeatures).t().long() + 1
    scales = module.scales.detach().cpu().float().t()
    groups = torch.div(cols, expected_group_size, rounding_mode="floor")
    current = codes[rows, cols]
    edited = current + move
    if not ((edited >= 0) & (edited <= 7)).all():
        raise ValueError("sparse action would move a code outside the W3 range")
    old = (scales[rows, groups] * (current.float() - zeros[rows, groups].float())).to(torch.bfloat16).float()
    new = (scales[rows, groups] * (edited.float() - zeros[rows, groups].float())).to(torch.bfloat16).float()
    return torch.sparse_coo_tensor(
        torch.stack([rows, cols]).to(device),
        (new - old).to(device),
        size=(module.outfeatures, module.infeatures),
        device=device,
    ).coalesce()


def build_layer_displacements(
    modules: dict[str, torch.nn.Module],
    bank: dict[str, torch.Tensor],
    diagnostic_layers: list[int],
    *,
    device: torch.device,
    expected_group_size: int = 128,
) -> dict[str, torch.Tensor]:
    layer_set = set(diagnostic_layers)
    depth = max(module_layer(name) for name in modules) + 1 if modules else 0
    bad_layers = [layer for layer in diagnostic_layers if layer >= depth]
    if bad_layers:
        raise ValueError(f"diagnostic layer out of range for model depth {depth}: {bad_layers}")
    directions: dict[str, torch.Tensor] = {}
    for name, module in modules.items():
        if module_layer(name) not in layer_set:
            continue
        index_key = f"{name}.indices"
        direction_key = f"{name}.directions"
        if index_key not in bank or direction_key not in bank:
            raise ValueError(f"bank is missing sparse action tensors for {name}")
        directions[name] = sparse_action_displacement(
            module,
            bank[index_key],
            bank[direction_key],
            expected_group_size=expected_group_size,
            device=device,
        )
    present_layers = {module_layer(name) for name in directions}
    missing = sorted(set(diagnostic_layers) - present_layers)
    if missing:
        raise ValueError(f"bank/model contain no qweight modules for diagnostic layers {missing}")
    return directions


def apply_sparse_layer_actions(
    modules: dict[str, torch.nn.Module],
    bank: dict[str, torch.Tensor],
    layer: int,
    *,
    expected_group_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Temporarily apply one layer of sparse code edits and return originals."""

    originals: dict[str, torch.Tensor] = {}
    try:
        for name, module in modules.items():
            if module_layer(name) != layer:
                continue
            validate_quant_module(module, expected_group_size=expected_group_size)
            index = bank[f"{name}.indices"].detach().cpu().long().flatten()
            move = bank[f"{name}.directions"].detach().cpu().long().flatten()
            # Reuse displacement validation for duplicate/range/legal checks.
            sparse_action_displacement(module, index, move, expected_group_size=expected_group_size)
            codes = unpack_weight_codes(module.qweight.detach().cpu()).long()
            flat = codes.flatten().clone()
            flat[index] += move
            originals[name] = module.qweight.detach().cpu().clone()
            with torch.no_grad():
                module.qweight.copy_(pack_weight_codes(flat.reshape(codes.shape)).to(module.qweight.device))
        if not originals:
            raise ValueError(f"no qweight module was edited for layer {layer}")
        return originals
    except Exception:
        restore_qweights(modules, originals)
        raise


def restore_qweights(modules: dict[str, torch.nn.Module], originals: dict[str, torch.Tensor]) -> int:
    with torch.no_grad():
        for name, tensor in originals.items():
            modules[name].qweight.copy_(tensor.to(modules[name].qweight.device))
            if not torch.equal(modules[name].qweight.detach().cpu(), tensor):
                raise RuntimeError(f"qweight restoration verification failed for {name}")
    return len(originals)


def count_layer_sparse_actions(modules: dict[str, torch.nn.Module], bank: dict[str, torch.Tensor], layer: int) -> int:
    return int(sum(bank[f"{name}.indices"].numel() for name in modules if module_layer(name) == layer))


def winner_and_margin_changes(anchor_scores: list[float], option_deltas: list[float]) -> dict[str, Any]:
    scores = torch.tensor(anchor_scores, dtype=torch.float64)
    deltas = torch.tensor(option_deltas, dtype=torch.float64)
    if scores.ndim != 1 or deltas.ndim != 1 or scores.numel() < 2 or scores.numel() != deltas.numel():
        raise ValueError("anchor scores and option deltas must be matching one-dimensional option vectors")
    if not torch.isfinite(scores).all() or not torch.isfinite(deltas).all():
        raise ValueError("finite anchor scores and option deltas required")
    winner = int(scores.argmax())
    competitors = [index for index in range(scores.numel()) if index != winner]
    margins = scores[winner] - scores[competitors]
    if not bool((margins > 0).all()):
        raise ValueError("anchor tie has no strictly positive all-competitor margin")
    changes = deltas[winner] - deltas[competitors]
    return {
        "anchor_winner": winner,
        "competitors": competitors,
        "anchor_margins": [float(x) for x in margins],
        "margin_changes": [float(x) for x in changes],
        "post_margins": [float(x) for x in margins + changes],
        "flips": [bool(x <= 0) for x in margins + changes],
    }


def aggregate_margin_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    abs_pred, abs_zero, signs, pred_flips, actual_flips = [], [], [], [], []
    for row in rows:
        for predicted, actual, pflip, aflip in zip(
            row["predicted_margin_changes"],
            row["actual_margin_changes"],
            row["predicted_flips"],
            row["actual_flips"],
        ):
            abs_pred.append(abs(predicted - actual))
            abs_zero.append(abs(actual))
            if predicted != 0 and actual != 0:
                signs.append((predicted > 0) == (actual > 0))
            pred_flips.append(bool(pflip))
            actual_flips.append(bool(aflip))
    return {
        "count": len(abs_pred),
        "mae_predicted": float(sum(abs_pred) / len(abs_pred)),
        "mae_zero_response": float(sum(abs_zero) / len(abs_zero)),
        "sign_agreement": None if not signs else float(sum(signs) / len(signs)),
        "sign_count": len(signs),
        "predicted_flip_count": int(sum(pred_flips)),
        "actual_flip_count": int(sum(actual_flips)),
        "flip_match_rate": float(sum(p == a for p, a in zip(pred_flips, actual_flips)) / len(pred_flips)),
    }


def summarize_audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_layer_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        layer = str(row["layer"])
        phase = str(row.get("phase", "unknown"))
        by_layer[layer].append(row)
        by_phase[phase].append(row)
        by_layer_phase[f"{layer}:{phase}"].append(row)
    return {
        "all": aggregate_margin_metrics(rows),
        "by_layer": {key: aggregate_margin_metrics(value) for key, value in sorted(by_layer.items(), key=lambda item: int(item[0]))},
        "by_phase": {key: aggregate_margin_metrics(value) for key, value in sorted(by_phase.items())},
        "by_layer_phase": {key: aggregate_margin_metrics(value) for key, value in sorted(by_layer_phase.items())},
    }


def score_options_no_grad(model: torch.nn.Module, documents: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    records = []
    with torch.no_grad():
        for doc in documents:
            scores = []
            for option in doc["encoded_options"]:
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                score = continuation_score(
                    logits,
                    ids,
                    int(option["context_tokens"]),
                    choice_characters=int(option["choice_characters"]),
                )
                scores.append(float(score.detach().cpu()))
            records.append({"id": doc["id"], "phase": doc.get("phase", "unknown"), "scores": scores})
    return records


def predict_option_responses(
    model: torch.nn.Module,
    modules: dict[str, torch.nn.Module],
    displacements: dict[str, torch.Tensor],
    documents: list[dict[str, Any]],
    diagnostic_layers: list[int],
    device: torch.device,
) -> tuple[list[dict[str, Any]], int, int]:
    layer_positions = {layer: pos for pos, layer in enumerate(diagnostic_layers)}
    current = {"responses": None}
    handles = []

    def hook_for(name: str):
        layer = module_layer(name)

        def hook(_module, inp, output):
            if current["responses"] is None:
                return
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient):
                current["responses"][layer_positions[layer]] += float(
                    sparse_linear_response(inp[0], gradient, displacements[name]).detach().cpu()
                )
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in modules.items():
            if name in displacements:
                handles.append(module.register_forward_hook(hook_for(name)))
        records = []
        forward_count = backward_count = 0
        for doc in documents:
            option_records = []
            for option in doc["encoded_options"]:
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                responses = torch.zeros(len(diagnostic_layers), dtype=torch.float64)
                current["responses"] = responses
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                forward_count += 1
                score = continuation_score(
                    logits,
                    ids,
                    int(option["context_tokens"]),
                    choice_characters=int(option["choice_characters"]),
                )
                score.backward()
                backward_count += 1
                option_records.append({
                    "score": float(score.detach().cpu()),
                    "predicted_layer_score_deltas": [float(x) for x in responses],
                })
                current["responses"] = None
                del logits, score
            records.append({"id": doc["id"], "phase": doc.get("phase", "unknown"), "options": option_records})
        return records, forward_count, backward_count
    finally:
        current["responses"] = None
        for handle in handles:
            handle.remove()


def make_prediction_payload(predicted: list[dict[str, Any]], anchor_no_grad: list[dict[str, Any]], diagnostic_layers: list[int]) -> dict[str, Any]:
    rows = []
    anchor_by_id = {row["id"]: row for row in anchor_no_grad}
    for doc_pred in predicted:
        anchor_scores = anchor_by_id[doc_pred["id"]]["scores"]
        grad_scores = [option["score"] for option in doc_pred["options"]]
        per_layer = []
        for pos, layer in enumerate(diagnostic_layers):
            deltas = [option["predicted_layer_score_deltas"][pos] for option in doc_pred["options"]]
            margins = winner_and_margin_changes(anchor_scores, deltas)
            per_layer.append({
                "layer": layer,
                "predicted_score_deltas": deltas,
                "predicted_margin_changes": margins["margin_changes"],
                "predicted_post_margins": margins["post_margins"],
                "predicted_flips": margins["flips"],
            })
        rows.append({
            "id": doc_pred["id"],
            "phase": doc_pred.get("phase", "unknown"),
            "anchor_scores_grad_forward": grad_scores,
            "anchor_scores_no_grad": anchor_scores,
            "grad_minus_no_grad_score_drift": [g - a for g, a in zip(grad_scores, anchor_scores)],
            "layers": per_layer,
        })
    return {"diagnostic_layers": diagnostic_layers, "documents": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True, help="Sparse acquisition bank directory")
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen option manifest JSON")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("one visible GPU required")
    started = time.perf_counter()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    checked = validate_manifest(manifest)
    diagnostic_layers = checked["diagnostic_layers"]
    documents = checked["documents"]
    bank_path = args.probe / "sparse_action_coordinates.safetensors"
    if not bank_path.is_file():
        raise FileNotFoundError(bank_path)
    bank_summary_path = args.probe / "summary.json"
    bank_summary = json.loads(bank_summary_path.read_text()) if bank_summary_path.is_file() else {}
    bank_anchor = bank_summary.get("protocol", {}).get("anchor")
    if bank_anchor and str(bank_anchor) != checked["anchor"]:
        raise ValueError("manifest anchor does not match sparse action bank anchor")
    protocol = {
        "anchor": checked["anchor"],
        "task": manifest["protocol"]["task"],
        "manifest": str(args.manifest),
        "probe": str(args.probe),
        "diagnostic_layers": diagnostic_layers,
        "documents": len(documents),
        "loader": "transformers",
        "dtype": "bfloat16",
        "device": "cuda:0",
        "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "no_selection_or_checkpoint_export": True,
        "scoring_encoding_checked": True,
        "hflm_numerical_equality": "pending; this diagnostic uses frozen TemplateLM encodings but does not run HFLM",
        "hashes": {
            "manifest_sha256": sha256_file(args.manifest),
            "bank_sha256": sha256_file(bank_path),
            "probe_option_action_response_py_sha256": sha256_file(Path(__file__)),
            "option_action_response_py_sha256": sha256_file(Path(__file__).with_name("option_action_response.py")),
        },
        "frozen_at_unix": time.time(),
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    bank = load_file(str(bank_path))
    displacements = build_layer_displacements(modules, bank, diagnostic_layers, device=device)
    prep_seconds = time.perf_counter() - started

    acquisition_started = time.perf_counter()
    predicted, grad_forwards, backwards = predict_option_responses(model, modules, displacements, documents, diagnostic_layers, device)
    anchor_no_grad = score_options_no_grad(model, documents, device)
    no_grad_anchor_forwards = sum(len(doc["encoded_options"]) for doc in documents)
    prediction_payload = make_prediction_payload(predicted, anchor_no_grad, diagnostic_layers)
    (args.output / "predictions_before_intervention.json").write_text(
        json.dumps(prediction_payload, indent=2), encoding="utf-8"
    )
    acquisition_seconds = time.perf_counter() - acquisition_started

    audit_started = time.perf_counter()
    anchor_by_id = {row["id"]: row for row in anchor_no_grad}
    predicted_by_id = {row["id"]: row for row in prediction_payload["documents"]}
    audit_rows = []
    restoration_checks = []
    actual_forward_count = 0
    temporary_qweight_tensors_edited = 0
    temporary_sparse_codes_edited = 0
    for layer in diagnostic_layers:
        originals: dict[str, torch.Tensor] = {}
        try:
            originals = apply_sparse_layer_actions(modules, bank, layer)
            temporary_qweight_tensors_edited += len(originals)
            temporary_sparse_codes_edited += count_layer_sparse_actions(modules, bank, layer)
            actual_scores = score_options_no_grad(model, documents, device)
            actual_forward_count += sum(len(doc["encoded_options"]) for doc in documents)
        finally:
            restored = restore_qweights(modules, originals)
            restoration_checks.append({"layer": layer, "qweight_tensors_restored": restored, "verified_equal": True})
        for actual in actual_scores:
            anchor_scores = anchor_by_id[actual["id"]]["scores"]
            actual_deltas = [a - b for a, b in zip(actual["scores"], anchor_scores)]
            actual_margins = winner_and_margin_changes(anchor_scores, actual_deltas)
            layer_prediction = next(row for row in predicted_by_id[actual["id"]]["layers"] if row["layer"] == layer)
            audit_rows.append({
                "id": actual["id"],
                "phase": actual.get("phase", "unknown"),
                "layer": layer,
                "anchor_scores_no_grad": anchor_scores,
                "actual_scores": actual["scores"],
                "actual_minus_anchor_score_deltas": actual_deltas,
                "anchor_winner": actual_margins["anchor_winner"],
                "competitors": actual_margins["competitors"],
                "anchor_margins": actual_margins["anchor_margins"],
                "predicted_margin_changes": layer_prediction["predicted_margin_changes"],
                "actual_margin_changes": actual_margins["margin_changes"],
                "predicted_flips": layer_prediction["predicted_flips"],
                "actual_flips": actual_margins["flips"],
            })
    audit_seconds = time.perf_counter() - audit_started
    summary = {
        "protocol": protocol,
        "timing_seconds": {
            "preparation": prep_seconds,
            "acquisition_prediction": acquisition_seconds,
            "audit": audit_seconds,
            "total": time.perf_counter() - started,
        },
        "counts": {
            "gradient_forward_passes": grad_forwards,
            "backward_passes": backwards,
            "anchor_no_grad_forward_passes": no_grad_anchor_forwards,
            "actual_intervention_forward_passes": actual_forward_count,
            "acquisition_candidate_blocks_materialized": 0,
            "diagnostic_layer_interventions": len(diagnostic_layers),
            "temporary_qweight_tensors_edited": temporary_qweight_tensors_edited,
            "temporary_sparse_codes_edited": temporary_sparse_codes_edited,
            "checkpoint_exports": 0,
        },
        "restoration_checks": restoration_checks,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "anchor_rescore_drift": {
            "max_abs_grad_minus_no_grad": max(
                abs(x)
                for row in prediction_payload["documents"]
                for x in row["grad_minus_no_grad_score_drift"]
            ),
            "documents": [
                {
                    "id": row["id"],
                    "phase": row["phase"],
                    "grad_minus_no_grad_score_drift": row["grad_minus_no_grad_score_drift"],
                }
                for row in prediction_payload["documents"]
            ],
        },
        "metrics": summarize_audit_rows(audit_rows),
        "audit_rows": audit_rows,
        "scope": "six-layer mechanism diagnostic only; no action selection, acceptance threshold, checkpoint export, or SOTA claim",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("audit_rows", "protocol")}, indent=2))


if __name__ == "__main__":
    main()
