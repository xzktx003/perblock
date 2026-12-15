"""Audit frozen code-atom selections with finite qweight interventions.

The script performs no selection.  It maps already-frozen global atom ids back
to sparse qweight coordinates, deduplicates identical selected coordinate sets
across rules, applies each unique set temporarily, scores the frozen option
manifest, and restores all qweights with verification.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from research_propagation.probe_option_action_response import (
    apply_sparse_layer_actions,
    module_layer,
    restore_qweights,
    score_options_no_grad,
    sha256_file,
    validate_manifest,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint


def _selection_ids(selection: dict[str, Any], *, expected_budget: int | None = 256) -> list[int]:
    raw = selection.get("global_ids")
    if not isinstance(raw, list):
        raise ValueError("selection must contain global_ids")
    ids = [int(value) for value in raw]
    if len(set(ids)) != len(ids):
        raise ValueError("selection global_ids must be unique")
    if any(value < 0 for value in ids):
        raise ValueError("selection global_ids must be nonnegative")
    if expected_budget is not None and len(ids) != expected_budget:
        raise ValueError(f"selection must contain exactly budget {expected_budget} ids")
    return ids


def validate_actual_code_counts(frozen: dict[str, Any]) -> dict[str, int]:
    """Validate explicit per-rule selected-code counts for variable-budget replay."""

    selections = frozen.get("selections")
    if not isinstance(selections, dict) or not selections:
        raise ValueError("frozen selection must contain selections")
    raw_counts = frozen.get("actual_code_counts")
    if not isinstance(raw_counts, dict):
        raise ValueError("variable budgets require frozen actual_code_counts")
    selection_keys = set(selections)
    count_keys = set(raw_counts)
    if count_keys != selection_keys:
        raise ValueError("actual_code_counts keys must exactly match selections")
    counts: dict[str, int] = {}
    for name, selection in selections.items():
        raw_count = raw_counts[name]
        if not isinstance(raw_count, int) or isinstance(raw_count, bool):
            raise ValueError("actual_code_counts values must be positive integers")
        if raw_count <= 0:
            raise ValueError("actual_code_counts values must be positive")
        ids = _selection_ids(selection, expected_budget=None)
        if raw_count != len(ids):
            raise ValueError(f"actual_code_counts[{name!r}] must equal unique global_ids length")
        counts[name] = raw_count
    return counts


def validate_sources(
    responses_dir: Path,
    selection_dir: Path,
    manifest_path: Path,
    metadata: dict[str, Any],
    frozen: dict[str, Any],
    *,
    expected_budget: int | None = 256,
    variable_budgets: bool = False,
) -> None:
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = sha256_file(manifest_path)
    response_path = responses_dir / "responses.safetensors"
    response_hash = sha256_file(response_path)
    frozen_hash = sha256_file(selection_dir / "frozen_selection.json")
    audit_path = selection_dir / "audit.json"
    if not audit_path.is_file():
        raise ValueError("selection audit.json is required for provenance")
    audit = json.loads(audit_path.read_text())
    if audit.get("frozen_selection_sha256") != frozen_hash:
        raise ValueError("selection audit frozen_selection_sha256 mismatch")
    if metadata.get("protocol", {}).get("manifest_sha256") != manifest_hash:
        raise ValueError("response metadata manifest hash mismatch")
    if metadata.get("protocol", {}).get("anchor") != manifest.get("protocol", {}).get("anchor"):
        raise ValueError("response metadata anchor does not match manifest anchor")
    if frozen.get("manifest_sha256") != manifest_hash:
        raise ValueError("frozen selection manifest hash mismatch")
    if frozen.get("response_sha256") != response_hash:
        raise ValueError("frozen selection response hash mismatch")
    if not variable_budgets and expected_budget is not None and int(frozen.get("budget", -1)) != expected_budget:
        raise ValueError(f"frozen selection budget must be {expected_budget}")
    selections = frozen.get("selections")
    if not isinstance(selections, dict) or not selections:
        raise ValueError("frozen selection must contain selections")
    if variable_budgets:
        validate_actual_code_counts(frozen)
    else:
        for selection in selections.values():
            _selection_ids(selection, expected_budget=expected_budget)


def validate_layout(layout: list[dict[str, Any]], atom_count: int | None = None) -> None:
    if not isinstance(layout, list) or not layout:
        raise ValueError("nonempty response layout required")
    cursor = 0
    seen_modules: set[str] = set()
    for entry in sorted(layout, key=lambda row: int(row["start"])):
        module = str(entry.get("module", ""))
        start, stop = int(entry.get("start", -1)), int(entry.get("stop", -1))
        indices = entry.get("indices")
        directions = entry.get("directions")
        if not module or module in seen_modules:
            raise ValueError("layout modules must be unique and nonempty")
        seen_modules.add(module)
        if start != cursor or stop < start:
            raise ValueError("layout global atom ranges must be contiguous without gaps or overlaps")
        if not isinstance(indices, list) or not isinstance(directions, list):
            raise ValueError("layout entries must contain indices and directions arrays")
        if stop - start != len(indices) or len(indices) != len(directions):
            raise ValueError("layout start/stop must match indices/directions lengths")
        if any(int(direction) not in (-1, 1) for direction in directions):
            raise ValueError("layout directions must be +/-1")
        cursor = stop
    if atom_count is not None and cursor != atom_count:
        raise ValueError("layout atom count does not match response tensor width")


def build_selected_bank(layout: list[dict[str, Any]], selected_ids: list[int]) -> dict[str, torch.Tensor]:
    """Map global atom ids to the sparse bank subset expected by apply helper."""

    validate_layout(layout)
    entries_by_module: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    sorted_layout = sorted(layout, key=lambda row: int(row["start"]))
    for global_id in selected_ids:
        match = None
        for entry in sorted_layout:
            start, stop = int(entry["start"]), int(entry["stop"])
            if start <= global_id < stop:
                match = entry
                offset = global_id - start
                break
        if match is None:
            raise ValueError(f"selected global atom id out of layout range: {global_id}")
        indices = match.get("indices")
        directions = match.get("directions")
        if not isinstance(indices, list) or not isinstance(directions, list) or len(indices) != len(directions):
            raise ValueError("layout entries must contain aligned indices and directions")
        if offset >= len(indices):
            raise ValueError("layout start/stop does not match coordinate arrays")
        entries_by_module[str(match["module"])].append((global_id, int(indices[offset]), int(directions[offset])))
    bank: dict[str, torch.Tensor] = {}
    for module, rows in entries_by_module.items():
        rows = sorted(rows, key=lambda row: row[0])
        coords = [row[1] for row in rows]
        if len(set(coords)) != len(coords):
            raise ValueError(f"duplicate selected sparse coordinates for {module}")
        dirs = [row[2] for row in rows]
        if any(direction not in (-1, 1) for direction in dirs):
            raise ValueError(f"invalid selected direction for {module}")
        bank[f"{module}.indices"] = torch.tensor(coords, dtype=torch.long)
        bank[f"{module}.directions"] = torch.tensor(dirs, dtype=torch.long)
    return bank


def deduplicate_selections(selections: dict[str, dict[str, Any]], *, expected_budget: int | None = 256) -> dict[str, Any]:
    unique: dict[tuple[int, ...], dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    for name in sorted(selections):
        ids = _selection_ids(selections[name], expected_budget=expected_budget)
        key = tuple(sorted(ids))
        if key not in unique:
            unique_name = f"unique_{len(unique)}"
            unique[key] = {"name": unique_name, "global_ids": list(key), "aliases": []}
        unique[key]["aliases"].append(name)
        aliases[name] = unique[key]["name"]
    return {"unique": list(unique.values()), "aliases": aliases}


def tensor_scores_by_document(metadata: dict[str, Any], tensor_scores: torch.Tensor, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = metadata.get("rows")
    if not isinstance(rows, list) or len(rows) != tensor_scores.numel():
        raise ValueError("response rows and score tensor length differ")
    index: dict[tuple[str, int], float] = {}
    for row, score in zip(rows, tensor_scores.tolist()):
        key = (str(row["id"]), int(row["option_index"]))
        if key in index:
            raise ValueError("duplicate response score row")
        index[key] = float(score)
    records = []
    for doc in documents:
        scores = []
        for option_index in range(len(doc["encoded_options"])):
            try:
                scores.append(index[(doc["id"], option_index)])
            except KeyError as exc:
                raise ValueError(f"missing response score for {doc['id']} option {option_index}") from exc
        records.append({"id": doc["id"], "phase": doc.get("phase", "unknown"), "scores": scores})
    return records


def scores_tensor(records: list[dict[str, Any]]) -> torch.Tensor:
    return torch.tensor([row["scores"] for row in records], dtype=torch.float64)


def selected_response_tensor(
    metadata: dict[str, Any],
    responses: torch.Tensor,
    documents: list[dict[str, Any]],
    selected_ids: list[int],
) -> torch.Tensor:
    if responses.ndim != 2:
        raise ValueError("responses tensor must have shape [rows, atoms]")
    rows = metadata.get("rows")
    if not isinstance(rows, list) or len(rows) != responses.shape[0]:
        raise ValueError("response rows and response tensor length differ")
    if any(atom < 0 or atom >= responses.shape[1] for atom in selected_ids):
        raise ValueError("selected response atom out of range")
    index: dict[tuple[str, int], int] = {}
    for i, row in enumerate(rows):
        index[(str(row["id"]), int(row["option_index"]))] = i
    result = torch.zeros((len(documents), max(len(doc["encoded_options"]) for doc in documents)), dtype=torch.float64)
    for doc_i, doc in enumerate(documents):
        for option_index in range(len(doc["encoded_options"])):
            row_i = index[(doc["id"], option_index)]
            result[doc_i, option_index] = responses[row_i, selected_ids].double().sum()
    return result


def phase_metrics(score_matrix: torch.Tensor, documents: list[dict[str, Any]], anchor_score_matrix: torch.Tensor | None = None) -> dict[str, Any]:
    if not torch.isfinite(score_matrix).all() or (anchor_score_matrix is not None and not torch.isfinite(anchor_score_matrix).all()):
        raise ValueError("finite score matrices required for metrics")
    gold = torch.tensor([int(doc["gold_index"]) for doc in documents], dtype=torch.long)
    prediction = score_matrix.argmax(1)
    correct_mask = prediction == gold
    result = {
        "ce": float(F.cross_entropy(score_matrix.double(), gold, reduction="mean")),
        "correct": int(correct_mask.sum()),
        "total": int(gold.numel()),
        "accuracy": float(correct_mask.double().mean()),
    }
    if anchor_score_matrix is not None:
        anchor_correct = anchor_score_matrix.argmax(1) == gold
        result["harmful_vs_anchor"] = int((anchor_correct & ~correct_mask).sum())
        result["beneficial_vs_anchor"] = int((~anchor_correct & correct_mask).sum())
    return result


def split_phase_metrics(score_matrix: torch.Tensor, documents: list[dict[str, Any]], anchor_score_matrix: torch.Tensor | None = None) -> dict[str, Any]:
    phases = sorted({str(doc.get("phase", "unknown")) for doc in documents})
    result = {"all": phase_metrics(score_matrix, documents, anchor_score_matrix)}
    for phase in phases:
        indices = [i for i, doc in enumerate(documents) if str(doc.get("phase", "unknown")) == phase]
        result[phase] = phase_metrics(
            score_matrix[indices],
            [documents[i] for i in indices],
            None if anchor_score_matrix is None else anchor_score_matrix[indices],
        )
    return result


def apply_selection_actions(
    modules: dict[str, torch.nn.Module],
    bank: dict[str, torch.Tensor],
    *,
    expected_group_size: int = 128,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    originals: dict[str, torch.Tensor] = {}
    checks: list[dict[str, Any]] = []
    selected_modules = {key[:-8] for key in bank if key.endswith(".indices")}
    layers = sorted({module_layer(name) for name in selected_modules})
    try:
        for layer in layers:
            layer_modules = {name: modules[name] for name in selected_modules if module_layer(name) == layer}
            layer_originals = apply_sparse_layer_actions(layer_modules, bank, layer, expected_group_size=expected_group_size)
            originals.update(layer_originals)
            checks.append({"layer": layer, "qweight_tensors_edited": len(layer_originals), "applied": True})
        return originals, checks
    except Exception:
        restore_qweights(modules, originals)
        raise


def restore_selection_actions(modules: dict[str, torch.nn.Module], originals: dict[str, torch.Tensor]) -> dict[str, Any]:
    restored = restore_qweights(modules, originals)
    return {"qweight_tensors_restored": restored, "verified_equal": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    metadata = json.loads((args.responses / "summary.json").read_text())
    frozen = json.loads((args.selection / "frozen_selection.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    checked = validate_manifest(manifest)
    validate_sources(args.responses, args.selection, args.manifest, metadata, frozen, expected_budget=256)
    tensors = load_file(str(args.responses / "responses.safetensors"))
    if "responses" not in tensors or "scores" not in tensors:
        raise ValueError("responses.safetensors must contain responses and scores")
    validate_layout(metadata.get("layout"), atom_count=int(tensors["responses"].shape[1]))
    response_score_records = tensor_scores_by_document(metadata, tensors["scores"], checked["documents"])
    dedup = deduplicate_selections(frozen["selections"], expected_budget=256)

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    prep_seconds = time.perf_counter() - started

    anchor_started = time.perf_counter()
    anchor_records = score_options_no_grad(model, checked["documents"], device)
    anchor_scores = scores_tensor(anchor_records)
    response_old_scores = scores_tensor(response_score_records)
    old_score_drift = float((anchor_scores - response_old_scores).abs().max())
    if old_score_drift != 0:
        raise ValueError("response tensor scores differ from independent anchor rescore")
    anchor_seconds = time.perf_counter() - anchor_started

    interventions = []
    unique_results: dict[str, Any] = {}
    intervention_forwards = 0
    intervention_started = time.perf_counter()
    for item in dedup["unique"]:
        unique_name = item["name"]
        selected_ids = item["global_ids"]
        bank = build_selected_bank(metadata["layout"], selected_ids)
        predicted_scores = anchor_scores + selected_response_tensor(metadata, tensors["responses"], checked["documents"], selected_ids)
        originals: dict[str, torch.Tensor] = {}
        apply_checks: list[dict[str, Any]] = []
        try:
            originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=128)
            actual_records = score_options_no_grad(model, checked["documents"], device)
            intervention_forwards += sum(len(doc["encoded_options"]) for doc in checked["documents"])
        finally:
            restore_check = restore_selection_actions(modules, originals)
        actual_scores = scores_tensor(actual_records)
        full_scores = []
        for i, doc in enumerate(checked["documents"]):
            full_scores.append({
                "id": doc["id"],
                "phase": doc.get("phase", "unknown"),
                "anchor": [float(x) for x in anchor_scores[i]],
                "predicted_response": [float(x) for x in predicted_scores[i]],
                "actual": [float(x) for x in actual_scores[i]],
            })
        unique_results[unique_name] = {
            "aliases": item["aliases"],
            "selected_global_ids": selected_ids,
            "selected_modules": sorted({key[:-8] for key in bank if key.endswith(".indices")}),
            "selected_coordinate_count": int(sum(value.numel() for key, value in bank.items() if key.endswith(".indices"))),
            "apply_checks": apply_checks,
            "restore_check": restore_check,
            "predicted_metrics": split_phase_metrics(predicted_scores, checked["documents"], anchor_scores),
            "actual_metrics": split_phase_metrics(actual_scores, checked["documents"], anchor_scores),
            "full_scores": full_scores,
        }
        interventions.append({"unique": unique_name, "aliases": item["aliases"], "actual_eval_deduplicated": True})
    intervention_seconds = time.perf_counter() - intervention_started

    summary = {
        "protocol": {
            "manifest": str(args.manifest),
            "responses": str(args.responses),
            "selection": str(args.selection),
            "anchor": checked["anchor"],
            "manifest_sha256": sha256_file(args.manifest),
            "responses_safetensors_sha256": sha256_file(args.responses / "responses.safetensors"),
            "frozen_selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
            "source_sha256": sha256_file(Path(__file__)),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "selection_inside_audit": False,
            "checkpoint_exports": 0,
        },
        "anchor_metrics": split_phase_metrics(anchor_scores, checked["documents"]),
        "response_old_score_max_abs_drift": old_score_drift,
        "aliases": dedup["aliases"],
        "interventions": interventions,
        "unique_results": unique_results,
        "counts": {
            "selection_aliases": len(frozen["selections"]),
            "unique_interventions": len(dedup["unique"]),
            "anchor_forward_passes": sum(len(doc["encoded_options"]) for doc in checked["documents"]),
            "intervention_forward_passes": intervention_forwards,
            "temporary_qweight_tensors_restored": sum(row["restore_check"]["qweight_tensors_restored"] for row in unique_results.values()),
            "checkpoint_exports": 0,
        },
        "timing_seconds": {
            "preparation": prep_seconds,
            "anchor_rescore": anchor_seconds,
            "interventions": intervention_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "finite-step option audit of frozen selections only; no selection or checkpoint export",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("unique_results",)}, indent=2))


if __name__ == "__main__":
    main()
