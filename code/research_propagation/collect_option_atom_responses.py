"""Collect legal code-atom option responses without materializing candidates."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file

from research_propagation.option_action_response import continuation_score
from research_propagation.probe_option_action_response import (
    build_layer_displacements, load_checkpoint, score_options_no_grad, sha256_file, validate_manifest,
)
from research_propagation.sparse_option_atoms import sparse_atom_responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("probe", "manifest", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    checked = validate_manifest(manifest)
    bank_summary = json.loads((args.probe / "summary.json").read_text())
    if checked["anchor"] != bank_summary["protocol"]["anchor"]:
        raise ValueError("bank and manifest anchor differ")
    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16,
                               device=device, gptq_backend="torch")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules()
               if name.startswith("model.layers.") and hasattr(module, "qweight")}
    bank_path = args.probe / "sparse_action_coordinates.safetensors"
    bank = load_file(str(bank_path))
    displacements = build_layer_displacements(modules, bank, checked["diagnostic_layers"], device=device)
    layout, size = [], 0
    for name, delta in displacements.items():
        indices = (delta.indices()[0] * delta.shape[1] + delta.indices()[1]).cpu()
        order = bank[name + ".indices"].argsort()
        if not torch.equal(indices, bank[name + ".indices"][order].long()):
            raise ValueError("coalesced displacement and bank coordinate order differ")
        layout.append({"module": name, "start": size, "stop": size + len(indices),
                       "indices": indices.tolist(), "directions": bank[name + ".directions"][order].tolist()})
        size += len(indices)
    preparation = time.perf_counter() - started
    current = {"response": None}
    handles = []

    def hook_for(entry):
        def forward_hook(module, inputs, output):
            if current["response"] is None:
                return
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient):
                _, values = sparse_atom_responses(inputs[0], gradient, displacements[entry["module"]])
                current["response"][entry["start"]:entry["stop"]] += values.detach().cpu().float()
                return gradient
            output.register_hook(backward)
        return forward_hook

    rows, responses, scores = [], [], []
    acquisition_started = time.perf_counter()
    try:
        for entry in layout:
            handles.append(modules[entry["module"]].register_forward_hook(hook_for(entry)))
        for doc in checked["documents"]:
            for option_index, option in enumerate(doc["encoded_options"]):
                current["response"] = torch.zeros(size)
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                score = continuation_score(logits, ids, option["context_tokens"],
                                           choice_characters=option["choice_characters"])
                score.backward()
                scores.append(float(score.detach().cpu()))
                responses.append(current["response"])
                rows.append({"id": doc["id"], "phase": doc["phase"], "option_index": option_index})
                current["response"] = None
                del logits, score
    finally:
        current["response"] = None
        for handle in handles:
            handle.remove()
    acquisition = time.perf_counter() - acquisition_started
    check_started = time.perf_counter()
    rescored = score_options_no_grad(model, checked["documents"], device)
    flat_rescore = [score for doc in rescored for score in doc["scores"]]
    drift = max(abs(a - b) for a, b in zip(scores, flat_rescore))
    response_tensor = torch.stack(responses)
    if not torch.isfinite(response_tensor).all() or not all(torch.isfinite(torch.tensor(scores))):
        raise ValueError("nonfinite responses or scores")
    save_file({"responses": response_tensor, "scores": torch.tensor(scores)}, str(args.output / "responses.safetensors"))
    result = {"protocol": {"manifest": str(args.manifest), "probe": str(args.probe), "anchor": checked["anchor"],
                           "manifest_sha256": sha256_file(args.manifest), "bank_sha256": sha256_file(bank_path),
                           "source_sha256": sha256_file(Path(__file__)), "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                           "atom_helper_sha256": sha256_file(Path(__file__).with_name("sparse_option_atoms.py")),
                           "labels_used": False, "candidate_materializations": 0, "checkpoint_exports": 0},
              "rows": rows, "layout": layout, "atom_count": size, "forward_count": len(rows) * 2,
              "backward_count": len(rows), "grad_no_grad_max_abs_drift": drift,
              "timing_seconds": {"preparation": preparation, "acquisition": acquisition,
                                 "rescore_and_save": time.perf_counter() - check_started,
                                 "total": time.perf_counter() - started},
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in ("rows", "layout")}, indent=2))


if __name__ == "__main__":
    main()
