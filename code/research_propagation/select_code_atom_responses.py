"""Freeze three budget-matched code selections before response-only audit."""
import argparse
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

from research_propagation.probe_option_action_response import sha256_file
from research_propagation.sparse_option_atoms import (
    static_initial_gradient_topk, matched_diagonal_quadratic_topk,
    sequential_greedy_exact_ce, option_cross_entropy,
)


def phase_tensors(metadata, tensors, manifest, phase):
    docs = [doc for doc in manifest["documents"] if doc["phase"] == phase]
    if not docs or len({doc["id"] for doc in manifest["documents"]}) != len(manifest["documents"]):
        raise ValueError("nonempty disjoint document phases required")
    index = {}
    for i, row in enumerate(metadata["rows"]):
        key = (row["id"], row["option_index"])
        if key in index:
            raise ValueError("duplicate option response row")
        index[key] = (i, row["phase"])
    rows = []
    for doc in docs:
        if len(doc["choices"]) != 4:
            raise ValueError("this frozen diagnostic requires four options")
        for option in range(4):
            i, row_phase = index[(doc["id"], option)]
            if row_phase != phase:
                raise ValueError("response and manifest phase mismatch")
            rows.append(i)
    return (tensors["scores"][rows].reshape(len(docs), 4).double(),
            tensors["responses"][rows].reshape(len(docs), 4, -1).double(),
            torch.tensor([doc["gold_index"] for doc in docs]), [doc["id"] for doc in docs])


def metrics(scores, responses, gold, selected):
    post = scores + responses[:, :, selected].sum(-1)
    anchor, winner = scores.argmax(1), post.argmax(1)
    return {"anchor_ce": option_cross_entropy(scores, gold), "predicted_ce": option_cross_entropy(post, gold),
            "anchor_correct": int((anchor == gold).sum()), "predicted_correct": int((winner == gold).sum()),
            "harmful": int(((anchor == gold) & (winner != gold)).sum()),
            "beneficial": int(((anchor != gold) & (winner == gold)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("responses", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    started = time.perf_counter()
    metadata = json.loads((args.responses / "summary.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    if not manifest["protocol"].get("construction_labels_allowed"):
        raise ValueError("manifest must explicitly permit construction labels")
    if sha256_file(args.manifest) != metadata["protocol"]["manifest_sha256"]:
        raise ValueError("manifest hash mismatch")
    if metadata["grad_no_grad_max_abs_drift"] != 0:
        raise ValueError("resolve score path drift before optimization")
    tensor_path = args.responses / "responses.safetensors"
    tensors = load_file(str(tensor_path))
    scores, responses, gold, ids = phase_tensors(metadata, tensors, manifest, "construction")
    shortlist = static_initial_gradient_topk(scores, responses, gold, 4096)["chosen_ids"]
    restricted = responses[:, :, shortlist]
    selections = {}
    for name, rule in (("static", static_initial_gradient_topk), ("diagonal", matched_diagonal_quadratic_topk),
                       ("greedy", sequential_greedy_exact_ce)):
        rule_start = time.perf_counter()
        result = rule(scores, restricted, gold, 256)
        result["global_ids"] = [shortlist[i] for i in result["chosen_ids"]]
        result["rule_seconds"] = time.perf_counter() - rule_start
        selections[name] = result
    args.output.mkdir(parents=True)
    frozen = {"manifest_sha256": sha256_file(args.manifest), "response_sha256": sha256_file(tensor_path),
              "source_sha256": sha256_file(Path(__file__)), "construction_ids": ids,
              "shortlist": shortlist, "budget": 256, "selections": selections,
              "selection_total_seconds": time.perf_counter() - started}
    (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2))
    # Audit tensors/labels are accessed only after selection has been persisted.
    phases = {}
    for phase in ("construction", "audit"):
        s, r, g, doc_ids = phase_tensors(metadata, tensors, manifest, phase)
        phases[phase] = {"ids": doc_ids, "metrics": {name: metrics(s, r, g, result["global_ids"])
                                                   for name, result in selections.items()}}
    overlap = {name: len(set(result["global_ids"]) & set(selections["greedy"]["global_ids"]))
               for name, result in selections.items()}
    result = {"scope": "additive response proxy only; no actual code interventions or quality claim",
              "phases": phases, "greedy_overlap_counts": overlap,
              "selection_seconds": frozen["selection_total_seconds"],
              "rule_seconds": {name: row["rule_seconds"] for name, row in selections.items()},
              "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json")}
    (args.output / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
