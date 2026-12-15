"""Post-hoc, label-blind risk rankings at identical veto counts.

This is not a selector and does not fit a threshold. Fractional inclusion at
score ties reports the exact expectation over tie permutations, without RNG.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def tied_top_k_weights(scores, k):
    if not scores or not 0 <= k <= len(scores) or not all(math.isfinite(s) for s in scores):
        raise ValueError("finite nonempty scores and valid veto count required")
    if k == 0:
        return [0.0] * len(scores)
    cutoff = sorted(scores, reverse=True)[k - 1]
    above = sum(score > cutoff for score in scores)
    tied = sum(score == cutoff for score in scores)
    fraction = (k - above) / tied
    return [1.0 if score > cutoff else fraction if score == cutoff else 0.0 for score in scores]


def ranking_curve(scores, labels):
    if len(scores) != len(labels):
        raise ValueError("score/label length mismatch")
    curve = []
    for k in range(len(scores) + 1):
        weights = tied_top_k_weights(scores, k)
        row = {"veto_count": k}
        for name in ("flip", "harmful", "beneficial"):
            total = sum(label[name] for label in labels)
            captured = sum(weight * label[name] for weight, label in zip(weights, labels))
            row[name + "_total"] = total
            row[name + "_vetoed_expected"] = captured
            row[name + "_recall"] = captured / total if total else None
        curve.append(row)
    return curve


def audit(summary, manifest):
    gold = {doc["id"]: doc["gold_index"] for doc in manifest["documents"]}
    phases = {}
    seen = set()
    for row in summary["audit_rows"]:
        key = (row["id"], row["layer"])
        if key in seen:
            raise ValueError("duplicate document/layer")
        seen.add(key)
        margins, deltas = row["anchor_margins"], row["predicted_margin_changes"]
        if not margins or len(margins) != len(deltas) or not all(math.isfinite(x) for x in margins + deltas):
            raise ValueError("finite matching margins/deltas required")
        # Scores consume neither actual intervention results nor gold labels.
        scores = {"margin_only": -min(margins), "option_response": -min(m + d for m, d in zip(margins, deltas))}
        actual = row["actual_scores"]
        if not actual or not all(math.isfinite(x) for x in actual):
            raise ValueError("finite actual scores required")
        winner = max(range(len(actual)), key=actual.__getitem__)
        anchor = row["anchor_winner"]
        target = gold[row["id"]]
        labels = {"flip": winner != anchor, "harmful": anchor == target and winner != target,
                  "beneficial": anchor != target and winner == target}
        phases.setdefault(row["phase"], []).append({"id": row["id"], "layer": row["layer"], "scores": scores, "labels": labels})
    return {phase: {"documents": len({row["id"] for row in rows}), "document_layer_units": len(rows),
                    "curves": {rule: ranking_curve([row["scores"][rule] for row in rows], [row["labels"] for row in rows])
                               for rule in ("margin_only", "option_response")}, "units": rows}
            for phase, rows in phases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary, manifest = [json.loads(path.read_text()) for path in (args.summary, args.manifest)]
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if summary["protocol"]["hashes"]["manifest_sha256"] != manifest_hash:
        raise ValueError("manifest hash does not match intervention summary")
    result = {"scope": "post-hoc exploratory control; same veto count, NOT same acquisition compute; no selected threshold",
              "tie_rule": "fractional exact expectation at cutoff, no RNG",
              "summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest(),
              "manifest_sha256": manifest_hash, "phases": audit(summary, manifest)}
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
