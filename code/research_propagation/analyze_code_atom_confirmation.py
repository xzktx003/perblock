"""Paired descriptive uncertainty for frozen code-atom confirmation results."""
import argparse
import json
import math
from pathlib import Path
import statistics


def ce(row):
    scores = row["scores"]
    top = max(scores)
    return top + math.log(sum(math.exp(s - top) for s in scores)) - scores[row["gold_index"]]


def paired_differences(values):
    if len(values) < 2 or not all(math.isfinite(v) for v in values):
        raise ValueError("at least two finite paired differences required")
    mean = statistics.mean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "standard_error": se,
            "normal_approx_95_interval": [mean - 1.96 * se, mean + 1.96 * se],
            "negative_count": sum(v < 0 for v in values), "positive_count": sum(v > 0 for v in values)}


def compare(left, right):
    a, b = left["arc_full_scores"], right["arc_full_scores"]
    if [(r["id"], r["gold_index"]) for r in a] != [(r["id"], r["gold_index"]) for r in b]:
        raise ValueError("paired document identity/labels differ")
    diffs = [ce(x) - ce(y) for x, y in zip(a, b)]
    wins = sum(x["prediction"] == x["gold_index"] and y["prediction"] != y["gold_index"] for x, y in zip(a, b))
    losses = sum(x["prediction"] != x["gold_index"] and y["prediction"] == y["gold_index"] for x, y in zip(a, b))
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant) if discordant else 1.0
    wiki = paired_differences([x - y for x, y in zip(left["wiki"]["per_segment_nll"], right["wiki"]["per_segment_nll"])])
    return {"arc_ce_left_minus_right": paired_differences(diffs),
            "accuracy_wins": wins, "accuracy_losses": losses,
            "exact_paired_accuracy_two_sided_p": p,
            "wiki_nll_left_minus_right": wiki,
            "wiki_ppl_relative_change": math.expm1(wiki["mean"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    states = {"anchor": data["anchor"], **{name: data["confirmation_results"][key] for name, key in data["aliases"].items()}}
    result = {"scope": "descriptive paired intervals only; normal approximation, correlated language segments; no model-level generalization or multiplicity correction",
              "greedy_vs_static": compare(states["greedy"], states["static"]),
              "greedy_vs_anchor": compare(states["greedy"], states["anchor"])}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
