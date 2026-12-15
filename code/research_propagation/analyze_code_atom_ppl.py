"""Compare frozen-patch PPL with paired, hash-checked segment differences."""
import argparse
import json
import math
from pathlib import Path

from research_propagation.analyze_code_atom_confirmation import paired_differences
from research_propagation.probe_option_action_response import sha256_file


def compare_ppl(left, right):
    a, b = left["segment_results"], right["segment_results"]
    keys = lambda rows: [(row["segment"], row["tokens"], row["input_sha256"]) for row in rows]
    if keys(a) != keys(b):
        raise ValueError("segment inputs or target counts differ")
    differences = [x["nll_sum"] / x["tokens"] - y["nll_sum"] / y["tokens"] for x, y in zip(a, b)]
    result = paired_differences(differences)
    result["ppl_relative_change"] = math.expm1(result["mean"])
    result["ppl_relative_normal_approx_95_interval"] = [math.expm1(x) for x in result["normal_approx_95_interval"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    states = {"anchor": data["state_results"]["anchor"]["ppl"],
              **{name: data["state_results"][key]["ppl"] for name, key in data["aliases"].items()}}
    result = {"source_sha256": sha256_file(args.summary),
              "scope": "descriptive paired normal approximation, not model-level uncertainty; no seed ablations",
              **{f"greedy_vs_{control}": {corpus: compare_ppl(states["greedy"][corpus], states[control][corpus])
                                          for corpus in ("wiki", "c4")}
                 for control in ("static", "anchor")}}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
