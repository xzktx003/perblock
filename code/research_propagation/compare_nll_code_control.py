"""Cross-run, paired comparison of frozen option and NLL code selections."""
import argparse
import json
from pathlib import Path

from research_propagation.analyze_code_atom_confirmation import compare
from research_propagation.analyze_code_atom_ppl import compare_ppl
from research_propagation.probe_option_action_response import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("option-arc", "nll-arc", "option-ppl", "nll-ppl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ("option_arc", "nll_arc", "option_ppl", "nll_ppl")}
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    if data["option_arc"]["anchor"]["arc_full_scores"] != data["nll_arc"]["anchor"]["arc_full_scores"]:
        raise ValueError("cross-run ARC anchor scores differ")
    option_arc = data["option_arc"]["confirmation_results"][data["option_arc"]["aliases"]["greedy"]]
    nll_arc = data["nll_arc"]["confirmation_results"][data["nll_arc"]["aliases"]["nll_gradient"]]
    option_ppl = data["option_ppl"]["state_results"][data["option_ppl"]["aliases"]["greedy"]]["ppl"]
    nll_ppl = data["nll_ppl"]["state_results"][data["nll_ppl"]["aliases"]["nll_gradient"]]["ppl"]
    for corpus in ("wiki", "c4"):
        if data["option_ppl"]["state_results"]["anchor"]["ppl"][corpus]["segment_results"] != data["nll_ppl"]["state_results"]["anchor"]["ppl"][corpus]["segment_results"]:
            raise ValueError("cross-run PPL anchor segment scores differ")
    result = {"source_hashes": {name: sha256_file(path) for name, path in paths.items()},
              "scope": "option greedy minus NLL control; paired descriptive intervals, no superiority guarantee",
              "arc_and_wiki_guard": compare(option_arc, nll_arc),
              "full_ppl": {corpus: compare_ppl(option_ppl[corpus], nll_ppl[corpus]) for corpus in ("wiki", "c4")}}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
