"""Retrospective prediction audit; selected sets are NOT an independent test set."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

KEYS = ("mean_nll", "mean_margin_violation", "confident_flips")


def audit(data):
    baseline = data["screen_anchor_risk"]
    rows = []
    for entry in data["exact_screen_results"]:
        blocks = sorted(entry["blocks"])
        if len(blocks) < 3:
            continue  # Singles and pairs are interpolation points, not validation.
        row = {"blocks": blocks, "cardinality": len(blocks), "risks": {}}
        for key in KEYS:
            additive = baseline[key] + sum(
                data["singleton_risks"][str(i)][key] - baseline[key]
                for i in blocks
            )
            quadratic = additive + sum(
                data["pair_interactions"][f"{i},{j}"][key]
                for i, j in itertools.combinations(blocks, 2)
            )
            actual = entry["exact_screen_risk"][key]
            if not all(math.isfinite(x) for x in (additive, quadratic, actual)):
                raise ValueError("nonfinite risk")
            row["risks"][key] = {
                "actual": actual, "additive": additive, "quadratic": quadratic,
                "additive_absolute_error": abs(additive - actual),
                "quadratic_absolute_error": abs(quadratic - actual),
                "additive_direction_correct": (additive < baseline[key]) == (actual < baseline[key]),
                "quadratic_direction_correct": (quadratic < baseline[key]) == (actual < baseline[key]),
            }
        rows.append(row)
    if not rows:
        raise ValueError("no exact sets of cardinality at least three")
    groups = {"all": rows}
    for size in sorted({r["cardinality"] for r in rows}):
        groups[str(size)] = [r for r in rows if r["cardinality"] == size]
    summary = {}
    for group, members in groups.items():
        summary[group] = {"count": len(members), "risks": {}}
        for key in KEYS:
            summary[group]["risks"][key] = {
                f"{model}_{metric}": sum(r["risks"][key][f"{model}_{field}"] for r in members) / len(members)
                for model in ("additive", "quadratic")
                for metric, field in (("mae", "absolute_error"), ("direction_accuracy", "direction_correct"))
            }
    return {"interpretation": "retrospective, CIRS-selected screen sets; selection biased; not independent mechanism validation or matched-budget evidence", "excluded_cardinalities": [1, 2], "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.selection.read_bytes()
    result = audit(json.loads(raw))
    result.update(source=str(args.selection.resolve()), source_sha256=hashlib.sha256(raw).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"]["all"], indent=2))


if __name__ == "__main__":
    main()
