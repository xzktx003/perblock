"""Create the frozen pilot manifest for the BIR->TCAP-Synth cascade."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--bir-probe", type=Path, required=True)
    parser.add_argument("--historical-probe", type=Path, required=True)
    parser.add_argument("--prefilter", type=Path, required=True)
    parser.add_argument("--tcap-probe", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    anchor = args.anchor.resolve()
    bir_path = args.bir_probe.resolve()
    historical_path = args.historical_probe.resolve()
    prefilter_path = args.prefilter.resolve()
    tcap_path = args.tcap_probe.resolve()
    candidate = args.candidate.resolve()
    pilot = args.pilot_dir.resolve()
    bir = json.loads(bir_path.read_text(encoding="utf-8"))
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    prefilter = json.loads(prefilter_path.read_text(encoding="utf-8"))
    tcap = json.loads(tcap_path.read_text(encoding="utf-8"))
    ranked_historical = sorted(
        historical["summary"],
        key=lambda row: (-float(row["acquisition_score"]), int(row["block"])),
    )
    expected = {int(row["block"]) for row in ranked_historical[:4]}
    actual = {int(block) for block in tcap["selected_blocks"]}
    if actual != expected:
        raise ValueError(f"shortlist TCAP set differs from historical full probe: {actual} vs {expected}")
    if Path(str(bir.get("source"))).resolve() != source or Path(str(bir.get("anchor"))).resolve() != anchor:
        raise ValueError("BIR source/anchor mismatch")
    if bir.get("audit", {}).get("heldout_or_test_read") is not False:
        raise ValueError("BIR probe is not train-only")
    if tcap.get("audit", {}).get("parent_candidates_materialized") != len(actual):
        raise ValueError("unexpected number of materialized one-step candidates")
    if float(tcap.get("synthesis_replay_max_abs_gain_delta", float("inf"))) > 1e-5:
        raise ValueError("TCAP synthesis replay mismatch")
    if not (candidate / "model.safetensors.index.json").is_file():
        raise ValueError("materialized candidate index is missing")

    pilot.mkdir(parents=True, exist_ok=True)
    lane = pilot / "tcap_prefilter"
    lane.mkdir(parents=True, exist_ok=True)
    selection = {
        "anchor": str(anchor),
        "candidate": str(candidate),
        "accepted_blocks": sorted(actual),
        "source_prefilter": str(prefilter_path),
        "source_prefilter_sha256": digest(prefilter_path),
        "frozen_before_candidate_training": True,
        "test_metrics_used_for_selection": False,
    }
    (lane / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source": str(source),
        "anchor": str(anchor),
        "method": "BIR-TCAP-Synth-Qwen3-14B-shortlist",
        "lanes": {"tcap_prefilter": sorted(actual)},
        "pilot": str(pilot),
        "bir_probe": str(bir_path),
        "bir_probe_sha256": digest(bir_path),
        "prefilter": str(prefilter_path),
        "prefilter_sha256": digest(prefilter_path),
        "tcap_probe": str(tcap_path),
        "tcap_probe_sha256": digest(tcap_path),
        "historical_full_probe": str(historical_path),
        "historical_full_probe_sha256": digest(historical_path),
        "historical_full_probe_top4": sorted(expected),
        "selection_frozen_before_CIRS": True,
        "test_metrics_used_for_selection": False,
        "candidate_parent_models": 0,
        "candidate_one_step_materialized": len(actual),
        "screen_segments": 8,
        "heldout_segments": 24,
        "gate_mode": "finite_resolution",
        "family_confidence_delta": 0.05,
    }
    (pilot / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"shortlist": prefilter["selected_blocks"], "selected": sorted(actual), "pilot": str(pilot)}))


if __name__ == "__main__":
    main()
