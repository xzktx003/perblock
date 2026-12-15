"""Build a train-only cross-model calibration bank for the meta pre-ranker.

The bank is intentionally assembled from raw train signature probes and
train-split exact NLL-gain labels only.  It is an auditable convenience script
for the leave-one-model-out selector; it never reads a validation/test metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"

MODEL_ARTIFACTS = {
    "qwen3_8b": {
        "raw": ROOT / "rauba_rc2a_signature2_qwen3_8b_20260926-1040" / "probe.json",
        "exact": ROOT / "tcap_synth_qwen3_8b_20260921-1012" / "pilot" / "tcap_synth" / "probe.json",
    },
    "qwen3_14b": {
        "raw": ROOT / "rauba_rc2a_signature2_qwen3_14b_20260926-0135" / "probe.json",
        "exact": ROOT / "tcap_synth_qwen3_14b_onestep_20260921-1815" / "pilot" / "tcap_synth" / "probe.json",
    },
}


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain an object")
    return payload


def _assert_train_probe(payload: dict, path: Path) -> None:
    dataset = str(payload.get("dataset", "")).lower()
    if "validation" in dataset or ":test" in dataset or payload.get("validation_or_test_input") not in (None, ""):
        raise ValueError(f"{path} is not train-only")
    if payload.get("quality_metrics_read") is True or payload.get("heldout_or_test_read") is True:
        raise ValueError(f"{path} reports held-out/quality access")
    audit = payload.get("audit", {})
    if isinstance(audit, dict) and (audit.get("quality_metrics_read") is True or audit.get("heldout_or_test_read") is True):
        raise ValueError(f"{path} audit reports held-out/quality access")


def _labels(exact: dict, path: Path) -> dict[str, float]:
    _assert_train_probe(exact, path)
    rows = exact.get("summary")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} has no summary")
    result: dict[str, float] = {}
    for row in rows:
        block = str(int(row["block"]))
        result[block] = float(row["mean_nll_gain"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-model",
        action="append",
        default=[],
        help="omit this model from the bank (repeat for leave-one-model-out runs)",
    )
    args = parser.parse_args()

    models = []
    receipts = {}
    for model_id, paths in MODEL_ARTIFACTS.items():
        if model_id in set(args.exclude_model):
            continue
        raw = _load(paths["raw"])
        exact = _load(paths["exact"])
        _assert_train_probe(raw, paths["raw"])
        labels = _labels(exact, paths["exact"])
        models.append(
            {
                "model_id": model_id,
                "raw_signature_probe": str(paths["raw"].resolve()),
                "labels": labels,
                "label_source": str(paths["exact"].resolve()),
                "label_split": "train",
            }
        )
        receipts[model_id] = {
            "raw_signature_probe": str(paths["raw"].resolve()),
            "raw_probe_sha256": __import__("hashlib").sha256(paths["raw"].read_bytes()).hexdigest(),
            "label_source": str(paths["exact"].resolve()),
            "label_source_sha256": __import__("hashlib").sha256(paths["exact"].read_bytes()).hexdigest(),
            "label_count": len(labels),
        }

    payload = {
        "method": "RAUBA-cross-model-train-only-calibration-bank-v1",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "label_split": "train",
        "excluded_models": sorted(set(args.exclude_model)),
        "models": models,
        "input_receipts": receipts,
        "interpretation": "Labels are used only for leave-one-model-out CPU pre-ranking; target-model labels are forbidden by the selector and any post-hoc target audit is separate.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "models": list(receipts), "label_counts": {k: v["label_count"] for k, v in receipts.items()}}, indent=2))


if __name__ == "__main__":
    main()
