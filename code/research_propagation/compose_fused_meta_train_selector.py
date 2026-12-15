"""Compose a fused-meta queue with a base train selector manifest.

This CPU-only utility bridges the fused meta pre-ranker to
``run_anchor_calibrated_fs_cba_tcapsynth.py``.  It preserves the base
selector's train-only proxy intervals and replaces only the acquisition queue
with the fused/meta selector queue.  The output is validated by
``_assert_train_selector`` before it is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_fs_cba_policy import _assert_train_selector


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_meta_selector(selector: Mapping[str, Any], *, source: str) -> None:
    if selector.get("heldout_or_test_read") is not False:
        raise ValueError(f"{source} consumed held-out/test input")
    if selector.get("quality_metrics_read") is not False:
        raise ValueError(f"{source} consumed quality metrics")
    if selector.get("target_exact_label_used") is not False:
        raise ValueError(f"{source} used target exact labels")
    queue = selector.get("ordered_acquisition_queue")
    if not isinstance(queue, list) or not queue:
        raise ValueError(f"{source} has no acquisition queue")
    try:
        normalized = [int(block) for block in queue]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} queue must contain integers") from exc
    if normalized != list(dict.fromkeys(normalized)):
        raise ValueError(f"{source} queue contains duplicate blocks")
    audit = selector.get("target_label_audit", {})
    if isinstance(audit, Mapping) and audit.get("target_exact_label_used") is not False:
        raise ValueError(f"{source} target-label audit is not clean")


def compose_train_selector(
    base_selector: Mapping[str, Any],
    meta_selector: Mapping[str, Any],
    *,
    base_selector_path: Path | None = None,
    meta_selector_path: Path | None = None,
) -> dict[str, Any]:
    """Return a train-only selector manifest compatible with FS-CBA."""

    _assert_train_selector(base_selector)
    _assert_meta_selector(meta_selector, source=str(meta_selector_path or "meta_selector"))
    queue = [int(block) for block in meta_selector["ordered_acquisition_queue"]]
    intervals = base_selector["intervals"]
    missing = [block for block in queue if str(block) not in intervals]
    if missing:
        raise ValueError(f"meta selector queue blocks missing from base intervals: {missing}")

    output = dict(base_selector)
    output["method"] = "RAUBA-fused-meta-train-selector-manifest-v1"
    output["selection_split"] = "train"
    output["ordered_acquisition_queue"] = queue
    # The base selector's exploitation/reserve lists describe its old queue.
    # Keeping them after replacing the queue creates a misleading manifest and
    # can make downstream budget audits disagree with the actual runner.  Keep
    # the base budget knobs, but derive the two views from the fused queue.
    soft_budget = min(int(base_selector.get("soft_max_generate", len(queue))), len(queue))
    hard_budget = min(
        int(base_selector.get("hard_max_generate", len(queue))),
        len(queue),
    )
    hard_budget = max(soft_budget, hard_budget)
    output["soft_max_generate"] = soft_budget
    output["hard_max_generate"] = hard_budget
    output["initial_exploitation_blocks"] = queue[:soft_budget]
    output["reserved_exploration_blocks"] = queue[soft_budget:hard_budget]
    output["quality_metrics_read"] = False
    output["heldout_or_test_read"] = False
    output["candidate_checkpoint_written"] = False
    output["base_selector_method"] = base_selector.get("method")
    output["fused_meta_selector_method"] = meta_selector.get("method")
    output["fused_meta_provenance"] = {
        "base_selector": str(base_selector_path) if base_selector_path is not None else None,
        "base_selector_sha256": _sha256(base_selector_path) if base_selector_path is not None else None,
        "meta_selector": str(meta_selector_path) if meta_selector_path is not None else None,
        "meta_selector_sha256": _sha256(meta_selector_path) if meta_selector_path is not None else None,
        "meta_selection_mode": meta_selector.get("selection_mode"),
        "calibration_mode": meta_selector.get("calibration_mode"),
        "fusion": meta_selector.get("fusion", {}),
        "target_label_audit": meta_selector.get("target_label_audit", {}),
        "abstention_audit": meta_selector.get("abstention_audit", {}),
    }
    output["composition_audit"] = {
        "preserved_base_intervals": True,
        "replaced_ordered_acquisition_queue": True,
        "rederived_budget_views": True,
        "soft_max_generate": soft_budget,
        "hard_max_generate": hard_budget,
        "initial_exploitation_blocks": output["initial_exploitation_blocks"],
        "reserved_exploration_blocks": output["reserved_exploration_blocks"],
        "train_selector_assertion_passed": False,
        "compatible_with_run_anchor_calibrated_fs_cba_tcapsynth": False,
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "target_exact_label_used": False,
    }
    _assert_train_selector(output)
    output["composition_audit"]["train_selector_assertion_passed"] = True
    output["composition_audit"]["compatible_with_run_anchor_calibrated_fs_cba_tcapsynth"] = True
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-selector", type=Path, required=True)
    parser.add_argument("--meta-selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    base_path = args.base_selector.resolve()
    meta_path = args.meta_selector.resolve()
    result = compose_train_selector(
        _load_json(base_path),
        _load_json(meta_path),
        base_selector_path=base_path,
        meta_selector_path=meta_path,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "ordered_acquisition_queue": result["ordered_acquisition_queue"],
                "train_selector_assertion_passed": result["composition_audit"][
                    "train_selector_assertion_passed"
                ],
                "meta_selector_sha256": result["fused_meta_provenance"]["meta_selector_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
