"""Create an auditable train-only selector with a fixed queue for runner controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from research_propagation.select_fs_cba_policy import _assert_train_selector


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_selector(
    base: dict[str, Any],
    *,
    queue: list[int],
    soft_budget: int,
    hard_budget: int,
    base_path: Path,
) -> dict[str, Any]:
    _assert_train_selector(base)
    if not queue or len(queue) != len(set(queue)):
        raise ValueError("queue must contain unique blocks")
    intervals = base["intervals"]
    missing = [block for block in queue if str(block) not in intervals]
    if missing:
        raise ValueError(f"queue blocks missing from base intervals: {missing}")
    if not 0 < soft_budget <= hard_budget <= len(queue):
        raise ValueError("budget views must satisfy 0 < soft <= hard <= len(queue)")
    output = dict(base)
    output["method"] = "RAUBA-fixed-queue-train-selector-v1"
    output["selection_split"] = "train"
    output["ordered_acquisition_queue"] = [int(block) for block in queue]
    output["soft_max_generate"] = int(soft_budget)
    output["hard_max_generate"] = int(hard_budget)
    output["initial_exploitation_blocks"] = [int(block) for block in queue[:soft_budget]]
    output["reserved_exploration_blocks"] = [int(block) for block in queue[soft_budget:hard_budget]]
    output["quality_metrics_read"] = False
    output["heldout_or_test_read"] = False
    output["candidate_checkpoint_written"] = False
    output["fixed_queue_provenance"] = {
        "base_selector": str(base_path.resolve()),
        "base_selector_sha256": _sha256(base_path),
        "queue_source": "frozen train-only control ordering",
        "queue": [int(block) for block in queue],
        "soft_max_generate": int(soft_budget),
        "hard_max_generate": int(hard_budget),
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
    }
    _assert_train_selector(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-selector", type=Path, required=True)
    parser.add_argument("--queue", required=True, help="comma-separated frozen block queue")
    parser.add_argument("--soft-budget", type=int, required=True)
    parser.add_argument("--hard-budget", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    queue = [int(token.strip()) for token in args.queue.split(",") if token.strip()]
    base_path = args.base_selector.resolve()
    result = build_selector(
        json.loads(base_path.read_text(encoding="utf-8")),
        queue=queue,
        soft_budget=args.soft_budget,
        hard_budget=args.hard_budget,
        base_path=base_path,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "queue": queue}, ensure_ascii=False))


if __name__ == "__main__":
    main()
