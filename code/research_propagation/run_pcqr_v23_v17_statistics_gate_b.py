#!/usr/bin/env python3
from __future__ import annotations

"""CPU-only fail-closed runner for V23 screening over V17 statistics receipts."""

import argparse
import json
from pathlib import Path
from typing import Any

from research_propagation.pcqr_v23_v17_real_stats_adapter import (  # type: ignore[import-untyped]
    inspect_v17_receipt_file,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v17-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    verdict = dict(inspect_v17_receipt_file(args.v17_result))
    _write_json(args.output, verdict)
    return 0 if verdict["status"] == "replayable" else 2


if __name__ == "__main__":
    raise SystemExit(main())
