"""Validation helpers for self-contained frozen packed-code selections."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from research_propagation.audit_code_atom_selection import (
    deduplicate_selections,
    validate_actual_code_counts,
    validate_layout,
)
from research_propagation.probe_option_action_response import sha256_file, validate_manifest


def canonical_layout_sha256(layout: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def load_standalone_selection(
    selection_dir: Path,
    source_manifest_path: Path,
    *,
    expected_budget: int | None = 256,
    expected_source_path: Path | None = None,
    variable_budgets: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Validate provenance, layout and selections without a response artifact."""

    frozen_path = selection_dir / "frozen_selection.json"
    audit_path = selection_dir / "audit.json"
    if not frozen_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("frozen_selection.json and audit.json are required")
    frozen = json.loads(frozen_path.read_text())
    audit = json.loads(audit_path.read_text())
    if audit.get("frozen_selection_sha256") != sha256_file(frozen_path):
        raise ValueError("selection receipt hash mismatch")
    manifest = json.loads(source_manifest_path.read_text())
    checked = validate_manifest(manifest)
    if frozen.get("manifest_sha256") != sha256_file(source_manifest_path):
        raise ValueError("frozen selection manifest hash mismatch")
    if frozen.get("anchor") != checked["anchor"]:
        raise ValueError("frozen selection anchor mismatch")
    if not variable_budgets and expected_budget is not None and int(frozen.get("budget", -1)) != expected_budget:
        raise ValueError(f"frozen selection budget must be {expected_budget}")
    layout = frozen.get("layout")
    atom_count = int(frozen.get("atom_count", -1))
    validate_layout(layout, atom_count=atom_count)
    if frozen.get("layout_sha256") != canonical_layout_sha256(layout):
        raise ValueError("frozen selection layout hash mismatch")
    if expected_source_path is not None and frozen.get("source_sha256") != sha256_file(expected_source_path):
        raise ValueError("selector source hash mismatch")
    selections = frozen.get("selections")
    if not isinstance(selections, dict) or not selections:
        raise ValueError("frozen selection must contain selections")
    if variable_budgets:
        validate_actual_code_counts(frozen)
    dedup = deduplicate_selections(selections, expected_budget=None if variable_budgets else expected_budget)
    return frozen, checked, dedup
