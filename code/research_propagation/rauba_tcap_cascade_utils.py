"""Utilities for the RAUBA-TCAP multi-fidelity cascade.

The cascade reduces candidate-generation cost by spending a cheap one-fold
TCAP probe on all blocks, then running the original four-fold TCAP probe only
on a frozen shortlist.  These helpers are pure or filesystem-local; they do
not run model code and do not read held-out/test metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


CASCADE_METHOD = "RAUBA-TCAP-multi-fidelity-cascade-v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_tree(root: Path) -> str:
    """Hash a file tree by relative path and content.

    The digest is stable for identical model directories and intentionally
    includes file names, so two trees with swapped content are not conflated.
    """

    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        return sha256_file(root)
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"{root} contains no files to hash")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def sha256_checkpoint_payload(root: Path) -> str:
    """Hash tensor payloads and their index, excluding provenance metadata.

    Composition runs can legitimately write different JSON manifests while
    producing byte-identical model tensors.  For deciding whether a full
    quality evaluation can be reused, compare the safetensors payload files
    and the tensor-to-shard index, not timestamps or method manifests.
    """

    root = root.resolve()
    index = root / "model.safetensors.index.json"
    shards = sorted(root.glob("*.safetensors"))
    if not index.is_file() or not shards:
        raise ValueError(f"{root} is missing a safetensors index or shard payload")
    digest = hashlib.sha256()
    for path in [index, *shards]:
        relative = path.name.encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def ranked_blocks_from_probe(probe: Mapping[str, Any]) -> list[int]:
    summary = probe.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError("probe is missing a non-empty summary list")
    rows = []
    for row in summary:
        if not isinstance(row, Mapping):
            raise ValueError("probe summary rows must be objects")
        block = int(row["block"])
        score = float(row["acquisition_score"])
        if block < 0 or not math.isfinite(score):
            raise ValueError("probe summary contains an invalid block or score")
        rows.append((block, score))
    if len({block for block, _score in rows}) != len(rows):
        raise ValueError("probe summary contains duplicate blocks")
    return [
        block
        for block, _score in sorted(rows, key=lambda item: (-item[1], item[0]))
    ]


def fixed_shortlist_from_probe(probe: Mapping[str, Any], *, top_m: int) -> list[int]:
    """Return exactly ``top_m`` ranked blocks without a positivity gate."""

    if top_m <= 0:
        raise ValueError("top_m must be positive")
    ranked = ranked_blocks_from_probe(probe)
    if top_m > len(ranked):
        raise ValueError("top_m exceeds the number of probed blocks")
    selected = ranked[:top_m]
    explicit = probe.get("selected_blocks")
    if explicit is not None:
        explicit_blocks = [int(block) for block in explicit]
        if explicit_blocks != selected:
            raise ValueError(
                "probe selected_blocks must equal the fixed ranked top-M shortlist"
            )
    return selected


def selected_blocks_from_high_probe(probe: Mapping[str, Any], *, expected_k: int) -> list[int]:
    if expected_k <= 0:
        raise ValueError("expected_k must be positive")
    selected = probe.get("selected_blocks")
    if not isinstance(selected, list):
        raise ValueError("high-fidelity probe is missing selected_blocks")
    blocks = [int(block) for block in selected]
    if not blocks or len(blocks) > expected_k or len(set(blocks)) != len(blocks):
        raise ValueError("high-fidelity selected_blocks has invalid cardinality")
    if any(block < 0 for block in blocks):
        raise ValueError("high-fidelity selected_blocks must be non-negative")
    return blocks


def validate_cascade_probes(
    *,
    low_probe: Mapping[str, Any],
    high_probe: Mapping[str, Any],
    top_m: int,
    final_k: int,
) -> tuple[list[int], list[int]]:
    low_config = low_probe.get("configuration", {})
    high_config = high_probe.get("configuration", {})
    if int(low_config.get("segments", -1)) != 1:
        raise ValueError("low-fidelity TCAP probe must use exactly one segment")
    if int(high_config.get("segments", -1)) != 4:
        raise ValueError("high-fidelity TCAP probe must use exactly four segments")
    low_blocks = low_config.get("probed_blocks")
    if low_blocks is not None and len(low_blocks) != len(set(map(int, low_blocks))):
        raise ValueError("low-fidelity probed blocks are not unique")
    shortlist = fixed_shortlist_from_probe(low_probe, top_m=top_m)
    high_probed = [int(block) for block in high_config.get("probed_blocks", [])]
    if high_probed != sorted(shortlist):
        raise ValueError("high-fidelity probed blocks must be the frozen low-fidelity shortlist")
    selected = selected_blocks_from_high_probe(high_probe, expected_k=final_k)
    if any(block not in shortlist for block in selected):
        raise ValueError("high-fidelity selected blocks must be a subset of the shortlist")
    audit = high_probe.get("audit", {})
    if int(audit.get("deployable_candidate_training_steps", -1)) != 0:
        raise ValueError("cascade must not run deployable parent candidate training")
    if int(audit.get("parent_candidates_materialized", -1)) != len(selected):
        raise ValueError("materialized one-step candidates must match high-fidelity selection")
    if float(high_probe.get("synthesis_replay_max_abs_gain_delta", 0.0)) > 1e-5:
        raise ValueError("high-fidelity materialization replay mismatch exceeds tolerance")
    return shortlist, selected


def write_cascade_pilot_manifest(
    *,
    source: Path,
    anchor: Path,
    low_probe_path: Path,
    high_probe_path: Path,
    candidate: Path,
    pilot_dir: Path,
    top_m: int,
    final_k: int,
    low_seconds: float | None = None,
    high_seconds: float | None = None,
) -> dict[str, Any]:
    """Freeze the CIRS pilot manifest for the selected cascade candidate lane."""

    source = source.resolve()
    anchor = anchor.resolve()
    low_probe_path = low_probe_path.resolve()
    high_probe_path = high_probe_path.resolve()
    candidate = candidate.resolve()
    pilot_dir = pilot_dir.resolve()
    low_probe = _load_json(low_probe_path)
    high_probe = _load_json(high_probe_path)
    shortlist, selected = validate_cascade_probes(
        low_probe=low_probe,
        high_probe=high_probe,
        top_m=top_m,
        final_k=final_k,
    )
    for key, expected in (("source", source), ("anchor", anchor)):
        for label, payload in (("low", low_probe), ("high", high_probe)):
            if key in payload and Path(str(payload[key])).resolve() != expected:
                raise ValueError(f"{label} probe {key} path does not match cascade input")
    index = candidate / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"materialized high-fidelity candidate is missing {index}")

    lane_name = "tcap_cascade"
    lane = pilot_dir / lane_name
    lane.mkdir(parents=True, exist_ok=True)
    lane_candidate = lane / "combined"
    if lane_candidate.exists() or lane_candidate.is_symlink():
        raise FileExistsError(lane_candidate)
    lane_candidate.symlink_to(candidate, target_is_directory=True)
    frozen_at = time.time()
    selection = {
        "anchor": str(anchor),
        "candidate": str(lane_candidate.resolve()),
        "candidate_source": str(candidate),
        "accepted_blocks": selected,
        "source_low_probe": str(low_probe_path),
        "source_low_probe_sha256": sha256_file(low_probe_path),
        "source_high_probe": str(high_probe_path),
        "source_high_probe_sha256": sha256_file(high_probe_path),
        "frozen_shortlist": shortlist,
        "frozen_before_CIRS": True,
        "test_metrics_used_for_selection": False,
        "historical_metrics_used_for_selection": False,
        "frozen_at_unix": frozen_at,
    }
    selection_path = lane / "selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "method": CASCADE_METHOD,
        "source": str(source),
        "anchor": str(anchor),
        "pilot": str(pilot_dir),
        "lanes": {lane_name: selected},
        "low_fidelity_probe": str(low_probe_path),
        "low_fidelity_probe_sha256": sha256_file(low_probe_path),
        "high_fidelity_probe": str(high_probe_path),
        "high_fidelity_probe_sha256": sha256_file(high_probe_path),
        "candidate": str(candidate),
        "pilot_lane_candidate": str(lane_candidate.resolve()),
        "candidate_tree_sha256": sha256_tree(candidate),
        "low_fidelity_shortlist": shortlist,
        "top_m": top_m,
        "final_k": final_k,
        "selection_frozen_before_CIRS": True,
        "test_metrics_used_for_selection": False,
        "heldout_metrics_used_for_selection": False,
        "historical_metrics_used_for_selection": False,
        "candidate_parent_models": 0,
        "candidate_one_step_materialized": len(selected),
        "low_probe_seconds": low_seconds,
        "high_probe_seconds": high_seconds,
        "screen_segments": 8,
        "heldout_segments": 24,
        "gate_mode": "finite_resolution",
        "family_confidence_delta": 0.05,
        "frozen_at_unix": frozen_at,
        "lane_selection_sha256": sha256_file(selection_path),
    }
    pilot_dir.mkdir(parents=True, exist_ok=True)
    (pilot_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def probe_command(
    *,
    source: Path,
    anchor: Path,
    output: Path,
    segments: int,
    seqlen: int,
    selected_count: int,
    bits: int,
    group_size: int,
    blocks: Sequence[int] | None = None,
    allow_nonpositive_topk: bool = False,
    materialize_root: Path | None = None,
    materialize_blocks: Sequence[int] | None = None,
    trust_remote_code: bool = True,
) -> list[str]:
    cmd = [
        "python",
        "-u",
        "-m",
        "research_propagation.probe_tcap_suffix_counterfactual",
        "--source",
        str(source),
        "--anchor",
        str(anchor),
        "--output",
        str(output),
        "--segments",
        str(segments),
        "--seqlen",
        str(seqlen),
        "--k",
        str(selected_count),
        "--bits",
        str(bits),
        "--group-size",
        str(group_size),
    ]
    if blocks is not None:
        cmd.extend(["--blocks", ",".join(str(block) for block in blocks)])
    if allow_nonpositive_topk:
        cmd.append("--allow-nonpositive-topk")
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if materialize_root is not None:
        cmd.extend(["--materialize-selected-candidate-root", str(materialize_root)])
    if materialize_blocks is not None:
        cmd.extend(["--materialize-blocks", ",".join(str(block) for block in materialize_blocks)])
    return cmd


def write_summary_report(
    *,
    run_dir: Path,
    report_path: Path,
    final_model: Path | None,
    equivalent_model: Path | None = None,
) -> dict[str, Any]:
    """Write a concise cost/selection report after a cascade run."""

    run_dir = run_dir.resolve()
    pilot = _load_json(run_dir / "pilot" / "manifest.json")
    low = _load_json(Path(pilot["low_fidelity_probe"]))
    high = _load_json(Path(pilot["high_fidelity_probe"]))
    selection_path = run_dir / "pilot" / "selection_finite_resolution" / "tcap_cascade_selection.json"
    selection = _load_json(selection_path) if selection_path.exists() else {}
    final_hash = sha256_tree(final_model) if final_model is not None and final_model.exists() else None
    equivalent_hash = (
        sha256_tree(equivalent_model)
        if equivalent_model is not None and equivalent_model.exists()
        else None
    )
    final_payload_hash = (
        sha256_checkpoint_payload(final_model)
        if final_model is not None and final_model.exists()
        else None
    )
    equivalent_payload_hash = (
        sha256_checkpoint_payload(equivalent_model)
        if equivalent_model is not None and equivalent_model.exists()
        else None
    )
    equivalent = bool(
        final_payload_hash
        and equivalent_payload_hash
        and final_payload_hash == equivalent_payload_hash
    )
    summary = {
        "method": CASCADE_METHOD,
        "run_dir": str(run_dir),
        "low_probe_seconds": float(low["cost"]["elapsed_seconds"]),
        "high_probe_seconds": float(high["cost"]["elapsed_seconds"]),
        "low_probed_blocks": len(low["configuration"]["probed_blocks"]),
        "high_probed_blocks": len(high["configuration"]["probed_blocks"]),
        "shortlist": pilot["low_fidelity_shortlist"],
        "high_selected_blocks": high["selected_blocks"],
        "cirs_accepted_blocks": selection.get("accepted_blocks", []),
        "candidate_parent_models": 0,
        "one_step_candidates_materialized": int(high["audit"]["parent_candidates_materialized"]),
        "final_model": str(final_model) if final_model is not None else None,
        "final_model_sha256": final_hash,
        "final_payload_sha256": final_payload_hash,
        "equivalent_model": str(equivalent_model) if equivalent_model is not None else None,
        "equivalent_model_sha256": equivalent_hash,
        "equivalent_payload_sha256": equivalent_payload_hash,
        "final_matches_equivalent_model": equivalent,
    }
    (run_dir / "cost_selection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"""# RAUBA-TCAP 多保真 Cascade 结果摘要

## 实验目的

减少 TCAP-Synth 需要生成/评估大量候选块的成本：先用 1-fold 低保真 TCAP 在全层筛出固定 top-M，再只对 shortlist 运行 4-fold 高保真 TCAP，并把高保真 one-step 候选送入 CIRS。

## 实验原理

- 低保真阶段：`segments=1`，`--allow-nonpositive-topk`，不使用正收益阈值，固定保留 top-M，避免“低保真全负”时提前坍缩。
- 高保真阶段：只在低保真 shortlist 上运行原 4-fold TCAP one-step，选 top-K 并 materialize 这些 one-step block。
- CIRS 阶段：只读取冻结 manifest 和 candidate，不读取历史 full-TCAP 指标或 held-out/test 指标作选择。

## 实验配置

- source：`{pilot['source']}`
- anchor：`{pilot['anchor']}`
- bits/group：W3/G128
- seqlen：2048
- low top-M：{pilot['top_m']}
- high top-K：{pilot['final_k']}
- CIRS：finite-resolution，screen 8 segments，heldout 24 segments

## 实验步骤与结果

| 项目 | 数值 |
|---|---:|
| low-fidelity probed blocks | {summary['low_probed_blocks']} |
| high-fidelity probed blocks | {summary['high_probed_blocks']} |
| low probe seconds | {summary['low_probe_seconds']:.4f} |
| high probe seconds | {summary['high_probe_seconds']:.4f} |
| parent candidate models | {summary['candidate_parent_models']} |
| one-step materialized candidates | {summary['one_step_candidates_materialized']} |

- low shortlist：`{summary['shortlist']}`
- high selected：`{summary['high_selected_blocks']}`
- CIRS accepted：`{summary['cirs_accepted_blocks']}`
- final model：`{summary['final_model']}`
- final hash：`{summary['final_model_sha256']}`
- tensor payload hash：`{summary['final_payload_sha256']}`
- equivalent tensor payload hash：`{summary['equivalent_payload_sha256']}`
- matches equivalent TCAP-Synth model：`{summary['final_matches_equivalent_model']}`

## 边界

该实验只证明 cascade 是否减少候选生成与高保真 probe 成本；不把低保真筛选当作 held-out 质量保证。若 CIRS 拒绝，则停止在选择证据；若 final hash 与既有 TCAP-Synth 完全一致，可复用既有完整质量评测而不重复跑 full quality。
""",
        encoding="utf-8",
    )
    return summary
