"""Build and validate document-disjoint token-window role manifests.

The SPCR E04 protocol separates construction, task-gradient, screen, and final
roles at the raw document level.  WikiText rows are paragraphs, so this helper
first reconstructs article-level documents from level-1 headings before drawing
2048-token windows.  Multiple non-overlapping windows may come from one article,
but an article/content hash can belong to only one role.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


METHOD = "spcr-document-disjoint-data-roles-v2"
LEGACY_METHOD = "spcr-document-disjoint-data-roles-v1"
UNIFIED_METHOD_20261021 = "spcr-unified-redpajama-wikitext-roles-20261021-v1"
REQUIRED_SEQLEN = 2048
DEFAULT_SPLIT_SEED = 42
DEFAULT_DRAW_SEED = 42
WIKITEXT_H1_RE = re.compile(r"^= [^=].*[^=] =$")
DEFAULT_ROLE_SPECS: dict[str, tuple[str, str | None, str, int]] = {
    "source_reconstruction": ("NeelNanda/pile-10k", None, "train", 4),
    "task_gradient": ("wikitext", "wikitext-2-raw-v1", "validation", 4),
    "screen": ("wikitext", "wikitext-2-raw-v1", "validation", 8),
    "final": ("wikitext", "wikitext-2-raw-v1", "validation", 24),
}
ROLE_ORDER = ("source_reconstruction", "task_gradient", "screen", "final")


@dataclass(frozen=True)
class Document:
    dataset: str
    config: str | None
    split: str
    document_index: int
    source_row_start: int
    source_row_end: int
    title: str | None
    text: str


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_tokens(tokens: Sequence[int]) -> str:
    payload = ",".join(str(int(token)) for token in tokens).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hash_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenizer_identity(tokenizer_source: str | Path) -> dict[str, Any]:
    path = Path(tokenizer_source)
    files = {
        name: _hash_file(path / name)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "sentencepiece.bpe.model",
            "tokenizer.model",
            "special_tokens_map.json",
        )
        if (path / name).exists()
    }
    return {
        "source": str(tokenizer_source),
        "resolved_path": str(path.resolve()) if path.exists() else str(path),
        "files_sha256": files,
    }


def _tokenizer_identity_matches(manifest_identity: Mapping[str, Any], source: Path) -> bool:
    current = tokenizer_identity(source)
    return dict(manifest_identity.get("files_sha256", {})) == current["files_sha256"]


def assert_tokenizer_matches(manifest: Mapping[str, Any], source: Path) -> None:
    identity = manifest.get("tokenizer_identity")
    if not isinstance(identity, Mapping):
        raise ValueError("data role manifest is missing tokenizer_identity")
    if not _tokenizer_identity_matches(identity, source):
        raise ValueError("data role manifest tokenizer identity does not match --source")


def role_document_keys(role: Mapping[str, Any]) -> set[str]:
    windows = role.get("windows")
    if not isinstance(windows, list):
        raise ValueError("role must contain a windows list")
    keys: set[str] = set()
    for window in windows:
        if not isinstance(window, Mapping):
            raise ValueError("window must be a JSON object")
        key = window.get("raw_document_key")
        if not isinstance(key, str) or not key:
            raise ValueError("window is missing raw_document_key")
        keys.add(key)
    return keys


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    required_roles: Sequence[str] = ROLE_ORDER,
    seqlen: int = REQUIRED_SEQLEN,
) -> None:
    method = manifest.get("method")
    if method not in {METHOD, LEGACY_METHOD, UNIFIED_METHOD_20261021}:
        raise ValueError(f"unsupported data role manifest method: {manifest.get('method')!r}")
    if int(manifest.get("seqlen", 0)) != int(seqlen):
        raise ValueError(f"data role manifest must use seqlen={seqlen}")
    roles = manifest.get("roles")
    if not isinstance(roles, Mapping):
        raise ValueError("data role manifest is missing roles")

    content_owner: dict[str, str] = {}
    document_owner: dict[str, str] = {}
    window_hashes: set[str] = set()
    for name in required_roles:
        role = roles.get(name)
        if not isinstance(role, Mapping):
            raise ValueError(f"data role manifest is missing role {name!r}")
        windows = role.get("windows")
        if not isinstance(windows, list) or not windows:
            raise ValueError(f"role {name!r} must contain windows")
        expected = int(role.get("segments", len(windows)))
        role_seqlen = int(role.get("seqlen", seqlen))
        if method == UNIFIED_METHOD_20261021:
            expected_seqlen = 4096 if name == "source_reconstruction" else REQUIRED_SEQLEN
            if role_seqlen != expected_seqlen:
                raise ValueError(
                    f"role {name!r} must use seqlen={expected_seqlen} under the unified protocol"
                )
        elif role_seqlen != seqlen:
            raise ValueError(f"role {name!r} must use seqlen={seqlen}")
        if expected != len(windows):
            raise ValueError(f"role {name!r} segment count does not match windows")
        per_document_ranges: dict[str, list[tuple[int, int]]] = {}
        for window_index, window in enumerate(windows):
            if not isinstance(window, Mapping):
                raise ValueError(f"role {name!r} window {window_index} must be an object")
            tokens = window.get("token_ids")
            if not isinstance(tokens, list) or len(tokens) != role_seqlen:
                raise ValueError(
                    f"role {name!r} window {window_index} must contain {role_seqlen} token ids"
                )
            token_hash = window.get("token_sha256")
            actual_token_hash = _sha256_tokens([int(token) for token in tokens])
            if token_hash != actual_token_hash:
                raise ValueError(f"role {name!r} window {window_index} token hash mismatch")
            if actual_token_hash in window_hashes:
                raise ValueError(f"duplicate token window hash across manifest: {actual_token_hash}")
            window_hashes.add(actual_token_hash)

            key = str(window["raw_document_key"])
            previous = document_owner.get(key)
            if previous is not None and previous != name:
                raise ValueError(
                    f"raw document {key!r} appears in both {previous!r} and {name!r}"
                )
            document_owner[key] = name

            content_hash = str(window.get("raw_text_sha256", ""))
            if not content_hash:
                raise ValueError(f"role {name!r} window {window_index} is missing raw_text_sha256")
            previous_content = content_owner.get(content_hash)
            if previous_content is not None and previous_content != name:
                raise ValueError(
                    f"content hash {content_hash!r} appears in both {previous_content!r} and {name!r}"
                )
            content_owner[content_hash] = name

            offset = int(window.get("token_offset", -1))
            length = int(window.get("token_length", 0))
            if offset < 0 or length != role_seqlen:
                raise ValueError(f"role {name!r} window {window_index} has invalid token range")
            ranges = per_document_ranges.setdefault(key, [])
            current = (offset, offset + length)
            for old_start, old_end in ranges:
                if max(old_start, current[0]) < min(old_end, current[1]):
                    raise ValueError(f"role {name!r} has overlapping windows for document {key!r}")
            ranges.append(current)


def load_manifest(path: Path, *, required_roles: Sequence[str] | None = None) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    validate_manifest(payload, required_roles=tuple(required_roles or ROLE_ORDER))
    return payload


def tokens_for_role(manifest: Mapping[str, Any], role: str) -> list[list[int]]:
    roles = manifest.get("roles")
    if not isinstance(roles, Mapping) or role not in roles:
        raise ValueError(f"data role manifest has no role {role!r}")
    windows = roles[role].get("windows")
    if not isinstance(windows, list):
        raise ValueError(f"role {role!r} has no windows")
    return [[int(token) for token in window["token_ids"]] for window in windows]


def _load_dataset_rows(dataset_name: str, config: str | None, split: str) -> Any:
    from datasets import load_dataset

    if config:
        return load_dataset(dataset_name, config, split=split)
    return load_dataset(dataset_name, split=split)


def _row_text(row: Mapping[str, Any]) -> str:
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError("dataset row does not expose a text field")
    return text


def _documents_from_rows(dataset_name: str, config: str | None, split: str) -> list[Document]:
    dataset = _load_dataset_rows(dataset_name, config, split)
    if "text" not in dataset.column_names:
        raise ValueError(f"{dataset_name}:{split} does not expose a text column")
    if dataset_name == "wikitext":
        return _wikitext_articles(dataset, dataset_name=dataset_name, config=config, split=split)
    docs: list[Document] = []
    for row_index in range(len(dataset)):
        text = _row_text(dataset[row_index]).strip()
        if not text:
            continue
        docs.append(
            Document(
                dataset=dataset_name,
                config=config,
                split=split,
                document_index=len(docs),
                source_row_start=row_index,
                source_row_end=row_index + 1,
                title=None,
                text=text,
            )
        )
    return docs


def _wikitext_articles(dataset: Any, *, dataset_name: str, config: str | None, split: str) -> list[Document]:
    articles: list[Document] = []
    current_title: str | None = None
    current_start: int | None = None
    paragraphs: list[str] = []

    def flush(row_end: int) -> None:
        nonlocal current_title, current_start, paragraphs
        text = "\n".join(paragraphs).strip()
        if text:
            articles.append(
                Document(
                    dataset=dataset_name,
                    config=config,
                    split=split,
                    document_index=len(articles),
                    source_row_start=0 if current_start is None else current_start,
                    source_row_end=row_end,
                    title=current_title,
                    text=text,
                )
            )
        current_title = None
        current_start = None
        paragraphs = []

    for row_index in range(len(dataset)):
        text = _row_text(dataset[row_index]).strip()
        if not text:
            continue
        if WIKITEXT_H1_RE.match(text):
            flush(row_index)
            current_title = text
            current_start = row_index
            paragraphs = [text]
        else:
            if current_start is None:
                current_start = row_index
            paragraphs.append(text)
    flush(len(dataset))
    return articles


def _window_count(token_count: int, *, seqlen: int) -> int:
    return max(0, token_count // seqlen)


def _doc_key(doc: Document) -> str:
    return f"{doc.dataset}:{doc.config or '-'}:{doc.split}:article:{doc.document_index}:{_sha256_text(doc.text)}"


def _eligible_docs(
    *,
    tokenizer: Any,
    dataset_name: str,
    config: str | None,
    split: str,
    seqlen: int,
) -> list[tuple[Document, list[int], int]]:
    docs = _documents_from_rows(dataset_name, config, split)
    eligible: list[tuple[Document, list[int], int]] = []
    seen_content: set[str] = set()
    for doc in docs:
        content_hash = _sha256_text(doc.text)
        if content_hash in seen_content:
            continue
        seen_content.add(content_hash)
        tokens = [int(token) for token in tokenizer(doc.text, add_special_tokens=False).input_ids]
        count = _window_count(len(tokens), seqlen=seqlen)
        if count > 0:
            eligible.append((doc, tokens, count))
    return eligible


def _assign_documents_to_roles(
    *,
    docs: list[tuple[Document, list[int], int]],
    role_needs: Mapping[str, int],
    split_seed: int,
) -> dict[str, list[tuple[Document, list[int], int]]]:
    rng = random.Random(split_seed)
    shuffled = list(docs)
    rng.shuffle(shuffled)
    assignment = {role: [] for role in role_needs}
    counts = {role: 0 for role in role_needs}
    roles = list(role_needs)
    role_index = 0
    for doc, tokens, count in shuffled:
        remaining = [role for role in roles if counts[role] < role_needs[role]]
        if not remaining:
            break
        role = remaining[role_index % len(remaining)]
        assignment[role].append((doc, tokens, count))
        counts[role] += count
        role_index += 1
    missing = {role: role_needs[role] - counts[role] for role in roles if counts[role] < role_needs[role]}
    if missing:
        raise ValueError(f"insufficient document-level windows for roles: {missing}")
    return assignment


def _draw_role_windows(
    *,
    role_name: str,
    assigned_docs: list[tuple[Document, list[int], int]],
    segments: int,
    seqlen: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(f"{seed}:{role_name}")
    candidates: list[tuple[float, Document, list[int], int]] = []
    for doc, tokens, count in assigned_docs:
        for window_number in range(count):
            candidates.append((rng.random(), doc, tokens, window_number))
    candidates.sort(key=lambda item: item[0])
    if len(candidates) < segments:
        raise ValueError(f"role {role_name!r} has only {len(candidates)} candidate windows")
    windows: list[dict[str, Any]] = []
    used_ranges: dict[str, list[tuple[int, int]]] = {}
    for _rank, doc, tokens, window_number in candidates:
        offset = window_number * seqlen
        doc_key = _doc_key(doc)
        current = (offset, offset + seqlen)
        ranges = used_ranges.setdefault(doc_key, [])
        if any(max(start, current[0]) < min(end, current[1]) for start, end in ranges):
            continue
        token_window = tokens[offset : offset + seqlen]
        windows.append(
            {
                "window_index": len(windows),
                "dataset": doc.dataset,
                "config": doc.config,
                "split": doc.split,
                "document_index": doc.document_index,
                "source_row_start": doc.source_row_start,
                "source_row_end": doc.source_row_end,
                "title": doc.title,
                "raw_document_key": doc_key,
                "raw_text_sha256": _sha256_text(doc.text),
                "token_offset": offset,
                "token_length": seqlen,
                "token_sha256": _sha256_tokens(token_window),
                "token_ids": token_window,
            }
        )
        ranges.append(current)
        if len(windows) >= segments:
            break
    if len(windows) != segments:
        raise ValueError(f"role {role_name!r} requested {segments} windows but drew {len(windows)}")
    return windows


def build_manifest(
    *,
    tokenizer: Any,
    tokenizer_source: str | Path,
    role_specs: Mapping[str, tuple[str, str | None, str, int]] = DEFAULT_ROLE_SPECS,
    seqlen: int = REQUIRED_SEQLEN,
    seed: int = DEFAULT_DRAW_SEED,
    split_seed: int = DEFAULT_SPLIT_SEED,
    source_pool_segments: int = 16,
) -> dict[str, Any]:
    if source_pool_segments < int(role_specs["source_reconstruction"][3]):
        raise ValueError("source_pool_segments must cover source_reconstruction segments")
    role_needs = {role: segments for role, (_dataset, _config, _split, segments) in role_specs.items()}
    role_needs["source_reconstruction"] = max(source_pool_segments, role_needs["source_reconstruction"])

    grouped: dict[tuple[str, str | None, str], dict[str, int]] = {}
    for role, (dataset_name, config, split, _segments) in role_specs.items():
        grouped.setdefault((dataset_name, config, split), {})[role] = role_needs[role]

    assigned_by_role: dict[str, list[tuple[Document, list[int], int]]] = {}
    for (dataset_name, config, split), needs in grouped.items():
        docs = _eligible_docs(
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            config=config,
            split=split,
            seqlen=seqlen,
        )
        assigned = _assign_documents_to_roles(docs=docs, role_needs=needs, split_seed=split_seed)
        assigned_by_role.update(assigned)

    roles: dict[str, Any] = {}
    for role_name in ROLE_ORDER:
        dataset_name, config, split, segments = role_specs[role_name]
        draw_segments = source_pool_segments if role_name == "source_reconstruction" else segments
        windows = _draw_role_windows(
            role_name=role_name,
            assigned_docs=assigned_by_role[role_name],
            segments=draw_segments,
            seqlen=seqlen,
            seed=seed,
        )
        if role_name == "source_reconstruction":
            windows = windows[:segments]
        roles[role_name] = {
            "dataset": dataset_name,
            "config": config,
            "split": split,
            "segments": segments,
            "source_pool_segments": source_pool_segments if role_name == "source_reconstruction" else None,
            "windows": windows,
        }
    manifest = {
        "method": METHOD,
        "seqlen": seqlen,
        "seed": seed,
        "split_seed": split_seed,
        "source_pool_segments": source_pool_segments,
        "role_disjointness": "raw_document_content_hash",
        "tokenizer_identity": tokenizer_identity(tokenizer_source),
        "roles": roles,
        "created_at_unix": time.time(),
    }
    validate_manifest(manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seqlen", type=int, default=REQUIRED_SEQLEN)
    parser.add_argument("--seed", type=int, default=DEFAULT_DRAW_SEED)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--source-segments", type=int, default=4, choices=(2, 4, 8, 16))
    parser.add_argument("--source-pool-segments", type=int, default=16)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.seqlen != REQUIRED_SEQLEN:
        raise SystemExit(f"seqlen must be {REQUIRED_SEQLEN}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    specs = dict(DEFAULT_ROLE_SPECS)
    dataset_name, config, split, _segments = specs["source_reconstruction"]
    specs["source_reconstruction"] = (dataset_name, config, split, int(args.source_segments))
    manifest = build_manifest(
        tokenizer=tokenizer,
        tokenizer_source=args.tokenizer,
        role_specs=specs,
        seqlen=args.seqlen,
        seed=args.seed,
        split_seed=args.split_seed,
        source_pool_segments=args.source_pool_segments,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "manifest": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
