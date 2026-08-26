#!/usr/bin/env python3
"""Audit a versioned LaTeX source package against machine-readable evidence."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
CITE_RE = re.compile(r"\\cite[pt]?\{([^}]+)\}")
BIB_KEY_RE = re.compile(r"^@\w+\{([^,]+),", re.MULTILINE)


def _resolve_tex_path(root: Path, raw: str) -> Path:
    path = root / raw
    return path if path.suffix else path.with_suffix(".tex")


def collect_tex_sources(main_tex: Path) -> list[Path]:
    """Return the recursively included TeX source closure."""
    root = main_tex.parent
    pending = [main_tex.resolve()]
    seen: set[Path] = set()
    ordered: list[Path] = []
    while pending:
        path = pending.pop(0)
        if path in seen:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"missing TeX input: {path}")
        seen.add(path)
        ordered.append(path)
        text = path.read_text(encoding="utf-8")
        for raw in INPUT_RE.findall(text):
            pending.append(_resolve_tex_path(root, raw).resolve())
    return ordered


def _brace_balance(text: str) -> int:
    """Count unescaped brace balance after removing TeX comments."""
    balance = 0
    for line in text.splitlines():
        line = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        balance += len(re.findall(r"(?<!\\)\{", line))
        balance -= len(re.findall(r"(?<!\\)\}", line))
        if balance < 0:
            return balance
    return balance


def _round_percent(value: float) -> str:
    return f"{100.0 * value:.2f}"


def audit(main_tex: Path, repo_root: Path) -> dict[str, object]:
    sources = collect_tex_sources(main_tex)
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    unbalanced = [
        str(path.relative_to(repo_root))
        for path in sources
        if _brace_balance(path.read_text(encoding="utf-8")) != 0
    ]

    bib_path = repo_root / "references.bib"
    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(BIB_KEY_RE.findall(bib_text))
    cited_keys = {
        key.strip()
        for group in CITE_RE.findall(source_text)
        for key in group.split(",")
    }
    missing_citations = sorted(cited_keys - bib_keys)

    generation = json.loads(
        (
            repo_root
            / "code/research_propagation/results/generation_qwen3_4b_w3_s42_20260822/paired_summary.json"
        ).read_text(encoding="utf-8")
    )
    w2 = json.loads(
        (
            repo_root
            / "code/research_propagation/results/qwen3_4b_instruct_w2_s42_best_20260822-1938/ppl_summary.json"
        ).read_text(encoding="utf-8")
    )
    expected_literals = {
        "gsm8k_baseline_flexible": _round_percent(
            generation["baseline"]["flexible_exact_match"]
        ),
        "gsm8k_candidate_flexible": _round_percent(
            generation["candidate"]["flexible_exact_match"]
        ),
        "gsm8k_flexible_gain": f'{100.0 * generation["difference_candidate_minus_baseline"]["flexible_exact_match"]:.2f}',
        "w2_baseline_test_ppl": f'{w2["baseline_test_ppl"]:.2f}',
        "w2_candidate_test_ppl": f'{w2["candidate_test_ppl"]:.2f}',
    }
    missing_evidence_literals = {
        name: literal
        for name, literal in expected_literals.items()
        if literal not in source_text
    }

    required_inputs = {
        "sec/abstract_v2.tex",
        "sec/introduction_v2.tex",
        "sec/related_work_v2.tex",
        "sec/method_v2.tex",
        "sec/experiment_v2.tex",
        "sec/conclusion_v2.tex",
        "appendix/additional_results_v2.tex",
    }
    source_relpaths = {str(path.relative_to(repo_root)) for path in sources}
    missing_required_inputs = sorted(required_inputs - source_relpaths)
    required_artifacts = {
        "reviews",
        "sec",
        "tab",
        "img",
        "code",
        "docs",
        "appendix",
        "template",
        "papers",
        "papers/paper_zh_v2.md",
        "references.bib",
        "template/iclr2026_conference.sty",
        "template/iclr2026_conference.bst",
    }
    missing_required_artifacts = sorted(
        artifact
        for artifact in required_artifacts
        if not (repo_root / artifact).exists()
    )
    compiler = next(
        (
            name
            for name in ("latexmk", "pdflatex", "tectonic", "xelatex")
            if shutil.which(name)
        ),
        None,
    )

    passed = not (
        unbalanced
        or missing_citations
        or missing_evidence_literals
        or missing_required_inputs
        or missing_required_artifacts
    )
    return {
        "main_tex": str(main_tex.relative_to(repo_root)),
        "passed": passed,
        "source_files": sorted(source_relpaths),
        "unbalanced_braces": unbalanced,
        "missing_citations": missing_citations,
        "missing_evidence_literals": missing_evidence_literals,
        "missing_required_inputs": missing_required_inputs,
        "missing_required_artifacts": missing_required_artifacts,
        "expected_evidence_literals": expected_literals,
        "latex_compiler_available": compiler is not None,
        "latex_compiler": compiler,
        "pdf_compilation_tested": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path("qdq_trust_v2.tex"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    main_tex = args.main if args.main.is_absolute() else repo_root / args.main
    result = audit(main_tex.resolve(), repo_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not result["passed"]:
        raise SystemExit("paper source audit failed")


if __name__ == "__main__":
    main()
