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
GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:eqref|ref)\{([^}]+)\}")
BEGIN_RE = re.compile(r"\\begin\{([^}]+)\}")
END_RE = re.compile(r"\\end\{([^}]+)\}")
VERSION_RE = re.compile(r"_v(\d+)$")
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^]]*\]\(([^)]+)\)")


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


def _source_version(main_tex: Path) -> int | None:
    match = VERSION_RE.search(main_tex.stem)
    return int(match.group(1)) if match else None


def _v15_evidence(repo_root: Path) -> dict[str, str]:
    """Resolve the V15 70B claims from formal machine-readable artifacts."""

    result_root = (
        repo_root
        / "code/research_propagation/results/llama3_70b_w3_dprq_gptq_anchor_certified_20260904-222500"
    )
    quality = json.loads((result_root / "quality_gate.json").read_text(encoding="utf-8"))
    screen = json.loads((result_root / "screen.json").read_text(encoding="utf-8"))
    candidate = json.loads(
        (
            repo_root
            / "code/research_propagation/results/llama3_70b_w3_dprq_candidate_128x2048_i200_20260904-124200/wikitext2_ppl_full.json"
        ).read_text(encoding="utf-8")
    )
    autoround = json.loads(
        (
            repo_root
            / "code/research_propagation/results/llama3_70b_w3_autoround_reference_i200_auto_round_20260904-085841/wikitext2_ppl_full.json"
        ).read_text(encoding="utf-8")
    )
    positive_blocks = sum(
        float(item["deltas"]["nll_improvement"]) >= 1e-5
        for item in screen["decisions"]
    )
    return {
        "llama70b_final_ppl": f'{quality["ppl"]:.4f}',
        "llama70b_macro_percent": f'{100.0 * quality["six_task_macro"]:.4f}',
        "llama70b_packed_bpw": f'{quality["packed_average_bits"]:.6f}',
        "llama70b_candidate_ppl": f'{candidate["perplexity"]:.4f}',
        "llama70b_autoround_ppl": f'{autoround["perplexity"]:.4f}',
        "llama70b_positive_screen_blocks": f"{positive_blocks} 个",
        "llama70b_empty_fallback": "0/80",
    }


def _v16_evidence(repo_root: Path) -> dict[str, str]:
    """Resolve the V16 CIRS and recent-baseline claims from saved artifacts."""

    cirs_root = (
        repo_root
        / "code/research_propagation/results/qwen3_4b_w3_finite_resolution_cirs_20260906"
    )
    quality = json.loads((cirs_root / "quality_gate.json").read_text(encoding="utf-8"))
    selection = json.loads(
        (cirs_root / "finite_resolution_selection.json").read_text(encoding="utf-8")
    )
    interaction = json.loads(
        (
            repo_root
            / "code/research_propagation/results/qwen3_4b_w3_interaction_risk_stratified_8x24_20260905/interaction_risk_selection.json"
        ).read_text(encoding="utf-8")
    )
    slider = json.loads(
        (
            repo_root
            / "code/public_baselines/results/sliderquant_qwen3_4b_w3_128x2048_e20_20260905/final_summary.json"
        ).read_text(encoding="utf-8")
    )
    d2quant = json.loads(
        (
            repo_root
            / "code/public_baselines/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905/final_summary.json"
        ).read_text(encoding="utf-8")
    )
    gate = selection["gate"]
    screen_safe = sum(
        bool(item["exact_screen_gate"]["accepted"])
        for item in interaction["exact_screen_results"]
    )
    evidence = _v15_evidence(repo_root)
    evidence.update(
        {
            "cirs_ppl": f'{quality["ppl"]:.4f}',
            "cirs_macro_percent": f'{100.0 * quality["six_task_macro"]:.4f}',
            "cirs_actual_bpw": f'{quality["actual_average_bits"]:.6f}',
            "cirs_dprq_ppl": f'{quality["dprq_ppl"]:.4f}',
            "cirs_dprq_macro_percent": f'{100.0 * quality["dprq_macro"]:.4f}',
            "cirs_nll_improvement": f'{gate["deltas"]["nll_improvement"]:.6f}',
            "cirs_margin_regression": f'{gate["deltas"]["mean_margin_violation"]:.6f}',
            "cirs_flip_regression": f'{gate["deltas"]["confident_flip_rate"]:.6f}',
            "cirs_margin_radius": f'{gate["resolution"]["margin_radius"]:.6f}',
            "cirs_flip_radius": f'{gate["resolution"]["flip_rate_radius"]:.6f}',
            "cirs_pair_count": str(interaction["measured_pair_count"]),
            "cirs_negative_pair_count": str(interaction["negative_nll_interactions"]),
            "cirs_exact_safe": f'{screen_safe}/{len(interaction["exact_screen_results"])}',
            "cirs_not_dual_dominance": "不能写成双指标统治",
            "slider_ppl": f'{slider["ppl"]:.4f}',
            "slider_macro_percent": f'{100.0 * slider["six_task_macro"]:.4f}',
            "d2quant_failed_ppl_scientific_prefix": f'{d2quant["ppl"]:.2e}'[:4],
        }
    )
    return evidence


def _v17_evidence(repo_root: Path) -> dict[str, str]:
    """Resolve cross-scale CIRS claims from formal saved artifacts."""

    evidence = _v16_evidence(repo_root)
    result_base = repo_root / "code/research_propagation/results"
    roots = {
        "8b": result_base / "qwen3_8b_w3_cirs_finite_8x24_20260906-021049",
        "14b": result_base / "qwen3_14b_w3_cirs_pack_bridge_20260906-083511",
        "dprq_4b": result_base / "qwen3_4b_w3_dprq_packed_audit_20260906-104828",
        "dprq_8b": result_base / "qwen3_8b_w3_dprq_packed_audit_20260906-112731",
    }
    quality_8b = json.loads((roots["8b"] / "quality_gate.json").read_text(encoding="utf-8"))
    raw_8b = json.loads(
        (roots["8b"] / "interaction_risk_selection.json").read_text(encoding="utf-8")
    )
    quality_14b = json.loads(
        (roots["14b"] / "quality_gate.json").read_text(encoding="utf-8")
    )
    original_14b = result_base / "qwen3_14b_w3_cirs_finite_8x24_20260906-043858"
    raw_14b = json.loads(
        (original_14b / "interaction_risk_selection.json").read_text(encoding="utf-8")
    )
    bridge_14b = json.loads(
        (roots["14b"] / "packing_bridge_audit.json").read_text(encoding="utf-8")
    )
    dprq_4b = json.loads(
        (roots["dprq_4b"] / "quality_gate.json").read_text(encoding="utf-8")
    )
    dprq_8b = json.loads(
        (roots["dprq_8b"] / "quality_gate.json").read_text(encoding="utf-8")
    )
    safe_8b = sum(
        bool(item["exact_screen_gate"]["accepted"])
        for item in raw_8b["exact_screen_results"]
    )
    safe_14b = sum(
        bool(item["exact_screen_gate"]["accepted"])
        for item in raw_14b["exact_screen_results"]
    )
    evidence.update(
        {
            "cirs_8b_ppl": f'{quality_8b["ppl"]:.4f}',
            "cirs_8b_macro_percent": f'{100.0 * quality_8b["six_task_macro"]:.4f}',
            "cirs_8b_actual_bpw": f'{quality_8b["actual_average_bits"]:.6f}',
            "cirs_8b_negative_pairs": str(raw_8b["negative_nll_interactions"]),
            "cirs_8b_exact_safe": f'{safe_8b}/{len(raw_8b["exact_screen_results"])}',
            "cirs_14b_ppl": f'{quality_14b["ppl"]:.4f}',
            "cirs_14b_macro_percent": f'{100.0 * quality_14b["six_task_macro"]:.4f}',
            "cirs_14b_actual_bpw": f'{quality_14b["actual_average_bits"]:.6f}',
            "cirs_14b_negative_pairs": str(raw_14b["negative_nll_interactions"]),
            "cirs_14b_exact_safe": f'{safe_14b}/{len(raw_14b["exact_screen_results"])}',
            "cirs_14b_converted_qzeros": f'{bridge_14b["converted_qzeros"]} 个',
            "dprq_4b_packed_bpw": f'{dprq_4b["actual_average_bits"]:.6f}',
            "dprq_4b_packed_ppl": f'{dprq_4b["ppl"]:.4f}',
            "dprq_8b_packed_bpw": f'{dprq_8b["actual_average_bits"]:.6f}',
            "dprq_8b_packed_ppl": f'{dprq_8b["ppl"]:.4f}',
        }
    )
    return evidence


def _v18_evidence(repo_root: Path) -> dict[str, str]:
    """Resolve the Qwen3-32B CIRS claims from formal saved artifacts."""

    evidence = _v17_evidence(repo_root)
    result_root = (
        repo_root
        / "code/research_propagation/results/qwen3_32b_w3_cirs_finite_8x24_20260906-124355"
    )
    quality = json.loads((result_root / "quality_gate.json").read_text(encoding="utf-8"))
    selection = json.loads(
        (result_root / "finite_resolution_selection.json").read_text(encoding="utf-8")
    )
    interaction = json.loads(
        (result_root / "interaction_risk_selection.json").read_text(encoding="utf-8")
    )
    composition = json.loads(
        (result_root / "composition.json").read_text(encoding="utf-8")
    )
    safe = sum(
        bool(item["exact_screen_gate"]["accepted"])
        for item in interaction["exact_screen_results"]
    )
    gate = selection["gate"]
    evidence.update(
        {
            "cirs_32b_ppl": f'{quality["ppl"]:.4f}',
            "cirs_32b_macro_percent": f'{100.0 * quality["six_task_macro"]:.4f}',
            "cirs_32b_actual_bpw": f'{quality["actual_average_bits"]:.6f}',
            "cirs_32b_singletons": f'{len(interaction["singleton_risks"])} 个',
            "cirs_32b_shortlist": f'K={len(interaction["shortlist"])}',
            "cirs_32b_pair_count": str(interaction["measured_pair_count"]),
            "cirs_32b_negative_pairs": str(interaction["negative_nll_interactions"]),
            "cirs_32b_exact_safe": f'{safe}/{len(interaction["exact_screen_results"])}',
            "cirs_32b_nll_improvement": f'{gate["deltas"]["nll_improvement"]:.6f}',
            "cirs_32b_margin_regression_magnitude": f'{abs(gate["deltas"]["mean_margin_violation"]):.6f}',
            "cirs_32b_flip_regression": f'{gate["deltas"]["confident_flip_rate"]:.6f}',
            "cirs_32b_converted_qzeros": f'{composition["packing_bridge"]["converted_qzeros"]} 个',
            "cirs_32b_tessera_ppl_improvement_percent": f'{100.0 * quality["ppl_relative_improvement_vs_anchor"]:.4f}',
            "cirs_32b_omni_ppl_gap_percent": f'{quality["external_pareto_reference"]["ppl_change_percent"]:.4f}',
            "cirs_32b_autoround_ppl_improvement_percent": f'{100.0 * quality["ppl_relative_improvement_vs_competitor"]:.4f}',
        }
    )
    return evidence


def _v19_evidence(repo_root: Path) -> dict[str, str]:
    """Resolve the Llama-3.1-8B CIRS boundary claims from saved artifacts."""

    evidence = _v18_evidence(repo_root)
    result_root = (
        repo_root
        / "code/research_propagation/results/llama31_8b_w3_cirs_finite_8x24_20260906-214518"
    )
    quality = json.loads((result_root / "quality_gate.json").read_text(encoding="utf-8"))
    selection = json.loads(
        (result_root / "finite_resolution_selection.json").read_text(encoding="utf-8")
    )
    interaction = json.loads(
        (result_root / "interaction_risk_selection.json").read_text(encoding="utf-8")
    )
    cleanup = json.loads(
        (result_root / "checkpoint_cleanup.json").read_text(encoding="utf-8")
    )
    safe = sum(
        bool(item["exact_screen_gate"]["accepted"])
        for item in interaction["exact_screen_results"]
    )
    gate = selection["gate"]
    evidence.update(
        {
            "cirs_llama8b_ppl": f'{quality["ppl"]:.4f}',
            "cirs_llama8b_macro_percent": f'{100.0 * quality["six_task_macro"]:.4f}',
            "cirs_llama8b_actual_bpw": f'{quality["actual_average_bits"]:.6f}',
            "cirs_llama8b_singletons": f'{len(interaction["singleton_risks"])} 个',
            "cirs_llama8b_pair_count": str(interaction["measured_pair_count"]),
            "cirs_llama8b_negative_pairs": str(interaction["negative_nll_interactions"]),
            "cirs_llama8b_exact_safe": f'{safe}/{len(interaction["exact_screen_results"])}',
            "cirs_llama8b_nll_improvement": f'{gate["deltas"]["nll_improvement"]:.6f}',
            "cirs_llama8b_margin_improvement": f'{abs(gate["deltas"]["mean_margin_violation"]):.6f}',
            "cirs_llama8b_flip_improvement": f'{abs(gate["deltas"]["confident_flip_rate"]):.6f}',
            "cirs_llama8b_autoround_ppl_improvement_percent": f'{100.0 * quality["ppl_relative_improvement_vs_anchor"]:.4f}',
            "cirs_llama8b_dprq_ppl_regression_percent": f'{-100.0 * quality["ppl_relative_improvement_vs_competitor"]:.4f}',
            "cirs_llama8b_dprq_macro_gap_pp": f'{abs(quality["macro_change_vs_competitor_percentage_points"]):.4f}',
            "cirs_llama8b_cleanup_bytes": f'{cleanup["freed_bytes"]:,}',
            "cirs_llama8b_dominated": "被 DPRQ 严格支配",
        }
    )
    return evidence


def audit(main_tex: Path, repo_root: Path) -> dict[str, object]:
    sources = collect_tex_sources(main_tex)
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    source_version = _source_version(main_tex)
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

    if source_version == 2:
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
    elif source_version == 15:
        expected_literals = _v15_evidence(repo_root)
    elif source_version == 16:
        expected_literals = _v16_evidence(repo_root)
    elif source_version == 17:
        expected_literals = _v17_evidence(repo_root)
    elif source_version == 18:
        expected_literals = _v18_evidence(repo_root)
    elif source_version == 19:
        expected_literals = _v19_evidence(repo_root)
    else:
        expected_literals = {}
    missing_evidence_literals = {
        name: literal
        for name, literal in expected_literals.items()
        if literal not in source_text
    }

    suffix = f"_v{source_version}" if source_version is not None else ""
    required_inputs = {
        f"sec/abstract{suffix}.tex",
        f"sec/introduction{suffix}.tex",
        f"sec/related_work{suffix}.tex",
        f"sec/method{suffix}.tex",
        f"sec/experiment{suffix}.tex",
        f"sec/conclusion{suffix}.tex",
        f"appendix/additional_results{suffix}.tex",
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
        f"papers/paper_zh{suffix}.md",
        "references.bib",
        "template/iclr2026_conference.sty",
        "template/iclr2026_conference.bst",
    }
    missing_required_artifacts = sorted(
        artifact
        for artifact in required_artifacts
        if not (repo_root / artifact).exists()
    )
    markdown_path = repo_root / f"papers/paper_zh{suffix}.md"
    markdown_text = markdown_path.read_text(encoding="utf-8") if markdown_path.is_file() else ""
    required_markdown_sections = {
        "abstract": "## 摘要",
        "introduction": "## 1. 引言",
        "related_work": "## 2. 相关工作",
        "method": "## 3. 方法",
        "experiment": "## 5. 实验结果",
        "conclusion": "## 7. 结论",
        "references": "## 参考文献",
    }
    missing_markdown_sections = sorted(
        name
        for name, heading in required_markdown_sections.items()
        if heading not in markdown_text
    )
    missing_markdown_evidence_literals = {
        name: literal
        for name, literal in expected_literals.items()
        if literal not in markdown_text
    }
    markdown_images = sorted(set(MARKDOWN_IMAGE_RE.findall(markdown_text)))
    missing_markdown_images = sorted(
        raw
        for raw in markdown_images
        if not (markdown_path.parent / raw).resolve().is_file()
    )
    graphics = sorted(set(GRAPHICS_RE.findall(source_text)))
    missing_graphics = sorted(
        raw for raw in graphics if not (repo_root / raw).is_file()
    )
    labels = LABEL_RE.findall(source_text)
    duplicate_labels = sorted({label for label in labels if labels.count(label) > 1})
    references = {ref for ref in REF_RE.findall(source_text) if not ref.startswith("#")}
    missing_label_references = sorted(references - set(labels))
    environment_mismatches = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        begins = BEGIN_RE.findall(text)
        ends = END_RE.findall(text)
        names = sorted(set(begins) | set(ends))
        for name in names:
            if begins.count(name) != ends.count(name):
                environment_mismatches.append(
                    {
                        "file": str(path.relative_to(repo_root)),
                        "environment": name,
                        "begin": begins.count(name),
                        "end": ends.count(name),
                    }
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
        or missing_graphics
        or duplicate_labels
        or missing_label_references
        or environment_mismatches
        or missing_markdown_sections
        or missing_markdown_evidence_literals
        or missing_markdown_images
    )
    return {
        "main_tex": str(main_tex.relative_to(repo_root)),
        "source_version": source_version,
        "passed": passed,
        "source_files": sorted(source_relpaths),
        "unbalanced_braces": unbalanced,
        "missing_citations": missing_citations,
        "missing_evidence_literals": missing_evidence_literals,
        "missing_required_inputs": missing_required_inputs,
        "missing_required_artifacts": missing_required_artifacts,
        "markdown_source": str(markdown_path.relative_to(repo_root)),
        "missing_markdown_sections": missing_markdown_sections,
        "missing_markdown_evidence_literals": missing_markdown_evidence_literals,
        "markdown_images": markdown_images,
        "missing_markdown_images": missing_markdown_images,
        "graphics": graphics,
        "missing_graphics": missing_graphics,
        "duplicate_labels": duplicate_labels,
        "missing_label_references": missing_label_references,
        "environment_mismatches": environment_mismatches,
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
