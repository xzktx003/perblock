from pathlib import Path

import pytest

from research_propagation.audit_paper_sources import (
    _brace_balance,
    _source_version,
    _v16_evidence,
    _v17_evidence,
    _v18_evidence,
    _v19_evidence,
    collect_tex_sources,
)


def test_collect_tex_sources_recurses_and_adds_tex_suffix(tmp_path: Path) -> None:
    main = tmp_path / "main.tex"
    section = tmp_path / "sec" / "method.tex"
    section.parent.mkdir()
    main.write_text(r"\input{sec/method}", encoding="utf-8")
    section.write_text(r"\section{Method}", encoding="utf-8")
    assert collect_tex_sources(main) == [main.resolve(), section.resolve()]


def test_collect_tex_sources_fails_on_missing_input(tmp_path: Path) -> None:
    main = tmp_path / "main.tex"
    main.write_text(r"\input{sec/missing}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing TeX input"):
        collect_tex_sources(main)


def test_brace_balance_ignores_comments_and_escaped_braces() -> None:
    assert _brace_balance("{ok} % {ignored\n\\{literal\\}") == 0
    assert _brace_balance("{missing") == 1


def test_source_version_uses_versioned_main_stem() -> None:
    assert _source_version(Path("qdq_trust_v15.tex")) == 15
    assert _source_version(Path("paper.tex")) is None


def test_v16_evidence_is_resolved_from_machine_artifacts() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    evidence = _v16_evidence(repo_root)
    assert evidence["cirs_ppl"] == "11.7515"
    assert evidence["cirs_exact_safe"] == "14/36"
    assert evidence["slider_ppl"] == "12.4423"
    assert evidence["d2quant_failed_ppl_scientific_prefix"] == "2.61"


def test_v17_evidence_is_resolved_from_machine_artifacts() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    evidence = _v17_evidence(repo_root)
    assert evidence["cirs_8b_ppl"] == "11.0409"
    assert evidence["cirs_8b_exact_safe"] == "15/36"
    assert evidence["cirs_14b_ppl"] == "9.5417"
    assert evidence["cirs_14b_exact_safe"] == "11/36"
    assert evidence["cirs_14b_converted_qzeros"] == "28 个"
    assert evidence["dprq_4b_packed_bpw"] == "4.391757"
    assert evidence["dprq_4b_packed_ppl"] == "11.6873"
    assert evidence["dprq_8b_packed_bpw"] == "5.101838"
    assert evidence["dprq_8b_packed_ppl"] == "11.1429"


def test_v18_evidence_is_resolved_from_machine_artifacts() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    evidence = _v18_evidence(repo_root)
    assert evidence["cirs_32b_ppl"] == "8.2412"
    assert evidence["cirs_32b_macro_percent"] == "73.7052"
    assert evidence["cirs_32b_actual_bpw"] == "3.759005"
    assert evidence["cirs_32b_singletons"] == "64 个"
    assert evidence["cirs_32b_shortlist"] == "K=40"
    assert evidence["cirs_32b_pair_count"] == "780"
    assert evidence["cirs_32b_negative_pairs"] == "379"
    assert evidence["cirs_32b_exact_safe"] == "31/36"
    assert evidence["cirs_32b_converted_qzeros"] == "77 个"
    assert evidence["cirs_32b_tessera_ppl_improvement_percent"] == "0.8860"
    assert evidence["cirs_32b_omni_ppl_gap_percent"] == "0.2314"
    assert evidence["cirs_32b_autoround_ppl_improvement_percent"] == "3.8359"


def test_v19_evidence_is_resolved_from_machine_artifacts() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    evidence = _v19_evidence(repo_root)
    assert evidence["cirs_llama8b_ppl"] == "8.5404"
    assert evidence["cirs_llama8b_macro_percent"] == "65.2424"
    assert evidence["cirs_llama8b_actual_bpw"] == "4.830352"
    assert evidence["cirs_llama8b_singletons"] == "32 个"
    assert evidence["cirs_llama8b_pair_count"] == "496"
    assert evidence["cirs_llama8b_negative_pairs"] == "346"
    assert evidence["cirs_llama8b_exact_safe"] == "36/36"
    assert evidence["cirs_llama8b_nll_improvement"] == "0.010779"
    assert evidence["cirs_llama8b_autoround_ppl_improvement_percent"] == "1.6488"
    assert evidence["cirs_llama8b_dprq_ppl_regression_percent"] == "0.1906"
    assert evidence["cirs_llama8b_dprq_macro_gap_pp"] == "0.5111"
    assert evidence["cirs_llama8b_cleanup_bytes"] == "4,866,001,161"
