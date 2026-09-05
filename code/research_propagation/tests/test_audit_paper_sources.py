from pathlib import Path

import pytest

from research_propagation.audit_paper_sources import (
    _brace_balance,
    _source_version,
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
