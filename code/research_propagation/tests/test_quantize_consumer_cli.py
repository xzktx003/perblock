from __future__ import annotations

import sys

from research_propagation.quantize_consumer_projected import parse_args


def test_low_gpu_memory_mode_is_opt_in(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["quantize_consumer_projected.py", "--model", "model", "--output-dir", "out"],
    )

    args = parse_args()

    assert args.low_gpu_mem_usage is False


def test_low_gpu_memory_mode_can_be_enabled(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quantize_consumer_projected.py",
            "--model",
            "model",
            "--output-dir",
            "out",
            "--low-gpu-mem-usage",
        ],
    )

    args = parse_args()

    assert args.low_gpu_mem_usage is True


def test_auto_gptq_export_can_be_selected(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quantize_consumer_projected.py",
            "--model",
            "model",
            "--output-dir",
            "out",
            "--export-format",
            "auto_gptq",
        ],
    )

    args = parse_args()

    assert args.export_format == "auto_gptq"
