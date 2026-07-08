#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PYTHON37 = Path("/data01/home/chenzx/anaconda3/bin/python3.7")
BOOTSTRAP = r"""
import marshal
import pathlib
import sys

pyc_path = pathlib.Path(sys.argv[1])
source_path = pathlib.Path(sys.argv[2])
original_executable = sys.argv[3]

with pyc_path.open('rb') as handle:
    handle.read(16)
    code = marshal.load(handle)

sys.argv = [str(source_path), *sys.argv[4:]]
sys.path[0] = str(source_path.parent)
sys.executable = original_executable

globals_dict = {
    '__name__': '__main__',
    '__file__': str(source_path),
    '__package__': None,
    '__cached__': str(pyc_path),
}
exec(code, globals_dict)
"""


def run_compiled_entry(script_name: str) -> int:
    source_path = Path(__file__).resolve().parent / f"{script_name}.py"
    pyc_path = Path(__file__).resolve().parent / "__pycache__" / f"{script_name}.cpython-37.pyc"
    if not PYTHON37.is_file():
        raise SystemExit(f"python3.7 not found: {PYTHON37}")
    if not pyc_path.is_file():
        raise SystemExit(f"compiled entry not found: {pyc_path}")
    completed = subprocess.run([
        str(PYTHON37),
        "-c",
        BOOTSTRAP,
        str(pyc_path),
        str(source_path),
        sys.executable,
        *sys.argv[1:],
    ])
    return completed.returncode