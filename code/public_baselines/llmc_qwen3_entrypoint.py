"""Bootstrap LightCompress's Qwen3 adapter before its CLI loads the registry."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    external_root = Path(os.environ.get("LIGHTCOMPRESS_ROOT", Path.cwd())).resolve()
    llmc_dir = external_root / "llmc"
    if not (llmc_dir / "__main__.py").is_file():
        raise FileNotFoundError(f"Expected LightCompress checkout in {external_root}")
    if str(external_root) not in sys.path:
        sys.path.insert(0, str(external_root))

    # The shared checkout has a user-modified models/__init__.py that no longer
    # imports Qwen3. Import the adapter explicitly instead of editing that tree.
    import llmc.models.qwen3  # noqa: F401

    runpy.run_path(str(llmc_dir / "__main__.py"), run_name="__main__")


if __name__ == "__main__":
    main()
