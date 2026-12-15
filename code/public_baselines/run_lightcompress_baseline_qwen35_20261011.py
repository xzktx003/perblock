#!/usr/bin/env python3
"""Run a pinned LightCompress baseline on exactly one visible GPU.

The external repository remains outside the project tree. This runner records
the resolved configuration, upstream commit, environment, wall time, and full
stdout under the project result directory so the public baseline is auditable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help=(
            "Optional external directory for large checkpoint artifacts. "
            "Logs, manifest, and resolved config remain in --output-dir."
        ),
    )
    parser.add_argument(
        "--entrypoint-script",
        type=Path,
        help="Optional local bootstrap script run by torch.distributed.run.",
    )
    parser.add_argument("--expected-commit", required=True)
    return parser.parse_args()


def check_single_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if len(devices) != 1:
        raise RuntimeError(f"Set CUDA_VISIBLE_DEVICES to exactly one physical GPU before launch; got {visible!r}.")
    return devices[0]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def package_versions() -> dict[str, str]:
    names = [
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "easydict",
        "einops",
        "qtorch",
        "timm",
    ]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def checkout_diff(root: Path) -> tuple[bool, str]:
    diff = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--binary"],
    )
    return bool(diff), hashlib.sha256(diff).hexdigest()


def main() -> None:
    args = parse_args()
    physical_gpu = check_single_gpu()
    external_root = args.external_root.resolve()
    config_path = args.config.resolve()
    entrypoint = (
        args.entrypoint_script.resolve()
        if args.entrypoint_script is not None
        else external_root / "llmc" / "__main__.py"
    )
    output_dir = args.output_dir.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else output_dir

    if not (external_root / "llmc" / "__main__.py").is_file():
        raise FileNotFoundError(f"Invalid LightCompress checkout: {external_root}")
    if not entrypoint.is_file():
        raise FileNotFoundError(f"Invalid LightCompress entrypoint: {entrypoint}")
    commit = subprocess.check_output(["git", "-C", str(external_root), "rev-parse", "HEAD"], text=True).strip()
    if commit != args.expected_commit:
        raise RuntimeError(f"LightCompress commit mismatch: expected {args.expected_commit}, got {commit}")
    checkout_dirty, checkout_diff_sha256 = checkout_diff(external_root)

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config["save"]["save_path"] = str(checkpoint_dir)
    resolved_config = output_dir / "resolved_config.yml"
    with resolved_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    port = free_port()
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc_per_node=1",
        f"--master_port={port}",
        str(entrypoint),
        "--config",
        str(resolved_config),
        "--task_id",
        str(port),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(external_root), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["LIGHTCOMPRESS_ROOT"] = str(external_root)
    env["TOKENIZERS_PARALLELISM"] = "false"

    manifest = {
        "upstream": "https://github.com/ModelTC/LightCompress",
        "upstream_commit": commit,
        "checkout_dirty": checkout_dirty,
        "checkout_diff_sha256": checkout_diff_sha256,
        "source_config": str(config_path),
        "resolved_config": str(resolved_config),
        "entrypoint_script": str(entrypoint),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "physical_gpu": physical_gpu,
        "visible_gpu_count": 1,
        "torch_cuda_device_count": torch.cuda.device_count(),
        "command": command,
        "packages": package_versions(),
        "start_time_unix": time.time(),
    }
    log_path = output_dir / "run.log"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=external_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_handle.write(line)
            log_handle.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        return_code = process.wait()

    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["return_code"] = return_code
    manifest["completed"] = return_code == 0
    manifest["end_time_unix"] = time.time()
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if return_code != 0:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
