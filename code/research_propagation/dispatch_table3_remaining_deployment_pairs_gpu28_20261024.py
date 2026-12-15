#!/usr/bin/env python3
"""Wait for the main queues, then run the three uncovered Table 3 pairs."""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOGS = RESULTS / "logs"
QUEUE = LOGS / "table3_remaining_deployment_pairs_gpu28_20261024"
RUNNER = PROJECT / "code/research_propagation/run_table3_deployment_pair_20261024.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")

QWEN32 = LOGS / "qwen3_32b_spcr_e13_remaining_wave4_20261023"
FINEGRID = LOGS / "llama2_7b_spcr_e13_finegrid_w44_w51_20261024-175954"
QWEN27_ANCHOR = LOGS / "qwen3_8_27b_autoround_after_bf16_20261024"
QWEN27_SPCR = LOGS / "qwen3_8_27b_spcr_e13_after_preflight_20261024"
LLAMA70_ANCHOR = LOGS / "llama31_70b_instruct_autoround_after_bf16_20261024"
LLAMA70_SPCR = LOGS / "llama31_70b_instruct_spcr_after_autoround_20261024"
TABLEH = LOGS / "qwen3_8b_e13_tableH_after_gpu28_batches_20261024"
TABLED = LOGS / "tableD_direction_consistency_after_tableH_20261024"
TABLE3 = LOGS / "table3_deployment_after_tableD_20261024"
TABLE3_L2 = LOGS / "table3_llama2_deployment_after_tableD_20261024"
IFEVAL8 = LOGS / "llama31_8b_ifeval_after_table3_20261024"

QWEN4_BASE = RUNTIME / "code/research_propagation/results/unified_table_fill_20261021"
QWEN4_ANCHOR = QWEN4_BASE / "anchors/qwen3_4b_w3a16g128_20261021-140823/checkpoint"
QWEN4_QUALITY = QWEN4_BASE / "quality/qwen3_4b_n16_nu1_g16_lambda0p25_qdq0p025_final_quality_20261021-1824/result_summary.json"
QWEN4_SPCR = QWEN4_BASE / "quality/qwen3_4b_n16_nu1_g16_lambda0p25_qdq0p025_final_quality_20261021-1824/quality/final/model"


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "watcher.log").open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value
    return values


def wait_file(path: Path) -> None:
    while not path.is_file() or path.stat().st_size == 0:
        time.sleep(60)


def wait_queue_output(queue: Path) -> tuple[bool, Path | None]:
    while not (queue / "DISPATCHED.txt").is_file() and not (queue / "SKIPPED.txt").is_file():
        time.sleep(60)
    if (queue / "SKIPPED.txt").is_file():
        note(f"dependency skipped: {queue.name}")
        return False, None
    receipt = read_kv(queue / "DISPATCHED.txt")
    output_text = receipt.get("output")
    if not output_text:
        note(f"dependency receipt has no output path: {queue}")
        return False, None
    output = Path(output_text)
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    if (output / "FAILED.txt").is_file():
        note(f"dependency failed: {output}")
        return False, output
    note(f"dependency complete: {output}")
    return True, output


def wait_label_outputs(root: Path, expected: int) -> None:
    wait_file(root / "DISPATCHED.txt")
    log = root / "dispatch.log"
    while True:
        labels = [line.partition("=")[2] for line in log.read_text().splitlines() if line.startswith("label=")]
        if len(labels) >= expected:
            break
        time.sleep(30)
    for label in labels[:expected]:
        output = RESULTS / label
        while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
            time.sleep(60)
        note(f"{label} {'complete' if (output / 'COMPLETED.txt').is_file() else 'failed'}")


def wait_existing_table3() -> None:
    log = TABLE3 / "dispatch.log"
    while not log.is_file() or not any(line.startswith("llama_out=") for line in log.read_text().splitlines()):
        time.sleep(60)
    paths = read_kv(log)
    for key in ("qwen_out", "llama_out"):
        output_text = paths.get(key)
        if not output_text:
            continue
        output = Path(output_text)
        while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
            time.sleep(60)
        note(f"existing {key} {'complete' if (output / 'COMPLETED.txt').is_file() else 'failed'}")


def active_roots() -> int:
    output = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for line in output.splitlines():
        pieces = line.strip().split(maxsplit=1)
        if len(pieces) != 2 or pieces[0].startswith("Z"):
            continue
        try:
            argv = shlex.split(pieces[1])
        except ValueError:
            continue
        if len(argv) >= 2 and argv[0] == "bash":
            script = argv[1]
            if "/code/research_propagation/run_" in script and script.endswith(".sh"):
                count += 1
    return count


def free_gpus() -> list[int]:
    gpu_rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    apps_output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    active_uuids = {line.strip() for line in apps_output.splitlines() if line.strip()}
    available = []
    for gpu, row in enumerate(gpu_rows.splitlines()):
        uuid, used = [part.strip() for part in row.split(",", 1)]
        if used.isdigit() and int(used) <= 2048 and uuid not in active_uuids:
            available.append(gpu)
    return available


def resolve_checkpoint(queue: Path) -> Path | None:
    receipt = read_kv(queue / "DISPATCHED.txt")
    output = Path(receipt.get("output", ""))
    checkpoint = output / "checkpoint_path.txt"
    if not checkpoint.is_file():
        return None
    value = checkpoint.read_text(encoding="utf-8").strip()
    return Path(value) if value else None


def prepare_specs(model: str, group: str, anchor: Path, spcr: Path, summary_path: Path) -> Path | None:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        note(f"missing quality summary for {model}: {summary_path}")
        return None
    accepted = sorted(int(value) for value in summary.get("accepted_blocks", []))
    if summary.get("status") != "complete" or not accepted:
        note(f"no accepted final SPCR model for {model}; leaving its pair blank")
        return None
    if not (anchor / "config.json").is_file() or not (spcr / "config.json").is_file():
        note(f"missing checkpoint config for {model}")
        return None
    bits = summary.get("effective_average_bits") or summary.get("effective_bits")
    if bits is None:
        candidates = [
            spcr / "effective_bitwidth.json",
            spcr.parent / "effective_bitwidth.json",
            spcr.parents[1] / "effective_bitwidth.json",
            spcr.parents[2] / "effective_bitwidth.json",
            summary_path.parent / "effective_bitwidth.json",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            audit = json.loads(path.read_text(encoding="utf-8"))
            bits = audit.get("packed_checkpoint", {}).get("effective_average_bits") or audit.get("effective_average_bits")
            if bits is not None:
                break
    if bits is None:
        note(f"missing effective bitwidth audit for {model}")
        return None
    specs_path = QUEUE / f"{group}_model_specs.json"
    payload = [
        {
            "label": f"{model} AutoRound W3A16/G128 anchor",
            "path": str(anchor),
            "accepted_blocks": [],
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": float(bits),
            "model": model,
            "method": "AutoRound anchor",
        },
        {
            "label": f"{model} fused SPCR E13",
            "path": str(spcr),
            "accepted_blocks": accepted,
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": float(bits),
            "model": model,
            "method": "fused SPCR E13",
        },
    ]
    specs_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    note(f"prepared {model} pair with blocks={accepted}, effective_bits={bits}")
    return specs_path


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if (QUEUE / "COMPLETED.txt").exists() or (QUEUE / "SKIPPED.txt").exists():
        return
    with (QUEUE / "dispatch.lock").open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        (QUEUE / "watcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        (QUEUE / "watcher_state.txt").write_text(
            f"pid={os.getpid()}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n", encoding="utf-8"
        )
        if not RUNNER.is_file():
            raise FileNotFoundError(RUNNER)

        note("waiting for main and existing deployment queues to finish")
        wait_file(QWEN32 / "ALL_COMPLETED.txt")
        while not any(line.startswith("queue_complete=") for line in (FINEGRID / "queue.log").read_text().splitlines()):
            time.sleep(60)
        qwen27_anchor_ok, _ = wait_queue_output(QWEN27_ANCHOR)
        qwen27_spcr_ok, _ = wait_queue_output(QWEN27_SPCR)
        llama70_anchor_ok, _ = wait_queue_output(LLAMA70_ANCHOR)
        llama70_spcr_ok, _ = wait_queue_output(LLAMA70_SPCR)
        wait_label_outputs(TABLEH, 2)
        wait_label_outputs(TABLED, 2)
        wait_existing_table3()
        wait_queue_output(TABLE3_L2)
        wait_file(IFEVAL8 / "COMPLETED.txt")

        pairs: list[tuple[str, str, Path, Path, Path]] = []
        if all(path.is_file() for path in (QWEN4_ANCHOR / "config.json", QWEN4_SPCR / "config.json", QWEN4_QUALITY)):
            pairs.append(("Qwen3-4B", "table3_qwen3_4b", QWEN4_ANCHOR, QWEN4_SPCR, QWEN4_QUALITY))
        else:
            note("Qwen3-4B checkpoint or quality evidence missing")

        if qwen27_anchor_ok and qwen27_spcr_ok:
            qwen27_anchor = resolve_checkpoint(QWEN27_ANCHOR)
            qwen27_output = Path(read_kv(QWEN27_SPCR / "DISPATCHED.txt").get("output", ""))
            if qwen27_anchor:
                pairs.append((
                    "Qwen3.8-27B", "table3_qwen3_8_27b", qwen27_anchor,
                    qwen27_output / "quality/quality/final/model",
                    qwen27_output / "quality/result_summary.json",
                ))
        if llama70_anchor_ok and llama70_spcr_ok:
            llama70_anchor = resolve_checkpoint(LLAMA70_ANCHOR)
            llama70_output = Path(read_kv(LLAMA70_SPCR / "DISPATCHED.txt").get("output", ""))
            if llama70_anchor:
                pairs.append((
                    "Llama3.1-70B-Instruct", "table3_llama31_70b", llama70_anchor,
                    llama70_output / "quality/quality/final/model",
                    llama70_output / "quality/result_summary.json",
                ))

        ready = []
        for model, group, anchor, spcr, summary in pairs:
            specs = prepare_specs(model, group, anchor, spcr, summary)
            if specs:
                ready.append((model, group, specs))
        if not ready:
            (QUEUE / "SKIPPED.txt").write_text(
                f"status=skipped\nreason=no complete missing deployment pairs\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                encoding="utf-8",
            )
            return

        started: list[tuple[str, str, Path]] = []
        for model, group, specs in ready:
            while True:
                roots = active_roots()
                available = free_gpus()
                if roots < 6 and available:
                    gpu = available[0]
                    break
                time.sleep(30)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            label = f"{group}_{stamp}"
            output = RESULTS / label
            log_path = LOGS / f"{label}.launcher.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    ["bash", str(RUNNER), str(gpu), label, str(specs), str(output)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            with (QUEUE / "dispatch.log").open("a", encoding="utf-8") as receipt:
                receipt.write(
                    f"model={model}\ngpu={gpu}\nlabel={label}\nrunner_pid={proc.pid}\n"
                    f"output={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
                )
            started.append((model, label, output))
            note(f"dispatched {model} on GPU {gpu}, pid={proc.pid}")
            time.sleep(5)

        (QUEUE / "DISPATCHED.txt").write_text(
            f"status=dispatched\nmodels={len(started)}\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        completed_models = []
        failed_models = []
        for model, label, output in started:
            while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
                time.sleep(60)
            if (output / "COMPLETED.txt").is_file():
                completed_models.append(model)
                note(f"{label} complete")
            else:
                failed_models.append(model)
                note(f"{label} failed")
        expected = {"Qwen3-4B", "Qwen3.8-27B", "Llama3.1-70B-Instruct"}
        missing_models = sorted(expected - set(completed_models))
        state = "complete" if not missing_models and not failed_models else "partial"
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={state}\ncompleted_models={','.join(completed_models)}\n"
            f"missing_or_failed_models={','.join(missing_models)}\n"
            f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
