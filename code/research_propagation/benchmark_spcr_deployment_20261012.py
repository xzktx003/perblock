"""Measure native checkpoint prefill and fixed-length cached decode on one GPU.

Model specs are a JSON list with label, path, accepted_blocks and representation
(``packed`` or ``fake_quant``). Optional comparison_group identifies paired models.
Outputs are persisted after every workload; partial records remain incomplete.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any


# This is the runner version that produced the in-progress Qwen3.8-27B
# deployment receipt resumed for the paper's Table 3 gap fill.
SUPPORTED_RESUME_SCRIPT_SHA256 = {
    "b6e82f248f69ca40f9a40f850c49ea6b10237c1143b4df6822ffe9896118965f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-specs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32", "auto"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--context-lengths", default="512,2048")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--measure-iters", type=int, default=30)
    parser.add_argument("--peer-wait-timeout-seconds", type=int, default=0,
                        help="Wait for other compute processes on the physical GPU before loading/warmup/measurement. 0 means wait without a fixed timeout.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt-text", default="A deterministic prompt for measuring quantized language model deployment latency. ")
    parser.add_argument("--resume", action="store_true", help="Resume a compatible partial output; completed workloads are retained.")
    return parser.parse_args()


def positive_csv(value: str) -> list[int]:
    values = [int(item) for item in value.split(",")]
    if not values or min(values) <= 0 or len(values) != len(set(values)):
        raise ValueError("workload values must be distinct positive integers")
    return values


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checkpoint_identity(path: Path) -> dict[str, Any]:
    """Hash small metadata; identify large weight files without rereading tensors."""
    metadata = {}
    for name in ("config.json", "quantization_config.json", "generation_config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json", "composition_manifest.json"):
        file = path / name
        if file.is_file():
            metadata[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    weights = []
    packed_keys = set()
    inspected_headers = 0
    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix not in {".safetensors", ".bin", ".pt"}:
            continue
        stat = file.stat()
        weights.append({"name": file.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        if file.suffix == ".safetensors":
            with file.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                if size > 128 * 1024 * 1024:
                    raise ValueError(f"unexpected safetensors header size in {file}")
                header = json.loads(stream.read(size))
            inspected_headers += 1
            packed_keys.update(key for key in header if key.endswith((".qweight", ".qzeros", ".scales")))
    fingerprint_material = {"metadata_sha256": metadata, "weight_file_inventory": weights}
    fingerprint = hashlib.sha256(json.dumps(fingerprint_material, sort_keys=True).encode()).hexdigest()
    return {
        **fingerprint_material,
        "metadata_inventory_sha256": fingerprint,
        "identity_scope": "metadata hashes and weight file name/size/mtime; not a content hash of all weight tensors",
        "safetensors_headers_inspected": inspected_headers,
        "packed_qweight_count": sum(key.endswith(".qweight") for key in packed_keys),
        "packing_detected": "packed" if any(key.endswith(".qweight") for key in packed_keys) else ("no_qweight_in_safetensors" if inspected_headers else "unknown"),
    }


def quantization_metadata(path: Path) -> dict[str, Any]:
    config = read_json(path / "config.json")
    quant = config.get("quantization_config") or {}
    external = path / "quantization_config.json"
    return {
        "model_type": config.get("model_type"),
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "quantization_config": quant,
        "external_quantization_config": read_json(external) if external.is_file() else None,
    }


def kernel_inventory(model: Any) -> dict[str, Any]:
    classes: dict[str, int] = {}
    details = []
    for name, module in model.named_modules():
        if not hasattr(module, "qweight"):
            continue
        kind = f"{type(module).__module__}.{type(module).__qualname__}"
        classes[kind] = classes.get(kind, 0) + 1
        row: dict[str, Any] = {"module": name, "class": kind}
        for key in ("bits", "group_size", "backend", "kernel_backend"):
            value = getattr(module, key, None)
            if value is not None:
                row[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
        details.append(row)
    return {"quantized_module_classes": classes, "quantized_modules": details}


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    index = .95 * (len(ordered) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def persist(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def memory(torch: Any, device: Any) -> dict[str, int]:
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def gpu_compute_processes(physical_gpu: str, own_pid: int) -> list[dict[str, Any]]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi", "-i", physical_gpu,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return [{"query_error": type(error).__name__, "message": str(error)}]
    processes = []
    if not output:
        return processes
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            processes.append({"raw": line})
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            processes.append({"raw": line})
            continue
        if pid == own_pid:
            continue
        processes.append({"pid": pid, "process_name": parts[1], "used_memory_mib": parts[2]})
    return processes


def peer_snapshot(physical_gpu: str, own_pid: int, stage: str) -> dict[str, Any]:
    peers = gpu_compute_processes(physical_gpu, own_pid)
    return {
        "stage": stage,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "physical_gpu": physical_gpu,
        "own_pid": own_pid,
        "peers": peers,
        "peer_compute_process_count": len(peers),
        "isolated": len(peers) == 0,
    }


def wait_for_no_peers(physical_gpu: str, own_pid: int, stage: str, timeout_seconds: int) -> dict[str, Any]:
    started = time.monotonic()
    snapshots = []
    while True:
        snapshot = peer_snapshot(physical_gpu, own_pid, stage)
        snapshots.append(snapshot)
        if snapshot["isolated"]:
            return {
                "stage": stage,
                "waited_seconds": time.monotonic() - started,
                "snapshots": snapshots,
                "result": "isolated",
            }
        if timeout_seconds and time.monotonic() - started >= timeout_seconds:
            return {
                "stage": stage,
                "waited_seconds": time.monotonic() - started,
                "snapshots": snapshots,
                "result": "timeout_with_peer_processes",
            }
        time.sleep(30)


def iteration(model: Any, input_ids: Any, output_tokens: int, torch: Any, device: Any) -> dict[str, Any]:
    """Generate exactly output_tokens, keeping EOS ordinary and cache enabled."""
    torch.cuda.synchronize(device)
    pre_start, pre_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dec_start, dec_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    started = time.perf_counter()
    pre_start.record()
    output = model(input_ids=input_ids, use_cache=True, return_dict=True)
    next_token = output.logits[:, -1:].argmax(dim=-1)
    cache = output.past_key_values
    if cache is None:
        raise RuntimeError("model did not return past_key_values with use_cache=True")
    del output
    pre_end.record()
    torch.cuda.synchronize(device)
    prefill_wall_ms = (time.perf_counter() - started) * 1000
    decode_started = time.perf_counter()
    dec_start.record()
    for _ in range(output_tokens - 1):
        output = model(input_ids=next_token, past_key_values=cache, use_cache=True, return_dict=True)
        cache = output.past_key_values
        next_token = output.logits[:, -1:].argmax(dim=-1)
        del output
    dec_end.record()
    torch.cuda.synchronize(device)
    decode_wall_ms = (time.perf_counter() - decode_started) * 1000
    result = {
        "prefill_wall_ms": prefill_wall_ms,
        "decode_wall_ms": decode_wall_ms,
        "total_wall_ms": prefill_wall_ms + decode_wall_ms,
        "prefill_cuda_ms": pre_start.elapsed_time(pre_end),
        "decode_cuda_ms": dec_start.elapsed_time(dec_end),
        "cuda_memory": memory(torch, device),
    }
    del cache, next_token
    return result


def compare_pairs(models: list[dict[str, Any]], loader: str, dtype: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for model in models:
        group = model["spec"].get("comparison_group")
        if group:
            groups.setdefault(str(group), []).append(model)
    results = []
    for group, members in groups.items():
        signatures = []
        for member in members:
            meta = member.get("checkpoint_metadata", {})
            quant = meta.get("quantization_config", {})
            signatures.append({
                "representation": member["spec"]["representation"],
                "model_type": meta.get("model_type"),
                "hidden_size": meta.get("hidden_size"),
                "num_hidden_layers": meta.get("num_hidden_layers"),
                "packing_format": quant.get("packing_format"),
                "quant_method": quant.get("quant_method"),
                "bits": quant.get("bits"), "group_size": quant.get("group_size"), "sym": quant.get("sym"),
                "kernel_classes": member.get("kernel_inventory", {}).get("quantized_module_classes"),
                "loader": loader, "dtype": dtype,
            })
        mismatches = [key for key in signatures[0] if len({json.dumps(value.get(key), sort_keys=True) for value in signatures}) > 1] if signatures else []
        results.append({"comparison_group": group, "labels": [m["spec"]["label"] for m in members], "signatures": signatures, "mismatched_fields": mismatches, "same_representation_and_kernel_metadata": not mismatches and len(members) > 1})
    return results


def main() -> None:
    args = parse_args()
    batches, contexts = positive_csv(args.batch_sizes), positive_csv(args.context_lengths)
    if args.output_tokens < 2 or args.warmup_iters < 0 or args.measure_iters <= 0:
        raise ValueError("need >=2 output tokens, nonnegative warmups, positive measurement count")
    specs = read_json(args.model_specs)
    if not isinstance(specs, list) or not specs:
        raise ValueError("--model-specs must contain a nonempty JSON list")
    labels = set()
    for spec in specs:
        for key in ("label", "path", "accepted_blocks", "representation"):
            if key not in spec:
                raise ValueError(f"missing model spec field {key}")
        if spec["label"] in labels:
            raise ValueError("model labels must be unique")
        labels.add(spec["label"])
        if spec["representation"] not in {"packed", "fake_quant"}:
            raise ValueError("representation must be packed or fake_quant")
        if not isinstance(spec["accepted_blocks"], list):
            raise ValueError("accepted_blocks must be a list")
        spec["path"] = str(Path(spec["path"]).expanduser().resolve())
        if not (Path(spec["path"]) / "config.json").is_file():
            raise FileNotFoundError(spec["path"])
    import torch
    # Reuse deterministic prompt construction and the existing explicit loaders.
    try:
        from research_propagation.benchmark_deployment_latency import ModelSpec, _load_model_and_tokenizer, _make_input_ids
    except ModuleNotFoundError:
        from benchmark_deployment_latency import ModelSpec, _load_model_and_tokenizer, _make_input_ids
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to exactly one allocated physical GPU")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        smi = subprocess.run(["nvidia-smi", "-i", visible, "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        smi = None
    own_pid = os.getpid()
    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "resume"
    }
    specs_sha256 = hashlib.sha256(args.model_specs.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not args.output.is_file():
            raise FileNotFoundError(f"cannot resume missing benchmark output: {args.output}")
        payload = read_json(args.output)
        if payload.get("benchmark") != "SPCR-native-prefill-cached-decode":
            raise ValueError("resume output has a different benchmark identity")
        if payload.get("script_sha256") not in SUPPORTED_RESUME_SCRIPT_SHA256:
            raise ValueError("resume output was produced by an unsupported benchmark runner version")
        if payload.get("model_specs_sha256") != specs_sha256:
            raise ValueError("resume model specs differ from the original benchmark")
        if payload.get("run_config") != run_config:
            raise ValueError("resume configuration differs from the original benchmark")
        existing_specs = [record.get("spec") for record in payload.get("models", [])]
        if existing_specs != specs:
            raise ValueError("resume checkpoint list or order differs from the original benchmark")
        payload["resume_history"] = payload.get("resume_history", [])
        payload["resume_history"].append({
            "resumed_at": datetime.now(timezone.utc).isoformat(),
            "process_pid": own_pid,
            "physical_gpu": visible,
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        payload["status"] = "running"
        payload.pop("finished_at", None)
    else:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        payload = {
            "benchmark": "SPCR-native-prefill-cached-decode", "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_specs_sha256": specs_sha256,
            "run_config": run_config,
            "environment": {"hostname": platform.node(), "python": sys.version, "python_executable": sys.executable, "process_pid": own_pid, "torch": torch.__version__, "cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(device), "physical_gpu": visible, "nvidia_smi": smi},
            "protocol": {"decode_forward_count": args.output_tokens - 1, "generated_tokens": args.output_tokens, "first_output_token": "generated by prefill", "eos_policy": "EOS is an ordinary token; no early termination", "decode_throughput_numerator": "batch_size * (output_tokens - 1) cached generated tokens", "prefill": "full causal LM forward with logits and cache allocation", "timing": "per-phase CUDA events and synchronized wall clock; summaries and throughput use wall clock", "p95": "linear interpolation at .95*(n-1)", "cache_reset": "fresh past_key_values for every iteration"},
            "peer_guard": {"policy": "wait for other compute processes before model load, warmup, and measured block; mark workload invalid if peer appears during measured samples", "timeout_seconds": args.peer_wait_timeout_seconds, "snapshots": []},
            "models": [],
        }
    persist(args.output, payload)
    for spec in specs:
        record = next((item for item in payload["models"] if item.get("spec", {}).get("label") == spec["label"]), None)
        if record is None:
            record = {"spec": spec, "status": "running", "workloads": []}
            payload["models"].append(record)
        elif record.get("spec") != spec:
            raise ValueError(f"resume spec mismatch for {spec['label']}")
        path = Path(spec["path"])
        current_identity = checkpoint_identity(path)
        current_metadata = quantization_metadata(path)
        if record.get("checkpoint_identity") not in (None, current_identity):
            raise ValueError(f"checkpoint identity changed for {spec['label']}")
        if record.get("checkpoint_metadata") not in (None, current_metadata):
            raise ValueError(f"checkpoint metadata changed for {spec['label']}")
        record["checkpoint_identity"] = current_identity
        record["checkpoint_metadata"] = current_metadata
        expected_pairs = {(batch, context) for batch in batches for context in contexts}
        completed_pairs = {
            (item.get("batch_size"), item.get("context_length"))
            for item in record.get("workloads", [])
            if item.get("status") == "complete"
            and len(item.get("samples", [])) == args.measure_iters
            and len(item.get("warmups", [])) == args.warmup_iters
        }
        if completed_pairs == expected_pairs and record.get("kernel_inventory"):
            record["status"] = "complete"
            persist(args.output, payload)
            continue
        model = tokenizer = wrapper = None
        record["status"] = "running"
        record.pop("error", None)
        record.pop("error_type", None)
        persist(args.output, payload)
        try:
            if spec["representation"] == "packed" and record["checkpoint_identity"]["packing_detected"] == "no_qweight_in_safetensors":
                raise ValueError("packed spec has no qweight tensors in safetensors headers")
            load_wait = wait_for_no_peers(visible, own_pid, f"{spec['label']}:before_model_load", args.peer_wait_timeout_seconds)
            record["peer_guard_before_load"] = load_wait
            payload["peer_guard"]["snapshots"].extend(load_wait["snapshots"])
            if load_wait["result"] != "isolated":
                raise RuntimeError("peer compute processes did not clear before model load")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            load_started = time.perf_counter()
            tokenizer, model, wrapper = _load_model_and_tokenizer(args, ModelSpec(spec["label"], path, spec["accepted_blocks"]), torch)
            model.config.use_cache = True
            torch.cuda.synchronize(device)
            record["load_wall_seconds"] = time.perf_counter() - load_started
            record["load_memory"] = memory(torch, device)
            record["kernel_inventory"] = kernel_inventory(model)
            packed_count = sum(record["kernel_inventory"]["quantized_module_classes"].values())
            if spec["representation"] == "packed" and not packed_count:
                raise ValueError("packed checkpoint loader exposes no qweight modules")
            if spec["representation"] == "fake_quant" and packed_count:
                raise ValueError("fake_quant spec loaded packed qweight modules")
            persist(args.output, payload)
            for batch in batches:
                for context in contexts:
                    workload = next((item for item in record["workloads"] if item.get("batch_size") == batch and item.get("context_length") == context), None)
                    if (
                        workload is not None
                        and workload.get("status") == "complete"
                        and len(workload.get("samples", [])) == args.measure_iters
                        and len(workload.get("warmups", [])) == args.warmup_iters
                    ):
                        continue
                    if workload is None:
                        workload = {}
                        record["workloads"].append(workload)
                    attempt_history = workload.get("attempt_history", [])
                    if workload:
                        attempt_history.append({
                            "status": workload.get("status"),
                            "warmup_count": len(workload.get("warmups", [])),
                            "sample_count": len(workload.get("samples", [])),
                            "samples": workload.get("samples", []),
                            "interrupted_at": datetime.now(timezone.utc).isoformat(),
                        })
                    workload.clear()
                    workload.update({"batch_size": batch, "context_length": context, "output_tokens": args.output_tokens, "cached_decode_forward_count": args.output_tokens - 1, "status": "running", "warmups": [], "samples": []})
                    if attempt_history:
                        workload["attempt_history"] = attempt_history
                    input_ids = None
                    persist(args.output, payload)
                    try:
                        input_ids = _make_input_ids(tokenizer, torch, text=args.prompt_text, seqlen=context, batch_size=batch, device=str(device))
                        workload["input_ids_sha256"] = hashlib.sha256(input_ids.cpu().numpy().tobytes()).hexdigest()
                        torch.cuda.reset_peak_memory_stats(device)
                        warm_wait = wait_for_no_peers(visible, own_pid, f"{spec['label']}:batch{batch}:ctx{context}:before_warmup", args.peer_wait_timeout_seconds)
                        measure_wait = None
                        workload["peer_guard_before_warmup"] = warm_wait
                        payload["peer_guard"]["snapshots"].extend(warm_wait["snapshots"])
                        if warm_wait["result"] != "isolated":
                            workload.update(status="invalid_peer_interference", peer_guard_failure="peer processes did not clear before warmup")
                            persist(args.output, payload)
                            continue
                        with torch.inference_mode():
                            for _ in range(args.warmup_iters):
                                workload["warmups"].append(iteration(model, input_ids, args.output_tokens, torch, device))
                            measure_wait = wait_for_no_peers(visible, own_pid, f"{spec['label']}:batch{batch}:ctx{context}:before_measurement", args.peer_wait_timeout_seconds)
                            workload["peer_guard_before_measurement"] = measure_wait
                            payload["peer_guard"]["snapshots"].extend(measure_wait["snapshots"])
                            if measure_wait["result"] != "isolated":
                                workload.update(status="invalid_peer_interference", peer_guard_failure="peer processes did not clear before measurement")
                                persist(args.output, payload)
                                continue
                            workload["peer_guard_measurement_start"] = peer_snapshot(visible, own_pid, f"{spec['label']}:batch{batch}:ctx{context}:measurement_start")
                            for _ in range(args.measure_iters):
                                workload["samples"].append(iteration(model, input_ids, args.output_tokens, torch, device))
                                peer_during_measurement = peer_snapshot(visible, own_pid, f"{spec['label']}:batch{batch}:ctx{context}:measurement_sample_{len(workload['samples'])}")
                                if not peer_during_measurement["isolated"]:
                                    workload["peer_guard_measurement_violation"] = peer_during_measurement
                                    workload.update(status="invalid_peer_interference", peer_guard_failure="peer process appeared during measured block")
                                    persist(args.output, payload)
                                    break
                                persist(args.output, payload)
                        if workload.get("status") == "invalid_peer_interference":
                            continue
                        workload["peer_guard_measurement_end"] = peer_snapshot(visible, own_pid, f"{spec['label']}:batch{batch}:ctx{context}:measurement_end")
                        if not workload["peer_guard_measurement_end"]["isolated"]:
                            workload.update(status="invalid_peer_interference", peer_guard_failure="peer process present at measurement end")
                            persist(args.output, payload)
                            continue
                        workload["timings"] = {key: summarize([sample[key] for sample in workload["samples"]]) for key in ("prefill_wall_ms", "decode_wall_ms", "total_wall_ms", "prefill_cuda_ms", "decode_cuda_ms")}
                        timings = workload["timings"]
                        workload["throughput"] = {
                            "prefill_tokens_per_second": batch * context / (timings["prefill_wall_ms"]["median_ms"] / 1000),
                            "decode_tokens_per_second": batch * (args.output_tokens - 1) / (timings["decode_wall_ms"]["median_ms"] / 1000),
                            "generated_tokens_per_second_total": batch * args.output_tokens / (timings["total_wall_ms"]["median_ms"] / 1000),
                        }
                        workload["cuda_memory"] = memory(torch, device)
                        workload["status"] = "complete"
                    except torch.cuda.OutOfMemoryError as error:
                        workload.update(status="oom", error=str(error))
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception as error:
                        workload.update(status="failed", error_type=type(error).__name__, error=str(error))
                        raise
                    finally:
                        del input_ids
                    persist(args.output, payload)
            record["status"] = "complete" if all(w["status"] == "complete" for w in record["workloads"]) else "complete_with_unrunnable_workloads"
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error))
        finally:
            del model, tokenizer, wrapper
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            payload["pair_metadata_checks"] = compare_pairs(payload["models"], args.loader, args.dtype)
            persist(args.output, payload)
    payload["status"] = "complete" if all(record["status"] == "complete" for record in payload["models"]) else "complete_with_failures"
    payload["finished_at"] = datetime.now(timezone.utc).isoformat()
    persist(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "status": payload["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
