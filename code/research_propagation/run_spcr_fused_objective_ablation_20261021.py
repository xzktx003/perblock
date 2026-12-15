#!/usr/bin/env python3
"""Fixed-seed objective-ablation runner layered over the audited base runner.

The selector, candidate queue, QDQ projection, fold scoring, CIRS certificate,
and materialization behavior remain owned by the frozen base runner. The
registered fused-task weights and suffix-gradient coefficient vary; the QDQ
projection can also be disabled for the Table E component ablation.
"""
from __future__ import annotations

import importlib.util
import hashlib
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.spcr_fused_objective_20261015 import (
    DEFAULT_BETA,
    DEFAULT_BUCKET_FLOOR,
    DEFAULT_GAMMA,
    DEFAULT_NU,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOPK,
    OBJECTIVE_NAME,
    average_terminal_exact_gradients,
    capture_fused_layer_contexts_with_gradients,
    objective_config,
    teacher_topk_targets,
)


BASE_RUNNER = HERE / "spcr_runner_snapshot_20261012-185042.py"
BASE_RUNNER_SHA256 = "63bd1e35af86d49badd776e5b9d8fcd7695757051a782e7a06dfbf3eaa085e16"
METHOD = "RAUBA-SPCR-fused-topk-band-v1"


def _load_base_runner() -> Any:
    if not BASE_RUNNER.is_file():
        raise FileNotFoundError(BASE_RUNNER)
    actual_sha256 = hashlib.sha256(BASE_RUNNER.read_bytes()).hexdigest()
    if actual_sha256 != BASE_RUNNER_SHA256:
        raise RuntimeError(f"base runner hash mismatch: {actual_sha256} != {BASE_RUNNER_SHA256}")
    spec = importlib.util.spec_from_file_location("spcr_base_runner_20261012_185042", BASE_RUNNER)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load frozen base runner at {BASE_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _patch_runner(base: Any) -> None:
    import torch

    from research_propagation import probe_tcap_suffix_counterfactual as tcap

    base.METHOD = METHOD
    original_build_parser = base.build_parser
    original_validate = base._validate_numeric_args
    original_build_plan = base.build_plan
    original_candidate_description = getattr(base, "_candidate_objective_description", None)
    terminal_feedback = "exact"
    source_shard_gpu_count = 1
    anchor_shard_gpu_count = 1
    original_require_exactly_one_visible_gpu = tcap.require_exactly_one_visible_gpu
    source_offload_before_anchor = False

    def is_colocated_single_gpu(args: Any) -> bool:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        gpu_ids = [item.strip() for item in visible.split(",") if item.strip()]
        return (
            int(args.source_shard_gpus) == 1
            and int(args.anchor_shard_gpus) == 1
            and len(gpu_ids) == 1
            and torch.cuda.device_count() == 1
        )

    def require_visible_gpus_for_fused_run() -> str:
        """Keep the Gate-0 single-GPU contract for normal runs, while allowing
        this runner's explicit anchor-plus-source-shards layout.
        """
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        gpu_ids = [item.strip() for item in visible.split(",") if item.strip()]
        if (
            source_shard_gpu_count == 1
            and anchor_shard_gpu_count == 1
            and len(gpu_ids) == 1
            and torch.cuda.device_count() == 1
        ):
            return original_require_exactly_one_visible_gpu()
        if len(gpu_ids) != source_shard_gpu_count + anchor_shard_gpu_count:
            raise ValueError(
                "fused sharding requires exactly "
                f"{anchor_shard_gpu_count} anchor GPUs plus {source_shard_gpu_count} source GPUs; "
                f"CUDA_VISIBLE_DEVICES={visible!r}"
            )
        if torch.cuda.device_count() != len(gpu_ids):
            raise ValueError(
                "visible CUDA device count does not match the fused anchor/source "
                f"layout: visible={len(gpu_ids)} torch={torch.cuda.device_count()}"
            )
        return gpu_ids[0]

    # The frozen base runner performs its generic one-GPU preflight before it
    # constructs FusedRealGpuBackend. Patch the imported guard only within this
    # wrapper so its explicit multi-GPU source-sharding path can reach setup.
    tcap.require_exactly_one_visible_gpu = require_visible_gpus_for_fused_run

    def build_parser():
        parser = original_build_parser()
        parser.add_argument("--suffix-objective", choices=("fused_band",), default="fused_band")
        parser.add_argument("--fused-nu", type=float, default=DEFAULT_NU)
        parser.add_argument("--fused-gamma", type=float, default=DEFAULT_GAMMA)
        parser.add_argument("--fused-beta", type=float, default=DEFAULT_BETA)
        parser.add_argument("--fused-temperature", type=float, default=DEFAULT_TEMPERATURE)
        parser.add_argument("--fused-topk", type=int, default=DEFAULT_TOPK)
        parser.add_argument("--fused-bucket-floor", type=float, default=DEFAULT_BUCKET_FLOOR)
        parser.add_argument(
            "--source-shard-gpus",
            type=int,
            default=1,
            help="shard the BF16 source across N GPUs",
        )
        parser.add_argument(
            "--anchor-shard-gpus",
            type=int,
            default=1,
            help="shard the quantized anchor across N GPUs before source GPUs",
        )
        parser.add_argument(
            "--offload-source-before-anchor",
            action="store_true",
            help=(
                "cache source teacher targets and move the full-precision source to CPU "
                "before loading the anchor across all visible GPUs"
            ),
        )
        parser.add_argument(
            "--terminal-feedback",
            choices=("exact", "linearized"),
            default="exact",
            help="use exact candidate terminal-head feedback or the anchor cotangent linearization",
        )
        return parser

    def validate_numeric_args(args: Any) -> None:
        nonlocal terminal_feedback, source_shard_gpu_count, anchor_shard_gpu_count
        nonlocal source_offload_before_anchor
        original_validate(args)
        terminal_feedback = args.terminal_feedback
        source_shard_gpu_count = int(args.source_shard_gpus)
        anchor_shard_gpu_count = int(args.anchor_shard_gpus)
        source_offload_before_anchor = bool(args.offload_source_before_anchor)
        if args.suffix_objective != "fused_band":
            raise ValueError("this frozen runner only accepts --suffix-objective fused_band")
        objective_config(
            nu=args.fused_nu,
            gamma=args.fused_gamma,
            beta=args.fused_beta,
            temperature=args.fused_temperature,
            topk=args.fused_topk,
            bucket_floor=args.fused_bucket_floor,
        )
        if args.data_role_manifest is None:
            raise ValueError("fused objective requires a document-disjoint data-role manifest")
        if args.candidate_objective != "joint":
            raise ValueError("fused objective requires joint source-reconstruction/task gradients")
        if args.anchor_proximal_weight != 0.0:
            raise ValueError("the registered fused configuration does not use an anchor-proximal term")
        if args.suffix_linear_weight not in (0.0, 1.0) or not args.suffix_norm_matching:
            raise ValueError("registered ablations allow lambda in {0,1} with norm matching")
        if args.source_fold_count != 4:
            raise ValueError("the registered fused experiment uses four source reconstruction folds")
        if args.source_shard_gpus <= 0 or args.anchor_shard_gpus <= 0:
            raise ValueError("source-shard-gpus and anchor-shard-gpus must be positive")
        if args.offload_source_before_anchor and (
            args.source_shard_gpus != 1 or args.anchor_shard_gpus < 2
        ):
            raise ValueError(
                "source offload requires one initial source GPU and at least two requested anchor GPUs"
            )

    def build_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        plan = original_build_plan(*args, **kwargs)
        plan["candidate_objective_description"] = "source_reconstruction_plus_fused_nll_topk_tail_band_kl"
        plan["fused_objective"] = {
            "name": OBJECTIVE_NAME,
            "configuration_source": "fixed command-line arguments, initially un-tuned",
        }
        plan["terminal_feedback"] = terminal_feedback
        plan["source_shard_gpus"] = source_shard_gpu_count
        plan["anchor_shard_gpus"] = anchor_shard_gpu_count
        plan["source_offloaded_before_anchor_load"] = source_offload_before_anchor
        return plan

    def candidate_description(args: Any) -> str:
        if args.suffix_objective == "fused_band":
            return "source_reconstruction_plus_fused_nll_topk_tail_band_kl"
        if original_candidate_description is not None:
            return original_candidate_description(args)
        return str(args.candidate_objective)

    def setup_source_sharded(backend: Any) -> None:
        import argparse
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from research_propagation.probe_tcap_suffix_counterfactual import (
            _decoder_layers,
            _load_token_segments,
            _load_wikitext_segments,
            capture_layer_contexts,
            capture_layer_contexts_with_gradients,
            first_cosine_lr,
            sha256_tensor,
        )
        from research_propagation.select_counterfactual_blocks import load_checkpoint
        from research_propagation.data_role_manifest import (
            assert_tokenizer_matches,
            load_manifest,
            tokens_for_role,
        )

        args = backend.args
        shard_gpus = int(args.source_shard_gpus)
        anchor_gpus = int(args.anchor_shard_gpus)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or torch.cuda.device_count() != shard_gpus + anchor_gpus:
            raise ValueError(
                "sharded fused execution requires CUDA_VISIBLE_DEVICES with the configured "
                "anchor GPUs followed by source-shard-gpus source GPUs"
            )
        backend.cost["visible_gpu"] = visible
        backend.cost["source_shard_logical_gpus"] = list(range(anchor_gpus, anchor_gpus + shard_gpus))
        backend.cost["anchor_logical_gpus_requested"] = list(range(anchor_gpus))
        backend.device = torch.device("cuda:0")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)

        tokenizer = AutoTokenizer.from_pretrained(
            args.source,
            trust_remote_code=args.trust_remote_code,
        )
        if args.data_role_manifest is None:
            source_segments = _load_token_segments(
                tokenizer,
                dataset_name=args.source_dataset,
                split=args.source_split,
                segments=args.source_fold_count,
                seqlen=args.seqlen,
            )
            task_args = argparse.Namespace(
                task_dataset=args.task_dataset,
                task_config=args.task_config,
                task_split=args.task_split,
                segments=base.VALIDATION_FOLD_COUNT,
                seqlen=args.seqlen,
            )
            task_segments = _load_wikitext_segments(tokenizer, task_args)
            backend.cost["data_role_protocol"] = "legacy_concatenated_prefix_windows"
        else:
            role_manifest = load_manifest(
                args.data_role_manifest,
                required_roles=("source_reconstruction", "task_gradient"),
            )
            assert_tokenizer_matches(role_manifest, args.source)
            source_segments = torch.tensor(
                tokens_for_role(role_manifest, "source_reconstruction"),
                dtype=torch.long,
            )
            task_segments = torch.tensor(
                tokens_for_role(role_manifest, "task_gradient"),
                dtype=torch.long,
            )
            if source_segments.shape[0] != int(args.source_fold_count):
                raise ValueError("source role window count differs from --source-fold-count")
            if task_segments.shape[0] != base.VALIDATION_FOLD_COUNT:
                raise ValueError("task-gradient role window count is invalid")
            backend.cost["data_role_manifest"] = str(args.data_role_manifest.resolve())
            backend.cost["data_role_protocol"] = "document_disjoint_role_manifest"
            backend.cost["legacy_selector_provenance"] = True
            backend.cost["selector_queue_provenance"] = (
                "historical_selector_queue_not_rebuilt_from_data_role_manifest"
            )
        backend.cost["source_segments_sha256"] = sha256_tensor(source_segments)
        backend.cost["validation_segments_sha256"] = sha256_tensor(task_segments)

        model_started = time.perf_counter()
        source_memory_gib = int(os.environ.get("PERBLOCK_SOURCE_SHARD_MEMORY_GIB", "24"))
        if source_memory_gib <= 0:
            raise ValueError("PERBLOCK_SOURCE_SHARD_MEMORY_GIB must be positive")

        source_config = AutoConfig.from_pretrained(
            args.source,
            trust_remote_code=args.trust_remote_code,
        )
        anchor_config = AutoConfig.from_pretrained(
            args.anchor,
            trust_remote_code=args.trust_remote_code,
        )
        depth = int(source_config.num_hidden_layers)
        if int(anchor_config.num_hidden_layers) != depth:
            raise ValueError("source and anchor decoder depths differ")

        def layerwise_device_map(layer_count: int, devices: list[int]) -> dict[str, int]:
            mapping = {
                "model.embed_tokens": devices[0],
                "model.rotary_emb": devices[0],
                "model.norm": devices[-1],
                "lm_head": devices[-1],
            }
            for index in range(layer_count):
                mapping[f"model.layers.{index}"] = devices[
                    min(len(devices) - 1, index * len(devices) // layer_count)
                ]
            return mapping

        source_devices = list(range(anchor_gpus, anchor_gpus + shard_gpus))
        source_map = layerwise_device_map(depth, source_devices)
        source_memory = {index: "1GiB" for index in range(torch.cuda.device_count())}
        source_memory.update({index: f"{source_memory_gib}GiB" for index in source_devices})
        source_memory["cpu"] = "128GiB"
        backend.source_model = AutoModelForCausalLM.from_pretrained(
            args.source,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=args.trust_remote_code,
            device_map=source_map,
            max_memory=source_memory,
        ).eval()
        backend.cost["model_loads"] += 1
        backend.cost["model_load_seconds"] += time.perf_counter() - model_started
        source_input_device = next(
            backend.source_model.get_input_embeddings().parameters()
        ).device

        source_context_started = time.perf_counter()
        for fold in range(int(args.source_fold_count)):
            _, records = capture_layer_contexts(
                backend.source_model,
                source_segments[fold : fold + 1].to(source_input_device),
            )
            backend.source_contexts.append(records)
        backend.cost["source_context_capture_folds"] = int(args.source_fold_count)
        backend.cost["source_context_seconds"] = time.perf_counter() - source_context_started

        backend.task_inputs = [
            task_segments[fold : fold + 1] for fold in range(base.VALIDATION_FOLD_COUNT)
        ]
        if args.offload_source_before_anchor:
            teacher_started = time.perf_counter()
            teacher_config = objective_config(
                nu=args.fused_nu,
                gamma=args.fused_gamma,
                beta=args.fused_beta,
                temperature=args.fused_temperature,
                topk=args.fused_topk,
                bucket_floor=args.fused_bucket_floor,
            )
            backend.precomputed_teacher_targets = [
                teacher_topk_targets(
                    backend.source_model,
                    task_input.to(source_input_device),
                    temperature=teacher_config["temperature"],
                    topk=teacher_config["topk"],
                )
                for task_input in backend.task_inputs
            ]
            backend.cost["fused_teacher_target_seconds"] = time.perf_counter() - teacher_started
            backend.cost["teacher_targets_precomputed_before_anchor_load"] = True

            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(backend.source_model, recurse=True)
            backend.source_model.to("cpu")
            gc.collect()
            for index in range(torch.cuda.device_count()):
                with torch.cuda.device(index):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            backend.cost["source_offloaded_to_cpu_before_anchor_load"] = True

        anchor_load_started = time.perf_counter()
        anchor_devices = (
            list(range(torch.cuda.device_count()))
            if args.offload_source_before_anchor
            else list(range(anchor_gpus))
        )
        backend.cost["anchor_logical_gpus"] = anchor_devices
        anchor_map = (
            layerwise_device_map(depth, anchor_devices)
            if len(anchor_devices) > 1
            else None
        )
        backend.anchor, _ = load_checkpoint(
            args.anchor,
            loader="transformers",
            dtype=torch.bfloat16,
            device=backend.device,
            gptq_backend="torch",
            device_map=anchor_map,
        )
        backend.anchor.eval()
        for parameter in backend.anchor.parameters():
            parameter.requires_grad_(False)
        backend.cost["model_loads"] += 1
        backend.cost["model_load_seconds"] += time.perf_counter() - anchor_load_started
        backend.depth = len(_decoder_layers(backend.anchor))
        if len(_decoder_layers(backend.source_model)) != backend.depth:
            raise ValueError("source and anchor decoder depths differ")

        if args.reconstruction_context == "anchor" or float(args.anchor_proximal_weight) > 0.0:
            anchor_source_started = time.perf_counter()
            for fold in range(int(args.source_fold_count)):
                _, records = capture_layer_contexts(
                    backend.anchor,
                    source_segments[fold : fold + 1].to(backend.device),
                )
                backend.anchor_source_contexts.append(records)
            backend.cost["anchor_source_context_capture_folds"] = int(args.source_fold_count)
            backend.cost["anchor_source_context_seconds"] = time.perf_counter() - anchor_source_started

        anchor_context_started = time.perf_counter()
        for fold in range(base.VALIDATION_FOLD_COUNT):
            capture = (
                capture_layer_contexts_with_gradients
                if float(args.suffix_linear_weight) > 0.0
                or args.candidate_objective == "suffix_only"
                else capture_layer_contexts
            )
            anchor_nll, records = capture(
                backend.anchor,
                task_segments[fold : fold + 1].to(backend.device),
            )
            backend.anchor_nlls.append(anchor_nll)
            backend.anchor_contexts.append(records)
        backend.cost["anchor_context_capture_folds"] = base.VALIDATION_FOLD_COUNT
        backend.cost["anchor_context_seconds"] = time.perf_counter() - anchor_context_started
        backend.first_middle_lr = first_cosine_lr(
            peak_lr=args.middle_lr,
            horizon=args.lr_horizon,
        )
        backend.first_last_lr = first_cosine_lr(
            peak_lr=args.last_lr,
            horizon=args.lr_horizon,
        )

    class FusedRealGpuBackend(base.RealGpuBackend):
        def setup(self) -> None:
            if is_colocated_single_gpu(self.args):
                super().setup()
            else:
                setup_source_sharded(self)
            config = objective_config(
                nu=self.args.fused_nu,
                gamma=self.args.fused_gamma,
                beta=self.args.fused_beta,
                temperature=self.args.fused_temperature,
                topk=self.args.fused_topk,
                bucket_floor=self.args.fused_bucket_floor,
            )

            # The base setup leaves the source on CPU and the anchor on the
            # selected GPU. Temporarily move the source back for teacher
            # distributions, then restore the base runner's CPU-resident
            # source-block construction contract.
            teacher_targets = getattr(self, "precomputed_teacher_targets", None)
            if teacher_targets is None:
                teacher_started = time.perf_counter()
                if is_colocated_single_gpu(self.args):
                    self.source_model.to(self.device)
                    source_input_device = self.device
                else:
                    source_input_device = next(
                        self.source_model.get_input_embeddings().parameters()
                    ).device
                teacher_targets = []
                for task_input in self.task_inputs:
                    teacher_targets.append(
                        teacher_topk_targets(
                            self.source_model,
                            task_input.to(source_input_device),
                            temperature=config["temperature"],
                            topk=config["topk"],
                        )
                    )
                if is_colocated_single_gpu(self.args):
                    self.source_model.to("cpu")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self.cost["fused_teacher_target_seconds"] = time.perf_counter() - teacher_started

            terminal_norm = getattr(self.anchor.model, "norm", None)
            terminal_head = getattr(self.anchor, "lm_head", None)
            if self.args.terminal_feedback == "exact" and (terminal_norm is None or terminal_head is None):
                raise ValueError("fused terminal exact branch requires anchor.model.norm and anchor.lm_head")

            fused_contexts = []
            anchor_components = []
            fused_nlls = []
            fused_capture_started = time.perf_counter()
            for task_input, target in zip(self.task_inputs, teacher_targets):
                records, components = capture_fused_layer_contexts_with_gradients(
                    self.anchor,
                    task_input.to(self.device),
                    target,
                    nu=config["nu"],
                    gamma=config["gamma"],
                    beta=config["beta_reverse_kl"],
                    temperature=config["temperature"],
                    bucket_floor=config["bucket_floor"],
                )
                if self.args.terminal_feedback == "exact":
                    terminal_record = records[self.depth - 1]
                    terminal_record["fused_terminal_context"] = {
                        "final_norm": terminal_norm,
                        "lm_head": terminal_head,
                        "input_ids": task_input.detach().to("cpu"),
                        "teacher_targets": target,
                    }
                fused_contexts.append(records)
                anchor_components.append(components)
                fused_nlls.append(components["nll"])
            self.cost["fused_anchor_gradient_capture_seconds"] = time.perf_counter() - fused_capture_started

            self.teacher_targets = teacher_targets
            self.anchor_contexts = fused_contexts
            self.anchor_nlls = fused_nlls
            self.fused_objective_config = config
            self.fused_anchor_components = {
                name: sum(row[name] for row in anchor_components) / len(anchor_components)
                for name in ("nll", "band_kl", "kl_student_teacher", "kl_teacher_student", "phi")
            }
            self.cost["fused_objective"] = config
            self.cost["anchor_fused_components_by_task_window"] = anchor_components
            self.cost["anchor_fused_components_mean"] = self.fused_anchor_components
            self.cost["teacher_target_protocol"] = "source_full_forward_topk_plus_tail_same_task_gradient_windows"

        def construct_candidate(self, block: int):
            original_average = tcap.average_suffix_linear_gradients
            self._last_fused_gradient_diagnostics = None
            if not is_colocated_single_gpu(self.args):
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(self.source_model.model.layers[block], recurse=True)

            def fused_average(block_module: Any, anchor_records: Any, parameters: Any, *, device: Any):
                terminal_flags = ["fused_terminal_context" in record for record in anchor_records]
                if any(terminal_flags) and not all(terminal_flags):
                    raise ValueError("terminal exact context must be present for every task-gradient window")
                if terminal_flags and all(terminal_flags):
                    gradients, loss, diagnostics = average_terminal_exact_gradients(
                        block_module,
                        anchor_records,
                        parameters,
                        device=device,
                        nu=self.fused_objective_config["nu"],
                        gamma=self.fused_objective_config["gamma"],
                        beta=self.fused_objective_config["beta_reverse_kl"],
                        temperature=self.fused_objective_config["temperature"],
                        bucket_floor=self.fused_objective_config["bucket_floor"],
                    )
                    diagnostics["task_gradient_norm"] = base._gradient_norm(gradients)
                    self._last_fused_gradient_diagnostics = diagnostics
                    return gradients, loss
                gradients, loss = original_average(
                    block_module,
                    anchor_records,
                    parameters,
                    device=device,
                )
                self._last_fused_gradient_diagnostics = {
                    "gradient_mode": "exact_anchor_full_model_phi_cotangent_linearized_at_boundary",
                    "linearized_task_objective_before_step": float(loss),
                    "task_gradient_norm": base._gradient_norm(gradients),
                    "anchor_full_model_cotangent": True,
                }
                return gradients, loss

            tcap.average_suffix_linear_gradients = fused_average
            try:
                candidate = super().construct_candidate(block)
            finally:
                tcap.average_suffix_linear_gradients = original_average
            candidate.construction_cost.update(
                {
                    "suffix_objective": "fused_band",
                    "fused_objective_config": self.fused_objective_config,
                    "fused_anchor_components": self.fused_anchor_components,
                    "fused_task_gradient_diagnostics": self._last_fused_gradient_diagnostics,
                    "fused_task_gradient_mode": (
                        self._last_fused_gradient_diagnostics["gradient_mode"]
                        if self._last_fused_gradient_diagnostics is not None
                        else "missing"
                    ),
                    "terminal_feedback": self.args.terminal_feedback,
                    "fused_terminal_layer_exact_forward": (
                        block == self.depth - 1 and self.args.terminal_feedback == "exact"
                    ),
                    "suffix_linear_objective": (
                        "exact_candidate_final_norm_lm_head_fused_phi"
                        if block == self.depth - 1 and self.args.terminal_feedback == "exact"
                        else "anchor_full_model_fused_phi_cotangent_linearization"
                    ),
                    "fused_task_gradient_norm": (
                        None
                        if self._last_fused_gradient_diagnostics is None
                        else self._last_fused_gradient_diagnostics["task_gradient_norm"]
                    ),
                }
            )
            return candidate

        def close(self) -> None:
            if is_colocated_single_gpu(self.args):
                return super().close()
            import torch

            self.source_model = None
            if self.anchor is not None and int(self.args.anchor_shard_gpus) == 1:
                self.anchor.to("cpu")
            self.anchor = None
            gc.collect()
            if torch.cuda.is_available():
                self.cost["peak_cuda_allocated_bytes_by_visible_gpu"] = {
                    str(index): int(torch.cuda.max_memory_allocated(index))
                    for index in range(torch.cuda.device_count())
                }
                self.cost["peak_cuda_reserved_bytes_by_visible_gpu"] = {
                    str(index): int(torch.cuda.max_memory_reserved(index))
                    for index in range(torch.cuda.device_count())
                }
                for index in range(torch.cuda.device_count()):
                    with torch.cuda.device(index):
                        torch.cuda.empty_cache()

    base.build_parser = build_parser
    base._validate_numeric_args = validate_numeric_args
    base.build_plan = build_plan
    base._candidate_objective_description = candidate_description
    base.RealGpuBackend = FusedRealGpuBackend


def main() -> None:
    base = _load_base_runner()
    _patch_runner(base)
    base.main()


if __name__ == "__main__":
    main()
