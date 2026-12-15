#!/usr/bin/env python3
"""Fixed-seed Table H multi-step source-reconstruction runner.

The selector, candidate queue, QDQ projection, fold scoring, CIRS certificate,
and materialization behavior remain owned by the frozen base runner. The
The frozen queue, QDQ projection, fold scoring, CIRS certificate, and
materialization remain owned by the audited base runner. This Table H lane
strictly uses lambda=0 and two fixed-rate SignSGD updates per candidate.
"""
from __future__ import annotations

import importlib.util
import hashlib
import gc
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


BASE_RUNNER = HERE / "spcr_runner_snapshot_tableH_20261022.py"
BASE_RUNNER_SHA256 = "53d530798ad3364fe20db721965575b608bd76bc5193b404ac9b221592691681"
METHOD = "RAUBA-SPCR-tableH-source-reconstruction-multistep-v1"


def _load_base_runner() -> Any:
    if not BASE_RUNNER.is_file():
        raise FileNotFoundError(BASE_RUNNER)
    actual_sha256 = hashlib.sha256(BASE_RUNNER.read_bytes()).hexdigest()
    if actual_sha256 != BASE_RUNNER_SHA256:
        raise RuntimeError(f"base runner hash mismatch: {actual_sha256} != {BASE_RUNNER_SHA256}")
    spec = importlib.util.spec_from_file_location("spcr_base_runner_tableH_20261022", BASE_RUNNER)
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
    original_freeze_manifest = base.freeze_manifest
    original_candidate_description = getattr(base, "_candidate_objective_description", None)
    terminal_feedback = "exact"

    def build_parser():
        parser = original_build_parser()
        parser.add_argument("--suffix-objective", choices=("fused_band",), default="fused_band")
        parser.add_argument("--fused-nu", type=float, default=DEFAULT_NU)
        parser.add_argument("--fused-gamma", type=float, default=DEFAULT_GAMMA)
        parser.add_argument("--fused-beta", type=float, default=DEFAULT_BETA)
        parser.add_argument("--fused-temperature", type=float, default=DEFAULT_TEMPERATURE)
        parser.add_argument("--fused-topk", type=int, default=DEFAULT_TOPK)
        parser.add_argument("--fused-bucket-floor", type=float, default=DEFAULT_BUCKET_FLOOR)
        parser.set_defaults(optimizer_steps=2)
        parser.add_argument(
            "--terminal-feedback",
            choices=("exact", "linearized"),
            default="exact",
            help="use exact candidate terminal-head feedback or the anchor cotangent linearization",
        )
        return parser

    def validate_numeric_args(args: Any) -> None:
        nonlocal terminal_feedback
        original_validate(args)
        terminal_feedback = args.terminal_feedback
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
        if args.suffix_linear_weight != 0.0:
            raise ValueError("Table H multi-step comparison requires lambda=0 source-only reconstruction")
        if args.optimizer_steps != 2:
            raise ValueError("Table H multi-step comparison is preregistered at two updates per candidate")
        if args.suffix_linear_weight not in (0.0, 1.0) or not args.suffix_norm_matching:
            raise ValueError("registered ablations allow lambda in {0,1} with norm matching")
        if args.source_fold_count != 4:
            raise ValueError("the registered fused experiment uses four source reconstruction folds")

    def build_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        plan = original_build_plan(*args, **kwargs)
        plan["candidate_objective_description"] = "source_reconstruction_plus_fused_nll_topk_tail_band_kl"
        plan["fused_objective"] = {
            "name": OBJECTIVE_NAME,
            "configuration_source": "fixed command-line arguments, initially un-tuned",
        }
        plan["terminal_feedback"] = terminal_feedback
        plan["optimizer_steps_per_candidate"] = 2
        plan["common_time_cap_seconds"] = 100.0
        plan["time_cap_scope"] = "candidate construction and validation runner; excludes final quality evaluation"
        return plan

    def freeze_manifest(*args: Any, **kwargs: Any) -> dict[str, Any]:
        manifest = original_freeze_manifest(*args, **kwargs)
        manifest["optimizer_steps_per_candidate"] = 2
        manifest["learning_rate_policy"] = "fixed first-step SignSGD learning rate for both updates"
        manifest["common_time_cap_seconds"] = 100.0
        manifest["time_cap_scope"] = "candidate construction and validation runner; excludes final quality evaluation"
        return manifest

    def candidate_description(args: Any) -> str:
        if args.suffix_objective == "fused_band":
            return "source_reconstruction_plus_fused_nll_topk_tail_band_kl"
        if original_candidate_description is not None:
            return original_candidate_description(args)
        return str(args.candidate_objective)

    class FusedRealGpuBackend(base.RealGpuBackend):
        def setup(self) -> None:
            super().setup()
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
            teacher_started = time.perf_counter()
            self.source_model.to(self.device)
            teacher_targets = []
            for task_input in self.task_inputs:
                teacher_targets.append(
                    teacher_topk_targets(
                        self.source_model,
                        task_input.to(self.device),
                        temperature=config["temperature"],
                        topk=config["topk"],
                    )
                )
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

    base.build_parser = build_parser
    base._validate_numeric_args = validate_numeric_args
    base.build_plan = build_plan
    base.freeze_manifest = freeze_manifest
    base._candidate_objective_description = candidate_description
    base.RealGpuBackend = FusedRealGpuBackend


def main() -> None:
    base = _load_base_runner()
    _patch_runner(base)
    base.main()


if __name__ == "__main__":
    main()
