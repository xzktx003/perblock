"""LR schedule helpers: swap AutoRound's per-block LinearLR for cosine annealing."""
from __future__ import annotations

import torch
from auto_round.compressors.base import BaseCompressor

_SCHEDULER = "linear"
_ETA_MIN_RATIO = 0.05
_INSTALLED = False


def configure_lr_scheduler(scheduler: str = "cosine", eta_min_ratio: float = 0.05) -> None:
    global _SCHEDULER, _ETA_MIN_RATIO
    _SCHEDULER = scheduler
    _ETA_MIN_RATIO = eta_min_ratio
    _install_patch()


def _make_scheduler(optimizer, peak_lr: float, iters: int):
    if _SCHEDULER == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=iters
        )
    if _SCHEDULER == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(iters, 1),
            eta_min=peak_lr * _ETA_MIN_RATIO,
        )
    raise ValueError(f"unknown scheduler: {_SCHEDULER}")


def _install_patch() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    _orig_block = BaseCompressor._quantize_block
    _real_linear = torch.optim.lr_scheduler.LinearLR

    def _quantize_block(
        self,
        block,
        input_ids,
        input_others,
        q_input=None,
        device="cpu",
        auto_offload=True,
    ):
        if self.lr_scheduler is not None or _SCHEDULER == "linear":
            return _orig_block(
                self, block, input_ids, input_others, q_input, device, auto_offload
            )

        def _fake_linear(optimizer, **kwargs):
            return _make_scheduler(optimizer, self.lr, self.iters)

        torch.optim.lr_scheduler.LinearLR = _fake_linear
        try:
            return _orig_block(
                self, block, input_ids, input_others, q_input, device, auto_offload
            )
        finally:
            torch.optim.lr_scheduler.LinearLR = _real_linear

    BaseCompressor._quantize_block = _quantize_block
    _INSTALLED = True
