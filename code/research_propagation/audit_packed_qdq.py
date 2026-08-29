#!/usr/bin/env python3
"""Audit exact packed-code and QDQ displacement against an RTN anchor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp-model", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


class TensorStore:
    """Read individual tensors from a sharded safetensors checkpoint."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        index_path = self.root / "model.safetensors.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = index["weight_map"]

    def get(self, name: str) -> torch.Tensor:
        filename = self.weight_map[name]
        with safe_open(self.root / filename, framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)


def _unpack_gptq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    shape: tuple[int, int],
    zero_point_offset: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unpacked unsigned codes and dequantized [out, in] weights."""

    if bits not in (2, 3, 4, 8):
        raise ValueError("packed audit supports 2, 3, 4, or 8 bits")
    out_features, in_features = shape
    mask = (1 << bits) - 1
    if bits == 3:
        # AutoRound densely packs every 32 three-bit values into three int32
        # words.  Values 10 and 21 cross a word boundary, so the ordinary
        # ``32 // bits`` unpacker silently loses 1/16 of the codes.
        wf = torch.tensor(
            [
                [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0],
                [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31],
                [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0],
            ],
            dtype=torch.int32,
        ).reshape(1, 3, 12)

        weight = qweight.reshape(qweight.shape[0] // 3, 3, 1, qweight.shape[1])
        weight = (weight.expand(-1, -1, 12, -1) >> wf.unsqueeze(-1)) & mask
        weight[:, 0, 10] = (weight[:, 0, 10] & 0x3) | (
            (weight[:, 1, 0] << 2) & 0x4
        )
        weight[:, 1, 11] = (weight[:, 1, 11] & 0x1) | (
            (weight[:, 2, 0] << 1) & 0x6
        )
        codes = torch.cat(
            [weight[:, 0, :11], weight[:, 1, 1:12], weight[:, 2, 1:11]],
            dim=1,
        ).reshape(-1, qweight.shape[1])[:in_features, :out_features]

        zero_words = qzeros.reshape(qzeros.shape[0], qzeros.shape[1] // 3, 3, 1)
        zero_words = zero_words.expand(-1, -1, -1, 12) >> wf.unsqueeze(0)
        zero_words[:, :, 0, 10] = (zero_words[:, :, 0, 10] & 0x3) | (
            (zero_words[:, :, 1, 0] << 2) & 0x4
        )
        zero_words[:, :, 1, 11] = (zero_words[:, :, 1, 11] & 0x1) | (
            (zero_words[:, :, 2, 0] << 1) & 0x6
        )
        zeros = torch.cat(
            [
                zero_words[:, :, 0, :11],
                zero_words[:, :, 1, 1:12],
                zero_words[:, :, 2, 1:11],
            ],
            dim=2,
        )
        zeros = (zeros & mask).reshape(qzeros.shape[0], -1)[:, :out_features]
    else:
        pack_factor = 32 // bits
        shifts = torch.arange(0, 32, bits, dtype=torch.int32)
        codes = torch.bitwise_and(
            torch.bitwise_right_shift(
                qweight.unsqueeze(1).expand(-1, pack_factor, -1),
                shifts.reshape(1, -1, 1),
            ),
            mask,
        )
        codes = codes.reshape(-1, qweight.shape[-1])[:in_features, :out_features]

        zeros = torch.bitwise_and(
            torch.bitwise_right_shift(
                qzeros.unsqueeze(-1).expand(-1, -1, pack_factor),
                shifts.reshape(1, 1, -1),
            ),
            mask,
        )
        zeros = zeros.reshape(qzeros.shape[0], -1)[:, :out_features]
    # auto_round:auto_gptq stores GPTQ-v1 zero points offset by minus one,
    # whereas the native auto_round format stores the zero points verbatim.
    zeros = zeros + zero_point_offset
    groups = torch.div(
        torch.arange(in_features, dtype=torch.long), group_size, rounding_mode="floor"
    )
    dequantized = (
        scales[groups].float() * (codes.float() - zeros[groups].float())
    ).t().contiguous()
    return codes, dequantized


def main() -> None:
    args = parse_args()
    fp_store = TensorStore(args.fp_model)
    anchor_store = TensorStore(args.anchor)
    candidate_store = TensorStore(args.candidate)
    quant_config = json.loads(
        (Path(args.candidate) / "quantization_config.json").read_text(encoding="utf-8")
    )
    bits = int(quant_config["bits"])
    group_size = int(quant_config["group_size"])
    if not bool(quant_config.get("sym", False)):
        raise ValueError("this audit currently requires symmetric quantization")

    qweight_names = sorted(
        name for name in candidate_store.weight_map if name.endswith(".qweight")
    )
    if not qweight_names:
        raise RuntimeError("candidate checkpoint contains no packed qweight tensors")

    layers = []
    total_codes = 0
    total_flips = 0
    total_anchor_error = 0.0
    total_candidate_error = 0.0
    total_displacement = 0.0
    for qweight_name in qweight_names:
        prefix = qweight_name.removesuffix(".qweight")
        fp_name = prefix + ".weight"
        fp = fp_store.get(fp_name).float()
        anchor_codes, anchor_qdq = _unpack_gptq(
            anchor_store.get(qweight_name),
            anchor_store.get(prefix + ".qzeros"),
            anchor_store.get(prefix + ".scales"),
            bits=bits,
            group_size=group_size,
            shape=tuple(fp.shape),
        )
        candidate_codes, candidate_qdq = _unpack_gptq(
            candidate_store.get(qweight_name),
            candidate_store.get(prefix + ".qzeros"),
            candidate_store.get(prefix + ".scales"),
            bits=bits,
            group_size=group_size,
            shape=tuple(fp.shape),
        )
        flips = int((candidate_codes != anchor_codes).sum())
        codes = anchor_codes.numel()
        anchor_error = float((fp - anchor_qdq).double().square().sum())
        candidate_error = float((fp - candidate_qdq).double().square().sum())
        displacement = float((candidate_qdq - anchor_qdq).double().square().sum())
        ratio = displacement / max(anchor_error, torch.finfo(torch.float64).tiny)
        layers.append(
            {
                "name": prefix,
                "shape": list(fp.shape),
                "codes": codes,
                "code_flips": flips,
                "code_flip_rate": flips / codes,
                "anchor_error_sse": anchor_error,
                "candidate_error_sse": candidate_error,
                "qdq_displacement_sse": displacement,
                "qdq_displacement_ratio": ratio,
            }
        )
        total_codes += codes
        total_flips += flips
        total_anchor_error += anchor_error
        total_candidate_error += candidate_error
        total_displacement += displacement

    result = {
        "fp_model": args.fp_model,
        "anchor": args.anchor,
        "candidate": args.candidate,
        "bits": bits,
        "group_size": group_size,
        "quantized_tensors": len(layers),
        "total_codes": total_codes,
        "total_code_flips": total_flips,
        "global_code_flip_rate": total_flips / total_codes,
        "global_anchor_error_sse": total_anchor_error,
        "global_candidate_error_sse": total_candidate_error,
        "global_qdq_displacement_sse": total_displacement,
        "global_qdq_displacement_ratio": total_displacement / total_anchor_error,
        "max_layer_qdq_displacement_ratio": max(
            layer["qdq_displacement_ratio"] for layer in layers
        ),
        "layers": layers,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
