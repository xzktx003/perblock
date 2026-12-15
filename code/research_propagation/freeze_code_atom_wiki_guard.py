"""Freeze fixed WikiText train sequences with explicit calibration/guard scope."""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-segment", type=int, default=256)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    tokens = tokenizer("\n\n".join(data["text"]), add_special_tokens=False, return_tensors="pt").input_ids[0]
    start, count, length = args.start_segment, args.segments, 2048
    if start < 0 or count <= 0:
        raise ValueError("nonnegative segment start and positive count required")
    if len(tokens) < (start + count) * length:
        raise ValueError("insufficient WikiText train tokens")
    ids = tokens[start * length:(start + count) * length].reshape(count, length).contiguous()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": ids}, str(args.output))
    metadata = {"anchor": args.anchor, "dataset": "wikitext/wikitext-2-raw-v1", "split": "train",
                "segment_indices": list(range(start, start + count)), "seqlen": length,
                "join": "double newline", "add_special_tokens": False, "selection_use": args.calibration,
                "input_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                "file_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
