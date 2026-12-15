"""Freeze full Wiki test and C4 prefix using the repository PPL protocol."""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import Dataset, load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--c4-arrow", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_ids = tokenizer("\n\n".join(wiki["text"]), return_tensors="pt", add_special_tokens=False).input_ids[0]
    if len(wiki_ids) // 2048 != 146:
        raise ValueError("expected full Wiki test to have 146 complete segments")
    c4 = Dataset.from_file(str(args.c4_arrow))
    documents, characters = [], 0
    for row in c4:
        document = str(row["text"])
        documents.append(document)
        characters += len(document) + 2
        if characters >= 128 * 2048 * 12:
            break
    c4_ids = tokenizer("\n\n".join(documents), return_tensors="pt", add_special_tokens=False).input_ids[0]
    if len(c4_ids) < 128 * 2048:
        raise ValueError("insufficient C4 prefix")
    tensors = {"wiki": wiki_ids[:146 * 2048].reshape(146, 2048).contiguous(),
               "c4": c4_ids[:128 * 2048].reshape(128, 2048).contiguous()}
    save_file(tensors, str(args.output))
    metadata = {"anchor": args.anchor, "wiki": "wikitext/wikitext-2-raw-v1:test", "c4_arrow": str(args.c4_arrow),
                "c4_prefix_documents": len(documents), "add_special_tokens": False, "join": "double newline",
                "seqlen": 2048, "input_file_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "segment_input_sha256": {name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in ids]
                                         for name, ids in tensors.items()},
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({key: value for key, value in metadata.items() if key != "segment_input_sha256"}, indent=2))


if __name__ == "__main__":
    main()
