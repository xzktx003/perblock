#!/usr/bin/env python3
"""Preprocess calibration datasets to ensure every sample tokenizes to >= seqlen tokens.

For short-text datasets (gpqa, gsm8k, humaneval, mmlu, wikitext2, existing_mix4),
concatenates neighboring texts until each output sample can fill a full seqlen window.
Writes final JSONL files ready for quantization WITHOUT --concat flag.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RESEARCH_ROOT.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from transformers import AutoTokenizer


def concat_texts_to_seqlen(
    texts: list[str],
    tokenizer,
    seqlen: int = 512,
    nsamples: int = 128,
    seed: int = 42,
) -> list[str]:
    """Concatenate all texts, tokenize, split into fixed-length token segments, decode back.

    This mirrors AutoRound's concat=true behavior but at the preprocessing stage.
    """
    random.seed(seed)
    random.shuffle(texts)

    # Tokenize all texts and concatenate token IDs
    all_ids = []
    for text in texts:
        ids = tokenizer(text.strip(), add_special_tokens=False).input_ids
        all_ids.extend(ids)

    # Split into chunks of seqlen+margin (compensate for decode/re-encode round-trip loss)
    margin = 10  # extra tokens to ensure >= seqlen after decode/re-encode
    chunk_size = seqlen + margin
    results = []
    for start in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk_ids = all_ids[start : start + chunk_size]
        text = tokenizer.decode(chunk_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        # Verify re-tokenization length
        retok = tokenizer(text, add_special_tokens=False).input_ids
        if len(retok) >= seqlen:
            results.append(text)
        if len(results) >= nsamples:
            break

    return results


def load_jsonl_texts(path: str | Path) -> list[str]:
    """Load texts from JSONL file."""
    texts = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                text = rec.get("text", "")
                if text.strip():
                    texts.append(text.strip())
    return texts


def write_jsonl(texts: list[str], out_path: str | Path):
    """Write texts to JSONL."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            f.write(json.dumps({"text": text, "index": i}, ensure_ascii=False) + "\n")


def prepare_wikitext2(tokenizer, seqlen: int = 512, nsamples: int = 128, seed: int = 42) -> list[str]:
    """Load wikitext-2-raw-v1 and create concatenated samples."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    all_texts = [row["text"].strip() for row in ds if row["text"].strip()]
    return concat_texts_to_seqlen(all_texts, tokenizer, seqlen, nsamples, seed)


def main():
    seqlen = 512
    nsamples = 128
    seed = 42

    data_root = RESEARCH_ROOT / "data"
    existing_dir = data_root / "existing_calibration_sets"
    processed_dir = data_root / "processed_calib"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Use a generic tokenizer for preprocessing (Qwen3-0.6B is fastest to load)
    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained("/data01/home/chenzx/model/Qwen3-0.6B", trust_remote_code=True)

    # Process single-domain datasets
    datasets_to_process = {
        "gpqa": existing_dir / "existing_gpqa_128x512.jsonl",
        "gsm8k": existing_dir / "existing_gsm8k_train_128x512.jsonl",
        "humaneval": existing_dir / "existing_humaneval_128x512.jsonl",
        "mmlu": existing_dir / "existing_mmlu_val_128x512.jsonl",
        "mix4": existing_dir / "existing_mix4_128x512.jsonl",
    }

    for name, src_path in datasets_to_process.items():
        print(f"\n=== Processing {name} ===")
        texts = load_jsonl_texts(src_path)
        print(f"  Source: {len(texts)} samples")

        # Check how many already have >= seqlen tokens
        valid_count = sum(1 for t in texts if len(tok(t, add_special_tokens=False).input_ids) >= seqlen)
        print(f"  Already >= {seqlen} tokens: {valid_count}/{len(texts)}")

        processed = concat_texts_to_seqlen(texts, tok, seqlen, nsamples, seed)
        out_path = processed_dir / f"{name}_128x512.jsonl"
        write_jsonl(processed, out_path)

        # Verify
        tok_lens = [len(tok(t, add_special_tokens=False).input_ids) for t in processed]
        valid = sum(1 for l in tok_lens if l >= seqlen)
        print(f"  Output: {len(processed)} samples, {valid} >= {seqlen} tokens")
        print(f"  Token len: min={min(tok_lens)}, max={max(tok_lens)}, mean={sum(tok_lens)/len(tok_lens):.0f}")

    # Process wikitext2
    print(f"\n=== Processing wikitext2 ===")
    wt_texts = prepare_wikitext2(tok, seqlen, nsamples, seed)
    out_path = processed_dir / "wikitext2_128x512.jsonl"
    write_jsonl(wt_texts, out_path)

    tok_lens = [len(tok(t, add_special_tokens=False).input_ids) for t in wt_texts]
    valid = sum(1 for l in tok_lens if l >= seqlen)
    print(f"  Output: {len(wt_texts)} samples, {valid} >= {seqlen} tokens")
    print(f"  Token len: min={min(tok_lens)}, max={max(tok_lens)}, mean={sum(tok_lens)/len(tok_lens):.0f}")

    print(f"\n=== All processed datasets saved to {processed_dir} ===")


if __name__ == "__main__":
    main()
