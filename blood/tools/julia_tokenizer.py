#!/usr/bin/env python3
"""Train Julia's byte-level BPE tokenizer and emit little-endian u32 token IDs."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def lines(paths: list[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line:
                    yield line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="+", type=Path, help="UTF-8 text corpus files")
    parser.add_argument("--output", type=Path, default=Path("data/julia-tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--max-bytes", type=int, default=0, help="optional per-file byte limit (0 = all)")
    args = parser.parse_args()

    for path in args.corpus:
        if not path.is_file():
            parser.error(f"corpus file not found: {path}")
    if args.vocab_size < 260:
        parser.error("--vocab-size must be at least 260")

    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["[BOS]", "[EOS]", "[PAD]", "[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(lines(args.corpus), trainer=trainer)
    vocab = tokenizer.get_vocab()
    required = {"[BOS]": 0, "[EOS]": 1, "[PAD]": 2, "[UNK]": 3}
    for token, expected in required.items():
        if vocab.get(token) != expected:
            raise RuntimeError(f"unexpected special-token ID for {token}: {vocab.get(token)}")

    tokenizer_path = args.output / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    ids_path = args.output / "train.tokens"
    total = 0
    with ids_path.open("wb") as output:
        for text in lines(args.corpus):
            ids = tokenizer.encode(text).ids
            output.write(struct.pack("<I", required["[BOS]"]))
            if ids:
                output.write(struct.pack(f"<{len(ids)}I", *ids))
            output.write(struct.pack("<I", required["[EOS]"]))
            total += len(ids) + 2

    metadata = {
        "format": "julia-bpe-u32le-v1",
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": required,
        "token_count": total,
        "tokenizer": str(tokenizer_path),
        "dataset": str(ids_path),
        "corpus_files": [str(p) for p in args.corpus],
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Tokenizer: {tokenizer_path}")
    print(f"Vocabulary: {metadata['vocab_size']:,} tokens")
    print(f"Training IDs: {total:,} -> {ids_path}")
    print("Ready for Julia's Blood token-dataset loader.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
