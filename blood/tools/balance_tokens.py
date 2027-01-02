#!/usr/bin/env python3
"""Build a deterministic 50/25/25 token-balanced stream from three language pools."""
from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

BOS = 0
EOS = 1
CHUNK = 4096


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/julia-tokenizer/tokenizer.json"))
    parser.add_argument("--en", type=Path, default=Path("data/julia-corpus-candidates/train/en.txt"))
    parser.add_argument("--fil", type=Path, default=Path("data/julia-corpus-candidates/train/fil.txt"))
    parser.add_argument("--taglish", type=Path, default=Path("data/julia-corpus-candidates/train/taglish.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/julia-tokenizer/train-balanced.tokens"))
    args = parser.parse_args()

    for path in (args.tokenizer, args.en, args.fil, args.taglish):
        if not path.is_file():
            parser.error(f"required file not found: {path}")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tokenizer.get_vocab_size()
    special = tokenizer.get_vocab()
    if any(special.get(token) != expected for token, expected in
           (("[BOS]", BOS), ("[EOS]", EOS), ("[PAD]", 2), ("[UNK]", 3))):
        raise SystemExit("Tokenizer special-token IDs do not match Julia's model.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="julia-balance-") as tmp:
        paths = {name: Path(tmp) / f"{name}.u32" for name in ("en", "fil", "taglish")}
        available = {}
        for name, source in (("en", args.en), ("fil", args.fil), ("taglish", args.taglish)):
            count = 0
            with paths[name].open("wb") as out, source.open("r", encoding="utf-8", errors="replace") as inp:
                for line in inp:
                    text = line.strip()
                    if not text:
                        continue
                    ids = tokenizer.encode(text).ids
                    values = [BOS, *ids, EOS]
                    out.write(struct.pack(f"<{len(values)}I", *values))
                    count += len(values)
            available[name] = count

        chunks = min(available[name] // CHUNK for name in available)
        if chunks == 0:
            raise SystemExit(f"Not enough tokens for a {CHUNK}-token balanced chunk: {available}")

        counts = {"en": 0, "fil": 0, "taglish": 0}
        with args.output.open("wb") as output:
            streams = {name: paths[name].open("rb") for name in paths}
            try:
                for _ in range(chunks):
                    for name in ("en", "en", "fil", "taglish"):
                        block = streams[name].read(CHUNK * 4)
                        if len(block) != CHUNK * 4:
                            raise RuntimeError(f"Unexpected end of {name} token stream")
                        output.write(block)
                        counts[name] += CHUNK
            finally:
                for stream in streams.values():
                    stream.close()

    total = sum(counts.values())
    report = {
        "format": "julia-bpe-u32le-balanced-v1",
        "tokenizer": str(args.tokenizer),
        "vocab_size": vocab_size,
        "chunk_tokens": CHUNK,
        "language_tokens": counts,
        "language_percent": {name: round(count / total * 100, 2) for name, count in counts.items()},
        "total_tokens": total,
        "dataset": str(args.output),
        "note": "Training stream only; validation files remain separate and are not consumed by the current trainer.",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
