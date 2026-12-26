#!/usr/bin/env python3
"""Build a provenance-preserving English/Filipino Wikipedia corpus.

Downloads the Wikimedia 20231101.en and 20231101.tl subsets in streaming
mode, pins the resolved dataset revision, filters empty/short/duplicate
articles, and makes deterministic train/validation/test splits. It also
retains per-article URL/title/ID metadata for attribution.

Requires: pip install "datasets>=3,<5" "huggingface_hub>=0.25"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

DATASET = "wikimedia/wikipedia"
DUMP = "20231101"
LANGUAGES = ("en", "tl")
LICENSE = "CC-BY-SA-3.0 AND GFDL (see Wikimedia dump terms)"
SPLITS = ("train", "validation", "test")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_for(key: str) -> str:
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else ("validation" if bucket < 95 else "test")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/expanded/julia-60m")
    parser.add_argument("--max-articles-per-language", type=int, default=300000,
                        help="Safety cap per language; set 0 for all available articles")
    parser.add_argument("--min-characters", type=int, default=200)
    parser.add_argument("--revision", default="main",
                        help="Dataset revision; resolved to an immutable commit SHA before download")
    args = parser.parse_args()
    if args.max_articles_per_language < 0 or args.min_characters < 1:
        parser.error("article cap must be >= 0 and min characters must be positive")

    print(f"Resolving {DATASET}@{args.revision} ...", flush=True)
    revision = HfApi().dataset_info(repo_id=DATASET, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Could not resolve immutable Hugging Face dataset revision")
    print(f"Pinned dataset revision: {revision}", flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    provenance_dir = out / "provenance"
    provenance_dir.mkdir(exist_ok=True)

    # Include the existing, already separated WikiText-2 splits without
    # moving validation/test material into the training split.
    existing = Path("data/prepared")
    existing_counts = {}
    documents: dict[str, list[tuple[str, str, dict]]] = {s: [] for s in SPLITS}
    seen = set()

    for split in SPLITS:
        source = existing / f"{split}.txt"
        if source.is_file():
            count = 0
            for paragraph in re.split(r"\n\s*\n", source.read_text(encoding="utf-8")):
                text = normalize(paragraph)
                if len(text) < args.min_characters:
                    continue
                key = digest(text.casefold())
                if key in seen:
                    continue
                seen.add(key)
                documents[split].append((key, text, {
                    "source": "Salesforce/wikitext:wikitext-2-raw-v1",
                    "source_split": split,
                    "license": "CC-BY-SA-3.0",
                    "content_sha256": key,
                }))
                count += 1
            existing_counts[split] = count

    language_counts = {}
    for language in LANGUAGES:
        config = f"{DUMP}.{language}"
        print(f"Streaming {DATASET}/{config} ...", flush=True)
        stream = load_dataset(DATASET, config, split="train",
                              revision=revision, streaming=True)
        accepted = 0
        rejected_short = 0
        rejected_duplicate = 0
        for row in stream:
            article_id = str(row.get("id", ""))
            title = normalize(str(row.get("title", "")))
            url = str(row.get("url", ""))
            text = normalize(str(row.get("text", "")))
            if len(text) < args.min_characters:
                rejected_short += 1
                continue
            content_hash = digest(text.casefold())
            if content_hash in seen:
                rejected_duplicate += 1
                continue
            seen.add(content_hash)
            key = f"{language}:{article_id}:{content_hash}"
            split = split_for(key)
            documents[split].append((content_hash, text, {
                "source": DATASET,
                "config": config,
                "dataset_revision": revision,
                "dump_date": DUMP,
                "language": language,
                "article_id": article_id,
                "title": title,
                "url": url,
                "license": LICENSE,
                "content_sha256": content_hash,
            }))
            accepted += 1
            if accepted % 10000 == 0:
                print(f"{language}: accepted {accepted:,} articles", flush=True)
            if args.max_articles_per_language and accepted >= args.max_articles_per_language:
                break
        language_counts[language] = {
            "accepted": accepted,
            "rejected_short": rejected_short,
            "rejected_duplicate": rejected_duplicate,
        }

    for split in SPLITS:
        text_path = out / f"{split}.txt"
        meta_path = provenance_dir / f"{split}.jsonl"
        with text_path.open("w", encoding="utf-8", newline="\n") as text_file, \
             meta_path.open("w", encoding="utf-8", newline="\n") as meta_file:
            for _, text, metadata in documents[split]:
                text_file.write(text + "\n\n")
                meta_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")

    report = {
        "dataset": DATASET,
        "dataset_revision": revision,
        "dump_date": DUMP,
        "languages": list(LANGUAGES),
        "license": LICENSE,
        "license_note": (
            "Wikimedia text is generally available under CC BY-SA 3.0 and GFDL; "
            "retain attribution and share-alike obligations. Check source terms "
            "and local law before redistribution or commercial use."
        ),
        "split_policy": "deterministic SHA-256 article split: 90% train, 5% validation, 5% test",
        "minimum_characters": args.min_characters,
        "max_articles_per_language": args.max_articles_per_language,
        "existing_wikitext2_documents": existing_counts,
        "wikipedia_articles": language_counts,
        "final_document_counts": {s: len(documents[s]) for s in SPLITS},
        "files": {
            s: {
                "text": f"{s}.txt",
                "attribution": f"provenance/{s}.jsonl",
            } for s in SPLITS
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"Expanded corpus written to {out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
