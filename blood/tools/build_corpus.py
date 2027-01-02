#!/usr/bin/env python3
"""Stream licensed candidate text into language-specific pools for Julia.

This does not train a model or claim a 50/25/25 token balance. Token balancing
happens after the tokenizer is trained and candidate pools are measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from datasets import load_dataset
except ImportError:
    print("Activate ~/julia-venv and install tools/requirements-tokenizer.txt", file=sys.stderr)
    raise


SOURCES = {
    "cosmopedia": {
        "repo": "HuggingFaceTB/cosmopedia-100k",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k",
    },
    "oasst1": {
        "repo": "OpenAssistant/oasst1",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
    },
    "ph_pretrain_03": {
        "repo": "jpaulpoliquit/ph-pretrain-03",
        "license": "Per-record; only ODC-BY-1.0 and CC-BY-SA-4.0 included",
        "url": "https://huggingface.co/datasets/jpaulpoliquit/ph-pretrain-03",
    },
}

ALLOWED_PH_LICENSES = {"odc-by-1.0", "cc-by-sa-4.0"}
PII_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)"),
)


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.replace("\x00", " ").split()).strip()
    if len(text) < 40 or len(text) > 12000:
        return ""
    if text.count("http://") + text.count("https://") > 4:
        return ""
    if any(pattern.search(text) for pattern in PII_PATTERNS):
        return ""
    return text


def stable_bucket(text: str, percent: int) -> str:
    value = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "validation" if value < percent else "train"


class Sink:
    def __init__(self, root: Path, split: str, language: str):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        self.text_file = (folder / f"{language}.txt").open("w", encoding="utf-8")
        self.meta_file = (folder / f"{language}.provenance.jsonl").open("w", encoding="utf-8")
        self.seen: set[str] = set()
        self.count = 0
        self.language = language

    def add(self, text: str, metadata: dict[str, Any]) -> bool:
        text = clean_text(text)
        if not text:
            return False
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in self.seen:
            return False
        self.seen.add(digest)
        self.text_file.write(text + "\n")
        self.meta_file.write(json.dumps(
            {"sha256": digest, **metadata}, ensure_ascii=False, default=str
        ) + "\n")
        self.count += 1
        return True

    def close(self):
        self.text_file.close()
        self.meta_file.close()


def stream(repo: str, seed: int):
    dataset = load_dataset(repo, split="train", streaming=True)
    return dataset.shuffle(seed=seed, buffer_size=10000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/julia-corpus-candidates")
    parser.add_argument("--max-records-per-language", type=int, default=200000)
    parser.add_argument("--max-taglish-records", type=int, default=10000)
    parser.add_argument("--max-ph-scan", type=int, default=350000)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_records_per_language, args.max_taglish_records, args.max_ph_scan) < 1:
        parser.error("record limits must be positive")
    if not 1 <= args.validation_percent <= 20:
        parser.error("--validation-percent must be 1..20")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    sinks = {
        (split, lang): Sink(root, split, lang)
        for split in ("train", "validation")
        for lang in ("en", "fil", "taglish")
    }
    counts = Counter()
    source_counts = Counter()
    rejected = Counter()
    errors = []

    def add(lang: str, text: Any, source: str, metadata: dict[str, Any],
            explicit_split: str | None = None):
        cleaned = clean_text(text)
        if not cleaned:
            rejected["invalid_or_pii"] += 1
            return
        split = explicit_split if explicit_split in {"train", "validation"} else stable_bucket(
            cleaned, args.validation_percent
        )
        details = {
            "source": source,
            "source_url": SOURCES[source]["url"],
            "declared_dataset_license": SOURCES[source]["license"],
            **metadata,
        }
        if sinks[(split, lang)].add(cleaned, details):
            counts[(split, lang)] += 1
            source_counts[(source, split, lang)] += 1
        else:
            rejected["duplicate"] += 1

    # English candidate pool: educational prose first, then reviewed English dialogue.
    try:
        ds = stream(SOURCES["cosmopedia"]["repo"], args.seed)
        for row in ds:
            if counts[("train", "en")] >= args.max_records_per_language:
                break
            seed_data = str(row.get("seed_data", "")).lower()
            if "web_samples" in seed_data or "web sample" in seed_data:
                continue
            add("en", row.get("text"), "cosmopedia", {
                "source_id": str(row.get("prompt", ""))[:160],
                "source_split": "train",
                "format": row.get("format"),
            })
    except Exception as exc:
        errors.append(f"Cosmopedia: {type(exc).__name__}: {exc}")

    try:
        if counts[("train", "en")] < args.max_records_per_language:
            ds = stream(SOURCES["oasst1"]["repo"], args.seed)
            for row in ds:
                if counts[("train", "en")] >= args.max_records_per_language:
                    break
                if row.get("lang") != "en" or row.get("deleted") is True:
                    continue
                if row.get("review_result") is False:
                    continue
                add("en", row.get("text"), "oasst1", {
                    "source_id": row.get("message_id", ""),
                    "source_split": "train",
                    "role": row.get("role"),
                    "synthetic": row.get("synthetic"),
                })
    except Exception as exc:
        errors.append(f"OASST1: {type(exc).__name__}: {exc}")

    # Filipino and Taglish use the current PH Pretrain 03 schema and per-row license.
    try:
        ds = stream(SOURCES["ph_pretrain_03"]["repo"], args.seed)
        ph_scanned = 0
        for row in ds:
            ph_scanned += 1
            if ph_scanned % 25000 == 0:
                print(f"PH Pretrain 03 scanned {ph_scanned:,}; Filipino={counts[('train', 'fil')]:,}; Taglish={counts[('train', 'taglish')]:,}", flush=True)
            if ph_scanned >= args.max_ph_scan:
                print(f"PH scan limit reached: {args.max_ph_scan:,}", flush=True)
                break
            bucket = row.get("language_bucket")
            if bucket not in {"filipino_formal", "filipino_casual", "taglish"}:
                continue
            lang = "taglish" if bucket == "taglish" else "fil"
            lang_limit = args.max_taglish_records if lang == "taglish" else args.max_records_per_language
            if counts[("train", lang)] >= lang_limit:
                continue
            if (row.get("language") or row.get("detected_lang")) != "tl":
                continue
            if row.get("quality_bucket") not in {"A", "B"}:
                continue
            license_name = str(row.get("license") or "").lower()
            if license_name not in ALLOWED_PH_LICENSES:
                rejected["license"] += 1
                continue
            source_split = str(row.get("split") or "").lower()
            if source_split == "test":
                continue
            # Preserve source validation; deterministically reserve validation from source train.
            # Source test rows were excluded above and are never reassigned.
            explicit_split = "validation" if source_split == "validation" else None
            add(lang, row.get("text"), "ph_pretrain_03", {
                "source_id": row.get("id", ""),
                "source_split": source_split or "unspecified",
                "source_license": license_name,
                "source_url_record": row.get("url", ""),
                "source_date": row.get("date", ""),
                "source_type": row.get("source_type", ""),
                "language_bucket": bucket,
                "register": row.get("register", ""),
                "language_confidence": row.get("language_confidence"),
                "quality_bucket": row.get("quality_bucket"),
            }, explicit_split)
            if (counts[("train", "fil")] >= args.max_records_per_language
                    and counts[("train", "taglish")] >= args.max_taglish_records):
                break
    except Exception as exc:
        errors.append(f"PH Pretrain 03: {type(exc).__name__}: {exc}")

    for sink in sinks.values():
        sink.close()

    manifest = {
        "format": "julia-corpus-candidates-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_token_mix": {"en": 0.50, "fil": 0.25, "taglish": 0.25},
        "max_records_per_language": args.max_records_per_language,
        "max_taglish_records": args.max_taglish_records,
        "max_ph_scan": args.max_ph_scan,
        "ph_records_scanned": locals().get("ph_scanned", 0),
        "validation_percent_for_sources_without_split": args.validation_percent,
        "shuffle_seed": args.seed,
        "counts": {
            f"{split}/{lang}": counts[(split, lang)]
            for split in ("train", "validation") for lang in ("en", "fil", "taglish")
        },
        "source_counts": [
            {"source": key[0], "split": key[1], "language": key[2], "records": value}
            for key, value in sorted(source_counts.items())
        ],
        "rejected": dict(rejected),
        "sources": SOURCES,
        "notes": [
            "These are candidate pools, not a token-balanced final corpus.",
            "The 50/25/25 target must be enforced and reported using the actual Julia tokenizer's token counts.",
            "PH Pretrain 03 language buckets are heuristic labels; preserve them in provenance.",
            "Only PH Pretrain 03 rows with ODC-BY-1.0 or CC-BY-SA-4.0 and quality A/B are included.",
            "Dataset-card licenses do not independently settle rights in underlying source material.",
            "Email and phone-like strings are filtered heuristically; this is not complete PII detection.",
            "Validation/test rows must never be moved into training. Source test rows are excluded.",
            "Review attribution and share-alike obligations before redistributing the corpus.",
        ],
        "errors": errors,
        "ready_for_training": False,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Manifest: {root / 'manifest.json'}")
    if errors:
        print("Source errors found; inspect manifest.json.", file=sys.stderr)
        return 2
    if not all(counts[("train", lang)] for lang in ("en", "fil", "taglish")):
        print("Candidate pools incomplete; all three training languages are required.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
