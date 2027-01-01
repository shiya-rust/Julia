#!/usr/bin/env python3
"""Build a licensed, language-balanced Julia pretraining corpus from HF datasets.

Outputs UTF-8 one-document-per-line files plus per-document provenance sidecars.
The 80/10/10 target is record-count based, not token-count based.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

try:
    from datasets import load_dataset
except ImportError:
    print("Missing dependency. Activate ~/julia-venv and install tools/requirements-tokenizer.txt", file=sys.stderr)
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
    "ph_pretrain": {
        "repo": "jpaulpoliquit/ph-pretrain",
        "license": "Per-document; see license field",
        "url": "https://huggingface.co/datasets/jpaulpoliquit/ph-pretrain",
    },
    "tagasenti": {
        "repo": "jjjardev/tagasenti",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/jjjardev/tagasenti",
    },
}

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
TAGALOG_MARKERS = re.compile(
    r"\b(ang|ng|mga|sa|na|naman|pero|kasi|ako|ikaw|siya|kami|tayo|hindi|opo|yung|iyon|ito|para|may|wala|lang|daw|raw|ba|po)\b",
    re.IGNORECASE,
)


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.replace("\x00", " ").split()).strip()
    if len(text) < 40 or len(text) > 12000:
        return ""
    if text.count("http://") + text.count("https://") > 4:
        return ""
    return text


def stable_bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100


def looks_taglish(text: str) -> bool:
    words = WORD.findall(text)
    if len(words) < 5:
        return False
    english = sum(1 for word in words if word.lower() in {
        "the", "and", "is", "are", "you", "your", "this", "that", "for",
        "with", "but", "not", "have", "was", "will", "can", "good", "very",
        "quality", "worth", "price", "update", "order", "because", "really",
    })
    filipino = len(TAGALOG_MARKERS.findall(text))
    return english >= 2 and filipino >= 1


class Sink:
    def __init__(self, root: Path, split: str, language: str):
        self.root = root / split
        self.root.mkdir(parents=True, exist_ok=True)
        self.language = language
        self.text_file = (self.root / f"{language}.txt").open("w", encoding="utf-8")
        self.meta_file = (self.root / f"{language}.provenance.jsonl").open("w", encoding="utf-8")
        self.seen: set[str] = set()
        self.count = 0
        self.licenses: Counter[str] = Counter()

    def add(self, text: str, source: str, license_name: str, source_url: str, source_id: str = "") -> bool:
        text = clean_text(text)
        if not text:
            return False
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in self.seen:
            return False
        self.seen.add(digest)
        self.text_file.write(text.replace("\n", " ") + "\n")
        self.meta_file.write(json.dumps({
            "sha256": digest,
            "source": source,
            "source_id": source_id,
            "license": license_name,
            "source_url": source_url,
        }, ensure_ascii=False) + "\n")
        self.count += 1
        self.licenses[license_name] += 1
        return True

    def close(self):
        self.text_file.close()
        self.meta_file.close()


def iter_rows(repo: str, split: str = "train") -> Iterable[dict]:
    return load_dataset(repo, split=split, streaming=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/julia-corpus")
    parser.add_argument("--english", type=int, default=80000, help="Maximum English training records")
    parser.add_argument("--filipino", type=int, default=10000, help="Maximum Filipino training records")
    parser.add_argument("--taglish", type=int, default=10000, help="Maximum Taglish training records")
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--include-tagasenti", action="store_true",
                        help="Include Tagalog/Taglish examples from the CC-BY-SA sentiment corpus")
    args = parser.parse_args()
    if not 1 <= args.validation_percent <= 20:
        parser.error("--validation-percent must be 1..20")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    sinks = {
        (split, lang): Sink(root, split, lang)
        for split in ("train", "validation")
        for lang in ("en", "fil", "taglish")
    }
    targets = {"en": args.english, "fil": args.filipino, "taglish": args.taglish}
    totals = Counter()
    source_counts = Counter()
    errors: list[str] = []

    def add(lang: str, text: str, source: str, license_name: str, source_url: str, source_id: str = ""):
        text = clean_text(text)
        if not text:
            return
        bucket = stable_bucket(text)
        validation = bucket < args.validation_percent
        split = "validation" if validation else "train"
        ok = sinks[(split, lang)].add(text, source, license_name, source_url, source_id)
        if ok:
            totals[(split, lang)] += 1
            source_counts[(source, split, lang)] += 1

    # Educational English. Exclude scraped web-sample seed categories.
    try:
        for row in iter_rows(SOURCES["cosmopedia"]["repo"]):
            if totals[("train", "en")] >= targets["en"] * 0.75:
                break
            seed = str(row.get("seed_data", "")).lower()
            if "web_samples" in seed or "web sample" in seed:
                continue
            add("en", row.get("text"), "HuggingFaceTB/cosmopedia-100k",
                "Apache-2.0", SOURCES["cosmopedia"]["url"], str(row.get("prompt", ""))[:120])
    except Exception as exc:
        errors.append(f"Cosmopedia: {type(exc).__name__}: {exc}")

    # English conversation, retaining both user and assistant turns.
    try:
        for row in iter_rows(SOURCES["oasst1"]["repo"]):
            if totals[("train", "en")] >= targets["en"]:
                break
            if row.get("lang") != "en" or row.get("deleted") is True:
                continue
            if row.get("review_result") is False:
                continue
            add("en", row.get("text"), "OpenAssistant/oasst1", "Apache-2.0",
                SOURCES["oasst1"]["url"], str(row.get("message_id", "")))
    except Exception as exc:
        errors.append(f"OASST1: {type(exc).__name__}: {exc}")

    # Filipino general text. Only rows explicitly marked redistributable and not train-only.
    try:
        for row in iter_rows(SOURCES["ph_pretrain"]["repo"]):
            if totals[("train", "fil")] >= targets["fil"]:
                break
            if row.get("language_guess") != "tl":
                continue
            if row.get("quality_bucket") not in {"A", "B"}:
                continue
            if row.get("redistribute") is not True or row.get("train_only") is True:
                continue
            license_name = str(row.get("license") or "UNSPECIFIED")
            add("fil", row.get("text"), "jpaulpoliquit/ph-pretrain", license_name,
                SOURCES["ph_pretrain"]["url"], str(row.get("document_id", "")))
    except Exception as exc:
        errors.append(f"PH Pretrain: {type(exc).__name__}: {exc}")

    # Taglish is supplemental language exposure from a small sentiment corpus,
    # not a general-purpose dialogue source. User must opt in because it is BY-SA.
    if args.include_tagasenti:
        try:
            for row in iter_rows(SOURCES["tagasenti"]["repo"]):
                if totals[("train", "taglish")] >= targets["taglish"]:
                    break
                sentence = row.get("sentence")
                if not isinstance(sentence, str) or not looks_taglish(sentence):
                    continue
                add("taglish", sentence, "jjjardev/tagasenti", "CC-BY-SA-4.0",
                    SOURCES["tagasenti"]["url"], str(row.get("label", "")))
        except Exception as exc:
            errors.append(f"TagaSenti: {type(exc).__name__}: {exc}")

    for sink in sinks.values():
        sink.close()

    manifest = {
        "format": "julia-corpus-v1",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "sampling_target_record_counts": targets,
        "validation_percent_hash_bucket": args.validation_percent,
        "counts": {f"{split}/{lang}": totals[(split, lang)]
                   for split in ("train", "validation") for lang in ("en", "fil", "taglish")},
        "source_counts": [
            {"source": key[0], "split": key[1], "language": key[2], "records": count}
            for key, count in sorted(source_counts.items())
        ],
        "sources": SOURCES,
        "license_note": (
            "Per-document provenance is recorded in matching *.provenance.jsonl files. "
            "PH Pretrain rows are included only when redistribute=true and train_only=false. "
            "TagaSenti is excluded unless --include-tagasenti is supplied; it is CC-BY-SA-4.0 "
            "and its examples are sentiment-domain language exposure, not general dialogue. "
            "Review all source terms and attribution obligations before redistribution."
        ),
        "errors": errors,
        "ready_for_training": False,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Manifest: {root / 'manifest.json'}")
    if errors:
        print("Some sources failed; inspect manifest.json before proceeding.", file=sys.stderr)
        return 2
    if not totals[("train", "en")] or not totals[("train", "fil")]:
        print("Corpus incomplete: English and Filipino training records are both required.", file=sys.stderr)
        return 3
    if not totals[("train", "taglish")]:
        print("No Taglish records collected. Re-run with --include-tagasenti if its BY-SA terms are acceptable.", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
