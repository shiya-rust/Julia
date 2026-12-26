#!/usr/bin/env python3
"""Import a license-tracked Filipino/English SFT seed into Julia's JSONL schema.

Requires: python -m pip install "datasets>=3,<5"
The importer never silently invents source provenance. It records the dataset id,
revision, row id, quality metadata, and the actual split used for every example.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

DATASET_ID = "jpaulpoliquit/ph-sft-ai-authored-v1"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
LICENSE = "Apache-2.0"
MIN_JUDGE_SCORE = 0.85
SPLITS = ("train", "validation", "test")


def norm(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def stable_bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100


def row_to_record(row: dict, split: str, revision: str, index: int, min_score: float) -> dict | None:
    instruction = str(row.get("instruction") or "").strip()
    extra = str(row.get("input") or "").strip()
    answer = str(row.get("output") or "").strip()
    if not instruction or not answer:
        return None

    user_text = instruction if not extra else f"{instruction}\n\n{extra}"
    example_id = str(row.get("example_id") or f"{split}-{index:06d}")
    score = row.get("judge_score")
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    if score < min_score:
        return None
    if str(row.get("quality_bucket", "")).upper() != "A":
        return None
    if str(row.get("contamination_verdict", "")).casefold() != "clean":
        return None

    language = str(row.get("language") or "unknown")
    task = str(row.get("task_type") or "general")
    register = str(row.get("source_register") or "unspecified")
    return {
        "id": f"phsft-{example_id}",
        "stage": f"imported_{task}",
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ],
        "expected_behavior": answer,
        "tools_allowed": [],
        "risk_class": "read_only",
        "requires_confirmation": False,
        "source": f"hf:{DATASET_ID}@{revision}",
        "source_id": example_id,
        "source_license": LICENSE,
        "language": language,
        "register": register,
        "quality_bucket": "A",
        "quality_score": score,
        "contamination_verdict": "clean",
        "split": split,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default="main",
                        help="Hugging Face dataset revision/tag/commit (pin a commit for reproducible releases)")
    parser.add_argument("--output-dir", default="data/instructions/imported")
    parser.add_argument("--min-judge-score", type=float, default=MIN_JUDGE_SCORE)
    args = parser.parse_args()

    if not 0.0 <= args.min_judge_score <= 1.0:
        parser.error("--min-judge-score must be between 0 and 1")

    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError:
        print('Missing dependency. Run: python -m pip install "datasets>=3,<5"', file=sys.stderr)
        return 2

    # Resolve mutable names (for example, main) once, then load by immutable
    # commit SHA so the dataset cannot change halfway through this import.
    resolved_revision = HfApi().dataset_info(
        repo_id=DATASET_ID, repo_type="dataset", revision=args.revision
    ).sha
    if not resolved_revision:
        raise RuntimeError(f"Could not resolve dataset revision: {args.revision}")
    dataset = load_dataset(DATASET_ID, revision=resolved_revision)
    raw_splits = {str(k).casefold(): v for k, v in dataset.items()}
    if "train" not in raw_splits:
        raise RuntimeError(f"Dataset has no train split: {sorted(raw_splits)}")

    # Prefer publisher-provided validation/test splits. When one is absent,
    # carve only that missing holdout from the publisher's train split.
    has_validation = any(k in raw_splits for k in ("valid", "dev", "validation"))
    has_test = "test" in raw_splits
    split_policy = "publisher-provided splits"
    if not has_validation or not has_test:
        split_policy = "publisher splits retained; missing holdout(s) deterministically carved from train"
    records = {name: [] for name in SPLITS}
    seen = set()
    rejected = Counter()

    def consume(rows, target_name):
        for index, row in enumerate(rows):
            record = row_to_record(dict(row), target_name, resolved_revision, index, args.min_judge_score)
            if record is None:
                rejected["quality_or_missing_fields"] += 1
                continue
            key = (norm(record["messages"][0]["content"]), norm(record["messages"][1]["content"]))
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            records[target_name].append(record)

    consume(raw_splits["train"], "train")
    for raw_name, rows in raw_splits.items():
        if raw_name == "train":
            continue
        target_name = "validation" if raw_name in ("valid", "dev", "validation") else raw_name
        if target_name in ("validation", "test"):
            consume(rows, target_name)

    if not has_validation or not has_test:
        source_records = records["train"]
        records["train"] = []
        for record in source_records:
            bucket = stable_bucket(record["id"])
            if not has_validation and not has_test:
                destination = "train" if bucket < 90 else ("validation" if bucket < 95 else "test")
            elif not has_validation:
                destination = "train" if bucket < 95 else "validation"
            else:
                destination = "train" if bucket < 95 else "test"
            record["split"] = destination
            records[destination].append(record)

    if not records["train"] or not records["validation"] or not records["test"]:
        raise RuntimeError(
            "Quality filtering left an empty split. Do not train on this import; "
            f"counts={ {k: len(v) for k, v in records.items()} }"
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, items in records.items():
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")

    report = {
        "dataset": DATASET_ID,
        "dataset_url": DATASET_URL,
        "license": LICENSE,
        "revision_requested": args.revision,
        "revision_resolved": resolved_revision,
        "split_policy": split_policy,
        "minimum_judge_score": args.min_judge_score,
        "filter": {"quality_bucket": "A", "contamination_verdict": "clean"},
        "counts": {k: len(v) for k, v in records.items()},
        "rejected": dict(rejected),
        "languages": dict(Counter(r["language"] for split in records.values() for r in split)),
        "quality_note": (
            "Publisher reports AI-authored examples and heuristic quality scores. "
            "Automated filtering is not equivalent to independent human review."
        ),
    }
    (out / "import-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
