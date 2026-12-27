#!/usr/bin/env python3
import json
import hashlib
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

ROOT = Path("data/raw/codesearchnet-mit")
PARQUET = ROOT / "code_search_net_mit.parquet"
OUT = Path("data/coding")

SPLITS = ("train", "validation", "test")
LANGUAGES = ("python", "java", "go", "ruby")

for split in SPLITS:
    (OUT / "code").mkdir(parents=True, exist_ok=True)
    (OUT / "instructions").mkdir(parents=True, exist_ok=True)
    (OUT / "provenance").mkdir(parents=True, exist_ok=True)

if not PARQUET.is_file():
    raise SystemExit(f"Missing dataset: {PARQUET}")

pf = pq.ParquetFile(PARQUET)

stats = {
    split: {
        "rows_seen": 0,
        "code_records": 0,
        "instruction_records": 0,
        "rejected": 0,
        "duplicates": 0,
        "languages": Counter(),
    }
    for split in SPLITS
}

seen_hashes = set()

handles = {}
for split in SPLITS:
    handles[split] = {
        "code": (OUT / "code" / f"{split}.txt").open("w", encoding="utf-8"),
        "instructions": (OUT / "instructions" / f"{split}.jsonl").open("w", encoding="utf-8"),
        "provenance": (OUT / "provenance" / f"{split}.jsonl").open("w", encoding="utf-8"),
    }

def write_jsonl(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False) + "\n")

try:
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            split = row.get("split")
            if split not in SPLITS:
                continue

            stat = stats[split]
            stat["rows_seen"] += 1

            language = (row.get("language") or "").lower()
            code = (row.get("code") or "").strip()
            docstring = (row.get("docstring") or "").strip()
            repo = row.get("repo") or ""
            url = row.get("url") or ""
            license_name = row.get("license") or ""
            license_source = row.get("license_source") or ""
            record_hash = row.get("record_sha256") or ""

            if (
                language not in LANGUAGES
                or len(code) < 20
                or license_name != "MIT"
                or not license_source
                or not record_hash
            ):
                stat["rejected"] += 1
                continue

            if record_hash in seen_hashes:
                stat["duplicates"] += 1
                continue

            seen_hashes.add(record_hash)
            stat["languages"][language] += 1

            # Code-pretraining record. Keep documentation with its implementation.
            code_handle = handles[split]["code"]
            code_handle.write(f"<|language|>{language}\n")
            if docstring:
                code_handle.write("<|documentation|>\n")
                code_handle.write(docstring + "\n")
            code_handle.write("<|code|>\n")
            code_handle.write(code + "\n")
            code_handle.write("<|endofcode|>\n\n")
            stat["code_records"] += 1

            # Source and licensing provenance remains separate from training text.
            provenance = {
                "id": row.get("id"),
                "record_sha256": record_hash,
                "repo": repo,
                "path": row.get("path"),
                "func_name": row.get("func_name"),
                "url": url,
                "language": language,
                "split": split,
                "license": license_name,
                "license_class": row.get("license_class"),
                "license_basis": row.get("license_basis"),
                "license_source": license_source,
                "dataset": "PiotrSty/code-search-net-mit",
                "dataset_revision": "e7b053345de5afdd7999699ba040ebf65f77ef9f",
            }
            write_jsonl(handles[split]["provenance"], provenance)

            # Documentation-to-code supervised instruction pair.
            if len(docstring) >= 20:
                instruction = {
                    "id": "codesearchnet-mit-" + str(row.get("id")),
                    "stage": "coding",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Implement the following {language} function "
                                "according to its documentation. Preserve the "
                                "described behavior and use the appropriate "
                                "language syntax.\n\n"
                                + docstring
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": code,
                        },
                    ],
                    "expected_behavior": (
                        f"Produce a {language} implementation consistent "
                        "with the supplied function documentation."
                    ),
                    "tools_allowed": [],
                    "risk_class": "read_only",
                    "requires_confirmation": False,
                    "source": "codesearchnet-mit",
                    "split": split,
                }
                write_jsonl(handles[split]["instructions"], instruction)
                stat["instruction_records"] += 1
finally:
    for group in handles.values():
        for handle in group.values():
            handle.close()

report = {
    "dataset": "PiotrSty/code-search-net-mit",
    "revision": "e7b053345de5afdd7999699ba040ebf65f77ef9f",
    "input_rows": pf.metadata.num_rows,
    "languages_included": list(LANGUAGES),
    "source_splits_preserved": True,
    "license_policy": (
        "Only rows marked MIT with a non-empty license_source were accepted. "
        "Original repository and license URLs are retained in provenance. "
        "Dataset curation MIT does not replace upstream attribution obligations."
    ),
    "limitations": [
        "Four languages only: Python, Java, Go, Ruby.",
        "Documentation-to-code pairs are automatically derived, not human reviewed.",
        "Dataset documentation reports that PII and vendored/generated code were not screened.",
        "This is a substantial seed corpus, not a complete coding corpus.",
    ],
    "splits": {},
}

for split in SPLITS:
    item = stats[split]
    report["splits"][split] = {
        "rows_seen": item["rows_seen"],
        "code_records": item["code_records"],
        "instruction_records": item["instruction_records"],
        "rejected": item["rejected"],
        "duplicates": item["duplicates"],
        "languages": dict(sorted(item["languages"].items())),
    }

manifest_path = OUT / "corpus-manifest.json"
manifest_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

readme = """# Julia Coding Corpus

Generated from PiotrSty/code-search-net-mit.

## Structure

- code/: code-pretraining text, separated by original split.
- instructions/: documentation-to-code SFT records.
- provenance/: source repository, URL, language, split, and license metadata.
- corpus-manifest.json: import counts and limitations.

## Important

The source contains Python, Java, Go, and Ruby only.
Original train, validation, and test assignments are preserved.
Instruction pairs are automatically derived and require quality review.
The source datasheet reports that PII and vendored/generated code were not screened.
Preserve upstream attribution and license obligations when using or redistributing code.
This corpus is a foundation, not a claim of complete language coverage.
"""
(OUT / "README.md").write_text(readme, encoding="utf-8")

print("===== CODING CORPUS IMPORT COMPLETE =====")
print("Input rows:", pf.metadata.num_rows)
for split in SPLITS:
    item = report["splits"][split]
    print(f"\n[{split}]")
    print("Code records:", item["code_records"])
    print("Instruction records:", item["instruction_records"])
    print("Rejected:", item["rejected"])
    print("Duplicates:", item["duplicates"])
    print("Languages:", item["languages"])

print("\nManifest:", manifest_path)
