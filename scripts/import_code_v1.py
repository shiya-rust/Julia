import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
SOURCE_ROOT = ROOT / "data/raw/code-v1-full"
OUT = ROOT / "data/coding/code-v1"
manifest = json.loads((SOURCE_ROOT / "manifest.json").read_text())

# Only recognized, individually identifiable licenses.
ALIASES = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "0bsd": "0BSD",
    "unlicense": "Unlicense",
    "cc0-1.0": "CC0-1.0",
    "public domain": "Public Domain",
    "public-domain": "Public Domain",
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
}

ALIASES.update({
    "creative commons - attribution - https://creativecommons.org/licenses/by/4.0/":
        "CC-BY-4.0",
    "creative commons - attribution share-alike - https://creativecommons.org/licenses/by-sa/3.0/":
        "CC-BY-SA-3.0",
    "creative commons - attribution share-alike - https://creativecommons.org/licenses/by-sa/4.0/":
        "CC-BY-SA-4.0",
})

OUT.mkdir(parents=True, exist_ok=True)
splits = ("train", "validation", "test")
text_outputs = {
    s: gzip.open(OUT / f"{s}.txt.gz", "wt", encoding="utf-8", compresslevel=5)
    for s in splits
}
provenance_outputs = {
    s: gzip.open(OUT / f"{s}.provenance.jsonl.gz", "wt",
                 encoding="utf-8", compresslevel=5)
    for s in splits
}

seen = set()
stats = Counter()
source_stats = {}
license_stats = Counter()

def normalize_license(value):
    if not isinstance(value, str):
        return None
    return ALIASES.get(value.strip().lower())

def assign_split(identity):
    number = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 100
    if number < 90:
        return "train"
    if number < 95:
        return "validation"
    return "test"

try:
    for source in manifest["sources"]:
        source_id = source["id"]
        source_stats[source_id] = Counter()

        for shard in source.get("shards", []):
            path = SOURCE_ROOT / shard["path"]
            print(f"Processing {source_id}/{path.name}", flush=True)

            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    stats["records_seen"] += 1
                    source_stats[source_id]["seen"] += 1

                    try:
                        row = json.loads(line)
                    except Exception:
                        stats["invalid_json"] += 1
                        source_stats[source_id]["invalid"] += 1
                        continue

                    text = row.get("text")
                    if not isinstance(text, str) or not text.strip():
                        stats["empty_text"] += 1
                        source_stats[source_id]["empty"] += 1
                        continue

                    license_name = normalize_license(row.get("license"))
                    if not license_name:
                        stats["excluded_license"] += 1
                        source_stats[source_id]["excluded_license"] += 1
                        continue

                    identity = row.get("content_sha256")
                    if not isinstance(identity, str) or not identity:
                        identity = hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest()

                    if identity in seen:
                        stats["duplicates"] += 1
                        source_stats[source_id]["duplicates"] += 1
                        continue
                    seen.add(identity)

                    split = assign_split(identity)
                    text_outputs[split].write(text.strip() + "\n\n")

                    provenance = {
                        "id": row.get("id"),
                        "content_sha256": identity,
                        "source": source_id,
                        "repository": row.get("repository"),
                        "path": row.get("path"),
                        "url": row.get("url"),
                        "language": row.get("language"),
                        "license": license_name,
                        "original_license": row.get("license"),
                        "token_count_source": row.get("token_count"),
                        "split": split,
                    }

                    provenance_outputs[split].write(
                        json.dumps(provenance, ensure_ascii=False) + "\n"
                    )

                    stats[f"{split}_records"] += 1
                    stats[f"{split}_source_tokens"] += int(
                        row.get("token_count") or 0
                    )
                    source_stats[source_id][split] += 1
                    license_stats[license_name] += 1

finally:
    for output in text_outputs.values():
        output.close()
    for output in provenance_outputs.values():
        output.close()

report = {
    "dataset": "Code-v1",
    "input_sources": len(manifest["sources"]),
    "input_shards": sum(len(s.get("shards", [])) for s in manifest["sources"]),
    "input_manifest_tokens": manifest.get("actual_tokens"),
    "records": dict(stats),
    "source_statistics": {
        key: dict(value) for key, value in source_stats.items()
    },
    "license_statistics": dict(license_stats),
    "split_ratio": "90/5/5 deterministic content-hash split",
    "token_count_note": "Source tokenizer counts; not Julia tokenizer counts.",
    "training_started": False,
}

(OUT / "manifest.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\nIMPORT COMPLETE")
print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"\nOutput: {OUT}")
print("Training started: NO")
