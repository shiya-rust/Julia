import gzip, json, hashlib, os, sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "data/raw/code-v1-full"
OUT = ROOT / "data/coding/code-v1"
manifest = json.loads((SRC / "manifest.json").read_text())

aliases = {
    "mit":"MIT", "apache-2.0":"Apache-2.0",
    "bsd-2-clause":"BSD-2-Clause", "bsd-3-clause":"BSD-3-Clause",
    "isc":"ISC", "0bsd":"0BSD", "unlicense":"Unlicense",
    "cc0-1.0":"CC0-1.0", "public domain":"Public Domain",
    "public-domain":"Public Domain", "cc-by-4.0":"CC-BY-4.0",
    "cc-by-sa-3.0":"CC-BY-SA-3.0", "cc-by-sa-4.0":"CC-BY-SA-4.0",
    "creative commons - attribution - https://creativecommons.org/licenses/by/4.0/":"CC-BY-4.0",
    "creative commons - attribution share-alike - https://creativecommons.org/licenses/by-sa/3.0/":"CC-BY-SA-3.0",
    "creative commons - attribution share-alike - https://creativecommons.org/licenses/by-sa/4.0/":"CC-BY-SA-4.0",
}

OUT.mkdir(parents=True, exist_ok=True)
splits = ("train", "validation", "test")
tmp = OUT / "rebuild-tmp"
tmp.mkdir(exist_ok=True)

seen = set()
stats = Counter()
source_stats = {}
license_stats = Counter()

def split_for(identity):
    n = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 90 else "validation" if n < 95 else "test"

text_files = {
    s: gzip.open(tmp / f"{s}.txt.gz", "wt", encoding="utf-8", compresslevel=5)
    for s in splits
}
prov_files = {
    s: gzip.open(tmp / f"{s}.provenance.jsonl.gz", "wt",
                 encoding="utf-8", compresslevel=5)
    for s in splits
}

try:
    shards = [
        (source["id"], shard)
        for source in manifest["sources"]
        for shard in source.get("shards", [])
    ]

    for i, (source_id, shard) in enumerate(shards, 1):
        path = SRC / shard["path"]
        source_stats.setdefault(source_id, Counter())
        print(f"[{i}/{len(shards)}] {source_id}/{path.name}", flush=True)

        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                stats["records_seen"] += 1
                source_stats[source_id]["seen"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    stats["invalid_json"] += 1
                    continue

                content = row.get("text")
                if not isinstance(content, str) or not content.strip():
                    stats["empty_text"] += 1
                    continue

                original_license = row.get("license")
                license_name = aliases.get(
                    original_license.strip().lower()
                    if isinstance(original_license, str) else ""
                )
                if not license_name:
                    stats["excluded_license"] += 1
                    continue

                identity = row.get("content_sha256")
                if not isinstance(identity, str) or not identity:
                    identity = hashlib.sha256(content.encode("utf-8")).hexdigest()

                if identity in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(identity)

                split = split_for(identity)
                text_files[split].write(content.strip() + "\n\n")

                provenance = {
                    "id": row.get("id"),
                    "content_sha256": identity,
                    "source": source_id,
                    "source_shard": path.name,
                    "repository": row.get("repository"),
                    "path": row.get("path"),
                    "url": row.get("url"),
                    "language": row.get("language"),
                    "license": license_name,
                    "original_license": original_license,
                    "token_count_source": row.get("token_count"),
                    "split": split,
                }
                prov_files[split].write(
                    json.dumps(provenance, ensure_ascii=False) + "\n"
                )
                stats[f"{split}_records"] += 1
                stats[f"{split}_source_tokens"] += int(row.get("token_count") or 0)
                source_stats[source_id][split] += 1
                license_stats[license_name] += 1
finally:
    for f in text_files.values():
        f.close()
    for f in prov_files.values():
        f.close()

report = {
    "dataset": "Code-v1",
    "input_sources": len(manifest["sources"]),
    "input_shards": len(shards),
    "input_manifest_tokens": manifest.get("actual_tokens"),
    "unique_records": len(seen),
    "records": dict(stats),
    "source_statistics": {k: dict(v) for k, v in source_stats.items()},
    "license_statistics": dict(license_stats),
    "split_ratio": "90/5/5 deterministic content-hash split",
    "token_count_note": "Source tokenizer counts, not Julia tokenizer counts.",
    "training_started": False,
}

(tmp / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

# Publish only after every shard has been processed successfully.
for s in splits:
    os.replace(tmp / f"{s}.txt.gz", OUT / f"{s}.txt.gz")
    os.replace(tmp / f"{s}.provenance.jsonl.gz",
               OUT / f"{s}.provenance.jsonl.gz")
os.replace(tmp / "manifest.json", OUT / "manifest.json")
tmp.rmdir()

print("\nCORPUS REBUILD COMPLETE")
print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"Output: {OUT}")
print("Training started: NO")
