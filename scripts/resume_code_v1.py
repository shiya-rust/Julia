import gzip, json, hashlib, sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "data/raw/code-v1-full"
OUT = ROOT / "data/coding/code-v1"
manifest = json.loads((SRC / "manifest.json").read_text())

splits = ("train", "validation", "test")
prov_paths = {s: OUT / f"{s}.provenance.jsonl.gz" for s in splits}
text_paths = {s: OUT / f"{s}.txt.gz" for s in splits}

if not all(p.exists() and p.stat().st_size for p in prov_paths.values()):
    sys.exit("Partial provenance files missing; refusing to overwrite existing data.")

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

seen = set()
stats = Counter()
source_stats = {}
license_stats = Counter()

print("Recovering existing imported records...", flush=True)
for split in splits:
    with gzip.open(prov_paths[split], "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            identity = row["content_sha256"]
            seen.add(identity)
            stats[f"{split}_records"] += 1
            stats[f"{split}_source_tokens"] += int(row.get("token_count_source") or 0)
            source = row.get("source", "unknown")
            source_stats.setdefault(source, Counter())[split] += 1
            license_stats[row.get("license", "unknown")] += 1

print(f"Recovered {len(seen):,} unique records.", flush=True)

def assign_split(identity):
    n = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 90 else "validation" if n < 95 else "test"

outputs = {
    s: gzip.open(text_paths[s], "at", encoding="utf-8", compresslevel=5)
    for s in splits
}
provenance = {
    s: gzip.open(prov_paths[s], "at", encoding="utf-8", compresslevel=5)
    for s in splits
}

try:
    shards = [
        (source["id"], shard)
        for source in manifest["sources"]
        for shard in source.get("shards", [])
    ]

    for index, (source_id, shard) in enumerate(shards, 1):
        path = SRC / shard["path"]
        source_stats.setdefault(source_id, Counter())
        print(f"[{index}/{len(shards)}] {source_id}/{path.name}", flush=True)

        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    stats["invalid_json"] += 1
                    continue

                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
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
                    identity = hashlib.sha256(text.encode("utf-8")).hexdigest()

                if identity in seen:
                    stats["already_imported_or_duplicate"] += 1
                    continue
                seen.add(identity)

                split = assign_split(identity)
                outputs[split].write(text.strip() + "\n\n")

                record = {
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
                provenance[split].write(json.dumps(record, ensure_ascii=False) + "\n")

                stats[f"{split}_records"] += 1
                stats[f"{split}_source_tokens"] += int(row.get("token_count") or 0)
                source_stats[source_id][split] += 1
                license_stats[license_name] += 1

finally:
    for f in outputs.values():
        f.close()
    for f in provenance.values():
        f.close()

report = {
    "dataset": "Code-v1",
    "input_sources": len(manifest["sources"]),
    "input_shards": len([
        shard for source in manifest["sources"]
        for shard in source.get("shards", [])
    ]),
    "input_manifest_tokens": manifest.get("actual_tokens"),
    "unique_records": len(seen),
    "records": dict(stats),
    "source_statistics": {k: dict(v) for k, v in source_stats.items()},
    "license_statistics": dict(license_stats),
    "split_ratio": "90/5/5 deterministic content-hash split",
    "token_count_note": "Source tokenizer counts, not Julia tokenizer counts.",
    "training_started": False,
}
(OUT / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print("\nIMPORT COMPLETE")
print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"Output: {OUT}")
print("Training started: NO")
