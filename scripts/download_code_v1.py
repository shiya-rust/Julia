import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
RAW = ROOT / "data/raw/code-v1-audit"
DEST = ROOT / "data/raw/code-v1-full"
MANIFEST = RAW / "manifest.json"
REPO = "owenqwenllmwine/code-v1"
RESERVE = 1024**3

if not MANIFEST.exists():
    sys.exit("Missing Code-v1 manifest.")

manifest = json.loads(MANIFEST.read_text())
sources = manifest["sources"]
shards = [
    (source["id"], shard)
    for source in sources
    for shard in source.get("shards", [])
]
required = sum(int(shard["bytes"]) for _, shard in shards)
free = shutil.disk_usage(ROOT).free

print(f"Sources: {len(sources)}")
print(f"Shard files: {len(shards)}")
print(f"Download size: {required / 1024**3:.2f} GiB")
print(f"Available storage: {free / 1024**3:.2f} GiB")

if free < required + RESERVE:
    sys.exit("Insufficient free storage. No downloads started.")

DEST.mkdir(parents=True, exist_ok=True)
completed = 0

for index, (source, shard) in enumerate(shards, 1):
    relative = Path(shard["path"])
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = int(shard["bytes"])

    if target.exists():
        size = target.stat().st_size
        if size == expected:
            completed += 1
            print(f"[{index}/{len(shards)}] Already complete: {relative}")
            continue
        if size > expected:
            sys.exit(f"Unexpected oversized file; preserving it: {target}")

    # Reuse the two previously downloaded educational shards.
    if not target.exists() and source == "stackv2_edu":
        old_name = relative.name.replace("train-", "stackv2_edu-")
        old = RAW / old_name
        if old.exists() and old.stat().st_size == expected:
            shutil.copy2(old, target)
            completed += 1
            print(f"[{index}/{len(shards)}] Reused: {relative}")
            continue

    url = (
        f"https://huggingface.co/datasets/{REPO}/resolve/main/"
        f"{relative.as_posix()}"
    )
    command = ["curl", "-fL", "--retry", "4"]
    if target.exists():
        command += ["-C", "-"]
    command += [url, "-o", str(target)]

    print(f"[{index}/{len(shards)}] Downloading {relative}", flush=True)
    subprocess.run(command, check=True)

    actual = target.stat().st_size
    if actual != expected:
        sys.exit(
            f"Size mismatch for {relative}: "
            f"expected {expected}, received {actual}. "
            "Partial file preserved for resuming."
        )

    completed += 1
    print(f"  Verified size: {actual:,} bytes")

shutil.copy2(MANIFEST, DEST / "manifest.json")

print("\nDOWNLOAD COMPLETE")
print(f"Verified files: {completed}/{len(shards)}")
print(f"Stored at: {DEST}")
print("Training started: NO")
