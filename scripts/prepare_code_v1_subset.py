import gzip
import random
from pathlib import Path

source = Path("data/coding/code-v1/train.txt.gz")
out = Path("data/coding/code-v1/subset")
train_path = out / "train.txt"
val_path = out / "validation.txt"

if not source.is_file():
    raise SystemExit(f"Missing source corpus: {source}")
if train_path.exists() or val_path.exists():
    raise SystemExit("Subset files already exist; refusing to overwrite.")

train_limit = 40 * 1024 * 1024
val_limit = 5 * 1024 * 1024
rng = random.Random(20261228)
train_bytes = val_bytes = 0
train_records = val_records = 0

with gzip.open(source, "rt", encoding="utf-8") as src, \
     train_path.open("w", encoding="utf-8") as train, \
     val_path.open("w", encoding="utf-8") as val:

    for line in src:
        choice = rng.random()

        if choice < 0.01 and train_bytes < train_limit:
            train.write(line)
            train_bytes += len(line.encode("utf-8"))
            train_records += 1
        elif choice < 0.011 and val_bytes < val_limit:
            val.write(line)
            val_bytes += len(line.encode("utf-8"))
            val_records += 1

print("Code-v1 subset preparation complete")
print(f"Training:   {train_records:,} records, {train_bytes:,} bytes")
print(f"Validation: {val_records:,} records, {val_bytes:,} bytes")
print("Original corpus unchanged.")
