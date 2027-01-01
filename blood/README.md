# Julia — Blood Rewrite

This is Julia's isolated Blood implementation. Existing Julia checkpoints remain untouched.

## Model target

The final architecture target is **300M parameters**. The 10M configuration is retained for CPU smoke tests and early runtime validation. Neither configuration has been trained into a usable model yet.

## Implemented foundations

- Transformer, autograd, cross-entropy, AdamW, and checkpoint serialization.
- Tiny-model learning test and deterministic checkpoint-resume test.
- Byte-level BPE preparation using the Hugging Face `tokenizers` library.
- Reserved IDs: BOS=0, EOS=1, PAD=2, UNK=3. Byte-level pre-tokenization preserves Unicode text.
- Prepared IDs are little-endian unsigned 32-bit integers and are loaded by the Blood training dataset reader.
- CLI operations: `report`, `train`, and `resume`.
- `julia-ready.sh` provides tokenizer preparation, validation, and explicit training commands.

## Prepare and validate

From this directory:

```sh
./julia-ready.sh prepare path/to/corpus.txt
./julia-ready.sh validate
```

Preparation writes `data/julia-tokenizer/tokenizer.json`, `train.tokens`, and `metadata.json`. The vocabulary target defaults to 32,768; actual size can be lower if the corpus does not contain enough distinct merge candidates.

## Training runner

Training is never started automatically. The runner currently initializes the 10M configuration for a first CPU smoke run:

```sh
JULIA_STEPS=100 ./julia-ready.sh train
JULIA_STEPS=100 ./julia-ready.sh resume
```

Set `JULIA_DATASET`, `JULIA_SEQUENCE_LENGTH`, and `JULIA_CHECKPOINT` to override defaults. Checkpoints include optimizer state. The current fit loop uses batch size 1 and sequential windows; it does not yet provide periodic mid-run checkpointing or shuffled batches.

**Do not start 300M training yet.** First validate the new Blood code, run a short 10M smoke test, and measure peak RAM. The current training step clones model/state and may use substantially more memory than parameter-count estimates suggest.
