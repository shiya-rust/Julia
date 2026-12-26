# AWS training handoff — Julia-1M

This is the operator runbook for the first EC2 training experiment. Repository work does not start a cloud job. Run these steps only when the instance is available and its owner has approved the resource use.

## What this first run proves

`configs/phone-1m.toml` is a 1,003,648-parameter reference model configuration. Its current 100-step setting is a pipeline smoke test, **not** enough to produce a useful general-purpose assistant. A successful run proves that this small model can train and write a checkpoint on the selected host; it does not prove that Julia has learned useful assistant behavior.

The current model is a simple CPU-first reference implementation. GPU acceleration, quantization, production tokenization, and Android inference are not implemented. The 1M run should therefore be treated as a small correctness experiment, not a performance or capability benchmark.

## 1. Check the EC2 host before installing or training

Run:

```bash
hostname
date -Is
nproc
free -h
df -h .
command -v julia || true
julia --version 2>/dev/null || true
sudo systemctl is-active minecraft 2>/dev/null || true
```

Do not stop Minecraft or other services automatically. If the host is also running a game server, check available RAM/CPU and arrange a maintenance window with the account owner before training. Do not resize the EC2 instance or create paid resources from this runbook.

## 2. Get the repository branch

The working changes are currently on `data/instruction-corpus-v2`, not `main`. From a clean directory:

```bash
git clone --branch data/instruction-corpus-v2 https://github.com/shiya-rust/Julia.git
cd Julia
```

The repository is private, so GitHub must already be authenticated for this host. Do not paste a personal access token into shell history or chat. If the branch has been merged into `main), clone `main` instead.

## 3. Install Julia dependencies

Use Julia 1.10 and instantiate the pinned project environment:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run the test suite before any training:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Do not continue if tests fail. Check the Actions result for the exact branch commit as well.

## 4. Add a licensed pretraining corpus

Put plain-text files that you are allowed to use for model training under `data/raw/`. Keep the original source names and record each source URL, license, revision/date, and SHA-256 in your own data manifest. Do not include private chats, account exports, credentials, or personal documents.

The repository's bundled Alice sample is only a tiny smoke-test fixture. The Filipino/English instruction seed is a separate SFT bootstrap set; it is not a replacement for a substantial next-token pretraining corpus. Do not treat either as enough data to train a capable assistant.

Prepare deduplicated paragraph splits:

```bash
julia --project=. scripts/prepare_corpus.jl data/raw data/prepared
wc -c data/prepared/{train,validation,test}.txt
cat data/prepared/manifest.toml
```

If the prepared corpus is tiny, stop. Obtain and review a suitably licensed corpus before spending EC2 time.

## 5. Check corpus and host readiness

Run the preflight before training:

```bash
julia --project=. scripts/check_training_readiness.jl configs/phone-1m.toml
```

It checks that train/validation/test corpora exist, counts the tokens after the actual tokenizer is built, reports host CPU/RAM, and prints lower-bound model/optimizer memory. The estimate excludes activations and runtime overhead. If the corpus is tiny, stop and improve the licensed data first. This check does not start training.

## 6. Run the 1M pipeline smoke test

```bash
julia --project=. scripts/train.jl configs/phone-1m.toml
```

Expected output includes model parameter count, training loss, validation loss, and checkpoint writes under `checkpoints/phone-1m/`. Confirm files:

```bash
ls -lh checkpoints/phone-1m/
```

The main checkpoint is `checkpoints/phone-1m/latest.jls`. Keep checkpoints outside Git and back them up to storage you control before changing the instance.

## 7. Test checkpoint inference

After a checkpoint exists:

```bash
julia --project=. scripts/chat.jl checkpoints/phone-1m/latest.jls 64
```

Type `/exit` to quit. A randomly initialized or 100-step model will produce poor output; this is a smoke test for checkpoint loading and autoregressive generation only.

## 8. Run a small instruction-tuning experiment

Only after base training and checkpoint loading work:

```bash
julia --project=. scripts/train_instructions.jl \
  configs/phone-1m.toml \
  checkpoints/phone-1m/latest.jls \
  data/instructions/train.jsonl \
  data/instructions/validation.jsonl
```

The CLI can resume the SFT optimizer state without modifying the base checkpoint:

```bash
julia --project=. scripts/train_instructions.jl \
  configs/phone-1m.toml \
  checkpoints/phone-1m/latest.jls \
  data/instructions/train.jsonl \
  data/instructions/validation.jsonl \
  --resume checkpoints/phone-1m/latest-instructions.jls
```

To save a qualitative review report with generated answers:

```bash
julia --project=. scripts/evaluate_instructions.jl \
  checkpoints/phone-1m/latest-instructions.jls \
  data/instructions/validation.jsonl \
  checkpoints/phone-1m/instruction-review.json
```


The SFT script writes instruction-stage checkpoints under the configured checkpoint directory. It starts a new optimizer stage. Keep the base checkpoint unchanged.

Evaluate the instruction validation loss:

```bash
julia --project=. scripts/evaluate_instructions.jl \
  checkpoints/phone-1m/latest-instructions.jls \
  data/instructions/validation.jsonl
```

Loss/perplexity alone does not prove that the model follows instructions safely. Review generated outputs and run behavioral tests before making capability claims.

## 9. Resume and preserve artifacts

The base training script supports optimizer-state resume:

```bash
julia --project=. scripts/train.jl configs/phone-1m.toml \
  --resume checkpoints/phone-1m/latest.jls
```

Record the Git commit, Julia version, config, corpus manifest, checkpoint SHA-256, and evaluation results for every run. Do not overwrite the only copy of a good checkpoint.

## Current limitations

- The default 1M config is only a 100-step smoke test.
- The bundled raw text is too small for meaningful pretraining.
- The model is word-level plus UTF-8 byte fallback, not a production BPE/Unigram tokenizer.
- CPU is the only implemented runtime path.
- The Android app does not yet load this checkpoint or connect to inference.
- No 600M+ training is authorized or recommended until the 1M path, data quality, memory use, and budget are measured.
