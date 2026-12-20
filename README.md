# Julia AI

Julia is a from-scratch, Julia-first language-model project.

## Current target

- Long-term initial architecture target: approximately **600M parameters**.
- Weight initialization: random; no pretrained weights.
- Main language: Julia. Python/C++ are optional support tools, not the model's primary implementation.
- Planned 600M CPU settings: micro-batch 1, sequence length 256, gradient accumulation 2.

**Important:** the current development environment previously reported about 5.8 GiB RAM and 3 CPU cores. That is not enough to assume a 600M training run will fit. Reducing micro-batch lowers activation memory, not the memory required for parameters, gradients, and optimizer states.

## First runnable milestone

This repository now includes a tiny character-level bigram model implemented in Julia using only standard libraries. It randomly initializes its trainable matrix and learns next-character statistics from the included small public-domain text sample. This is a **pipeline smoke test**, not the 600M Transformer and not evidence that Julia has been trained to assistant-level capability.

Install Julia 1.10 or newer, then from the repository root run:

```sh
julia --project=. scripts/prepare_data.jl
julia --project=. scripts/train_bigram.jl
julia --project=. scripts/generate_bigram.jl
```

The baseline checkpoint is written to `checkpoints/bigram.jls`. You can change the run with environment variables, for example:

```sh
JULIA_AI_EPOCHS=50 JULIA_AI_LR=0.03 julia --project=. scripts/train_bigram.jl
```

## Included files

- `Project.toml` — Julia project and standard-library dependencies.
- `scripts/prepare_data.jl` — Unicode normalization and line deduplication.
- `scripts/train_bigram.jl` — randomly initialized baseline training loop.
- `scripts/generate_bigram.jl` — sample generation from the saved baseline.
- `configs/cpu-600m.toml` — the requested 600M target settings, clearly marked as a target rather than a tested run.
- `data/raw/alice_sample.txt` — small Project Gutenberg public-domain starter excerpt.
- `data/README.md` — dataset provenance and usage notes.

## Data and safety rules

1. Do not load pretrained model weights.
2. Record source URL, license, collection date, version, filtering decisions, and SHA-256 hashes for every dataset shard.
3. Do not put private conversations, credentials, or personal files into training by default.
4. Keep train, validation, and test splits separate and prevent document leakage.
5. Review each dataset's current license and terms before use. Public availability does not automatically grant unrestricted training or redistribution rights.
6. Keep large datasets and checkpoints outside Git; store manifests, scripts, docs, and small test fixtures here.
7. Do not claim training succeeded until forward, backward/update, checkpoint save, and reload have actually been tested.

## Next milestone

Replace the character bigram smoke test with the Julia decoder-only Transformer, tokenizer, validation split, gradient accumulation, and memory profiling. The 600M architecture must remain the target; do not silently shrink it to fit a small host.
