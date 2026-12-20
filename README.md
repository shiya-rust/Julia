# Julia AI

Julia is a from-scratch, Julia-first language model project.

## Current training target

- Architecture target: approximately 600M parameters.
- Initialization: random weights; no pretrained checkpoint.
- Initial execution target: CPU-only.
- Initial micro-batch: 1.
- Initial sequence length: 256 tokens.
- Gradient accumulation: 2 steps.
- First milestone: a verified tiny-model training run, then memory profiling before attempting the 600M model.

> Important: the current development environment previously reported about 5.8 GiB RAM and 3 CPU cores. That is not enough to assume a 600M AdamW training run will fit. Batch size reduction lowers activation memory, but not the model's full parameter, gradient, and optimizer-state memory. Do not claim training has started until a real forward, backward, optimizer, and checkpoint test succeeds.

## Start here

- [Training data catalogue](docs/DATA_SOURCES.md)
- [Training preparation and safety checklist](docs/TRAINING_READINESS.md)

## Core rules

1. Train from random initialization. Do not load pretrained model weights.
2. Keep source URL, source license, collection date, dataset version, filtering decisions, and SHA-256 hashes for every dataset shard.
3. Never put raw private conversations, credentials, or personal files into training by default.
4. Keep train, validation, and test splits separate and prevent document leakage.
5. Review each dataset's current card and license before use. A dataset's presence on a public hosting site does not automatically grant unrestricted training or redistribution rights.
6. Store large datasets outside Git. This repository should contain manifests, scripts, documentation, and small test fixtures—not multi-gigabyte corpora or checkpoints.
7. Keep immutable, versioned checkpoints and record the exact model, tokenizer, data, seed, optimizer, and training configuration.

## Project status

This repository was found empty before this initial documentation commit. These documents are a source catalogue and preparation plan, not a claim that a dataset has already been downloaded, approved, or trained on.
