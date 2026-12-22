# Implementation status

This document describes the code on the `implementation/600m-core` branch.

## Implemented in this branch

- Julia package entry point and TOML configuration loader.
- Deterministic baseline whitespace tokenizer with save/load.
- Text corpus loading and next-token window helper.
- A reference decoder-only Transformer with causal multi-head attention, GELU MLP, RMS normalization, and tied token/output embeddings.
- Parameter counting.
- AdamW training loop, random initialization, periodic checkpoints, and resume loading.
- Held-out next-token loss/perplexity script.
- Tiny CPU development profile and GitHub Actions test workflow.

## Not yet production-ready

The code is a correctness-oriented first implementation, not a completed or benchmarked 600M training system.

- The reference attention path is intentionally unoptimized and is not suitable for long 600M runs.
- CUDA/GPU execution, mixed precision, activation checkpointing, gradient clipping, and efficient batched data loading are not implemented by this reference path. The g5 profile is not yet executable GPU support.
- The baseline tokenizer is whitespace-based, not the planned production subword tokenizer. Its actual vocabulary may be smaller than the configured embedding vocabulary.
- Corpus splitting, provenance manifests, filtering, and robust train/validation/test isolation still need implementation.
- Training currently samples from one token stream; validation-based early stopping, scheduler, metrics logging, and instruction tuning remain future work.
- The model and optimizer checkpoint path has not yet been validated by a successful end-to-end training run.
- The CI workflow must pass before this branch is considered merge-ready.

## Safe next gate

Run the CI tests, then run a tiny CPU experiment using `configs/dev-small.toml`. Confirm loss decreases, save a checkpoint, resume from it, and evaluate on a held-out text file. Only after those checks should the implementation be optimized for the 600M profile.

Do not launch paid GPU instances until a parent/account holder has reviewed the provider terms, current price, quota, and budget. Do not use production game servers for training.
