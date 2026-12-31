# Julia — Blood Rewrite

This directory is the isolated workspace for migrating Julia AI's implementation to Blood.

## Migration principles

- Keep the existing Julia implementation untouched while the rewrite is developed.
- Preserve compatibility with existing model checkpoints and tokenizer artifacts.
- Do not delete, overwrite, or regenerate existing datasets or model weights.
- Validate numerical correctness before replacing any existing component.
- Benchmark CPU and GPU paths against the current implementation.

## Planned components

- `core/` — runtime and model orchestration
- `tokenizer/` — tokenizer implementation and compatibility
- `data/` — corpus loading, batching, and validation
- `tensor/` — tensor operations and backend interfaces
- `gpu/` — GPU/CUDA execution and training kernels
- `training/` — optimizer, training loop, evaluation, and checkpointing
- `inference/` — checkpoint loading and generation
- `tests/` — compatibility and correctness tests
- `benchmarks/` — CPU/GPU performance comparisons

## Initial milestone

Build a minimal Blood prototype that can read an existing Julia checkpoint and run a small inference test. GPU training migration follows after tensor correctness and checkpoint compatibility are established.

## Status

Workspace initialized. Components are not yet implemented.
