# Julia AI — training readiness checklist

## A. Model and tokenizer

- [ ] Confirm architecture config and exact parameter count.
- [ ] Confirm all model weights are randomly initialized.
- [ ] Confirm tokenizer is trained from approved training text only.
- [ ] Version tokenizer files and vocabulary metadata.
- [ ] Add shape, numerical-stability, and deterministic-seed tests.

## B. Dataset governance

- [ ] Create one manifest entry per source and shard.
- [ ] Record URL, publisher, dataset revision, download date, license, terms, and intended use.
- [ ] Record source-level and record-level provenance where available.
- [ ] Exclude private conversations and personal files unless explicitly approved for this training run.
- [ ] Filter secrets and personal data.
- [ ] Normalize text and remove malformed records.
- [ ] Deduplicate exact and near-duplicate documents.
- [ ] Inspect language, quality, length, and source distributions.
- [ ] Split by document/source before token chunking to prevent leakage.
- [ ] Freeze and hash train, validation, and test manifests.

## C. CPU training configuration

Initial constrained-environment settings:

- Parameters: retain the planned approximately 600M architecture.
- Device: CPU only.
- Micro-batch: 1.
- Sequence length: 256 tokens initially.
- Gradient accumulation: 2 micro-batches per optimizer update.
- Checkpoint cadence: frequent during initial verification.
- Run a tiny-model smoke test before loading the full architecture.

Memory note: smaller micro-batches and shorter sequences reduce activation memory. They do not halve parameter, gradient, or optimizer-state memory. A conventional FP32 Adam/AdamW setup for 600M parameters can exceed the available memory before activations. Measure actual allocations; use a memory-efficient optimizer or parameter/optimizer-state offloading only after correctness tests. If it still does not fit, stop rather than silently reducing the 600M architecture.

## D. Required training verification

A training run is considered started only after all of these succeed:

1. Load Julia runtime and instantiate pinned dependencies.
2. Run unit tests.
3. Initialize model weights from the configured random seed.
4. Execute forward pass and compute loss on a small batch.
5. Execute backward pass and verify finite gradients.
6. Apply one optimizer update and verify parameters changed.
7. Save a checkpoint and reload it.
8. Resume training and verify the step counter and optimizer state.
9. Run validation without updating weights.
10. Record peak RAM, elapsed time, tokens/second, loss, and checkpoint hash.

## E. Reproducibility record

For every run, record:

- Git commit
- Julia version and dependency manifest
- Model configuration and parameter count
- Tokenizer version/hash
- Dataset manifest hash and split hashes
- Random seed
- Optimizer and hyperparameters
- Sequence length, micro-batch, and accumulation steps
- CPU model, core count, available RAM, and OS
- Training step, token count, elapsed time, peak RAM
- Training and validation metrics
- Checkpoint hashes

## F. Separate phases

1. **Pretraining:** next-token prediction on approved text; random initialization.
2. **Instruction tuning:** a separate curated conversation/instruction dataset after base pretraining.
3. **Evaluation:** held-out language, reasoning, math, code, safety, and regression tests.
4. **Deployment:** only after quality, security, and resource gates pass.

Do not mix evaluation benchmarks into training. Do not describe a model as capable or trained based solely on a successful code build or one-step smoke test.
