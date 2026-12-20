# Julia-600M training readiness

## A. Model implementation (not yet complete)

- [ ] Implement decoder-only Transformer blocks in Julia.
- [ ] Implement token embedding, positional encoding/embedding strategy, attention, MLP, normalization, residuals, and language-model head.
- [ ] Add configurable model dimensions and a parameter-count report.
- [ ] Confirm all weights are randomly initialized; no pretrained checkpoint is loaded.
- [ ] Implement next-token cross-entropy loss.
- [ ] Implement backward gradients and optimizer update.
- [ ] Add deterministic seed and numerical-stability tests.
- [ ] Save and reload model plus optimizer state.
- [ ] Add a tiny-model overfit test before scaling to 600M.

## B. 600M target and hardware

- [ ] Confirm exact parameter count is close to 600M.
- [ ] Inspect actual GPU, VRAM, host RAM, disk, CUDA/driver, and Julia/CUDA.jl versions.
- [ ] Run a tiny forward/backward memory test on the target GPU.
- [ ] Start with micro-batch 1, sequence length 256, gradient accumulation 2.
- [ ] Enable supported mixed precision only after numerical checks.
- [ ] Measure optimizer-state and activation memory; do not infer total fit from parameter size alone.
- [ ] Save resumable checkpoints frequently.

AWS g5.xlarge is a candidate, commonly listed with A10G 24 GiB GPU memory, 4 vCPUs, and 16 GiB system RAM. Confirm the exact region and instance configuration in AWS before launch. This is a plausible target, not a guarantee that the final implementation fits.

## C. Dataset governance

- [ ] Record source URL, publisher, dataset revision, collection date, license, terms, source IDs, and hashes.
- [ ] Inspect source-specific terms and restrictions before downloading.
- [ ] Exclude private conversations, credentials, and personal files unless the exact use is explicitly approved.
- [ ] Remove secrets and unnecessary personal data.
- [ ] Normalize text and remove malformed records.
- [ ] Deduplicate exact and near-duplicate documents.
- [ ] Inspect language, quality, length, and source distribution.
- [ ] Split train, validation, and test by source/document before token chunking.
- [ ] Freeze and hash manifests.

## D. Pretraining verification

- [ ] Tokenizer training and vocabulary are versioned.
- [ ] Forward pass produces finite logits and loss.
- [ ] Backward pass produces finite gradients.
- [ ] Optimizer update changes parameters.
- [ ] Tiny dataset overfit test shows loss reduction.
- [ ] Checkpoint and optimizer state reload successfully.
- [ ] Resume training preserves step count and optimizer state.
- [ ] Validation runs without updating weights.
- [ ] Record tokens/sec, peak VRAM/RAM, loss, elapsed time, and checkpoint hash.

## E. Instruction tuning and evaluation (later phase)

- [ ] Create a separate reviewed instruction dataset after pretraining.
- [ ] Keep validation/test examples out of training.
- [ ] Evaluate instruction following, coding, reasoning, factuality, and uncertainty.
- [ ] Evaluate Filipino, English, and Taglish if included in training goals.
- [ ] Test prompt injection and unsafe tool requests.
- [ ] Keep memory, retrieval, and action permissions in separate application services.

Do not call Julia trained or ready for assistant use until the relevant training, checkpoint, and held-out evaluation gates pass.
