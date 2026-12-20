# Julia training readiness — progressive 600M to 2B

## 1. Model implementation

- [ ] Implement decoder-only Transformer blocks in Julia.
- [ ] Implement token embeddings, positional method, causal attention, MLP, normalization, residuals, and output head.
- [ ] Implement and test tied embeddings.
- [ ] Add configurable model dimensions and exact parameter-count reporting.
- [ ] Confirm random initialization; no pretrained checkpoint loaded.
- [ ] Implement next-token cross-entropy loss.
- [ ] Verify finite forward outputs, loss, and gradients.
- [ ] Verify optimizer updates parameters.
- [ ] Add deterministic seeds and numerical-stability tests.
- [ ] Save and reload model plus optimizer state.
- [ ] Add a tiny-model overfit test before scaling.

## 2. 600M baseline

Proposed shape: vocabulary 32K, hidden width 1,280, 28 layers, 20 attention heads, GELU MLP width 5,120, tied embeddings. Expected count is approximately 592M; the implementation must calculate the exact value.

- [ ] Confirm exact count.
- [ ] Run tiny forward/backward tests on target GPU.
- [ ] Begin with micro-batch 1 and sequence length 256.
- [ ] Test mixed precision only after numerical checks.
- [ ] Measure optimizer-state, activation, temporary-buffer, and runtime memory.
- [ ] Save resumable checkpoints and verify resume.

## 3. Progressive model growth

- [ ] 600M checkpoint passes held-out evaluation.
- [ ] Prototype expansion on tiny models before using real checkpoints.
- [ ] Validate width/depth weight mappings and output continuity.
- [ ] Compare expansion + continued training with same-size-from-scratch control.
- [ ] 1B checkpoint passes evaluation.
- [ ] Repeat expansion experiment for 1.5B.
- [ ] 1.5B checkpoint passes evaluation.
- [ ] Reassess hardware, storage, and budget before 2B.
- [ ] 2B checkpoint passes evaluation.

Proposed shapes are in `docs/MODEL_STRATEGY.md`. Expansion is not guaranteed to preserve model behavior; if transfer fails, train the larger stage independently.

## 4. Hardware

- [ ] Record GPU model, free/total VRAM, system RAM, disk, driver, CUDA, Julia, and package versions.
- [ ] Run a tiny forward/backward memory probe before long training.
- [ ] Measure tokens/sec and peak memory.
- [ ] Increase sequence length, batch size, or model size only after measuring headroom.
- [ ] Checkpoint frequently.
- [ ] Check current cloud price and obtain account-holder approval before paid compute.

The g5.xlarge is only a candidate for 600M tests. It is not a guarantee that the complete training run fits. Larger stages require a fresh hardware assessment.

## 5. Dataset governance

- [ ] Record source URL, publisher, dataset revision, collection date, license, terms, source IDs, and hashes.
- [ ] Inspect source-specific restrictions before downloading.
- [ ] Exclude private conversations, credentials, and personal files unless the exact use is explicitly approved.
- [ ] Remove secrets and unnecessary personal data.
- [ ] Normalize and deduplicate.
- [ ] Inspect language, quality, length, and source distribution.
- [ ] Split train/validation/test by source/document before token chunking.
- [ ] Freeze and hash manifests.

## 6. Pretraining verification

- [ ] Tokenizer and vocabulary are versioned.
- [ ] Forward pass returns finite logits and loss.
- [ ] Backward pass returns finite gradients.
- [ ] Optimizer update changes parameters.
- [ ] Tiny dataset overfit test reduces loss.
- [ ] Checkpoint and optimizer state reload successfully.
- [ ] Resume preserves step count and optimizer state.
- [ ] Validation does not update weights.
- [ ] Record tokens/sec, peak VRAM/RAM, loss, elapsed time, and checkpoint hash.

## 7. Instruction tuning and assistant evaluation

- [ ] Create a separate reviewed instruction dataset after pretraining.
- [ ] Keep validation/test examples out of training.
- [ ] Evaluate instruction following, coding, reasoning, factuality, and uncertainty.
- [ ] Evaluate Filipino, English, and Taglish if included in training goals.
- [ ] Test prompt injection and unsafe tool requests.
- [ ] Keep memory, retrieval, and action permissions in separate application services.

Do not call Julia trained or ready for assistant use until the relevant training, checkpoint, and held-out evaluation gates pass.
