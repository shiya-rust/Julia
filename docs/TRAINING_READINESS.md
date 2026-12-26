# Julia training and assistant readiness

This checklist separates model training, portable inference, and assistant application readiness.

## 1. Model implementation and 1M gate
- [x] Reference decoder-only Transformer blocks exist.
- [x] Parameter counting and tied embeddings exist.
- [x] Random initialization is used by the current training path.
- [ ] Verify finite forward outputs, loss, and gradients in CI.
- [ ] Verify optimizer updates parameters.
- [ ] Verify model and optimizer checkpoint save/reload/resume.
- [ ] Run a tiny-model overfit test.
- [ ] Confirm successful CI on the latest branch commit.
- [ ] Complete end-to-end tiny training and held-out evaluation.
- [ ] Verify the 1M configuration on the intended host.

## 2. Data governance
- [x] Define instruction JSONL schema and synthetic starter examples.
- [ ] Record source URL, revision, license, terms, source IDs, collection date, and hashes for external sources.
- [ ] Inspect source-specific restrictions before downloading.
- [ ] Exclude private conversations, credentials, and personal files unless exact use is approved.
- [ ] Normalize, deduplicate, split by source/document, and freeze manifests.
- [ ] Keep large corpora and checkpoints outside Git.

## 3. Instruction tuning
- [x] Add JSONL validation and split checks.
- [x] Add assistant-only target masks and reference SFT loop.
- [x] Add synthetic train and validation examples.
- [ ] Run schema and SFT tests in CI.
- [ ] Improve tokenizer beyond whitespace and verify instruction vocabulary coverage.
- [ ] Add reviewed examples for every curriculum stage.
- [ ] Add licensed, source-reviewed instruction data after governance checks.
- [ ] Evaluate intent, constraints, tool choice, confirmation, and verification.

## 4. Portable inference and hardware
- [x] Add initial CPU capability probe and conservative model-memory estimate.
- [ ] Detect accelerator, VRAM/unified memory, drivers, and runtime versions.
- [ ] Implement versioned model artifact manifests.
- [ ] Implement backend selection with verified CPU fallback.
- [ ] Test CPU inference and numerical parity.
- [ ] Add CUDA, mobile, AMD, and Apple backends only with real device tests.
- [ ] Implement INT8/INT4 with quality regression tests.

## 5. Assistant tools and memory
- [x] Add initial tool risk classification and permission/confirmation functions.
- [x] Add basic persistent TOML memory CRUD.
- [x] Add Android prompt/draft share-chooser scaffold and Gradle project configuration.
- [ ] Implement strict tool execution isolation and per-adapter argument schemas.
- [ ] Implement trusted confirmation UI and action audit.
- [ ] Add narrowly allowlisted terminal commands and isolated working directories.
- [ ] Add cancellation, timeout, bounded retry, and idempotency.
- [ ] Verify real tool results before reporting completion.
- [ ] Add protected memory storage and view/edit/export/delete controls to Android.
- [ ] Add authenticated inference client and explicit local/remote status.
- [ ] Add authorized messaging integrations with confirmation before sending.
- [ ] Build and test Android app on physical devices.

## 6. 600M and larger model gates
- [ ] Confirm exact parameter count.
- [ ] Run tiny forward/backward tests on target GPU.
- [ ] Measure optimizer, activation, temporary-buffer, and runtime memory.
- [ ] Verify resumable checkpoints and held-out quality.
- [ ] Review cloud price and obtain account-holder approval before paid compute.

## 7. Release gates
- Training-ready only after data, tokenizer, training, checkpoint, resume, and evaluation gates pass.
- Portable-inference-ready only for devices/backends that pass load, inference, memory, and correctness tests.
- Assistant-ready only after permissioned tools, memory controls, verification, Android integration, and safety tests pass.

A falling training loss alone does not establish useful assistant behavior.
