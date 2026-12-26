# Julia training and assistant readiness

This checklist separates model training, portable inference, and assistant application readiness. Passing one does not imply the others are complete.

## 1. Model implementation and 1M gate

- [ ] Implement and test decoder-only Transformer blocks.
- [ ] Confirm tied embeddings and exact parameter count.
- [ ] Confirm random initialization; no pretrained checkpoint loaded.
- [ ] Verify finite forward outputs, loss, and gradients.
- [ ] Verify optimizer updates parameters.
- [ ] Add deterministic seeds and numerical-stability tests.
- [ ] Save and reload model plus optimizer state.
- [ ] Add a tiny-model overfit test.
- [ ] Run CI on the active implementation branch.
- [ ] Complete an end-to-end tiny training, checkpoint, resume, and held-out evaluation run.
- [ ] Verify the 1M configuration on the intended host before any longer experiment.

## 2. Data governance

- [ ] Record source URL, publisher, dataset revision, collection date, license, terms, source IDs, and hashes.
- [ ] Inspect source-specific restrictions before downloading.
- [ ] Exclude private conversations, credentials, and personal files unless the exact use is explicitly approved.
- [ ] Remove secrets and unnecessary personal data.
- [ ] Normalize and deduplicate.
- [ ] Inspect language, quality, length, and source distribution.
- [ ] Split train/validation/test by source/document before token chunking.
- [ ] Freeze and hash manifests.
- [ ] Keep large corpora and checkpoints outside Git.

## 3. Instruction-tuning readiness

- [ ] Finalize tokenizer and version it with model artifacts.
- [ ] Validate JSONL instruction records against `schemas/instruction-record.schema.json`.
- [ ] Implement a supervised fine-tuning loader and loss; current training script does not support this format.
- [ ] Build small, synthetic, reviewed examples for command comprehension and task planning.
- [ ] Add structured tool-call examples with allowed-tool lists and risk classes.
- [ ] Include negative examples for clarification, refusal, and confirmation.
- [ ] Keep held-out test examples out of training.
- [ ] Evaluate exact intent, constraints, tool choice, confirmation, and result verification.
- [ ] Test English and any explicitly selected Philippine language/Taglish coverage.

## 4. Portable inference and hardware

- [ ] Record OS, CPU architecture, free RAM, accelerator, available VRAM/unified memory, drivers, and runtime versions.
- [ ] Implement a capability probe.
- [ ] Implement memory estimation including weights, context/KV cache, and temporary buffers.
- [ ] Implement backend selection with CPU fallback and clear failure when no profile fits.
- [ ] Validate model/tokenizer/runtime compatibility.
- [ ] Test CPU inference and numerical output parity.
- [ ] Add CUDA only after CPU interface and backend tests are stable.
- [ ] Add mobile, AMD, and Apple backends only with physical-device tests.
- [ ] Implement INT8/INT4 only with quality regression tests.
- [ ] Record peak memory and tokens/sec for every supported device/profile.

## 5. Assistant tool and memory readiness

- [ ] Implement structured tool schemas and strict argument validation.
- [ ] Keep tool execution outside the model process.
- [ ] Add allowlisted terminal commands and isolated working directories.
- [ ] Implement action risk classes and trusted confirmation UI.
- [ ] Require confirmation for external communication, deletion, purchases, sensitive sharing, and security/account changes.
- [ ] Treat messages, documents, and web content as untrusted input.
- [ ] Add cancellation, timeout, bounded retry, and idempotency handling.
- [ ] Verify real tool results before reporting completion.
- [ ] Implement persistent memory separate from model weights.
- [ ] Add memory view, edit, export, and delete controls.
- [ ] Keep credentials and authentication tokens out of memory and logs.
- [ ] Implement Android app/bridge with explicit permissions.
- [ ] Add authorized messaging and AI-app integrations; draft before send.

## 6. 600M and larger model gates

Proposed 600M shape: vocabulary 32K, hidden width 1,280, 28 layers, 20 attention heads, GELU MLP width 5,120. Calculate the exact count in code.

- [ ] Confirm exact parameter count.
- [ ] Run tiny forward/backward tests on the target GPU.
- [ ] Start with micro-batch 1 and sequence length 256.
- [ ] Test mixed precision only after numerical checks.
- [ ] Measure optimizer-state, activation, temporary-buffer, and runtime memory.
- [ ] Save resumable checkpoints and verify resume.
- [ ] Evaluate held-out quality before scaling.
- [ ] Review cloud price and obtain account-holder approval before paid compute.

## 7. Release gates

Julia may be described as:
- **Training-ready** only after data, tokenizer, training, checkpoint, resume, and evaluation gates pass.
- **Portable-inference-ready** only for devices/backends that pass load, inference, memory, and correctness tests.
- **Assistant-ready** only after permissioned tools, memory controls, verification, Android integration, and safety tests pass.

A falling training loss alone does not establish useful assistant behavior. Do not claim a capability is implemented until its tests pass.
