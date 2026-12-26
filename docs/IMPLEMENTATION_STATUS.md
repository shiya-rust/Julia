# Implementation status

This document describes code on the implementation/600m-core branch. Implementation does not imply tests have passed.

## Implemented code
- Julia package entry point and TOML configuration loader.
- Deterministic baseline whitespace tokenizer with save/load and reserved chat-role markers.
- Text corpus loading and next-token window helper.
- Reference decoder-only Transformer, parameter counting, AdamW training loop, checkpointing, and resume.
- JSONL instruction validation, split checking, assistant-only target masks, and supervised fine-tuning loop.
- Synthetic starter train and validation instruction JSONL files.
- Persistent TOML memory CRUD with provenance/confidence and basic credential-like key rejection.
- Tool risk classes, permission gate, and explicit confirmation decision for consequential actions.
- CPU runtime capability probe and conservative model memory estimate.
- Minimal Android Studio app scaffold for prompt preview and user-mediated sharing.
- Architecture, hardware portability, teaching curriculum, and readiness specifications.

## Not yet implemented or verified
- Latest GitHub Actions result has not been confirmed successful.
- No dependency installation or end-to-end training has been run as part of these changes.
- The 1M profile has not been trained or evaluated on the target EC2.
- The whitespace tokenizer is not production subword tokenization; out-of-vocabulary instruction words map to the unknown token.
- SFT is an initial reference loop with no quality or scaling benchmark.
- CUDA/GPU, Metal, ROCm, Android mobile acceleration, mixed precision, quantization, and automatic accelerator selection are not implemented.
- Runtime probe reports CPU only; memory estimates are approximate.
- Tool policy does not execute actions and is not a security sandbox.
- Persistent memory is plain TOML, not encrypted.
- Android app does not connect to Julia inference, terminal tools, accessibility, Messenger, or Discord. It has not been built or tested on a phone.
- No production task planner, tool executor, audit service, or end-to-end verification loop exists.

## Product decisions
Hybrid autonomy; hybrid Android/cloud execution; persistent editable user-controlled memory; portable model artifacts with CPU fallback.

## Next gates
1. Run CI and tiny CPU forward/backward/update tests.
2. Verify checkpoint save, reload, resume, and held-out evaluation.
3. Verify JSONL validation and assistant-only masked SFT on a tiny model.
4. Improve whitespace tokenization and verify vocabulary coverage.
5. Implement strict tool execution isolation, trusted confirmation UI, cancellation, and audit.
6. Implement persistent memory UI and privacy controls.
7. Build and test Android app on a physical device.
8. Implement inference endpoint/client and verify CPU portability.
9. Implement and benchmark one accelerator backend at a time.
10. Reassess hardware, storage, and budget before 600M training.

Do not describe Julia as trained, Android-capable, GPU-ready, or ready for autonomous task execution until the relevant tests pass.
