# Implementation status

This document describes code on the implementation/600m-core branch. Implementation does not imply tests have passed.

## Implemented code

- Julia package entry point and TOML configuration loader.
- Deterministic word-level tokenizer with reserved chat-role markers and UTF-8 byte fallback for out-of-vocabulary words when the configured vocabulary has at least 264 slots.
- Text corpus loading and next-token window helper.
- Reference decoder-only Transformer with differentiable adjacent-pair rotary embeddings, deterministic local-RNG initialization, tied/untied output embeddings, parameter counting, AdamW training loop, checkpointing, and resume.
- JSONL instruction validation, split checking, assistant-only target masks, and supervised fine-tuning loop.
- 25 synthetic training and 11 held-out validation instruction JSONL examples, including Taglish and Filipino command, safety, and verification cases.
- Persistent TOML memory CRUD with provenance/confidence, individual/all-item deletion, key syntax/size validation, and expanded credential-like key rejection.
- Tool risk classes, permission gate, structured JSON proposal parser, strict tool-name and allowed/required argument-name checks, and explicit confirmation decision for consequential actions.
- CPU capability probe and memory estimate that accounts for tied versus untied embeddings.
- Android prompt/draft share-chooser scaffold and local non-sensitive preference storage with credential-like key filtering, per-key deletion, export, and clear controls.
- Android Gradle Kotlin DSL project configuration (SDK 35, JDK 17, AGP 8.7.3, Kotlin 2.0.21); duplicate Groovy build files removed.
- Architecture, hardware portability, teaching curriculum, and readiness specifications.

## Not yet implemented or verified

- New regression tests cover rotary coordinate ordering, deterministic initialization, forward/backward gradients, optimizer updates, checkpoint resume, untied embeddings, invalid model dimensions, invalid training settings, and memory-estimate differences. The latest GitHub Actions run is pending; these changes are not yet CI-verified.
- No dependency installation or end-to-end training has been run as part of these changes.
- The 1M profile has not been trained or evaluated on the target EC2.
- The tokenizer is still word-level rather than BPE/Unigram subword tokenization. UTF-8 byte fallback prevents unknown words for the standard 1M vocabulary profile, but increases sequence length and is not yet benchmarked.
- SFT is an initial reference loop with no quality or scaling benchmark.
- CUDA/GPU, Metal, ROCm, Android mobile acceleration, mixed precision, quantization, and automatic accelerator selection are not implemented.
- Runtime probing currently selects CPU only; memory estimates are conservative approximations and not a safety guarantee.
- Tool policy parses and authorizes proposals but does not execute actions and is not a security sandbox.
- Persistent Julia memory is plain TOML, not encrypted.
- Android app does not connect to Julia inference, terminal tools, accessibility, Messenger, or Discord. Preference storage remains plaintext SharedPreferences; key-name filtering cannot detect secrets stored under ordinary names. Gradle files are present, but the app has not been built or tested on a phone.
- No production task planner, tool executor, audit service, or end-to-end verification loop exists.

## Product decisions

Hybrid autonomy; hybrid Android/cloud execution; persistent editable user-controlled memory; portable model artifacts with CPU fallback where verified.

## Next gates

1. Confirm CI; if green, run tiny CPU forward/backward/update and tiny-set overfit tests.
2. Verify checkpoint save, reload, resume, and held-out evaluation.
3. Verify JSONL validation and assistant-only masked SFT on a tiny model.
4. Replace whitespace tokenization and verify vocabulary coverage before serious instruction tuning.
5. Implement strict tool execution isolation, trusted confirmation UI, cancellation, and audit.
6. Replace plaintext memory with Android Keystore-backed protection and add OS-protected Julia memory.
7. Build and test Android app on a physical device.
8. Implement an authenticated inference endpoint/client and verify CPU portability.
9. Implement and benchmark one accelerator backend at a time.
10. Reassess hardware, storage, and budget before 600M training.

Do not describe Julia as trained, GPU-ready, Android-operational, or ready for autonomous task execution until the relevant tests pass.
