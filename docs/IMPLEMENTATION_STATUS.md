# Implementation status

This document describes code on the data/instruction-corpus-v2 branch. Implementation does not imply tests have passed.

## Implemented code

- Julia package entry point and TOML configuration loader.
- Deterministic word-level tokenizer with reserved chat-role markers and UTF-8 byte fallback for out-of-vocabulary words when the configured vocabulary has at least 264 slots.
- Text corpus loading and next-token window helper.
- Reference decoder-only Transformer with differentiable adjacent-pair rotary embeddings, deterministic local-RNG initialization, tied/untied output embeddings, parameter counting, AdamW training loop, checkpointing, resume, autoregressive sampling, and a checkpoint chat CLI.
- JSONL instruction validation, split checking, assistant-only target masks, and supervised fine-tuning loop.
- 25 synthetic training and 11 held-out validation instruction JSONL examples, including Taglish and Filipino command, safety, and verification cases.
- Provenance-aware importer for the Apache-2.0 Filipino/English `jpaulpoliquit/ph-sft-ai-authored-v1` instruction seed; filters publisher quality bucket A, clean contamination verdict, and configurable judge-score threshold; preserves row provenance and language metadata; deduplicates and produces train/validation/test splits plus an import report.
- Corpus source policy and quality-gate documentation in `data/instructions/SOURCES.md`; CI now imports and validates the external seed and all three splits before running Julia tests.
- Persistent TOML memory CRUD with provenance/confidence, individual/all-item deletion, key syntax/size validation, and expanded credential-like key rejection.
- Tool risk classes, permission gate, structured JSON proposal parser, strict tool-name and allowed/required argument-name checks, and explicit confirmation decision for consequential actions.
- CPU capability probe and memory estimate that accounts for tied versus untied embeddings.
- Android prompt/draft share-chooser scaffold and local non-sensitive preference storage with credential-like key filtering, per-key deletion, export, and clear controls.
- Android Gradle Kotlin DSL project configuration (SDK 35, JDK 17, AGP 8.7.3, Kotlin 2.0.21); duplicate Groovy build files removed.
- Architecture, hardware portability, teaching curriculum, and readiness specifications.

## Not yet implemented or verified

- New regression tests cover rotary coordinate ordering, deterministic initialization, forward/backward gradients, optimizer updates, checkpoint resume, untied embeddings, bounded autoregressive generation, instruction-window context bounds, confirmation state, invalid model dimensions, invalid training settings, and memory-estimate differences. The new corpus importer and CI integration have not yet completed a successful Actions run.
- The external dataset has not yet been downloaded/imported in a successful CI run. The importer defaults to mutable `main`; reproducible training releases must pass an immutable dataset revision.
- The Filipino seed is publisher-described as AI-authored and heuristic-scored. Automated filtering is not independent human review; the seed is a bootstrap corpus, not a complete production dataset.
- No dependency installation or end-to-end training has been run as part of these changes.
- The 1M profile has not been trained or evaluated on the target EC2.
- The tokenizer is still word-level rather than BPE/Unigram subword tokenization. UTF-8 byte fallback prevents unknown words for the standard 1M vocabulary profile, but increases sequence length and is not yet benchmarked.
- SFT is an initial reference loop with no quality or scaling benchmark.
- CUDA/GPU, Metal, ROCm, Android mobile acceleration, mixed precision, quantization, and automatic accelerator selection are not implemented.
- Runtime probing currently selects CPU only; memory estimates are conservative approximations and not a safety guarantee.
- Tool policy parses and authorizes proposals but does not execute actions and is not a security sandbox.
- Persistent Julia memory is plain TOML, not encrypted.
- Android app does not connect to Julia inference, terminal tools, accessibility, Messenger, or Discord. Preference storage remains plaintext SharedPreferences; key-name filtering cannot detect secrets stored under ordinary names. Gradle files are present, but the app has not been built or tested on a phone.
- No production task planner, tool executor, audit service, authenticated inference service, or end-to-end verification loop exists.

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
