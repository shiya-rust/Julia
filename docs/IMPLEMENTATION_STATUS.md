# Implementation status

This document describes the code on the `implementation/600m-core` branch.

## Implemented in this branch

- Julia package entry point and TOML configuration loader.
- Deterministic baseline whitespace tokenizer with save/load.
- Text corpus loading and next-token window helper.
- Reference decoder-only Transformer with causal multi-head attention, GELU MLP, RMS normalization, and tied token/output embeddings.
- Parameter counting.
- AdamW training loop, random initialization, periodic checkpoints, and resume loading.
- Held-out next-token loss/perplexity script.
- Tiny CPU correctness-test profile and approximately 1M-parameter phone experiment profile.
- GitHub Actions Julia test workflow.
- Assistant architecture, hybrid autonomy/execution/memory design, and action-safety specification.
- Hardware portability specification covering capability detection, backend selection, and model artifact manifests.
- Teaching curriculum, JSONL instruction-record contract, and JSON Schema for future instruction examples.

## Not yet implemented or verified

The code is a correctness-oriented first implementation, not a completed assistant or a benchmarked large-model training system.

- CI and a successful end-to-end training run have not yet been verified for the latest repository state.
- The reference attention path is unoptimized and not suitable for long 600M runs.
- CUDA/GPU, Metal, ROCm, Android/mobile acceleration, mixed precision, quantization, and automatic backend selection are not implemented.
- The baseline tokenizer is whitespace-based, not a production subword tokenizer.
- The current training script performs next-token training only. It does not parse the new instruction JSONL schema or perform supervised instruction tuning.
- Android app integration, accessibility bridge, terminal tool isolation, Messenger/Discord adapters, AI-app orchestration, persistent memory service, permissions UI, audit service, and tool verification are not implemented.
- The current checkpoint path needs successful end-to-end validation, including optimizer-state resume.
- The 1M profile has not been trained or evaluated on the target EC2.

## Product decisions

- Hybrid autonomy: safe, scoped actions may run independently; consequential external actions require explicit confirmation.
- Hybrid execution: Android owns local phone interaction; compatible devices or cloud hosts may perform inference/training.
- Persistent memory: editable, exportable, and user-controlled; separate from model weights.
- Portability: select only verified hardware backends, with CPU fallback where supported.

## Current next gates

1. Run CI and tiny CPU forward/backward/update tests.
2. Verify checkpoint save, reload, resume, and held-out evaluation.
3. Verify the 1M configuration's exact parameter count and run a small approved experiment only after hardware/budget approval.
4. Implement a supervised instruction-tuning pipeline that consumes the documented JSONL schema; add schema validation and held-out evaluation.
5. Implement and test a structured tool protocol and policy gate before any real app control.
6. Implement persistent memory with user controls and privacy tests.
7. Implement hardware detection and one verified accelerated backend at a time.
8. Build the Android bridge and app adapters with explicit permissions and confirmation screens.
9. Reassess hardware, storage, and budget before 600M training.

Do not describe Julia as trained, Android-capable, GPU-ready, or ready for autonomous task execution until the relevant tests pass. No installation or training is part of this documentation update.
