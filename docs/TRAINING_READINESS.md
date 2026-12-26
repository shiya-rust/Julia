# Julia training and assistant readiness

This checklist separates a tested reference training pipeline from a trained model, portable inference, and a production assistant.

## 1. Model implementation and Julia-1M gate

- [x] Reference decoder-only Transformer and parameter counter.
- [x] Deterministic initialization, forward pass, loss, and gradient checks.
- [x] Optimizer update and checkpoint save/load/resume regression tests.
- [x] Exact Julia-1M configuration test (1,003,648 parameters).
- [x] CPU training CLI writes a SHA-256/size/architecture manifest beside its final checkpoint.
- [x] Standalone CPU inference CLI validates the manifest, checks the runtime memory estimate, and performs bounded greedy generation.
- [x] CI exercises end-to-end CLI training, checkpoint/manifest verification, held-out evaluation, one-shot inference, and interactive chat.
- [ ] End-to-end CI run passes with the new training and inference commands.
- [ ] Controlled CPU training run on the intended host.
- [ ] Held-out quality and manual sample review after a real training run.

## 2. Data governance and quality

- [x] Instruction JSONL schema, synthetic starter examples, and split validation.
- [x] Licensed Filipino/English seed importer with provenance, quality filters, deduplication, and deterministic split handling.
- [x] Text-corpus preparation with deduplication and train/validation/test manifest.
- [ ] Human review of all instruction and validation examples used for a release.
- [ ] Large, license-reviewed next-token pretraining corpus with immutable source revisions and hashes.
- [ ] Freeze and publish reproducible dataset manifests outside Git for large corpora.
- [ ] Replace word-level tokenizer with a benchmarked subword tokenizer before serious scaling.

## 3. Instruction tuning and evaluation

- [x] JSONL validation and assistant-only target masks.
- [x] Reference SFT loop and checkpoint resume tests.
- [x] Diagnostic assistant-token loss/perplexity and generated-sample report.
- [ ] Larger, human-reviewed instruction data and held-out evaluation.
- [ ] Manual scoring of instruction following, factuality, safety, tool boundaries, and language quality.
- [ ] Automated semantic/safety evaluation validated against human labels.

## 4. Portable inference and hardware

- [x] CPU capability report and conservative model-memory estimate.
- [x] Checkpoint SHA-256, size, parameter-count, and architecture validation.
- [x] Standalone manifest-validated CPU inference CLI (scripts/infer.jl).
- [x] CPU is explicitly identified as the only implemented reference backend.
- [ ] Accelerator and driver discovery with verified backend self-tests.
- [ ] Runtime selection with memory reservation and graceful CPU fallback.
- [ ] CUDA, AMD, Apple, Android CPU/GPU/NPU backends with real-device tests.
- [ ] Quantization/mixed precision with quality and performance regression tests.
- [ ] Portable non-Julia checkpoint format and tokenizer/runtime compatibility manifest.

## 5. Assistant tools, memory, and Android

- [x] Tool proposal parsing, payload bounds, argument allowlists, risk classes, and confirmation decision logic.
- [x] Julia-side persistent TOML memory CRUD with atomic writes and owner-only Unix permissions.
- [x] Android Keystore AES-GCM local preference storage and debug APK CI build.
- [ ] Tool executor with per-adapter schemas, process isolation, and narrow permissions.
- [ ] Trusted confirmation UI, cancellation, timeout, idempotency, and action audit.
- [ ] Authenticated inference service/client with explicit local/remote status.
- [ ] Android inference integration and physical-device tests.
- [ ] Android memory management UI with complete view/edit/export/delete verification.
- [ ] Official/authorized app integrations; external communications require explicit confirmation.

## 6. Larger model stages

- [ ] Confirm exact parameter count for each architecture.
- [ ] Validate optimizer/activation/temporary memory and throughput on target hardware.
- [ ] Complete training, checkpoint resume, held-out evaluation, and manual quality review at each stage.
- [ ] Obtain explicit budget approval before any paid cloud or accelerator use.

## Release interpretation

- **Configuration-tested:** model dimensions, forward path, and gradients pass tests.
- **Smoke-training-ready:** end-to-end training, checkpoint manifest, evaluation, and inference commands pass on a controlled test fixture.
- **Experimentally trained:** a real run produced a checkpoint and reproducible evaluation report.
- **Assistant-quality:** human-reviewed held-out tasks meet documented quality and safety thresholds.
- **Portable-inference-ready:** each claimed device/backend passes load, correctness, memory, and performance tests.
- **Assistant-ready:** trusted tools, confirmation, memory controls, verification, and Android integration pass end-to-end tests.

A passing unit test, falling training loss, or compiled APK alone does not establish assistant quality or production readiness.
