# Julia implementation status

This file describes the `data/instruction-corpus-v2` branch. A passing test suite verifies the tested code paths; it does not establish model quality or production readiness.

## Verified on commit `03c11d667f7792fd696da309e018ac2d032c56f8`

GitHub Actions run [51952584626](https://github.com/shiya-rust/Julia/actions/runs/51952584626) passed both jobs on 2026-12-26:

- Julia foundations: 33/33 tests passed.
- Instruction data and supervised fine-tuning: 18/18 passed.
- Persistent memory, policy and runtime: 49/49 passed.
- Julia-1M target configuration: 8/8 passed, including the 1,003,648-parameter count, forward output, finite logits, and gradient checks.
- Corpus preparation, training preflight, instruction split validation, and safety-example validation passed.
- Android debug APK assembly passed.

A follow-up CI change now adds a full small CPU training CLI smoke run, checkpoint-manifest validation, held-out loss evaluation, and one generated chat turn. That new workflow run is pending; it must pass before the end-to-end CLI path is called CI-verified.

## Implemented foundations

- Decoder-only reference Transformer, deterministic initialization, rotary embeddings, tied/untied embeddings, parameter counting, next-token training, optimizer-state resume, checkpoint save/load, and autoregressive generation.
- Instruction JSONL validation, assistant-only supervised target masks, SFT training, and diagnostic evaluation reports.
- Deterministic, deduplicated text-corpus preparation with train/validation/test splits and provenance manifest.
- Licensed Filipino/English instruction-seed importer with quality filtering, provenance, deduplication, split validation, and immutable resolved source revision.
- Persistent Julia TOML memory with atomic writes, provenance/confidence, deletion, and owner-only Unix permissions. Julia-side memory is not encrypted.
- Android local preferences encrypted with Android Keystore AES-GCM, including legacy migration, save, delete, export, and clear controls.
- Bounded JSON tool-proposal parsing, argument allowlists, risk classification, permission checks, and confirmation decisions.
- CPU capability reporting, conservative memory estimates, checkpoint SHA-256 manifests, and architecture/hash validation.
- Android prompt/draft sharing scaffold and successful debug APK compilation in CI.

## Remaining work — not claimed complete

### Training and data
- The 1M model has not been meaningfully pretrained. The 100-step phone profile is only a smoke configuration.
- The bundled Alice text is a tiny test fixture, not a training corpus.
- The imported instruction seed is AI-authored and heuristically filtered, not independently human-reviewed or production-scale.
- The tokenizer is word-level with UTF-8 byte fallback, not a production BPE/Unigram tokenizer.
- Training and SFT need larger licensed corpora, human-reviewed validation, longer runs, and measured held-out quality.
- No trained production checkpoint exists.

### Runtime and hardware
- CPU is the only implemented and verified backend.
- CUDA, ROCm, Metal, Android NNAPI/GPU/NPU, quantization, mixed precision, and automatic accelerator selection are not implemented.
- Memory estimates are planning estimates, not hard guarantees.
- Julia Serialization checkpoints are currently Julia-runtime artifacts, not a portable interchange format.

### Assistant and Android
- Tool calls are proposals only. There is no executor, OS sandbox, trusted confirmation UI, audit service, or end-to-end task planner.
- Android does not yet connect to Julia inference or provide terminal, accessibility, or messaging integrations.
- APK compilation is not a physical-device compatibility test.
- Julia-side memory is not encrypted; Android preference encryption does not encrypt Julia-side TOML files.
- No authenticated inference service/client or local/remote model handoff exists.

## Release gates

1. Pass the new end-to-end CPU train/checkpoint/evaluate/chat CI smoke test.
2. Run a controlled CPU smoke training job only after the host, budget, and service impact are reviewed and explicitly approved.
3. Prepare a substantially larger, license-reviewed pretraining corpus and human-reviewed instruction/validation sets.
4. Benchmark tokenizer coverage, training throughput, memory, checkpoint recovery, and held-out task quality.
5. Implement and independently test a trusted tool executor with strict isolation, confirmation, cancellation, timeouts, and audit.
6. Integrate authenticated inference with Android and test on named physical devices.
7. Add accelerator backends one at a time, each with real hardware correctness and performance tests.
8. Gate 600M, 1B, 1.5B, and 2B stages on the previous stage's measured quality, memory, and checkpoint-resume results.

**Current status:** Julia-1M's model configuration and gradient path pass CI. The repository is ready for a controlled CPU smoke-training experiment once the additional end-to-end CI job passes. It is not a trained general-purpose assistant, a portable multi-device runtime, or an autonomous agent.
