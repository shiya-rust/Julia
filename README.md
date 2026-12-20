# Julia AI

Julia is a from-scratch language-model project whose goal is to become a personalized AI assistant.

## Final initial model decision

- **Model:** Julia-600M, decoder-only Transformer.
- **Initialization:** all model weights start from random initialization. No pretrained model weights.
- **Training objective:** next-token prediction first; instruction tuning comes only after the base model has learned useful language patterns.
- **Primary implementation:** Julia.
- **Support languages:** Python for dataset preparation and optional utilities; C++ only for measured performance-critical kernels.
- **Initial training host target:** AWS EC2 `g5.xlarge` (NVIDIA A10G, 24 GiB GPU memory, 4 vCPUs, 16 GiB system RAM), subject to region/quota availability and a measured memory test.

This decision supersedes the Qwen3-8B fine-tuning experiment. Qwen-related files remain in the repository as an optional future experiment, but they are not part of the current Julia-600M training path.

## Initial training configuration

See `configs/cpu-600m.toml` for the architecture target and `configs/g5-600m.toml` for the initial GPU-run profile.

- Parameters: approximately 600 million; verify exact count from the implemented architecture.
- Device: CUDA GPU when available.
- Micro-batch: 1.
- Sequence length: 256 initially.
- Gradient accumulation: 2.
- Mixed precision: use a supported mode after validating numerical stability.
- Checkpoint frequently and retain resumable optimizer state.
- Measure peak GPU memory, host RAM, tokens/second, and validation loss before scaling sequence length or batch size.

A g5.xlarge's 24 GiB GPU memory makes it a plausible starting point for a carefully optimized 600M run, not a guarantee. The model implementation, activation checkpointing, precision, optimizer state, and data pipeline determine actual memory use. Run a small memory/forward-backward test before committing to a long training session.

## Architecture and language responsibilities

### Julia — primary

Implement the decoder-only Transformer, model initialization, forward pass, loss, gradients/training loop, optimizer integration, checkpointing, tokenizer/data pipeline interfaces, evaluation, and later assistant orchestration.

### Python — supporting only

Use Python for corpus acquisition/inspection, dataset conversion, and external evaluation utilities where useful. It must not become the main model implementation.

### C++ — optional

Only add C++ kernels or native interfaces after profiling identifies a real bottleneck and a simpler Julia/CUDA.jl solution is insufficient.

## Training phases

1. **Model implementation:** build and test a small configurable Transformer in Julia, then scale the same verified implementation to the 600M configuration.
2. **Pretraining:** train from random initialization on a licensed, curated text corpus using next-token prediction.
3. **Instruction tuning:** after pretraining, teach Julia assistant response patterns using a separately curated dataset.
4. **Evaluation:** test language quality, coding, reasoning, factuality, safety, and regression behavior.
5. **Assistant services:** add retrieval, memory, tool permissions, authentication, and audit logging as separate application layers.

## Important reality checks

- The current character-level bigram trainer is only a pipeline smoke test. It is not a Transformer and does not train the 600M model.
- The executable 600M Transformer training implementation is still to be built and tested.
- Do not claim Julia has been trained until forward/backward/update, checkpoint save/reload, and held-out validation all succeed.
- Do not provision paid cloud resources without checking price and obtaining explicit approval.
- Do not use unrelated production servers for model training.

## Data governance

1. Record source URL, publisher, revision, collection date, license, terms, and content hashes.
2. Exclude private conversations, credentials, and personal files unless the exact use is explicitly approved.
3. Normalize, deduplicate, inspect quality and language balance, and filter secrets/personal data.
4. Split train/validation/test by source/document before chunking to avoid leakage.
5. Keep large corpora and checkpoints outside Git; commit manifests and small test fixtures only.

## Repository map

- `configs/cpu-600m.toml` — model architecture and conservative baseline settings.
- `configs/g5-600m.toml` — candidate AWS g5.xlarge GPU profile.
- `docs/MODEL_STRATEGY.md` — final from-scratch 600M decision.
- `docs/TRAINING_READINESS.md` — implementation, hardware, data, and training gates.
- `docs/DATA_SOURCES.md` — dataset catalogue and governance.
- `scripts/train_bigram.jl` — tiny random-init smoke test only; not the target model.
- `scripts/generate_bigram.jl` — tiny baseline sampler only.
- `python/train_qwen3_qlora.py`, `scripts/train_qwen3.jl`, and `configs/qwen3-8b.toml` — optional future Qwen experiment, not current training.
