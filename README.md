# Julia AI

Julia is a from-scratch language-model project whose goal is to become a personalized AI assistant.

## Model roadmap

The agreed growth path is **1M → 600M → 1B → 1.5B → 2B parameters**.

- **Current target:** Julia-1M, a randomly initialized decoder-only Transformer for phone-scale pipeline experiments.
- **Next milestone:** Julia-600M, only after the 1M model passes its forward/backward, checkpoint, resume, and held-out evaluation gates.
- **Later milestones:** 1B, 1.5B, then 2B, only after the preceding model passes training and evaluation gates.
- **No pretrained model weights** are used in the current plan.
- **Julia is the primary implementation language.** Python is limited to supporting data utilities; C++ is optional only for measured bottlenecks.

The Qwen3-8B experiment is deferred and is not part of the active training path.

## Current 1M model configuration

See `configs/phone-1m.toml` and `docs/PHONE_1M.md` for the first small-scale profile.

- Decoder-only Transformer with 2,688-token vocabulary, hidden size 128, 4 layers, 4 attention heads, and 384-wide GELU MLP.
- Tied token/output embeddings; random initialization and next-token prediction.
- Expected parameter count from the current implementation: 1,003,648 (verify using the runtime's `parameter_count` output).
- CPU-first profile intended for small phone experiments; not a production assistant.

The 600M profile remains a later target and must not be trained until the small model and optimized runtime pass their gates.

The parameter count is an architectural estimate until the model implementation reports and tests the exact count.

## How we will grow Julia

1. **1M:** validate the complete training pipeline on a phone or ordinary CPU, including loss updates, checkpoint save/reload, resume, and held-out evaluation.
2. **600M:** implement and benchmark the larger model only after the 1M gate passes; GPU support and memory measurements are required.
3. **1B:** expand the architecture using a tested weight-transfer method, or train a separate 1B model if expansion is not stable.
4. **1.5B and 2B:** proceed only after each preceding stage passes the same gates and receives a fresh hardware and budget review.

Changing hidden size or layer count does not automatically preserve what the smaller model learned. Each expansion must be tested against the previous model. If a safe weight-transfer method cannot be validated, we will train the larger stage independently rather than pretend the weights transferred correctly.

## Architecture and language responsibilities

### Julia — primary

Implement the Transformer, initialization, forward pass, loss, gradients/training loop, optimizer integration, checkpointing, tokenizer/data interfaces, evaluation, and later assistant orchestration.

### Python — supporting only

Use Python for corpus acquisition/inspection, dataset conversion, and selected external evaluation utilities. It must not become the main model implementation.

### C++ — optional

Only add C++ kernels or native interfaces after profiling identifies a real bottleneck and a simpler Julia/CUDA.jl solution is insufficient.

## Training phases

1. **Implementation:** test a tiny configurable Transformer before scaling to 600M.
2. **Pretraining:** train from random initialization on a reviewed, licensed corpus using next-token prediction.
3. **Instruction tuning:** after pretraining, use a separate reviewed instruction dataset.
4. **Evaluation:** test language quality, coding, reasoning, factuality, safety, and regression behavior.
5. **Assistant services:** add retrieval, memory, tool permissions, authentication, and audit logging as separate application layers.

## Important reality checks

- The existing character-level bigram trainer is only a pipeline smoke test. It is not a Transformer and does not train the 600M model.
- A first reference Transformer and CPU training loop now exist on `implementation/600m-core`. They are correctness-oriented and must pass CI plus an end-to-end tiny training/checkpoint/resume/validation run before being treated as usable. GPU execution and 600M-scale performance are not implemented or verified yet.
- Do not claim Julia has been trained until forward/backward/update, checkpoint save/reload, and held-out validation all succeed.
- A 600M model trained from scratch will not initially match a mature, instruction-tuned commercial assistant.
- Do not provision paid cloud resources without checking price and obtaining explicit approval.
- Do not use unrelated production servers for model training.

## Training resources

See [docs/TRAINING_RESOURCES.md](docs/TRAINING_RESOURCES.md) for the Julia learning stack, GPU guides, data sources, training stages, and evaluation checklist. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for dataset terms and provenance requirements.

## Data governance

1. Record source URL, publisher, revision, collection date, license, terms, and content hashes.
2. Exclude private conversations, credentials, and personal files unless the exact use is explicitly approved.
3. Normalize, deduplicate, inspect quality and language balance, and filter secrets/personal data.
4. Split train/validation/test by source/document before chunking to avoid leakage.
5. Keep large corpora and checkpoints outside Git; commit manifests and small test fixtures only.

## Repository map

- `configs/cpu-600m.toml` — 600M target architecture and baseline settings.
- `configs/g5-600m.toml` — candidate GPU profile.
- `docs/TRAINING_RESOURCES.md` — curated training and learning resources.
- `docs/MODEL_STRATEGY.md` — model-growth strategy.
- `docs/TRAINING_READINESS.md` — implementation, hardware, data, and training gates.
- `docs/DATA_SOURCES.md` — dataset catalogue and governance.
- `scripts/train_bigram.jl` — tiny random-init smoke test only; not the target model.
- `scripts/generate_bigram.jl` — tiny baseline sampler only.
- `src/` — reference Transformer, tokenizer, corpus helpers, training loop, and checkpointing on the implementation branch.
- `scripts/prepare_corpus.jl` — deterministic document-level train/validation/test split and source manifest.
- `scripts/train.jl` — reference CPU training entry point.
- `scripts/evaluate.jl` — held-out next-token loss/perplexity.
- Qwen-related files — optional future experiment, not the current training path.


## Current implementation branch

The active implementation work is on [implementation/600m-core](https://github.com/shiya-dev/Julia/tree/implementation/600m-core), not merged into `main`.

The reference model includes rotary positional embeddings, causal attention, tied embeddings, AdamW, gradient clipping, and checkpoint serialization. The tokenizer is currently a whitespace baseline, and the model path is CPU-only. Do not use the 600M profile for a real run until GPU support, efficient attention/batching, tokenizer quality, memory measurement, and all CI/end-to-end gates are complete.

### Tiny CPU validation workflow

1. Install Julia 1.10 and instantiate the project:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```
2. Prepare a reviewed set of permitted text documents:
   ```bash
   julia scripts/prepare_corpus.jl data/raw data/prepared
   ```
3. Set `data_path` in `configs/dev-small.toml` to `data/prepared/train.txt`.
4. Run a tiny test:
   ```bash
   julia --project=. scripts/train.jl configs/dev-small.toml
   julia --project=. scripts/evaluate.jl checkpoints/dev/latest.jls data/prepared/validation.txt
   ```

The current training script is an early reference implementation. The command sequence is subject to CI and local end-to-end verification; it is not a 600M training recipe.
