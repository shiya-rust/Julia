# Julia AI

Julia is a from-scratch language-model project whose goal is to become a portable, hardware-adaptive personal AI assistant.

## Product decisions

- **Autonomy:** hybrid. Safe, scoped actions may run independently; external communication and consequential actions require explicit confirmation.
- **Execution:** hybrid. Android owns local device interaction; compatible computers/cloud hosts may provide inference or training. Local inference remains an option when supported.
- **Memory:** persistent, editable, exportable, and user-controlled; separate from model weights.
- **Portability:** detect hardware, select only verified backends and compatible model artifacts, and fall back to CPU when possible.

See [the assistant architecture](docs/ASSISTANT_BLUEPRINT.md) and [hardware portability specification](docs/HARDWARE_PORTABILITY.md).

## Model roadmap

The agreed growth path is **1M → 600M → 1B → 1.5B → 2B parameters**.

- **Current target:** Julia-1M, a randomly initialized decoder-only Transformer for pipeline experiments.
- **Next milestone:** Julia-600M, only after the 1M model passes forward/backward, checkpoint, resume, and held-out evaluation gates.
- **Later milestones:** 1B, 1.5B, then 2B, only after the preceding model passes training and evaluation gates.
- **No pretrained model weights** are used in the current plan.
- **Julia is the primary implementation language.** Python is limited to supporting data utilities; C++ is optional only for measured bottlenecks.

The Qwen3-8B experiment is deferred and is not part of the active training path.

## Current 1M model configuration

See `configs/phone-1m.toml` and [Julia-1M phone prototype](docs/PHONE_1M.md).

- Decoder-only Transformer with 2,688-token vocabulary, hidden size 128, 4 layers, 4 attention heads, and 384-wide GELU MLP.
- Tied token/output embeddings; random initialization and next-token prediction.
- Expected parameter count from the current implementation: 1,003,648 (verify using the runtime's `parameter_count` output).
- CPU-first profile intended for small experiments; not a production assistant.

The 600M profile remains a later target and must not be trained until the small model and optimized runtime pass their gates.

## How we will grow Julia

1. **1M:** validate the complete training pipeline, including loss updates, checkpoint save/reload, resume, and held-out evaluation.
2. **Portable inference:** establish versioned model artifacts, runtime capability detection, CPU fallback, and backend compatibility tests.
3. **Assistant foundation:** implement the permissioned tool protocol, persistent user-controlled memory, task planning, and result verification.
4. **Android integration:** implement a phone-side app/bridge with explicit permissions and confirmation screens.
5. **Instruction tuning:** use reviewed, licensed instruction data with held-out tests for command comprehension, planning, tool use, and safety.
6. **600M and beyond:** scale only after the earlier gates pass and hardware/budget are reviewed.

Changing hidden size or layer count does not automatically preserve what the smaller model learned. Each expansion must be tested against the previous model. If a safe weight-transfer method cannot be validated, train the larger stage independently.

## Architecture and language responsibilities

### Julia — primary
Implement the Transformer, initialization, forward pass, loss, gradients/training loop, optimizer integration, checkpointing, tokenizer/data interfaces, evaluation, and later assistant orchestration.

### Python — supporting only
Use Python for corpus acquisition/inspection, dataset conversion, and selected external evaluation utilities. It must not become the main model implementation.

### C++ — optional
Only add C++ kernels or native interfaces after profiling identifies a real bottleneck and a simpler Julia/CUDA.jl solution is insufficient.

## Assistant architecture

The model is not the whole assistant. The planned layers are:

- **Model:** weights, tokenizer, language generation.
- **Runtime:** hardware detection, model loading, precision and backend selection.
- **Orchestration:** task planning, structured tool calls, and verification.
- **Adapters:** Android, isolated terminal, authorized messaging, and AI-app workflows.
- **Memory:** persistent, editable, user-controlled information kept separate from model weights.
- **Safety/audit:** scoped permissions, confirmations, logs that avoid secrets, cancellation, and prompt-injection defenses.

External content such as messages and documents is untrusted input, not authorization. Julia must not send, delete, purchase, or change sensitive settings merely because model output suggests it.

## Teaching and data

See:
- [Teaching curriculum](docs/TEACHING_CURRICULUM.md)
- [Instruction record format](docs/TEACHING_DATA_FORMAT.md)
- [Instruction JSON Schema](schemas/instruction-record.schema.json)
- [Instruction dataset directory](data/instructions/README.md)
- [Training resources](docs/TRAINING_RESOURCES.md)
- [Data source catalogue](docs/DATA_SOURCES.md)

The instruction-tuning dataset is a separate stage after a working base model. The current training script does **not** yet consume the new instruction JSONL schema or perform supervised fine-tuning. Start with small, synthetic, reviewed examples. Keep private messages, credentials, personal phone data, and unapproved conversations out of training.

## Important reality checks

- The existing character-level bigram trainer is only a pipeline smoke test. It is not a Transformer and does not train the 600M model.
- A first reference Transformer and CPU training loop exist on `implementation/600m-core`. They are correctness-oriented and must pass CI plus end-to-end tiny training/checkpoint/resume/validation tests before being treated as usable.
- GPU execution, mobile execution, automatic backend selection, quantization, Android control, messaging adapters, persistent memory service, and production tool orchestration are not yet implemented or verified.
- Do not claim Julia has been trained until forward/backward/update, checkpoint save/reload, and held-out validation all succeed.
- A 1M model is a pipeline milestone, not a capable general-purpose assistant by itself.
- Do not provision paid cloud resources without checking price and obtaining explicit approval.
- Do not use unrelated production servers for model training.

## Repository map

- `configs/phone-1m.toml` — 1M CPU experiment profile.
- `configs/dev-small.toml` — tiny CPU correctness profile.
- `docs/ASSISTANT_BLUEPRINT.md` — product and tool architecture.
- `docs/HARDWARE_PORTABILITY.md` — hardware-adaptive runtime design.
- `docs/TEACHING_CURRICULUM.md` — staged assistant teaching plan.
- `docs/TEACHING_DATA_FORMAT.md` — instruction dataset contract.
- `schemas/instruction-record.schema.json` — JSON Schema for instruction examples.
- `data/instructions/README.md` — instruction data handling rules.
- `docs/TRAINING_READINESS.md` — implementation, hardware, data, and training gates.
- `docs/DATA_SOURCES.md` — dataset catalogue and governance.
- `scripts/prepare_corpus.jl` — deterministic document-level train/validation/test split.
- `scripts/train.jl` — early reference CPU training entry point.
- `scripts/evaluate.jl` — held-out next-token loss/perplexity.
- `src/` — reference Transformer, tokenizer, corpus helpers, training loop, and checkpointing.

## Active implementation branch

The active implementation work is on [implementation/600m-core](https://github.com/shiya-dev/Julia/tree/implementation/600m-core), not merged into `main`.

### Tiny CPU validation workflow

1. Install Julia 1.10 and instantiate the project:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```
2. Prepare a reviewed set of permitted text documents:
   ```bash
   julia scripts/prepare_corpus.jl data/raw data/prepared
   ```
3. Run a tiny test:
   ```bash
   julia --project=. scripts/train.jl configs/dev-small.toml
   julia --project=. scripts/evaluate.jl checkpoints/dev/latest.jls data/prepared/validation.txt
   ```

These commands are not yet verified on the target EC2. No installation or training is being performed as part of this repository documentation update.
