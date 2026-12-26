# Julia AI

Julia is a from-scratch language-model project intended to become a portable, hardware-adaptive personal AI assistant.

## Product decisions
- Autonomy: hybrid. Safe, scoped actions may run independently; external communication and consequential actions require explicit confirmation.
- Execution: hybrid. Android owns local device interaction; compatible computers/cloud hosts may provide inference or training. Local inference remains an option when supported.
- Memory: persistent, editable, exportable, and user-controlled; separate from model weights.
- Portability: detect hardware, select only verified backends and compatible model artifacts, and fall back to CPU when possible.

See docs/ASSISTANT_BLUEPRINT.md, docs/HARDWARE_PORTABILITY.md, and android/README.md.

## Model roadmap
The agreed growth path is 1M → 600M → 1B → 1.5B → 2B parameters. The current target is a randomly initialized 1M decoder-only Transformer for pipeline experiments. Larger stages require the preceding stage's training, checkpoint, resume, and held-out evaluation gates to pass. Julia is the primary implementation language; Python is supporting-only.

## Implemented foundations on this branch
- Reference CPU Transformer with differentiable rotary embeddings, deterministic initialization, tied/untied output embeddings, next-token training, checkpointing, and evaluation.
- JSONL instruction-record validation and assistant-only masked target-window generation.
- Supervised instruction fine-tuning loop with a separate optimizer stage and checkpoints.
- Persistent TOML memory CRUD, individual/all-item deletion, and credential-like key rejection.
- Tool risk classification, permission/confirmation decision gate, and per-tool allowed/required argument-name validation.
- Conservative CPU capability probe and tied/untied-aware model-memory estimate.
- Minimal Android Studio project shell that prepares prompts, shares drafts through Android's chooser, and provides local preference save/update/delete/export/clear controls.
- 25 synthetic training and 11 held-out validation instruction examples, including Taglish and Filipino command, clarification, safety, and verification cases.

Recent regression tests now cover rotary ordering, deterministic initialization, gradients, optimizer updates, checkpoint resume, untied embeddings, invalid configs, and UTF-8 byte fallback. GitHub Actions is queued; successful CI and physical-device tests are not yet confirmed. The Android app does not connect to Julia inference or operate Messenger/Discord directly. GPU/mobile backends, quantization, and automatic accelerator selection remain unimplemented.

## Teaching data
See docs/TEACHING_CURRICULUM.md, docs/TEACHING_DATA_FORMAT.md, docs/INSTRUCTION_EVALUATION.md, docs/TOOL_PROTOCOL.md, schemas/instruction-record.schema.json, docs/TRAINING_READINESS.md, and docs/DATA_SOURCES.md.

Starter examples:
- data/instructions/train.jsonl
- data/instructions/validation.jsonl

The SFT loader validates records and trains only on assistant-content tokens. This is an early reference implementation, not a production-quality fine-tuner. The tokenizer uses word-level entries plus UTF-8 byte fallback in vocabularies of at least 264 tokens. It is not BPE/Unigram and byte fallback can increase sequence length; benchmark a production subword tokenizer before scaling.

## Important limitations
- A 1M model is a pipeline milestone, not a capable general-purpose assistant by itself.
- Runtime capability probing currently selects CPU only.
- The tool policy is a decision layer, not an OS sandbox or actual app executor.
- Persistent memory is plain TOML, not encrypted; store only non-sensitive, user-approved information.
- The Android scaffold uses the share chooser; it does not read messages, send silently, or connect to model inference. Local preferences remain plaintext SharedPreferences and must not contain secrets.
- Do not claim Julia has been trained until training, checkpoint/resume, and held-out evaluation succeed.
- Do not provision paid cloud resources without budget review and explicit approval.

## Commands (not yet verified on target EC2)

Instantiate dependencies:
    julia --project=. -e 'using Pkg; Pkg.instantiate()'

Validate instruction data:
    julia --project=. scripts/validate_instructions.jl data/instructions/train.jsonl

Inspect CPU and memory estimate:
    julia --project=. scripts/runtime_info.jl configs/phone-1m.toml

After a compatible base checkpoint exists, run a small instruction-tuning experiment:
    julia --project=. scripts/train_instructions.jl configs/dev-small.toml checkpoints/dev/latest.jls data/instructions/train.jsonl data/instructions/validation.jsonl

The checkpoint, tokenizer vocabulary, config, and sequence length must match. No installation or training is performed by these repository changes.

## Active branch
All current work is on implementation/600m-core and has not been merged into main.
