# Julia AI

Julia is a from-scratch language-model project intended to become a portable, hardware-adaptive personal AI assistant.

## Product decisions
- Autonomy: hybrid. Safe, scoped actions may run independently; external communication and consequential actions require explicit confirmation.
- Execution: hybrid. Android owns local device interaction; compatible computers/cloud hosts may provide inference or training. Local inference remains an option when supported.
- Memory: persistent, editable, exportable, and user-controlled; separate from model weights.
- Portability: detect hardware, select only verified backends and compatible model artifacts, and fall back to CPU when possible.

See docs/ASSISTANT_BLUEPRINT.md, docs/HARDWARE_PORTABILITY.md, docs/AWS_1M_TRAINING.md, and android/README.md.

## Model roadmap
The agreed growth path is 1M → 600M → 1B → 1.5B → 2B parameters. The current target is a randomly initialized 1M decoder-only Transformer for pipeline experiments. Larger stages require the preceding stage's training, checkpoint, resume, and held-out evaluation gates to pass. Julia is the primary implementation language; Python is supporting-only.

## Implemented foundations on this branch
- Reference CPU Transformer with differentiable rotary embeddings, deterministic initialization, tied/untied output embeddings, next-token training, checkpointing, evaluation, and a small autoregressive sampler / checkpoint chat CLI (`scripts/chat.jl`).
- JSONL instruction-record validation and assistant-only masked target-window generation.
- Supervised instruction fine-tuning loop with a separate optimizer stage and checkpoints.
- Persistent Julia-side TOML memory CRUD with atomic writes, private Unix file permissions, and credential-like key rejection; this file is not encrypted.
- Android local preferences use AES-GCM encryption with an Android Keystore key, including best-effort migration from legacy plaintext preferences.
- Tool risk classification, permission/confirmation decision gate, and per-tool allowed/required argument-name validation.
- Conservative CPU capability probe and tied/untied-aware model-memory estimate.
- Minimal Android Studio project shell that prepares prompts, shares drafts through Android's chooser, and provides encrypted local preference save/update/delete/export/clear controls.
- 25 Julia-authored synthetic training and 11 held-out validation safety/agent-behavior examples.
- A provenance-aware importer for a separately licensed Filipino/English instruction seed, with quality filters, deduplication, language metadata, train/validation/test separation, and an import report.

The completed CI run on 2026-12-26 passed 33 Julia foundation tests, 18 instruction/SFT tests, 49 memory/policy/runtime tests, and 8 Julia-1M configuration/gradient tests; the Android debug APK also compiled successfully. The training CLI now writes a verified checkpoint manifest, and a standalone CPU inference CLI validates that manifest and checks a conservative memory estimate before generation. CI now exercises training, manifest verification, held-out evaluation, one-shot inference, and interactive chat; the updated run must pass before these paths are considered smoke-tested. Physical-device tests are not confirmed. The Android app does not connect to Julia inference or operate Messenger/Discord directly. GPU/mobile backends, quantization, and automatic accelerator selection remain unimplemented.

## Teaching data
See docs/TEACHING_CURRICULUM.md, docs/TEACHING_DATA_FORMAT.md, docs/INSTRUCTION_EVALUATION.md, docs/TOOL_PROTOCOL.md, schemas/instruction-record.schema.json, docs/TRAINING_READINESS.md, and docs/DATA_SOURCES.md.

Starter Julia-authored examples:
- data/instructions/train.jsonl
- data/instructions/validation.jsonl

External Filipino/English seed:
- Source and license notes: data/instructions/SOURCES.md
- Importer: scripts/import_instruction_corpus.py
- Run: `python -m pip install 'datasets>=3,<5' && python scripts/import_instruction_corpus.py --revision main`
- Output: `data/instructions/imported/{train,validation,test}.jsonl` and `import-report.json`
- For reproducible releases, pass an immutable Hugging Face dataset commit with `--revision`; `main` is mutable.

The importer keeps publisher quality-A, clean-contamination examples above a configurable judge-score threshold, preserves provenance, removes duplicates, and creates disjoint splits. The publisher describes the seed as AI-authored and heuristically scored; this is a bootstrap source, not independently human-reviewed production data. CI imports it and validates all splits before running Julia tests. The SFT loader validates records and trains only on assistant-content tokens. This is an early reference implementation, not a production-quality fine-tuner. The tokenizer uses word-level entries plus UTF-8 byte fallback in vocabularies of at least 264 tokens. It is not BPE/Unigram and byte fallback can increase sequence length; benchmark a production subword tokenizer before scaling.

## Important limitations
- A 1M model is a pipeline milestone, not a capable general-purpose assistant by itself.
- Runtime capability probing currently selects CPU only.
- The tool policy is a decision layer, not an OS sandbox or actual app executor.
- Julia-side persistent memory is plain TOML with restrictive file permissions, not encrypted; store only non-sensitive, user-approved information.
- The Android scaffold uses the share chooser; it does not read messages, send silently, or connect to model inference. Android local preferences are encrypted with Android Keystore, but should still be limited to non-sensitive preferences and are not a password manager.
- Do not claim Julia has been trained until training, checkpoint/resume, and held-out evaluation succeed.
- Do not provision paid cloud resources without budget review and explicit approval.

## Commands (not yet verified on target EC2)

Instantiate dependencies:
    julia --project=. -e 'using Pkg; Pkg.instantiate()'

Validate instruction data:
    julia --project=. scripts/validate_instructions.jl data/instructions/train.jsonl

Inspect CPU and memory estimate:
    julia --project=. scripts/runtime_info.jl configs/phone-1m.toml

Run the bounded development training smoke configuration (not the full Julia-1M run):
    julia --project=. scripts/train.jl configs/dev-small.toml

After a training run creates latest.jls and model-manifest.toml, run CPU inference:
    julia --project=. scripts/infer.jl checkpoints/dev/latest.jls checkpoints/dev/model-manifest.toml "Hello, Julia" 64 256

After a compatible base checkpoint exists, run a small instruction-tuning experiment:
    julia --project=. scripts/train_instructions.jl configs/dev-small.toml checkpoints/dev/latest.jls data/instructions/train.jsonl data/instructions/validation.jsonl

The checkpoint, tokenizer vocabulary, config, and sequence length must match. No installation or training is performed by these repository changes.

## Active branch
Current work is on data/instruction-corpus-v2 and has not been merged into main.
