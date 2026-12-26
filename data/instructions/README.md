# Julia instruction datasets

This directory contains small synthetic starter files:

- train.jsonl — command comprehension, planning, draft-only communication, clarification, AI prompt preparation, read-only terminal concepts, and prompt-injection resistance.
- validation.jsonl — held-out verification and memory-consent examples.

These examples are smoke tests, not enough data to produce a capable assistant.

Validate with:
    julia --project=. scripts/validate_instructions.jl data/instructions/train.jsonl

Follow the teaching curriculum and record schema. Keep train, validation, and test records separate. Do not commit large corpora, private chat exports, credentials, or personal phone data. The SFT pipeline trains only on assistant-content tokens; user/tool content is context, not a supervised target. The baseline whitespace tokenizer maps unseen words to the unknown token, so verify vocabulary coverage before training.
