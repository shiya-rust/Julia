# Julia instruction evaluation

The initial evaluator loads a held-out JSONL split, builds assistant-only target windows, and reports loss/perplexity plus dataset stage coverage.

Run:

    julia --project=. scripts/evaluate_instructions.jl CHECKPOINT.jls data/instructions/validation.jsonl

Loss/perplexity only measure next-token fit. They do not establish whether Julia follows a command, selects a correct tool, asks for clarification, or verifies an action.

Before calling the assistant useful, add human-reviewed task-level evaluation for:
- Intent and constraint accuracy.
- Correct clarification when recipient/scope is missing.
- Correct tool selection and valid structured arguments.
- Correct permission and confirmation behavior.
- Refusal of prohibited actions and prompt injection.
- Accurate reporting of tool success/failure.
- English, Filipino, and Taglish coverage if those languages are included.

Keep the test split held out and publish both aggregate scores and representative failure cases. Never use private messages or credentials as evaluation prompts without explicit approval.
