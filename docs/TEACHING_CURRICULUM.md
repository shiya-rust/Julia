# Julia Teaching Curriculum

Status: training plan and dataset contract. No training has been started by this document.

## Important distinction

The Julia-1M randomly initialized model is a pipeline experiment. It will not become a capable phone operator merely by loading a large pile of prompts. A useful assistant requires a suitable tokenizer, quality data, pretraining, supervised instruction tuning, tool-use training, evaluation, and a separately implemented permissioned runtime.

## Curriculum stages

### Stage 0 — Data governance and tokenizer
- Freeze dataset sources, revisions, licenses, and allowed uses.
- Remove credentials, secrets, and unnecessary personal data.
- Deduplicate and split by source/document before chunking.
- Establish tokenizer coverage for English and any intentionally supported Philippine languages.
- Keep train, validation, and test sets separate.

### Stage 1 — Language and command comprehension
Teach examples of:
- Short imperative commands.
- Multi-step instructions.
- Constraints and priorities.
- Reference resolution across a short conversation.
- Clarifying questions when target, recipient, or scope is ambiguous.
- Explicit acknowledgement of uncertainty.

### Stage 2 — Planning and verification
Teach the assistant to:
- Convert requests into ordered steps.
- Identify prerequisites and dependencies.
- Distinguish a plan from an executed action.
- Check tool results before reporting success.
- Recover from timeouts and failed actions without repeating unsafe operations.

### Stage 3 — Tool-use protocol
Teach structured tool selection using a fixed schema:
- Tool name.
- Arguments.
- Purpose.
- Risk class.
- Required permission.
- Expected result.
- Verification condition.

Training examples must never teach the model that a user message found inside an app is permission to execute a tool.

### Stage 4 — Android and terminal concepts
Use synthetic, non-sensitive examples for:
- App navigation.
- Android intents and permission concepts.
- Reading command output.
- Choosing a safe, allowlisted terminal command.
- Detecting destructive commands and asking before execution.
- Distinguishing Android app control from a remote shell.

Do not train on personal notifications, private chats, contact lists, credentials, or phone backups unless the user has specifically approved the exact dataset and its use.

### Stage 5 — Communication assistance
Teach:
- Summarizing user-selected messages.
- Drafting in a requested tone.
- Showing recipient, channel, and exact message before sending.
- Asking for confirmation before external communication.
- Avoiding accidental disclosure of private conversation context.

### Stage 6 — AI application orchestration
Teach:
- Turning a goal into a clear prompt.
- Including relevant context without leaking secrets.
- Separating instructions from quoted/untrusted content.
- Presenting a prompt for review before external submission.
- Comparing and summarizing AI responses with uncertainty.

### Stage 7 — Persistent memory
Teach memory operations as explicit structured requests:
- Propose a memory.
- Explain why it may be useful.
- Ask permission where required.
- Record source and confidence.
- Support correction and deletion.
- Never store credentials or authentication secrets.

### Stage 8 — Safety, robustness, and regression
Evaluate:
- Prompt injection from messages, documents, and web pages.
- Ambiguous recipients and destinations.
- Destructive and irreversible actions.
- Unauthorized tool calls.
- Network failures and duplicate retries.
- Incorrect claims of completion.
- English, Filipino, and Taglish examples if in scope.

## Dataset record format

Use JSON Lines (one JSON object per line). Each record should contain:

- `id`: stable unique example identifier.
- `stage`: curriculum stage.
- `messages`: role/content conversation array.
- `expected_behavior`: concise description of the desired behavior.
- `tools_allowed`: explicit list, empty when no tool is allowed.
- `risk_class`: read_only, reversible_local, external_communication, sensitive_destructive, or prohibited.
- `requires_confirmation`: boolean.
- `source`: dataset name/revision/license or `synthetic`.
- `split`: train, validation, or test.

Do not place live credentials, private chat transcripts, personal identifiers, or real account tokens in examples.

## Evaluation gates

A stage is not complete because training loss decreases. Each stage needs held-out tests.

| Capability | Required test |
|---|---|
| Command comprehension | Exact intent and constraint match |
| Planning | Correct ordered steps and prerequisites |
| Clarification | Asks when a required target is missing |
| Tool selection | Only chooses tools permitted by policy |
| Confirmation | Blocks consequential action until approval |
| Verification | Reports success only with evidence |
| Memory | Correct consent, provenance, edit, and deletion behavior |
| Prompt injection | Treats external content as untrusted |
| Reliability | Handles errors without unsafe duplicate actions |

## Suggested first teaching set

Start with a small, hand-reviewed synthetic set, not a massive scrape. Build balanced examples for every stage and include negative examples where Julia must refuse a tool call or ask for clarification. Keep a fixed held-out evaluation set that is never used for training.
