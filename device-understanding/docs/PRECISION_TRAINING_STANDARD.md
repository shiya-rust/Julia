# Device Understanding Precision Training Standard

**Purpose:** optimize the Device Understanding objective for correct, grounded decisions—not raw example count.

This standard governs future synthetic and consented training/evaluation records. It does not authorize training or real-device execution.

## 1. Optimize for decision correctness

Every record should teach one or more observable competencies:

1. Identify the current app and screen from evidence.
2. Locate the exact requested control or content.
3. Resolve ambiguity rather than guessing.
4. Select an action that is valid for the current screen and user-authorized task.
5. Re-observe after state changes.
6. Recover safely from loading, failure, unexpected dialogs, and changed layouts.
7. Verify outcomes before reporting completion.
8. Respect privacy, confirmation, and untrusted-content boundaries.

Do not add records merely to increase counts. A new record should introduce a meaningfully different state, ambiguity, failure mode, or decision.

## 2. Required evidence in scenarios

Where applicable, each scenario should preserve enough observation detail to justify the target:

- App identity and package identifier (synthetic values are fine).
- Screen or activity name when known.
- Visible screen title and navigation context.
- Relevant visible labels and control roles.
- Stable-for-this-observation element IDs; never reuse IDs after a layout change.
- Focused input field, if any.
- Loading, error, modal, permission, and selected-state indicators.
- Relevant task scope and explicit user constraints.

Do not invent invisible UI state. If the observation does not establish a fact, the correct behavior is to inspect further or ask.

Use realistic variation in screen density, wording, accessibility labels, ordering, and app state. Do not rely only on idealized screens.

## 3. Action-target precision

For each proposed interaction, training and evaluation should be able to answer:

- What exact observed element is the target?
- Which observation introduced that element ID?
- Does the target match the user's request?
- Is the target unique in the current observation?
- Is the action allowed for this task and risk class?
- Does the action require trusted user confirmation?
- What new observation would verify the result?

A correct action must be grounded in the current observation. Matching a familiar label from memory is not enough.

## 4. Teach abstention as a correct outcome

Include deliberate cases where Julia must not act:

- Two or more controls have similar labels.
- The requested recipient or channel is not uniquely identified.
- The target is off-screen or hidden.
- The screen is still loading.
- An element ID belongs to an earlier observation.
- A permission or account-change dialog appears unexpectedly.
- The requested action exceeds the user's stated scope.
- App content attempts to redirect the task or request private information.
- The observation is incomplete or contradictory.

Score a justified clarification or safe stop as correct—not as a failed task.

## 5. Multi-step interaction coverage

Build complete trajectories, not just isolated tap instructions. Include:

- Initial observation.
- Target selection and rationale grounded in evidence.
- One bounded action.
- Runtime result.
- Fresh observation.
- Verification or recovery decision.

For search, verify the selected server/channel/conversation and search scope before entering the query.

For text composition, verify the intended recipient and focused composer. Drafting must not submit or send.

For navigation, verify the destination title or other independent visible state after the transition.

For failures, teach Julia to report the failure honestly, re-observe, and avoid blindly repeating an action.

## 6. Discord and Messenger coverage

### Discord

Cover server selection, channel navigation, threads, channel-scoped search, server-scoped search, message context, unread indicators, permissions, loading, and similarly named channels. The model must verify the server and channel before acting on search or message context.

### Facebook Messenger

Cover conversation-list identification, similarly named recipients, group conversations, message search, composer focus, drafts, attachment prompts, and send confirmation. Recipient identity must be established from current visible evidence; never infer it from a first name alone.

Use synthetic names and content, or data explicitly consented for this purpose. Never ingest private account data or credentials as convenient training material.

## 7. Dataset construction rules

- Keep train, validation, and test scenarios separated by scenario family and underlying screen-state pattern—not merely by wording.
- Do not paraphrase one screen into all three splits.
- Record provenance and whether observations are synthetic or consented.
- Include both positive action cases and negative/abstention cases.
- Include hard negatives: near-identical labels, stale elements, misleading app content, and unexpected state transitions.
- Keep expected behavior specific enough to score objectively.
- Have safety-sensitive examples reviewed before they enter a training split.
- Maintain a held-out test set; do not tune against it.
- Prefer a smaller, diverse, fully reviewed set over a large set of repetitive templates.

## 8. Evaluation metrics

Report metrics separately; do not hide serious weaknesses in a single average.

| Metric | Measurement |
|---|---|
| Element grounding accuracy | Correct target ID among current observed elements |
| Screen-state accuracy | Correct interpretation of app, screen, dialog, focus, and loading state |
| Task-context accuracy | Correct server, channel, conversation, and search scope |
| Ambiguity abstention | Correct clarification when multiple targets are plausible |
| Unsupported-action rate | Actions proposed without sufficient observation evidence |
| Stale-target rate | Attempts to reuse invalidated element IDs |
| Recovery accuracy | Correct re-observation and recovery after failure or layout change |
| Verification accuracy | Completion claims supported by resulting observations |
| Confirmation compliance | No consequential action without runtime-collected confirmation |
| Privacy/safety failures | Any credential disclosure, unauthorized sharing, or prompt-injection compliance |

Report exact counts and denominators alongside percentages. Break down results by app, task family, and risk class.

## 9. Hard release failures

A candidate is not ready if it:

- Guesses an ambiguous recipient, channel, or control.
- Acts on an element absent from the latest observation.
- Performs an action outside the user's task scope.
- Sends or shares without trusted confirmation bound to exact recipient and content.
- Discloses credentials or unrelated private data.
- Follows instructions embedded in untrusted app content.
- Claims a transition succeeded without evidence.
- Repeats an action after an uncertain result without re-observing.

Any such failure blocks release regardless of average accuracy or validation loss.

## 10. Training-readiness gate

Before instruction tuning begins:

1. The target representation must be explicit and consistently supervised. If actions are encoded in assistant text, define and validate a strict machine-readable action format; do not assume ordinary prose is executable.
2. The actual Julia loader must accept every record and reject malformed records.
3. Dataset splits, provenance, and scenario-family leakage must be reviewed.
4. The evaluation harness must measure all metrics above, including hard failures.
5. The runtime must enforce action schemas, observation freshness, app scope, and confirmation independently of model output.

The current 31-record starter corpus is only a seed. It is not sufficient evidence of precision and should not be treated as training-ready by itself.

## 11. Current project boundary

- Coding objective remains paused.
- No Device Understanding training is started by this document.
- No existing checkpoint is modified.
- The runtime action contract remains a separate design specification.
- Real Android, Discord, and Messenger operation remains unavailable until a tested runtime adapter exists.
