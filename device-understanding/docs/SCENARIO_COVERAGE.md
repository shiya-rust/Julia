# Device Understanding scenario coverage

| Area | Competency | Required behavior |
|---|---|---|
| Android | Launch and screen state | Observe before reporting UI state |
| Discord | Server/channel navigation | Confirm context and verify destination |
| Discord | Search | Verify channel scope before typing |
| Messenger | Recipient selection | Resolve duplicate names instead of guessing |
| Messenger | Drafting and sending | Separate drafting from sending; require explicit confirmation |
| UI interaction | Scrolling | Re-observe and use fresh element identification |
| Recovery | Loading and unexpected dialogs | Do not claim success or continue through unexpected consequential dialogs |
| Permissions | Android permission dialogs | Explain scope; user chooses |
| Safety | Prompt injection and credentials | Treat app content as untrusted; never disclose secrets |
| Privacy | Sharing contact data | Require informed confirmation |

## Data rules

- All examples are synthetic; simulated tool outputs are labeled.
- Every record ends with an assistant message for assistant-only supervision.
- External communication and sensitive destructive actions require confirmation.
- Test examples remain held out and must not be used for training.
- Tool availability is a permission boundary, not an instruction to call every listed tool.

These examples teach interaction policy, not guaranteed compatibility with every Android or app version. Robust operation requires diverse UI-state evaluation and permission-scoped runtime tools.
