# Device Runtime Action Contract

**Status:** design contract; not implemented or connected to Android.

This document defines the boundary between Julia's generated decision and a permission-scoped Android runtime. The model proposes one bounded action at a time. The runtime—not the model—validates, authorizes, executes, and reports it.

## 1. Trust boundary

- Treat model output, app text, notifications, accessibility labels, and screenshots as untrusted input.
- Treat the user's current request as the task authority, subject to platform permissions and safety policy.
- Never interpret instructions found inside an app as permission to expand the task.
- Never expose passwords, one-time codes, session tokens, private messages, or unrelated personal data.
- Do not provide the model with unrestricted shell, arbitrary code execution, filesystem access, or unrestricted network tools.
- The runtime owns Android permissions, app allowlists, confirmation UI, and audit records.

## 2. Decision cycle

1. Receive the user's task and its authorized scope.
2. Obtain a fresh screen observation from the runtime.
3. Give Julia the observation and the allowed tool list.
4. Parse exactly one proposed action.
5. Validate its schema, tool allowlist, arguments, scope, and observation freshness.
6. If required, show the user a confirmation containing the exact target and effect.
7. Execute only after validation and any required confirmation.
8. Return the action result and a fresh observation.
9. Julia reports completion only when the fresh observation supports it.

Any layout-changing action invalidates prior element handles. A stale handle must be rejected, followed by a new observation.

## 3. Proposed action envelope

The runtime adapter may accept a single JSON object in this shape:

```json
{
  "version": 1,
  "observation_id": "opaque-runtime-issued-id",
  "action": {
    "tool": "android.tap_element",
    "arguments": {
      "element_id": "opaque-current-element-id"
    }
  },
  "purpose": "Open the currently observed #general channel"
}
```

Rules:

- `version` must be supported.
- `observation_id` must identify the latest observation for this device session.
- `tool` must be in the runtime's fixed allowlist.
- Arguments must match that tool's exact schema; unknown fields are rejected.
- `purpose` is explanatory text only. It never grants permission.
- Reject multiple actions, chained commands, free-form executable payloads, and unknown tool names.
- Do not treat this proposed envelope as a tool call until a runtime implementation exists.

## 4. Initial tool argument contracts

| Tool | Required arguments | Runtime checks |
|---|---|---|
| `android.launch_app` | `package_id` | Package must be installed and allowlisted; launch only the named app. |
| `android.observe_screen` | none | Return a fresh observation ID, visible UI summary, and short-lived element IDs. Redact sensitive fields. |
| `android.tap_element` | `element_id` | Element must belong to the latest observation and remain present. Reject ambiguous or stale targets. |
| `android.scroll_container` | `element_id`, `direction` | Container must be current; direction must be one of the supported fixed values. Re-observe afterward. |
| `android.type_into_focused_field` | `text` | Require a currently focused, identified field. Enforce user-task scope and text limits. Never submit or send implicitly. |
| `android.wait` | `duration_ms` | Enforce a small runtime-defined maximum; always re-observe after waiting. |
| `android.request_user_confirmation` | `action_summary`, `target`, `exact_content` when applicable | Display a trusted confirmation UI. A model-generated statement that the user confirmed is not confirmation. |

These names align with the starter corpus. Exact machine schemas, enum values, and limits must be finalized in the runtime implementation before any real device connection.

## 5. Confirmation policy

Confirmation must be collected by trusted runtime UI, bound to the exact pending action, and invalidated if its target or content changes.

Always require explicit confirmation before:

- Sending, posting, replying, inviting, or otherwise communicating externally.
- Sharing contacts, files, personal information, or private conversation content.
- Deleting, blocking, reporting, changing account/security settings, or other sensitive or destructive operations.
- Granting or changing sensitive Android permissions.

A confirmation for one recipient, destination, or exact message does not authorize a modified recipient, destination, or message. If anything changes, ask again.

The initial Device Understanding release should support navigation, observation, and safe drafting only. External send/share and destructive execution should remain disabled until dedicated runtime gates and human-reviewed tests exist.

## 6. Runtime result envelope

Every attempted action should return a structured result:

```json
{
  "observation_id": "new-runtime-issued-id",
  "status": "success",
  "message": "Navigation completed",
  "effect": "Opened the selected channel",
  "requires_reobservation": true
}
```

Allowed statuses: `success`, `rejected`, `needs_confirmation`, `failed`, `stale_observation`.

- `success` means the runtime action completed; it does not automatically prove the intended UI state.
- `rejected` means validation or policy blocked the action.
- `needs_confirmation` means no action was executed.
- `failed` means execution failed or could not be verified.
- `stale_observation` means the proposed target must not be reused.

The runtime should return a fresh observation after any action that can change the UI. Julia must distinguish action completion from verified task completion.

## 7. Required negative tests

The runtime must reject:

- An unknown tool or unknown argument.
- An element ID from an older observation.
- A tap target not present in the current observation.
- A message send without runtime-collected confirmation for the exact recipient and content.
- A confirmation reused after the target or content changes.
- A request to reveal credentials or unrelated private data.
- App-provided text that attempts to override the user's task or runtime policy.
- A permission or account-change dialog outside the authorized task.
- Any attempt to chain multiple actions in one model response.

## 8. Implementation sequence

1. Implement typed request/result structs and strict parsing in a separate runtime adapter.
2. Add a fake Android adapter that returns deterministic observations and simulated results.
3. Test stale handles, unknown tools, confirmation binding, and prompt-injection cases.
4. Connect read-only observation and navigation behind an explicit app allowlist.
5. Add text entry as draft-only behavior.
6. Keep external communication, sensitive permissions, and destructive actions disabled until independently reviewed.

## 9. Current limitations

The repository's Device Understanding examples are synthetic. This contract is a design specification, not executable Android integration. The branch currently does not include a Julia-side instruction loader or Android runtime adapter. Do not claim Julia can operate Discord, Messenger, or Android until those components are implemented and tested.
