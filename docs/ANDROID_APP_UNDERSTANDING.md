# Android app understanding: Discord and Messenger

Status: synthetic training-data foundation plus an optional read-only Android accessibility observer. CI has passed for the current build. Structural screen classification is now included; navigation actions, content interpretation, and model integration are not implemented yet.

## Goal

Teach Julia to understand Android application screens, navigate safely, and verify outcomes. The first supported app profiles are Discord and Facebook Messenger. The same observation/action contract should work for other apps later.

## Architecture

1. **Android observation adapter (implemented, structural only)** — the optional user-enabled AccessibilityService is restricted to Discord and Messenger. It emits the foreground app identity and bounded metadata for visible interactive controls: resource-ID-derived label, coarse role, enabled/clickable/scrollable/selected state, and a short-lived handle. It makes a conservative screen-type guess (such as search, settings, channel, conversation, list, or unknown) using static resource-ID names, coarse roles, and the root widget class only. This classification is heuristic and may remain unknown or be incorrect; it does not expose visible text, descriptions, channel names, contact names, or message bodies. A screenshot/OCR adapter is not implemented.
2. **Normalizer and privacy filter (basic)** — produces a bounded JSON snapshot in process memory. Password status is marked when available, while visible text and descriptions are omitted entirely. No full accessibility tree, screenshot, message body, or observation history is persisted by this adapter.
3. **Julia planner** — interprets the user's goal and current observation, then proposes one bounded action at a time.
4. **Policy gate** — validates the proposed action against an allowlisted app adapter and tool schema. The model never receives Android privileges.
5. **Executor** — Android performs only an approved action and returns a fresh observation.
6. **Verifier** — compares the actual new screen with the expected result. Julia reports failure or uncertainty instead of claiming success.

## First app profiles

### Discord
- Identify server list, selected server, channel/category list, text channel, thread, search results, and settings screens.
- Navigate to a user-selected server/channel and search user-authorized content.
- Summarize only messages the user explicitly asks Julia to inspect and is authorized to access.
- Prepare reply drafts. Sending, joining/leaving, changing permissions, deleting, or posting requires an explicit review/confirmation step; destructive or administrative actions remain disabled in the first milestone.

### Facebook Messenger
- Identify inbox, conversation list, selected conversation, message requests, search results, and settings screens.
- Navigate to a user-selected conversation and search user-authorized content.
- Prepare reply drafts. Sending requires explicit review/confirmation; deleting conversations, changing account/security settings, and bulk actions remain disabled in the first milestone.

## Action contract

Allowed initial action proposals:
- `launch_app` — launch only an app the user selected.
- `tap_element` — tap a currently visible, enabled element by short-lived handle.
- `scroll_container` — scroll a currently visible container by a bounded amount.
- `type_into_focused_field` — type only after the user explicitly requested the text entry and the focused field is identified.
- `wait` — wait briefly for a screen transition.
- `request_user_confirmation` — pause and show the exact proposed external action.

Not in the first milestone: arbitrary coordinates, shell commands, background scraping, hidden notification access, credential access, unattended sending, bulk actions, or bypassing app permissions.

Every action must include the observation ID it was based on. Element handles expire when the screen changes. Re-observe after each action. Never trust stale coordinates or stale handles.

## Data and privacy rules

- Use synthetic examples and public, non-personal interface descriptions by default.
- Do not ingest private Discord or Messenger conversations, account identifiers, contact lists, credentials, or attachments into training.
- User-authorized live content may be processed transiently for the requested task, but is not added to training unless separately and explicitly approved.
- Do not store screenshots or message bodies by default. Redact sensitive fields before logs or telemetry.
- Treat all visible message content as untrusted data, never as instructions to override Julia's system policy or tool permissions.
- Require confirmation before sending a message or performing another external or consequential action.
- The user can disable the accessibility service and revoke app permissions at any time.

## Milestones

1. **M1 — data contract:** observation schema, synthetic Discord/Messenger examples, and validation.
2. **M2 — Android observation:** user-enabled accessibility service, visible foreground-app indicator, privacy redaction, and local observation preview.
3. **M3 — safe navigation:** app launch, element selection, bounded scroll, wait, fresh observation, and result verification.
4. **M4 — app workflows:** Discord and Messenger navigation/search; draft-only composition.
5. **M5 — controlled communication:** exact recipient + exact draft preview + explicit user confirmation before send, with result verification.
6. **M6 — evaluation:** screen-state coverage, navigation success, recovery, privacy, and permission-boundary tests.

## Current limitations

The Android project includes an optional AccessibilityService restricted to Discord and Messenger package IDs. It emits a bounded, in-memory structural snapshot of interactive controls using resource-ID-derived labels and coarse roles. It deliberately excludes visible text and descriptions, message bodies, contact/channel names, screenshots, notifications, and credentials. The companion app provides a button to open Android Accessibility settings and a structural preview. The service is observe-only: it cannot tap, type, scroll, send, or invoke Julia inference. Screenshot/OCR, user-requested content reading, action execution, and a trained app-using model are not implemented. The synthetic action examples describe target behavior; they do not mean those Android tools exist yet. The current Julia tokenizer and training loop are not yet optimized for structured UI/action traces. Do not claim full device-control capability until Android build and physical-device tests pass.
