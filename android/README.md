# Julia Android companion — integration contract

Status: interface specification and scaffold only. This directory is not yet a buildable Android Studio project and has not been tested on a physical device.

## Responsibilities

The Android application owns:
- Runtime permission prompts and revocation.
- Local task preview and confirmation UI.
- User-visible status for local versus remote inference.
- Accessibility-service enablement only after the user explicitly enables it in Android Settings.
- Local memory view/edit/export/delete controls.
- Stop/cancel control for active tasks.

The model process never receives Android permissions directly. All device actions go through a narrow adapter owned by the Android app.

## Planned adapter operations

| Operation | Default policy |
|---|---|
| Launch an installed app by package chosen by user | Permissioned low-risk |
| Read a user-selected screen or shared text | Explicit user action |
| Create a message draft | Local reversible |
| Send a Messenger/Discord message | Show destination and exact text; confirm |
| Submit a prompt to another AI app | Show destination and exact prompt; confirm |
| Delete content or change security settings | Explicit confirmation; prefer native app UI |
| Terminal command | Allowlist only; no arbitrary shell |

Do not scrape private messages or bypass app protections. Prefer official APIs and user-selected sharing intents. App availability and API permissions vary by region and app version.

## Local/remote execution protocol

The Android app sends only the minimum context required to the configured inference endpoint. It must display when remote processing is active. The endpoint must use authenticated transport, short-lived credentials, request size limits, and no raw-content logging by default. Local-only mode must remain available where a compatible model fits.

## Build milestones

1. Create Android Studio project and Kotlin UI.
2. Add explicit permission and confirmation screens.
3. Implement app-launch and Android share-intent adapters.
4. Add accessibility adapter only for user-authorized, visible interactions.
5. Add authenticated Julia inference client.
6. Add persistent-memory controls and local encrypted storage if sensitive data is ever supported.
7. Test on named Android versions/devices; do not claim support before tests pass.

No Messenger/Discord private API reverse engineering, notification scraping, or unattended message sending is part of this design.
