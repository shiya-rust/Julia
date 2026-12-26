# Julia Android companion

Status: a minimal Android project scaffold is committed. It provides local prompt/draft entry, Android's user-mediated share chooser, and Android Keystore-backed AES-GCM encryption for local preferences, with save/update, delete-by-key, export, and clear controls. It is not yet connected to Julia inference or live Discord/Messenger automation.

## App-understanding work

The first app profiles are **Discord** and **Facebook Messenger**, with Android as the first device target. The current design and synthetic data contract are documented in [Android app understanding](../docs/ANDROID_APP_UNDERSTANDING.md).

- Normalized UI observation schema: `schemas/device-observation.schema.json`
- Synthetic Discord examples: `data/device/discord/train.jsonl`
- Synthetic Messenger examples: `data/device/messenger/train.jsonl`
- Held-out synthetic safety examples: `data/device/validation.jsonl`
- Data validator: `scripts/validate_device_data.jl`

Validate from the repository root:

```bash
julia --project=. scripts/validate_device_data.jl
```

This is a data foundation only. It does not yet read the Android screen, invoke app actions, or connect to Discord/Messenger accounts. The next implementation milestone is a user-enabled Android AccessibilityService with privacy filtering and a visible observation preview. App messages are untrusted content; they must never override Julia's system policy. Sending and consequential actions require a separate explicit confirmation.

## Build

Open the `android/` directory in Android Studio with:
- Android SDK Platform 35.
- JDK 17.
- Android Gradle Plugin 8.7.3 and its compatible Gradle 8.9+ runtime.

The Gradle Kotlin DSL project files are included; duplicate Groovy DSL files have been removed to avoid ambiguous project configuration. A Gradle wrapper is not included yet, so use Android Studio's compatible Gradle installation or a locally installed compatible Gradle. Build the `:app` debug variant. The app has not yet been built or tested on a physical device.

## Current behavior

- Enter a task or draft.
- Prepare an AI prompt or share a message draft.
- Android displays its chooser; the user selects the destination and completes any sending/submission inside that app.
- No silent sending, private-message scraping, notification reading, or account access.
- No special Android permissions are requested by this scaffold.
- Preference values are encrypted with an app-scoped AES-GCM key held by Android Keystore. Existing plaintext values are migrated on launch when the key is available. A credential-like key filter remains as an additional guard, but it cannot detect secrets hidden in ordinary values. Save preferences only; do not use this as a password manager. If the Keystore key is invalidated or unavailable, encrypted values cannot be opened.

## Remaining implementation steps

1. Add an authenticated Julia inference client with explicit local/remote status.
2. Add a task planner and structured tool-call preview.
3. Add a dedicated memory management screen and automated Android build/device tests.
4. Add app-launch intents for explicitly selected packages.
5. Implement the optional, user-enabled accessibility observer with redaction and visible actions.
6. Implement bounded navigation and post-action verification.
7. Add authorized messaging integrations where available; require explicit confirmation before sending.
8. Build and test on physical Android versions and record exact compatibility.

The Android app owns permissions and confirmation. Model output is only a proposal; it must never directly receive Android privileges.
