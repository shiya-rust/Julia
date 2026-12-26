# Julia Android companion

Status: a minimal Android project scaffold is committed. It provides local prompt/draft entry, Android's user-mediated share chooser, and Android Keystore-backed AES-GCM encryption for local preferences, with save/update, delete-by-key, export, and clear controls. It is not connected to Julia inference, terminal execution, accessibility services, Messenger, or Discord APIs.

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

## Next implementation steps

1. Add an authenticated Julia inference client with explicit local/remote status.
2. Add a task planner and structured tool-call preview.
3. Add a dedicated memory management screen and automated Android build/device tests.
4. Add app-launch intents for explicitly selected packages.
5. Add accessibility integration only as an optional user-enabled service with visible actions.
6. Add official/authorized messaging APIs where available; require user confirmation before sending.
7. Build and test on physical Android versions and record exact compatibility.

The Android app owns permissions and confirmation. Model output is only a proposal; it must never directly receive Android privileges.
