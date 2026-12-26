# Julia Android companion

Status: a minimal Android project scaffold is committed. It provides local prompt/draft entry, Android's user-mediated share chooser, and local storage for non-sensitive preferences. It is not connected to Julia inference, terminal execution, accessibility services, Messenger, or Discord APIs.

## Build

Open the `android/` directory in Android Studio with:
- Android SDK Platform 35.
- JDK 17.
- Android Gradle Plugin 8.7.3 and its compatible Gradle 8.9+ runtime.

The Gradle Kotlin DSL project files are included. A Gradle wrapper is not included yet, so use Android Studio's compatible Gradle installation or a locally installed compatible Gradle. Build the `:app` debug variant. The app has not yet been built or tested on a physical device.

## Current behavior

- Enter a task or draft.
- Prepare an AI prompt or share a message draft.
- Android displays its chooser; the user selects the destination and completes any sending/submission inside that app.
- No silent sending, private-message scraping, notification reading, or account access.
- No special Android permissions are requested by this scaffold.
- Simple preferences are stored in SharedPreferences. They are not encrypted; save non-sensitive preferences only.

## Next implementation steps

1. Add an authenticated Julia inference client with explicit local/remote status.
2. Add a task planner and structured tool-call preview.
3. Add user-controlled memory view, edit, export, and delete screens.
4. Add app-launch intents for explicitly selected packages.
5. Add accessibility integration only as an optional user-enabled service with visible actions.
6. Add official/authorized messaging APIs where available; require user confirmation before sending.
7. Build and test on physical Android versions and record exact compatibility.

The Android app owns permissions and confirmation. Model output is only a proposal; it must never directly receive Android privileges.
