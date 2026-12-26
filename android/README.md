# Julia Android companion

Status: a minimal Android Studio project scaffold is committed. It provides a local text-entry screen and Android's user-mediated share chooser for AI prompts or message drafts. It stores simple non-sensitive preferences in local Android SharedPreferences and supports deleting all saved preferences. It is not yet connected to Julia inference, a terminal, accessibility services, Messenger, or Discord APIs. Local preferences are not encrypted; do not store sensitive information. It has not been built or tested on a physical device.

## Build

Open the `android/` directory in Android Studio with Android SDK 35 and a compatible JDK/Gradle installation. Build the `:app` debug variant. No Gradle wrapper is committed yet.

## Current behavior

- Enter a task or draft.
- Prepare an AI prompt or share a message draft.
- Android displays its chooser; the user selects the destination and completes any sending/submission inside that app.
- No silent sending, private-message scraping, notification reading, or account access.
- No special Android permissions are requested by this scaffold.

## Next implementation steps

1. Add a Julia inference client with explicit local/remote status and authenticated transport.
2. Add a task planner and structured tool-call preview.
3. Add user-controlled persistent-memory screens.
4. Add app-launch intents for explicitly selected packages.
5. Add accessibility integration only as an optional user-enabled service with visible actions.
6. Add official/authorized messaging APIs where available; keep user confirmation before sending.
7. Test on physical Android versions and record exact compatibility.

The Android app owns permissions and confirmation. The language model must never directly receive Android privileges.
