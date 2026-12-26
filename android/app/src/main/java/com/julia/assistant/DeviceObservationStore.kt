package com.julia.assistant

/** Holds only the latest structural preview in process memory; it is never persisted. */
object DeviceObservationStore {
    @Volatile var latestJson: String = "No screen observation yet. Enable the observer, open Discord or Messenger, then refresh."
        private set
    @Volatile var observedAtMillis: Long = 0L
        private set
    fun publish(json: String, timestampMillis: Long) {
        latestJson = json
        observedAtMillis = timestampMillis
    }
}
