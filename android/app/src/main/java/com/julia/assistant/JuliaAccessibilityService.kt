package com.julia.assistant

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityServiceInfo
import android.os.SystemClock
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject

/**
 * Optional read-only observer for Discord and Messenger.
 * It records no message text, contact names, screenshots, notifications, or credentials.
 * It publishes a bounded structural snapshot in process memory only. It performs no UI actions.
 */
class JuliaAccessibilityService : AccessibilityService() {
    private var lastCaptureAt = 0L

    override fun onServiceConnected() {
        serviceInfo = serviceInfo.apply {
            eventTypes = AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED or
                AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED
            feedbackType = AccessibilityServiceInfo.FEEDBACK_GENERIC
            notificationTimeout = 350
            flags = flags or AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS or
                AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS
            packageNames = ALLOWED_PACKAGES.toTypedArray()
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val packageId = event?.packageName?.toString() ?: return
        if (packageId !in ALLOWED_PACKAGES) return

        val now = SystemClock.elapsedRealtime()
        if (now - lastCaptureAt < CAPTURE_INTERVAL_MS) return
        lastCaptureAt = now

        val root = rootInActiveWindow ?: return
        try {
            val elements = JSONArray()
            collectInteractiveElements(root, 0, elements)
            val appLabel = try {
                packageManager.getApplicationLabel(
                    packageManager.getApplicationInfo(packageId, 0)
                ).toString()
            } catch (_: Exception) {
                packageId
            }

            val snapshot = JSONObject()
                .put("schema_version", 1)
                .put("observation_id", now.toString() + "-" + elements.length())
                .put("platform", "android")
                .put("foreground_app", JSONObject()
                    .put("app_id", packageId)
                    .put("app_label", appLabel))
                .put("screen", JSONObject()
                    .put("screen_type", classifyScreen(root, elements))
                    .put("summary", "Window " + (root.className ?: "unknown") +
                        "; " + elements.length() + " interactive controls. Screen type is a structural guess; text content is intentionally hidden."))
                .put("elements", elements)
                .put("redactions_applied", JSONArray()
                    .put("all_visible_message_text")
                    .put("contact_and_channel_names")
                    .put("password_and_credential_fields")
                    .put("screenshots_and_notifications"))

            DeviceObservationStore.publish(snapshot.toString(2), System.currentTimeMillis())
        } catch (_: Exception) {
            // A transient accessibility-tree failure must not crash the service.
        }
    }

    /**
     * Classifies only from static resource-ID names and coarse widget roles.
     * It never reads visible labels or message content. Unknown is preferred
     * over guessing when the available structure is inconclusive.
     */
    private fun classifyScreen(root: AccessibilityNodeInfo, elements: JSONArray): String {
        val labels = (0 until elements.length()).mapNotNull { index ->
            elements.optJSONObject(index)?.optString("label")?.lowercase()
        }
        val joined = labels.joinToString(" ")
        val rootName = root.className?.toString().orEmpty()

        fun has(vararg terms: String) = terms.any { term ->
            Regex("(^|[^a-z0-9])" + Regex.escape(term) + "([^a-z0-9]|$)")
                .containsMatchIn(joined)
        }

        return when {
            rootName.contains("Dialog", ignoreCase = true) -> "dialog"
            has("settings", "preferences", "setting") -> "settings"
            has("search", "search_bar", "search_field", "search_input") -> "search"
            has("thread", "thread_header", "replies") -> "thread"
            has("channel", "channel_list", "guild", "server_list") -> "channel"
            has("conversation", "chat", "message_list", "inbox_thread") -> "conversation"
            has("home", "inbox", "navigation") -> "home"
            has("form", "input_field", "text_input") -> "form"
            (0 until elements.length()).any {
                elements.optJSONObject(it)?.optBoolean("scrollable", false) == true
            } -> "list"
            else -> "unknown"
        }
    }

    private fun collectInteractiveElements(
        node: AccessibilityNodeInfo,
        depth: Int,
        output: JSONArray
    ) {
        if (depth > MAX_DEPTH || output.length() >= MAX_ELEMENTS) return
        if (!node.isVisibleToUser) return

        if (node.isClickable || node.isFocusable || node.isScrollable) {
            val className = node.className?.toString().orEmpty()
            val role = when {
                className.contains("Button", ignoreCase = true) -> "button"
                className.contains("EditText", ignoreCase = true) -> "text_field"
                className.contains("Tab", ignoreCase = true) -> "tab"
                className.contains("List", ignoreCase = true) ||
                    className.contains("RecyclerView", ignoreCase = true) -> "list"
                node.isScrollable -> "container"
                else -> "unknown"
            }
            val resourceLabel = node.viewIdResourceName
                ?.substringAfterLast("/")
                ?.takeIf { it.isNotBlank() }
                ?: role
            output.put(JSONObject()
                .put("handle", "e" + output.length())
                .put("role", role)
                .put("label", resourceLabel.take(MAX_LABEL_LENGTH))
                .put("enabled", node.isEnabled)
                .put("clickable", node.isClickable)
                .put("scrollable", node.isScrollable)
                .put("selected", node.isSelected)
                .put("sensitive", node.isPassword))
        }

        for (index in 0 until minOf(node.childCount, MAX_CHILDREN_PER_NODE)) {
            if (output.length() >= MAX_ELEMENTS) break
            val child = try { node.getChild(index) } catch (_: Exception) { null } ?: continue
            collectInteractiveElements(child, depth + 1, output)
        }
    }

    override fun onInterrupt() = Unit

    companion object {
        private val ALLOWED_PACKAGES = setOf("com.discord", "com.facebook.orca")
        private const val CAPTURE_INTERVAL_MS = 350L
        private const val MAX_DEPTH = 8
        private const val MAX_ELEMENTS = 80
        private const val MAX_CHILDREN_PER_NODE = 30
        private const val MAX_LABEL_LENGTH = 80
    }
}
