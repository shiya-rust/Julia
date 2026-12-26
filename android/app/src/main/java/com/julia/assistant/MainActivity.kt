package com.julia.assistant

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.ScrollView
import android.widget.Toast
import java.util.Locale

/**
 * Minimal, permission-light Julia companion shell.
 * Text sharing uses Android's chooser; simple non-sensitive preferences use local app storage.
 * No private-message scraping, notification access, or silent sending.
 */
class MainActivity : Activity() {
    private lateinit var request: EditText
    private lateinit var memoryKey: EditText
    private lateinit var memoryValue: EditText
    private lateinit var memoryList: TextView
    private lateinit var observationPreview: TextView

    private val memoryVault by lazy { LocalMemoryVault(this) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 40, 32, 32)
        }
        val heading = TextView(this).apply {
            text = "Julia Assistant"
            textSize = 26f
        }
        val description = TextView(this).apply {
            text = "Prepare prompts and message drafts, or save non-sensitive preferences locally."
            textSize = 15f
            setPadding(0, 12, 0, 20)
        }
        request = EditText(this).apply {
            hint = "Describe what Julia should help you with…"
            minLines = 4
            gravity = Gravity.TOP
        }
        val promptButton = Button(this).apply {
            text = "Prepare AI prompt"
            setOnClickListener {
                val text = request.text.toString().trim()
                if (text.isEmpty()) {
                    toast("Enter a task first.")
                } else {
                    val prompt = "Help me complete this task. Ask if an essential detail is missing, explain your plan, and verify the result:\n\n$text"
                    shareText(prompt, "Choose an AI app")
                }
            }
        }
        val draftButton = Button(this).apply {
            text = "Share message draft"
            setOnClickListener {
                val text = request.text.toString().trim()
                if (text.isEmpty()) toast("Write a draft first.")
                else shareText(text, "Choose a messaging app")
            }
        }

        val memoryHeading = TextView(this).apply {
            text = "Persistent preferences (stored on this phone)"
            textSize = 18f
            setPadding(0, 20, 0, 8)
        }
        memoryKey = EditText(this).apply { hint = "Preference name (e.g. reply_style)" }
        memoryValue = EditText(this).apply { hint = "Non-sensitive preference" }
        val saveMemory = Button(this).apply {
            text = "Save preference"
            setOnClickListener {
                val key = memoryKey.text.toString().trim()
                val value = memoryValue.text.toString().trim()
                if (key.isEmpty() || value.isEmpty()) {
                    toast("Enter both a name and a value.")
                } else if (isSensitiveMemoryKey(key)) {
                    toast("Do not save credentials or secrets.")
                } else {
                    try {
                        memoryVault.put(key, value)
                        memoryValue.text.clear()
                        refreshMemory()
                        toast("Preference saved securely on this phone.")
                    } catch (_: Exception) {
                        toast("Could not encrypt this preference. Nothing was saved.")
                    }
                }
            }
        }
        val deleteMemory = Button(this).apply {
            text = "Delete preference by name"
            setOnClickListener {
                val key = memoryKey.text.toString().trim()
                if (key.isEmpty()) toast("Enter the preference name to delete.")
                else {
                    memoryVault.remove(key)
                    refreshMemory()
                    toast("Preference deleted if it existed.")
                }
            }
        }
        val exportMemory = Button(this).apply {
            text = "Export non-sensitive preferences"
            setOnClickListener {
                val export = memoryVault.getAll().toSortedMap().entries.joinToString("\n") { "${it.key}=${it.value}" }
                if (export.isEmpty()) toast("There are no preferences to export.")
                else shareText(export, "Export non-sensitive preferences")
            }
        }
        memoryList = TextView(this).apply { textSize = 13f; setPadding(0, 8, 0, 12) }
        val clearMemory = Button(this).apply {
            text = "Delete all saved preferences"
            setOnClickListener {
                memoryVault.clear()
                refreshMemory()
                toast("Local preferences cleared.")
            }
        }

        root.addView(heading)
        root.addView(description)

        val observerHeading = TextView(this).apply {
            text = "Optional app screen observer"
            textSize = 18f
            setPadding(0, 20, 0, 8)
        }
        val observerDescription = TextView(this).apply {
            text = "If enabled in Android Accessibility settings, Julia can inspect the structure of Discord and Messenger screens. This first version hides message text and performs no actions."
            textSize = 14f
        }
        val accessibilitySettings = Button(this).apply {
            text = "Enable / manage screen observer"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }
        val refreshObservation = Button(this).apply {
            text = "Refresh screen structure preview"
            setOnClickListener { refreshObservationPreview() }
        }
        observationPreview = TextView(this).apply {
            textSize = 12f
            setPadding(0, 8, 0, 12)
            text = DeviceObservationStore.latestJson
        }
        root.addView(request)
        root.addView(promptButton)
        root.addView(draftButton)
        root.addView(observerHeading)
        root.addView(observerDescription)
        root.addView(accessibilitySettings)
        root.addView(refreshObservation)
        root.addView(observationPreview)
        root.addView(memoryHeading)
        root.addView(memoryKey)
        root.addView(memoryValue)
        root.addView(saveMemory)
        root.addView(deleteMemory)
        root.addView(exportMemory)
        root.addView(memoryList)
        root.addView(clearMemory)
        val scroll = ScrollView(this).apply { addView(root) }
        setContentView(scroll)
        try {
            memoryVault.migratePlaintext()
        } catch (_: Exception) {
            toast("Could not securely migrate existing preferences. They were left unchanged.")
        }
        refreshMemory()
    }

    override fun onResume() {
        super.onResume()
        if (::observationPreview.isInitialized) refreshObservationPreview()
    }

    private fun refreshObservationPreview() {
        observationPreview.text = DeviceObservationStore.latestJson
    }

    private fun isSensitiveMemoryKey(key: String): Boolean {
        val normalized = key.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9]"), "")
        val forbidden = listOf(
            "password", "passphrase", "token", "apikey", "accesskey", "secret",
            "recoverycode", "privatekey", "credential", "cookie", "authorization",
            "session", "bearer", "jwt"
        )
        return forbidden.any { normalized.contains(it) }
    }

    private fun refreshMemory() {
        val entries = memoryVault.getAll().toSortedMap()
        memoryList.text = if (entries.isEmpty()) "No saved preferences." else
            entries.entries.joinToString("\n") { "${it.key}: ${it.value}" }
    }

    private fun toast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun shareText(text: String, chooserTitle: String) {
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(intent, chooserTitle))
    }
}
