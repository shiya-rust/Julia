package com.julia.assistant

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast

/**
 * Minimal, permission-light Julia companion shell.
 * It previews text and invokes Android's user-mediated share chooser.
 * It does not read notifications, inspect private chats, or send messages silently.
 */
class MainActivity : Activity() {
    private lateinit var request: EditText
    private lateinit var status: TextView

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
            text = "Write a task, prepare a prompt, or share a message draft. You choose the destination app."
            textSize = 15f
            setPadding(0, 12, 0, 20)
        }
        request = EditText(this).apply {
            hint = "Describe what Julia should help you with…"
            minLines = 4
            gravity = Gravity.TOP
        }
        status = TextView(this).apply {
            text = "Local companion scaffold — model connection not configured."
            setPadding(0, 16, 0, 16)
        }
        val promptButton = Button(this).apply {
            text = "Prepare AI prompt"
            setOnClickListener {
                val text = request.text.toString().trim()
                if (text.isEmpty()) {
                    Toast.makeText(this@MainActivity, "Enter a task first.", Toast.LENGTH_SHORT).show()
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
                if (text.isEmpty()) {
                    Toast.makeText(this@MainActivity, "Write a draft first.", Toast.LENGTH_SHORT).show()
                } else {
                    shareText(text, "Choose a messaging app")
                }
            }
        }
        root.addView(heading)
        root.addView(description)
        root.addView(request, LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(promptButton)
        root.addView(draftButton)
        root.addView(status)
        setContentView(root)
    }

    private fun shareText(text: String, chooserTitle: String) {
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(intent, chooserTitle))
    }
}
