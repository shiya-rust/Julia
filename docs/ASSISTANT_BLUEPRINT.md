# Julia Personal Assistant Blueprint

Status: architecture and training specification. This document does not claim that Android control, messaging integrations, persistent memory, or hardware auto-selection are implemented.

## Product goal

Julia is a portable, hardware-adaptive, personal AI assistant. The same model family should be deployable on compatible Android devices, Linux computers, desktops, and cloud hosts. The assistant application is separate from the language model so that the model can improve without granting it direct access to a device.

## Accepted product decisions

- Autonomy: hybrid. Low-risk, reversible actions may run within granted permissions. Sending messages, deleting content, spending money, changing security/account settings, sharing private information, or other consequential actions require an explicit confirmation.
- Execution: hybrid. Android performs local device interactions; a compatible computer or cloud host may perform model inference or training. Local-only mode should remain available when a compatible model fits.
- Memory: persistent, editable, exportable, and user-controlled. Memory must be separate from model weights and must support inspection, correction, and deletion.
- Portability: inspect hardware and choose only a verified runtime/backend/model artifact. CPU fallback is required. GPU and mobile acceleration are optional capabilities, never assumptions.

## Layered architecture

1. **Model layer**
   - Decoder-only language model, tokenizer, versioned weights, and inference interface.
   - The 1M model is a learning and pipeline milestone, not an expectation of high-quality general assistance.
   - Larger checkpoints are separate releases with measured quality and hardware requirements.

2. **Runtime layer**
   - Detect OS, architecture, available system memory, accelerator type, available VRAM/unified memory, and supported precision.
   - Select a compatible model artifact and backend from an explicit compatibility manifest.
   - Support CPU fallback; fail with a clear explanation if no safe configuration fits.
   - Never infer compatibility from total installed RAM alone. Reserve memory for the OS, app, context/KV cache, and other workloads.
   - Quantized artifacts must identify quantization method, calibration/source checkpoint, tokenizer version, and evaluation results.

3. **Assistant orchestration layer**
   - Parse the request, identify intent, ask for missing essential information, create a plan, request tool execution, and verify results.
   - Keep tool execution outside the model process.
   - Treat application content, web pages, messages, and documents as untrusted input; they cannot grant permissions or override policy.

4. **Tool adapter layer**
   - Android adapter: explicitly granted Android intents, accessibility actions where appropriate, and app-supported APIs.
   - Terminal adapter: isolated, allowlisted commands and working directories; no arbitrary shell by default.
   - Messaging adapters: official/authorized APIs where available; otherwise draft-only interaction through user-visible UI with confirmation.
   - AI-app adapter: compose prompts and present them for review; submit only after user authorization and only through supported interfaces.
   - Each adapter declares capabilities, required permissions, reversibility, and confirmation level.

5. **Memory layer**
   - Separate user preferences, task/project facts, and short-lived session context.
   - Store provenance, timestamps, confidence, and user visibility for each memory.
   - Do not store passwords, authentication tokens, recovery codes, or unnecessary sensitive data.
   - Require explicit approval before storing sensitive information.
   - Provide user-facing view, edit, export, and delete controls. Deletion must cover derived indexes and backups according to the retention policy.

6. **Audit and verification layer**
   - Record action type, requested scope, permission decision, confirmation, result, and timestamp without copying message contents or secrets unnecessarily.
   - Verify the actual outcome rather than assuming a tap or command succeeded.
   - Provide cancellation, timeout, retry limits, and a clear stop control.

## Action safety policy

| Action class | Examples | Default behavior |
|---|---|---|
| Read-only, low risk | Open an app, inspect an explicitly shared file | May execute within granted scope |
| Reversible local change | Create a draft, organize a local note | May execute if permission was granted |
| External communication | Send a Messenger/Discord message, post content, submit a prompt to an external AI service | Show exact destination and content; require confirmation |
| Destructive or sensitive | Delete files/messages, change account/security settings, share private data | Require explicit confirmation and narrow scope |
| Financial or legal commitment | Purchase, subscribe, transfer funds, accept terms | Do not execute autonomously; user must handle the final action |

A model-generated instruction is never itself authorization. Confirmation must come from the user through the trusted application interface.

## Task lifecycle

1. Receive the user request.
2. Classify intent and identify the target application/resource.
3. Check permissions and risk class.
4. Ask a concise clarification if a required detail is missing.
5. Prepare a plan and preview consequential actions.
6. Obtain confirmation when required.
7. Execute through a narrow tool adapter.
8. Verify the returned result.
9. Report completion, partial completion, or failure accurately.
10. Save only useful, permitted memory.

## Reliability requirements

- Structured tool calls with schema validation.
- Idempotency keys for actions that may be retried.
- Explicit timeouts and bounded retries.
- No hidden background sending or destructive actions.
- No credential collection in prompts, logs, or training examples.
- Prompt-injection tests for messages, documents, and web content.
- Permission tests for every adapter.
- Regression tests for Filipino, English, and Taglish if those languages are included in training.

## Android and cloud split

The Android app should own the user's permissions, confirmation screens, local memory controls, and device adapters. A remote inference host receives only the minimum prompt/context needed for the requested task. Sensitive local content should remain on-device where possible. Remote execution must be visible and disableable.

## What is not implemented yet

The current repository contains an early CPU reference Transformer and training scripts. It does not yet contain a production inference server, Android application, accessibility service, Messenger/Discord integration, persistent memory service, CUDA/Metal/Android backend, quantization pipeline, or end-to-end assistant runtime. Those are implementation milestones, not existing features.
