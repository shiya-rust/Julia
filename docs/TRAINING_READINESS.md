# Julia AI — Qwen3-8B training readiness

## 1. Foundation model

- [ ] Confirm repository ID is `Qwen/Qwen3-8B`.
- [ ] Pin and record the exact model revision/commit.
- [ ] Save a copy of the upstream model card and license notice in the run manifest.
- [ ] Confirm the selected runtime supports Qwen3 architecture and the chosen precision.
- [ ] Keep upstream weights read-only; Julia's changes must be stored as a separate adapter.

## 2. Runtime and hardware

- [ ] Record GPU model, VRAM total/free, system RAM, disk, driver, CUDA/runtime, and Python/Julia versions.
- [ ] Check that the intended quantization backend is supported on the actual device.
- [ ] Use a conservative sequence length and micro-batch for the first smoke test.
- [ ] Checkpoint often enough to recover from notebook/session shutdown.
- [ ] Stop early if memory is insufficient; do not silently change the model or claim a completed run.

Qwen's published 8B LoRA self-cognition example lists 22 GB GPU memory for that example. This is a planning reference, not a universal minimum for all LoRA/QLoRA configurations. A ~5.8 GiB CPU host is not an appropriate QLoRA training target for Qwen3-8B.

## 3. Dataset governance

- [ ] Use a documented JSONL schema for message conversations.
- [ ] Record source URL, publisher, dataset revision, collection date, license, terms, source IDs, and content hashes.
- [ ] Inspect each source's current license and applicable restrictions.
- [ ] Exclude private conversations and personal files unless the exact use has been explicitly approved.
- [ ] Remove credentials, secrets, and unnecessary personal information.
- [ ] Normalize text and remove malformed records.
- [ ] Deduplicate exact and near-duplicate examples.
- [ ] Keep train, validation, and test sets separate by source/document before splitting into samples.
- [ ] Review answer quality, language balance, and coverage of desired tasks.

## 4. Julia behavior coverage

Prepare distinct, reviewed examples for:
- [ ] Julia's identity and what it can/cannot do.
- [ ] Helpful conversational behavior and instruction following.
- [ ] Coding assistance, debugging, and explanation.
- [ ] Filipino, English, and Taglish where quality is verified.
- [ ] Tool selection and structured tool-call examples.
- [ ] Asking for approval before external side effects.
- [ ] Handling untrusted documents and prompt-injection attempts.
- [ ] Acknowledging uncertainty and avoiding fabricated tool results.

Do not rely on a tiny "who am I" dataset to teach broad assistant competence. Keep changing facts and private user knowledge in retrieval/memory services, not fine-tuning examples.

## 5. Fine-tuning smoke test

- [ ] Load the pinned Qwen3-8B checkpoint.
- [ ] Apply the chosen LoRA/QLoRA configuration.
- [ ] Verify only adapter parameters are trainable.
- [ ] Run a short forward/backward/update step on a tiny reviewed sample.
- [ ] Confirm finite loss and gradients.
- [ ] Save the adapter and reload it with the same base-model revision.
- [ ] Compare base and adapter outputs on held-out prompts.
- [ ] Record peak VRAM/RAM, elapsed time, tokens/sec, loss, and artifact hashes.

## 6. Evaluation and release gates

- [ ] Held-out coding and reasoning checks.
- [ ] Factuality and uncertainty checks.
- [ ] Philippine English/Taglish checks if included in the training objective.
- [ ] Tool-call schema and argument correctness.
- [ ] Prompt-injection and untrusted-input checks.
- [ ] Privacy and cross-user isolation checks at the application layer.
- [ ] Confirm the model cannot self-authorize external actions.
- [ ] Rollback to the base model or previous adapter is tested.

A fine-tuning run is successful only after the adapter can be reloaded and passes the held-out evaluation. A script starting or a loss decreasing is not sufficient evidence of a usable Julia release.
