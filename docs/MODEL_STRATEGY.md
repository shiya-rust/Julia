# Julia foundation-model strategy

## Decision

Use the post-trained conversational checkpoint **Qwen/Qwen3-8B** as Julia's initial foundation model.

Official references:
- Model card: https://huggingface.co/Qwen/Qwen3-8B
- License file: https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE
- Qwen3 technical announcement: https://qwenlm.github.io/blog/qwen3/
- Qwen's fine-tuning guide/example: https://github.com/QwenLM/Qwen3/blob/main/docs/source/training/ms_swift.md

The model card identifies approximately 8.2B parameters, 36 layers, grouped-query attention with 32 query heads and 8 key/value heads, and 32,768 native context tokens (131,072 with YaRN). It lists Apache-2.0. Verify the exact revision and current license before using or redistributing weights.

## Why the conversational checkpoint

Use `Qwen/Qwen3-8B`, not `Qwen/Qwen3-8B-Base`, for the first Julia prototype. The selected checkpoint has already completed pretraining and post-training, so we can customize assistant behavior without first having to teach a base model how to follow instructions. Consider the Base checkpoint only if a later experiment specifically needs base-model continuation or a different post-training recipe.

## Adaptation plan

- Begin with supervised fine-tuning using LoRA or QLoRA.
- Keep the original Qwen weights frozen; train a small adapter.
- Store the adapter as a separate, versioned artifact. Do not overwrite or modify the upstream model.
- Build a compact, high-quality dataset for Julia's identity, response style, coding workflow, tool-call formats, and safe approval behavior.
- Evaluate against held-out examples and the unmodified model before accepting an adapter.
- Keep factual/reference knowledge in retrieval rather than trying to memorize frequently changing documents in model weights.

QLoRA is a parameter-efficient approach: the foundation model is loaded in lower precision while additional LoRA parameters are trained. It reduces memory needs but does not make an 8B training run fit on every GPU. Hugging Face's PEFT documentation describes 4-bit NF4 quantization with LoRA; Qwen's 8B example lists 22 GB GPU memory for its particular LoRA self-cognition run. These are references, not a blanket guarantee for every configuration.

## Language responsibilities

### Julia — primary application and orchestration language

Own the assistant service, request lifecycle, memory/retrieval interfaces, permission checks, tool routing, dataset validation, run orchestration, evaluation reports, model/adapter registry, and operational integrations.

### Python — limited model-runtime bridge

Use the mature Transformers/PEFT/PyTorch ecosystem for Qwen3 fine-tuning and, initially, model loading where Julia packages do not provide equivalent supported features. Keep the bridge small and expose a stable interface to Julia. Do not duplicate application logic in Python.

### C++ — only when measured

Add native kernels or interfaces only after profiling proves a bottleneck that cannot be solved simply with the supported runtime.

## Hardware and rollout

- Do not run QLoRA on the previously observed ~5.8 GiB RAM CPU host.
- Before a training run, inspect GPU model, total/free VRAM, RAM, disk, driver, CUDA/runtime versions, and session time limit.
- Start with a tiny dataset and short sequence length for a smoke test. A successful smoke test does not prove the full dataset will fit.
- Save checkpoints frequently and validate adapter save/load before scaling up.
- Free notebook hardware is variable; never assume a particular GPU or uninterrupted session.
- Do not provision paid cloud resources or use unrelated production servers without explicit approval.

## What fine-tuning does not provide

A persona adapter does not create durable memory, private document search, safe tool execution, authentication, or user-specific access control. Implement those as separate Julia application services. The model must never be the authority that approves its own external actions.
