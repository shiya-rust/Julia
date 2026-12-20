# Julia model strategy — final initial plan

## Decision

Build **Julia-600M**, a decoder-only Transformer with approximately 600 million parameters, initialized entirely from random weights. Do not load Qwen, Llama, or any other pretrained checkpoint in the current training path.

The Qwen3-8B fine-tuning direction is deferred as an optional future experiment. It is not the current plan.

## Why this is the chosen starting point

- The user has chosen a smaller from-scratch model as the final initial target.
- A 600M model is a more manageable engineering and training milestone than an 8B foundation model.
- It still requires a substantial, clean corpus, a tested Transformer implementation, and repeated GPU training runs. It will not have the language capability of a mature 8B instruction-tuned model at the start.

## Model and training phases

1. Implement a configurable decoder-only Transformer in Julia.
2. Verify parameter count and random initialization.
3. Validate forward pass, next-token loss, backward gradients, optimizer update, and checkpoint round-trip on a tiny configuration.
4. Scale the same implementation to approximately 600M parameters.
5. Pretrain on reviewed, licensed text using next-token prediction.
6. Add a separate supervised instruction-tuning stage after base pretraining.
7. Evaluate and only then integrate into the Julia assistant application.

## Language roles

- **Julia is primary:** model layers, initialization, training loop, optimizer, checkpointing, tokenizer/data interfaces, evaluation, and assistant application.
- **Python is support:** corpus preparation, data conversion, and selected evaluation/utility scripts only.
- **C++ is optional:** only for profiled bottlenecks where a native kernel is justified.

Do not quietly move the model implementation to Python. If a critical operation cannot yet be implemented reliably in Julia, document the gap and keep any bridge narrow and temporary.

## Candidate hardware: AWS g5.xlarge

The g5.xlarge instance family configuration is commonly listed with an NVIDIA A10G GPU with 24 GiB GPU memory, 4 vCPUs, and 16 GiB system memory. Verify the exact instance details, region availability, quota, EBS cost, and current price in the AWS console before launching.

A 24 GiB A10G is a plausible starting target for a carefully memory-managed 600M training run. It is not a guarantee. A rough FP32 accounting for 600M parameters is 2.4 GB for weights, 2.4 GB for gradients, and 4.8 GB for two Adam moments, before activations, temporary buffers, and runtime overhead. Mixed precision changes this budget and may introduce master weights. Measure the actual implementation.

Initial profile:
- micro-batch 1
- sequence length 256
- gradient accumulation 2
- mixed precision only after numerical tests
- activation/gradient checkpointing if supported
- frequent full-state checkpoints

Do not increase batch size or context until the baseline is stable and memory headroom is measured.

## Current repository status

The existing character bigram example is a smoke test only. It is not the 600M Transformer. The Qwen3 scripts are retained as an optional experiment but must not be described as the active model trainer. The next engineering task is the Julia Transformer implementation and its tests.

## Safety and governance

- Preserve dataset provenance, licenses, revisions, and hashes.
- Keep evaluation data held out.
- Exclude personal conversations and private files unless specifically approved for the exact training purpose.
- Keep model output separate from authorization. The model cannot approve its own external actions.
- Do not spend money on cloud resources until the user has checked and approved the expected cost.
