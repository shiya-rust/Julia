# Julia AI

Julia is a personalized AI assistant built around a pre-trained foundation model.

## Current foundation model

- **Model:** [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- **Size:** approximately 8.2 billion parameters.
- **License shown on the model card:** Apache-2.0. Re-check the model card and license before each redistribution or deployment.
- **Context:** 32,768 tokens natively; longer context requires the documented YaRN configuration.
- **Adaptation:** start with LoRA/QLoRA supervised fine-tuning. Keep the original foundation weights frozen and save Julia's learned adapter separately.

This replaces the old plan to pretrain a randomly initialized 600M model. The old bigram trainer and 600M config remain only as historical pipeline experiments; they are **not** Julia's foundation model and must not be used as its fine-tuning pipeline.

## Architecture and language roles

- **Julia — primary project language:** assistant orchestration, application logic, experiment/run coordination, data validation, evaluation harnesses, checkpoint/catalog management, and service integration.
- **Python — model compatibility backend:** initially used only where needed to call the established Qwen/Transformers/PEFT training and inference ecosystem. This is a backend, not a second assistant or a replacement for Julia's application layer.
- **C++ — optional optimization:** only for measured performance bottlenecks after profiling.

The Qwen3 model implementation and tensor execution are provided by its supported model runtime. We will not pretend that the pretrained Qwen checkpoint is being trained natively in Julia.

## First training strategy

1. Verify the exact model revision, license, runtime, GPU type, and available VRAM.
2. Prepare a reviewed instruction dataset in a documented JSONL format. Keep training, validation, and test sets separate.
3. Run a small QLoRA/LoRA smoke test and verify loss, gradients, adapter save/load, and a held-out evaluation.
4. Train a Julia behavior adapter on carefully selected examples covering identity, helpfulness, coding assistance, tool-use formats, and refusal/approval boundaries.
5. Evaluate the adapter against the untouched base model. Keep the base model and previous adapter available for rollback.

**Hardware note:** Qwen's published 8B LoRA self-cognition example lists 22 GB of GPU memory. Treat that as a useful reference point, not a universal minimum. Actual needs depend on sequence length, batch size, precision, optimizer, and runtime. Free GPU sessions are not guaranteed to provide sufficient memory or continuous runtime. The earlier small CPU host (about 5.8 GiB RAM) is not a suitable QLoRA training machine for this model.

## Important separation of responsibilities

Fine-tuning teaches response patterns and preferred behavior. It is not a substitute for:
- retrieval over Julia's approved documents and knowledge;
- an explicit, permission-checked tool execution layer;
- long-term memory with user controls;
- authentication, privacy boundaries, audit logs, and approval gates.

Those capabilities belong in Julia's application architecture. Do not train private conversations or personal files into the adapter by default.

## Repository contents

- `docs/MODEL_STRATEGY.md` — model decision, adaptation plan, and language roles.
- `docs/TRAINING_READINESS.md` — readiness and evaluation checklist for Qwen3-8B.
- `docs/DATA_SOURCES.md` — source catalogue and dataset governance notes.
- `configs/qwen3-8b.toml` — conservative first-run fine-tuning settings.
- `python/train_qwen3_qlora.py` — QLoRA SFT backend with JSONL validation and adapter-only output.
- `python/requirements.txt` — Python model-runtime dependencies.
- `scripts/train_qwen3.jl` — Julia entry point that reads the TOML config and launches the backend.
- `data/examples/julia_sft.example.jsonl` — one schema example only; not a useful training dataset.
- `scripts/train_bigram.jl` and `scripts/generate_bigram.jl` — legacy random-init smoke-test only, unrelated to Qwen3-8B fine-tuning.
- `configs/cpu-600m.toml` — legacy random-init target only; superseded by Qwen3-8B.

## Training setup

1. Create a Python environment with a compatible CUDA-enabled PyTorch build for your GPU.
2. Install the backend packages: `python -m pip install -r python/requirements.txt` (install the correct PyTorch/CUDA build for the machine first if needed).
3. Create `data/processed/julia_train.jsonl` and `data/processed/julia_validation.jsonl` using the message format shown in `data/examples/julia_sft.example.jsonl`. Keep a separate held-out test set.
4. Run the data/hardware smoke test without loading model weights: `python python/train_qwen3_qlora.py --train data/processed/julia_train.jsonl --validation data/processed/julia_validation.jsonl --dry-run`.
5. Once the GPU and dataset are ready, run from the repository root: `julia --project=. scripts/train_qwen3.jl`.

The dry run checks JSONL structure only. It does not download Qwen, test CUDA kernels, train weights, or prove the full run fits. The first real run must be short and monitored.

## Data and release rules

1. Record the exact model revision, source license, dataset revision, and source provenance.
2. Never put credentials or secrets in model data, prompts, logs, or Git.
3. Exclude private conversations and personal files unless the user has explicitly approved the exact data and purpose.
4. Freeze separate train/validation/test manifests and prevent source/document leakage.
5. Test factuality, coding, Filipino/English/Taglish behavior, tool correctness, prompt injection resistance, privacy, and regressions.
6. Never grant model output direct authority to send, delete, spend, publish, install, or change security settings. Require an independent permission and approval layer.
7. Do not claim Julia has been fine-tuned until a real training run, adapter reload, and evaluation have succeeded.
