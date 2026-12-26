# Julia model strategy — 600M to 2B roadmap

## Decision

Build and verify **Julia-1M** first as a CPU-sized pipeline milestone, then scale to 600M → 1B → 1.5B → 2B only after the 1M data, training, checkpoint/resume, and held-out evaluation gates pass. The 1M model is not intended to be a capable general-purpose assistant. No pretrained checkpoint is used in the active plan.

The Qwen3-8B fine-tuning direction is deferred.

## First architecture target

Proposed 600M configuration:

- Vocabulary: 32,000 tokens.
- Hidden width: 1,280.
- Transformer blocks: 28.
- Attention heads: 20 (head width 64).
- Standard GELU MLP width: 5,248 (a hardware-friendly multiple of 128, slightly above 4× hidden width).
- Tied token embedding and output projection.
- Decoder-only causal self-attention.
- Random initialization; next-token prediction objective.

With the current reference implementation's biases and tied embeddings, this shape computes to 600,964,864 parameters (about 0.16% above the 600M target). Recompute with `scripts/inspect_model_size.jl`; the exact count is implementation-dependent. The model must report its actual parameter count; do not label it 600M until measured.

## Growth stages

| Stage | Hidden width | Layers | Attention heads | MLP width | Approx. parameters |
|---|---:|---:|---:|---:|---:|
| 600M | 1,280 | 28 | 20 | 5,120 | 592M |
| 1B | 1,536 | 34 | 24 | 6,144 | 1.01B |
| 1.5B | 1,792 | 38 | 28 | 7,168 | 1.52B |
| 2B | 2,048 | 38 | 32 | 8,192 | 1.98B |

These are proposed shapes, not trained checkpoints. The final count depends on biases, normalization, embedding tying, and exact layer implementation.

## How to move between sizes

A larger model is not a simple config edit. Its tensors have different shapes, and adding layers changes the computation. Before using the smaller checkpoint as the starting point for a larger one:

1. Implement and test a deterministic checkpoint format.
2. Prototype a width/depth expansion method on tiny models.
3. Copy compatible weights, initialize added dimensions/blocks using a documented method, and verify tensor mappings.
4. Compare the expanded model's outputs with the smaller model on fixed prompts.
5. Continue training and compare validation loss against a same-size-from-scratch control.
6. If transfer is unstable or offers no benefit, train that larger stage independently.

Never silently reshape or discard checkpoint tensors. Keep the original checkpoint and optimizer state immutable.

## Training phases

1. Implement a tiny decoder-only Transformer in Julia and prove forward, loss, gradients, optimizer update, and checkpoint round-trip.
2. Scale the verified implementation to the 600M shape.
3. Pretrain with next-token prediction on a reviewed, licensed corpus.
4. Save resumable checkpoints and evaluate on a held-out set.
5. Run separate instruction tuning after pretraining.
6. Only then begin 1B, 1.5B, and 2B experiments.

## Julia-first software stack

- Flux.jl for model composition, automatic differentiation integration, and training examples.
- CUDA.jl for NVIDIA GPU arrays and kernels.
- Optimisers.jl for optimizer state and updates.
- Julia standard libraries for configuration, logging, hashing, and basic file handling.
- Add other packages only when a concrete implementation need is identified.

Use the official documentation linked in `docs/TRAINING_RESOURCES.md`. Keep the Transformer and training orchestration in Julia.

## Hardware and budget

The g5.xlarge A10G is a candidate for initial 600M experiments, not a guarantee of full-run fit or affordable training. Check exact region availability, current price, quota, storage, and expected runtime before any paid launch. The 1B–2B stages will need a new memory/performance estimate and may require more capable or multiple GPUs.

## Current repository status

The 1M reference Transformer, tokenizer pipeline, training loop, checkpoint/resume logic, and autoregressive sampler are implemented on the active branch, but successful CI and end-to-end training are still pending. The 600M configuration remains a future target, not a trained model. Do not claim training has begun or completed until it actually has.

## Data and safety

- Preserve dataset provenance, licenses, revisions, and hashes.
- Keep validation and test sources separate from training.
- Exclude personal conversations and private files unless specifically approved for the exact training purpose.
- Keep model output separate from authorization. The model cannot approve its own external actions.
