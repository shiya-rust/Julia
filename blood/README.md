# Julia — Blood Rewrite

This directory is the isolated Blood implementation. The existing Julia implementation and its checkpoints remain unchanged.

## Current target: Julia Blood 10M

The first Blood model is configured close to 10 million parameters:

| Setting | Value |
|---|---:|
| Vocabulary | 32,768 |
| Hidden size | 256 |
| Transformer layers | 2 |
| Attention heads | 8 |
| Feed-forward width | 1,024 |
| Embeddings | Tied |
| Exact parameter count | 9,968,640 |
| Target | 10,000,000 |

The count includes token embeddings, Q/K/V/output attention projections and biases, feed-forward weights and biases, and normalization scales. Tied embeddings mean there is no separate output projection matrix.

## Implemented foundations

- `src/tensor.blood`, `linear.blood` — tensor storage and BLAS-backed dense layers.
- `src/embedding.blood`, `norm.blood` — token embeddings and layer normalization.
- `src/attention.blood`, `feed_forward.blood`, `transformer.blood` — causal attention, ReLU feed-forward, and residual transformer blocks.
- `src/model.blood` — deterministic initialization, tied-embedding model assembly, and vocabulary-logit forward pass.
- `src/autograd.blood` — backward gradients for dense layers, layer normalization, causal attention, feed-forward blocks, transformer residual blocks, and tied-embedding model.
- `src/loss.blood`, `optimizer.blood` — stable cross-entropy, AdamW updates, bias correction, decoupled weight decay, and non-finite input rejection.
- `src/tokenizer.blood`, `dataset.blood` — byte tokenizer and next-token batch extraction.
- `src/checkpoint.blood` — versioned model checkpoints and full training-state checkpoints including AdamW moments.
- `src/training.blood` — end-to-end training steps, per-tensor gradient clipping, cosine learning-rate decay, corpus loading, and sequential next-token fitting.
- `src/model_tests.blood`, `src/training_tests.blood` — architecture, forward, checkpoint, and training-step tests.

## Training readiness

The end-to-end training path has now been implemented: model forward pass, cross-entropy gradients, backward propagation through the transformer, AdamW updates for model parameters, sequential next-token fitting, and checkpoint serialization of optimizer state.

**It is not yet verified on the EC2 compiler/runtime.** The new model and training tests must execute successfully before a real training run. The training loop currently uses batch size 1 and sequential windows; it does not yet provide shuffled/multi-example batching or a learned subword tokenizer. The byte tokenizer emits 258 possible IDs while the model reserves 32,768 vocabulary entries, so most embedding rows are initially unused.

Do not launch the 10M training run until `blood check` and the full test suite pass, and the tiny training test confirms finite loss and parameter updates.

## Run and verify

From the repository root:

```sh
cd blood
blood check
blood test
blood run
```

## Important status

This is the first architecture/configuration milestone, not yet a trained or inference-capable model. Tensor storage, forward pass, tokenizer port, optimizer/training loop, checkpoint compatibility, and GPU execution remain to be implemented and tested. Do not use this branch to replace or overwrite the existing Julia checkpoints.

Blood is still pre-alpha and its compiler/API can change before 1.0. The rewrite will be validated against the installed Blood compiler before additional model functionality is added.
