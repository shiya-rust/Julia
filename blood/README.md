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
- `src/autograd.blood` — dense-layer backward gradients only; full transformer backward propagation is not implemented.
- `src/loss.blood`, `optimizer.blood` — cross-entropy and single-tensor AdamW update.
- `src/tokenizer.blood`, `dataset.blood` — byte tokenizer and next-token batch extraction.
- `src/checkpoint.blood` — versioned JSON model checkpoint save/load.
- `src/model_tests.blood` — config, parameter-count, tiny forward-pass, and checkpoint round-trip tests.

## Training readiness

**Not training-ready yet.** The remaining critical work is end-to-end gradient propagation through embeddings, attention, feed-forward blocks and normalization; applying AdamW to every trainable tensor; corpus loading and validation; and a tested training/resume loop that demonstrates falling loss. The byte tokenizer currently emits only 258 IDs while the 10M model reserves 32,768 vocabulary entries, so a learned subword tokenizer is also still needed for full vocabulary use.

Do not start a 10M training run until these items compile and pass numerical tests. The current checkpoint code is model serialization, not a training-resume checkpoint with optimizer state.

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
