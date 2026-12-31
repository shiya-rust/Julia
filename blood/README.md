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
| Exact parameter count | 9,967,360 |
| Target | 10,000,000 |

The count includes token embeddings, Q/K/V/output attention projections and biases, feed-forward weights and biases, and normalization scales. Tied embeddings mean there is no separate output projection matrix.

## Current implementation

- `package.blood` — Blood package definition.
- `src/config.blood` — validated 10M model configuration.
- `src/model.blood` — parameter breakdown and architecture-size validation.
- `src/main.blood` — prints the configured model and exact parameter count.
- `tests/model_tests.blood` — configuration, parameter-count, and tied/untied embedding tests.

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
