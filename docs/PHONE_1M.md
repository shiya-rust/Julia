# Julia-1M phone prototype

This is the first small, randomly initialized Julia Transformer target before the planned 600M stage.

## Architecture

- Vocabulary capacity: 2,688
- Hidden size: 128
- Transformer blocks: 4
- Attention heads: 4 (head dimension 32)
- MLP width: 384
- Tied token/output embeddings
- Estimated implementation parameter count: **1,003,648** (about 1.0M)

The count includes embedding weights, all six linear layers per block and their biases, and the final normalization scale. It is an estimate from the current implementation's parameter-count formula; run the model and check the printed count before training.

## Phone expectations

A 1M-parameter FP32 model has roughly 4 MB of raw parameter weights. Training also needs gradients, Adam optimizer state, activations, Julia's runtime, and temporary arrays, so total memory use is higher. This small configuration is a reasonable phone experiment, not a promise of fast training on every Android device.

Use short sessions, keep the phone cool, close other heavy apps, and start with the 100-step configuration. Android may stop background processes. Do not run long sessions unattended.

## Important: Julia is the model runtime

The model and training code in this repository are written in **Julia**, not Python. Python on Android can still be used for helper scripts, but `python train.py` will not train this repository's model. Run the Julia project with `julia --project=.` once a compatible Julia runtime is available on the device.

Android setup is not identical to installing Python in Termux: Julia needs a compatible Linux userspace/runtime on the phone, and package compatibility must be checked. First verify that `julia --version` works, then install project dependencies with:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Prepare a small, reviewed text corpus and run:

```sh
julia --project=. scripts/prepare_corpus.jl data/raw data/prepared
julia --project=. scripts/train.jl configs/phone-1m.toml
julia --project=. scripts/evaluate.jl checkpoints/phone-1m/latest.jls data/prepared/validation.txt
```

The training and evaluation commands are the current repository interface; run them only after the dependencies install successfully. This branch's reference attention implementation is CPU-only and correctness-oriented. GPU support is not implied by this phone profile.

## Limits

- This is a learning and pipeline-validation model, not a capable general assistant yet.
- Train/validation data must be reviewed for permission, quality, and personal information.
- Keep datasets and checkpoints outside Git.
- A successful 1M run does not prove the 600M architecture is ready; the larger model needs separate optimization, memory, and training tests.
