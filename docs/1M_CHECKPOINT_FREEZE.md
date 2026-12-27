# Julia 1M checkpoint — frozen baseline

**Status: frozen. Do not resume, fine-tune, overwrite, or delete this checkpoint unless the project owner explicitly reopens training.**

## Preserved artifact

- Checkpoint: `checkpoints/julia-1m-code-v1-session5/best.jls`
- Objective: coding
- Cumulative training step: 13,500
- Model: `Julia-1M-RoPE-v2`
- Vocabulary size: 2,688
- Hidden size: 128
- Layers: 4
- Attention heads: 4
- Intermediate size: 384
- Embeddings: tied
- Best recorded validation loss: 3.6119819

The checkpoint is a local training artifact and is not stored in this Git repository. This document records its identity and preservation policy; it does not claim that a second backup or checksum has been created.

## Rules

1. Treat `best.jls` as read-only. Do not pass it to a training or resume command.
2. Do not run coding-objective training or instruction fine-tuning against this checkpoint.
3. Do not replace it with the separate `checkpoints/phone-1m/` smoke-test artifact.
4. Keep any future experiments in a new checkpoint directory with a new run name.
5. Before moving the host, changing storage, or deleting old run files, verify that this exact checkpoint exists and make a separate backup.
6. Record a SHA-256 checksum and verify the backup before considering preservation complete.
7. Inference-only inspection is allowed, provided it does not write to or mutate the checkpoint.

## Resume gate

Training may resume only after the owner explicitly requests reopening the coding objective. A new run must write to a new directory and must not mutate this frozen baseline.

## Current project direction

Continue repository and architecture work without training: improve Device Understanding precision, define the inference-to-evaluation interface, and prepare safe Discord/Messenger workflows. Julia's agreed final model target is 300 million parameters; the 1M checkpoint remains a preserved development baseline, not a reason to begin scaling or training now.
