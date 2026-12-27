# Julia Transformer compatibility assessment for GGUF

## Scope

This assessment is based on the repository source at the time of writing, especially:
- `src/transformer.jl`
- `src/config.jl`
- `src/tokenizer.jl`
- `src/checkpoint.jl`

It is a source-level review only. The frozen 1M checkpoint was not opened, hashed, converted, or modified.

## Architecture observed in source

The current reference model contains:
- Token embedding matrix with optional tied output projection.
- A sequence of blocks, each with separate biased Q, K, V, and output linear projections.
- Rotary position embedding applied to Q and K, with a fixed base of 10,000 in the current implementation.
- Causal attention computed per head.
- Residual attention and feed-forward paths.
- RMS normalization with epsilon 1e-5. The per-block normalization calls currently pass vectors of ones rather than learned per-block scale parameters.
- A two-projection feed-forward network using the repository's tanh-approximate GELU.
- A learned final RMS normalization scale.
- Optional untied output projection.

This is a recognizable decoder-only Transformer family, but it is not automatically identical to a named architecture supported by llama.cpp. In particular, the exact normalization placement, attention tensor layout, linear biases, rotary convention, and feed-forward activation must match a runtime implementation.

## Tokenizer compatibility

The tokenizer is not a standard BPE or SentencePiece tokenizer. It uses:
- A word-level vocabulary.
- Whitespace tokenization.
- UTF-8 byte fallback for out-of-vocabulary words when the vocabulary is large enough.
- Julia-specific special-token IDs and decoding behavior.

A GGUF metadata writer must not silently substitute a different tokenizer. If the chosen runtime cannot represent this vocabulary and its byte-fallback semantics exactly, GGUF export to that runtime is not valid.

## Current conclusion

**GGUF compatibility is unproven and must be treated as blocked pending runtime support verification.**

A GGUF file can technically carry metadata and tensors, but a runtime still needs an architecture implementation that interprets them correctly. Do not label the model as a supported llama.cpp architecture, and do not create a converter that maps tensors to a superficially similar architecture.

The lowest-risk paths are:

1. Identify a GGUF runtime with an existing implementation that exactly matches Julia's architecture and tokenizer; or
2. Implement and maintain a Julia-specific Android inference runtime, then use a portable format designed for that runtime if GGUF cannot represent the model faithfully; or
3. Deliberately revise a future model architecture to a well-supported format before training that future model. This is a model-design decision and must not be applied retroactively to the frozen checkpoint.

## Required proof before export

- Enumerate the actual checkpoint fields, tensor names, shapes, and dtypes using a read-only inspector.
- Confirm the checkpoint's embedded config and tokenizer match the expected source configuration.
- Select a specific GGUF architecture identifier and runtime version.
- Verify that the runtime implements all observed operations and tensor conventions.
- Define a lossless tokenizer mapping, including byte fallback and special tokens.
- Export a separate FP16 artifact and compare native Julia logits with runtime logits on fixed token sequences.
- Test tokenization round trips and generated text.
- Only after FP16 parity passes, evaluate a named 4-bit quantization format.

## Preservation

The canonical checkpoint remains the frozen `.jls` file. Inspection must be read-only. Exports, test fixtures, and manifests must be written to separate paths. No training, fine-tuning, checkpoint rewrite, or model architecture change is authorized by this assessment.
