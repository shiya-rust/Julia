# Julia model export and quantization plan

## Decision

Keep the trained 1M Julia checkpoint in its native Julia serialization format as the immutable source artifact. GGUF is a possible **deployment/export format**, not the checkpoint's current format and not a filename extension that can be applied by renaming the file.

The project may produce separate FP16 and 4-bit GGUF artifacts only after a verified converter and compatible inference runtime exist.

## Terms

- **GGUF** is a container format used by llama.cpp-family inference tools. It stores model metadata, tensors, and tokenizer-related metadata in a standardized layout.
- **FP16** is 16-bit floating-point tensor storage. It generally reduces weight storage relative to FP32 while retaining more precision than low-bit quantization.
- **4-bit quantization** represents weights with roughly four bits per quantized value, using a specific quantization scheme and block metadata. It reduces storage further, but can change model outputs and quality.
- **Q4_K_M** is one commonly used llama.cpp quantization type; it is not interchangeable with every other 4-bit format.
- GGUF and quantization are different concepts: GGUF is the file container; FP16 or a 4-bit type describes tensor representation.

## Current checkpoint compatibility

The frozen checkpoint is:

`checkpoints/julia-1m-code-v1-session5/best.jls`

The repository's current `src/checkpoint.jl` serializes a Julia object containing the model, optimizer state, step, tokenizer, and metadata using Julia `Serialization`. This is not GGUF.

The current tokenizer in `src/tokenizer.jl` is a custom word-level vocabulary with UTF-8 byte fallback. A valid GGUF export must preserve exact token IDs, token strings, special-token behavior, and decoding semantics. A generic tokenizer conversion could silently break prompt encoding or generated text.

Before GGUF is viable, verify all of the following:

1. The exact model tensor names, shapes, orientation, normalization, attention layout, rotary-embedding parameters, and tied-embedding behavior.
2. The target GGUF architecture metadata and whether the selected llama.cpp runtime actually implements that architecture.
3. A tokenizer metadata mapping that preserves the Julia tokenizer exactly, including byte fallback and special tokens.
4. Tensor conversion correctness, including output-embedding tying and any required transposition.
5. Numerical parity between native Julia FP32 inference and exported FP16 inference on fixed token sequences.
6. Quantized inference quality and token-level differences against the native baseline.
7. Runtime loading tests and memory measurements on the intended target device.

Do not assume a model is compatible with llama.cpp merely because both use decoder-only Transformers. If the architecture or tokenizer cannot be represented faithfully, retain native Julia inference and define a Julia-specific portable format instead of forcing GGUF compatibility.

## Artifact layout

Keep exports separate from the original checkpoint:

- `exports/julia-1m-fp16.gguf`
- `exports/julia-1m-q4_k_m.gguf`
- `exports/manifest.toml`

The manifest should record the source checkpoint SHA-256, source Git commit, model configuration, tokenizer hash, converter version and commit, GGUF architecture identifier, quantization type, tensor dtype mapping, and parity/evaluation results.

The export directory must not overwrite the source checkpoint. The original `.jls` remains the canonical preserved artifact, including optimizer state and training metadata; a deployment GGUF may not contain resumable optimizer state.

## Recommended order

1. Verify and back up the frozen native checkpoint; record its SHA-256.
2. Inspect the actual model implementation and checkpoint tensor inventory without modifying the checkpoint.
3. Build a read-only export tool that loads the source checkpoint and writes a new artifact directory.
4. First prove an unquantized or FP16 export with exact tokenizer and architecture compatibility.
5. Compare native and exported logits on deterministic test prompts; define numerical tolerances before testing.
6. Only after FP16 parity passes, produce a 4-bit derivative and measure output differences, loadability, memory use, and generation behavior.
7. Keep both exports optional. Do not make a quantized artifact the only surviving copy.

## Scope and restrictions

This is a documentation and design decision only. It does not run conversion, inference, quantization, training, or modify any checkpoint. The 1M model remains frozen. No new dependencies or runtime support are claimed by this plan.
