# Julia-600M dual distribution plan

Status: architecture decision and implementation plan. This document does not claim that a 600M model, quantizer, portable runtime, or Android inference integration exists.

## Product editions

Both editions use the same Julia model release, tokenizer, prompt template, inference semantics, and safety policy. They differ only in where inference executes.

### Julia Offline (Android)

- A dedicated Android product flavor named `offline`.
- The release APK bundles the selected quantized model artifact and its manifest.
- On first launch, the app verifies the artifact hash and copies it into app-private storage. The runtime loads it from device storage; it does not need EC2, a VPS, or internet access after installation.
- The app must report model readiness, model version, storage use, and measured memory requirements before enabling inference.
- If the device cannot safely load the model, show a clear unsupported/insufficient-memory state; do not silently fall back to a cloud service.
- User memory and preferences remain separate from model weights and stay on-device unless the user explicitly exports them.

### Julia Cloud (Android)

- A separate Android product flavor named `cloud`.
- The APK contains the frontend, account/session handling, and an authenticated HTTPS inference client; it does not bundle model weights.
- A user-controlled VPS hosts the model artifact and inference service.
- The client displays connection and model status and handles timeouts, cancellation, and interrupted streams.
- No EC2 dependency is required after the final model artifact and service are deployed to the VPS.
- Cloud requests must not silently upload local preferences, app observations, or message content. Send only the user-approved task payload.

## Shared model release

A model release is a versioned bundle, not just a weight file. It must include:

- Quantized model weights in a format supported by both Android and VPS runtimes.
- Tokenizer vocabulary and tokenizer configuration.
- Architecture and tensor-shape metadata.
- Prompt/chat template and special-token definitions.
- Quantization method and precision metadata.
- Exact parameter count, model revision, training-data manifest references, and evaluation report.
- SHA-256 hashes for every artifact and a compatibility version.

The proposed 600M shape in `configs/cpu-600m.toml` uses a 5,248-wide MLP and computes to **600,964,864 parameters** with the current reference parameter-count formula (about 0.16% above the 600M target). Recompute with `scripts/inspect_model_size.jl`; the exact count is implementation-dependent. Run `julia --project=. scripts/inspect_model_size.jl configs/cpu-600m.toml` to recompute the count and storage estimates without allocating the model. The current Julia checkpoint uses Julia Serialization and Float32 tensors. That checkpoint is useful for Julia experiments but is not yet a portable Android/VPS deployment format. A conversion/export path and a production inference runtime must be implemented and tested before either edition can ship the 600M model. Do not assume a GGUF, ONNX, or other format is compatible until a real conversion and numerical-equivalence test passes.

## Size and device budget

For a model near 600 million parameters, approximate weight-only sizes are:

| Weight representation | Approximate weights only |
| --- | ---: |
| FP32 | 2.4 GB |
| FP16 / BF16 | 1.2 GB |
| INT8 | 600 MB |
| 4-bit | 300 MB |

Actual package and runtime size will be larger due to metadata, tokenizer files, alignment, temporary buffers, activations, and runtime libraries. Quantization can affect quality and must be evaluated against the unquantized checkpoint.

The Offline APK may therefore be large. Bundle the model as a versioned asset, verify it, and extract it to app-private storage. Keep enough free storage for both the packaged asset and extracted copy during installation/upgrade. Measure peak RAM and latency on the actual target phone before declaring support. Do not infer support from parameter count alone.

## Training and deployment boundaries

1. Complete the existing 1M training/evaluation gates and preserve its checkpoint.
2. Verify the exact 600M architecture parameter count and add a bounded forward/backward memory-and-throughput benchmark.
3. Implement and test a scalable training backend. The current reference Transformer uses Float32 CPU arrays and a deliberately simple attention implementation; the existing g5 config is only a candidate profile, not evidence of working CUDA training.
4. Prepare a sufficiently large, license-reviewed pretraining corpus with immutable provenance and separate train/validation/test splits. Current synthetic instruction examples are not a pretraining corpus.
5. Decide and test whether 600M is trained from scratch or initialized through a validated smaller-checkpoint expansion. A config edit does not transfer learned capability.
6. Train with resumable checkpoints, monitor validation, and produce a reproducible evaluation report.
7. Export the trained checkpoint to the shared portable artifact format, quantize it, and compare quality and numerical behavior.
8. Test the same artifact on a Linux VPS runtime and an Android runtime.
9. Build `offline` and `cloud` APK flavors from the shared Android project. Verify offline mode with networking disabled and cloud mode against the deployed VPS.
10. Publish model artifacts independently of EC2. The APK release and VPS deployment must use immutable model versions and verified hashes.

## Safety and privacy requirements

- Model output is a proposal, never authorization for device actions.
- Discord and Messenger access remains limited to user-authorized, visible content and explicitly approved workflows.
- Sending messages or other consequential external actions always requires a separate user confirmation.
- Cloud mode must make data transfer visible and minimize payloads. Never upload credentials, private conversations, or the local memory store by default.
- Keep action permissions and confirmation enforcement in trusted app/service code, not in model-generated instructions.

## Current verified limitations

- The active repository has a reference Julia Transformer and a proposed 600M shape estimated at roughly 592M parameters; the exact count must be computed by the implementation before labeling a release 600M.
- The reference checkpoint format is Julia Serialization.
- The reference runtime is CPU-only; CUDA and Android inference backends are not implemented.
- Quantization, portable export, shared Android/VPS inference, cloud authentication, and physical-device performance tests are not implemented.
- The Android app-understanding observer currently reports bounded structural metadata only; it does not provide model-driven navigation or messaging automation.
