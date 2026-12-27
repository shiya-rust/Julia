# Android model packaging and offline inference

## Decision

Julia's Android edition should support a self-contained, offline-first installation. A compatible model artifact may be shipped with the app, but the APK must also include a compatible inference runtime. A GGUF file is model data, not an executable runtime.

For the first integration, keep the model optional and separate from the existing Android UI scaffold until conversion and runtime compatibility are proven. Do not add a placeholder or rename a native checkpoint to `.gguf`.

## Packaging choices

### Bundled in the APK

Place a small, verified model under the Android app's asset resources and configure Android packaging so the model is not compressed. At first launch, the app can copy the asset into app-private storage and verify its manifest hash before opening it with the inference runtime.

Advantages:
- One installation contains the app, model, and runtime.
- Works offline after installation.
- Model files remain in app-private storage.

Trade-offs:
- Increases APK download and installed size.
- Every model update requires a new app build/release.
- The model may be duplicated between the APK and app-private storage if the runtime requires a filesystem path.

### Install-time asset delivery

For a model that makes the base APK too large, package the model as an install-time asset pack. The user still receives it as part of the app installation flow, but the model is delivered separately from the base APK.

Advantages:
- Keeps the base APK smaller.
- Can keep the model associated with the same app release.

Trade-offs:
- Requires Android App Bundle / Play asset-delivery integration and distribution testing.
- Availability and delivery behavior depend on the distribution channel.

### Download after installation

Offer an optional model download with a visible progress state, checksum verification, sufficient-storage check, and recovery for interrupted downloads. This is not the default for Julia's offline-first edition.

## Runtime requirements

The Android package must contain or depend on a runtime that:
- Supports the exact exported Julia architecture and GGUF metadata.
- Supports the model's tokenizer without changing token IDs or byte-fallback behavior.
- Runs on the app's supported Android ABI(s), such as arm64-v8a.
- Uses bounded memory, handles cancellation, and reports load/inference errors.
- Does not grant the model direct Android permissions or execute model output as commands.

The current Android project is only a UI/security scaffold. It has no model loader, native inference library, or GGUF support yet. The current minimum Android SDK setting does not prove inference compatibility.

## Size and memory planning

Approximate raw weight storage, before metadata and alignment:
- 1M parameters: about 2 MB at FP16 or 0.5 MB at an idealized 4-bit average.
- 300M parameters: about 600 MB at FP16 or 150 MB at an idealized 4-bit average.

Actual GGUF files are larger because quantization formats include block scales/metadata and GGUF includes tensor and model metadata. Runtime memory is also higher than the file size because of activations, context/KV buffers, temporary workspaces, and native runtime overhead. The 300M target must be measured on the intended phones before choosing a default quantization.

## Required release gates

1. Prove the model architecture and tokenizer can be represented by the selected GGUF runtime.
2. Export a separate artifact without changing the canonical `.jls` checkpoint.
3. Verify deterministic native-vs-exported outputs and tokenizer round trips.
4. Load and generate on a physical Android device for every supported ABI.
5. Measure cold-start time, peak memory, sustained generation speed, battery/thermal behavior, and storage.
6. Verify offline launch after installation and after app restart.
7. Verify model integrity before loading and fail closed on a hash mismatch.

## Current status

- Android app: scaffold only; no inference connection.
- Frozen 1M Julia checkpoint: remains native `.jls`; no export has been performed.
- GGUF architecture/runtime compatibility: not established.
- APK model bundling: planned, not implemented or device-tested.
- No training or checkpoint modification is part of this plan.
