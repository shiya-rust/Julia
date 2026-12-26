# Julia Hardware Portability Specification

Status: CPU reference path and hashed checkpoint-manifest validation are implemented. Accelerator discovery/selection and non-CPU backends are not implemented.

## Goal

Run compatible Julia model artifacts on different devices without tying the assistant to one EC2 instance. Training and inference are separate workloads with separate hardware requirements.

## Device capability probe

A future runtime should collect:

- Operating system and version.
- CPU architecture and available logical cores.
- Available system RAM (not just installed RAM).
- Accelerator vendor/model and runtime availability.
- Available VRAM or unified memory.
- Supported numeric types and kernels.
- Free disk space and model artifact size.
- Runtime, driver, and backend versions.

Do not upload device identifiers or detailed hardware fingerprints unless necessary and explicitly disclosed.

## Backend selection

Selection order is capability-based, not vendor-name-based:

1. Validate the model artifact and tokenizer compatibility.
2. Estimate memory for weights, context/KV cache, runtime buffers, and temporary workspace.
3. Reserve memory for the OS and other applications.
4. Choose the fastest verified backend that fits the configured memory budget.
5. Fall back to CPU when acceleration is unavailable or fails its self-test.
6. Refuse to load if no safe profile fits; explain which requirement failed.

Potential future backends:

| Platform | Candidate backend | Status |
|---|---|---|
| Linux CPU | Julia CPU reference / optimized BLAS | Reference path exists; needs benchmarks |
| NVIDIA GPU | CUDA.jl or a compatible inference engine | Not implemented |
| AMD GPU | ROCm-compatible runtime where supported | Not implemented |
| Apple GPU | Metal-compatible runtime | Not implemented |
| Android CPU | Android-compatible native inference runtime | Not implemented |
| Android GPU/NPU | Supported vendor/mobile delegate | Not implemented |

Backend availability depends on operating system, device, driver, package, and model support. No platform should be advertised as supported until a real load, inference, and correctness test passes.

## Model artifact manifest

The current `write_model_manifest` helper writes a TOML manifest containing the model family, serialized checkpoint filename, SHA-256, byte size, parameter count, tokenizer vocabulary size, core architecture fields, and the CPU-reference/FP32 designation. `validate_model_manifest` verifies the hash, size, parameter count, and architecture fields before deployment. This is an initial integrity/compatibility manifest, not yet a full release manifest. A production manifest should additionally include:

- Model family and exact architecture revision.
- Parameter count and tokenizer revision.
- Weight format and quantization method.
- Required runtime/backend versions.
- Minimum tested RAM/VRAM, context length, and batch size.
- Test devices and measured peak memory/tokens per second.
- Evaluation results and known limitations.
- SHA-256 hashes for all artifacts.

## Precision and quantization

FP32 is the reference numerical format. FP16/BF16 should be used only where supported and validated. INT8 and INT4 are future deployment formats requiring quantization-aware evaluation. Smaller files do not guarantee faster execution or acceptable quality.

## Training versus inference

Inference loads existing weights and generates output. Training additionally requires gradients, optimizer state, activations, and data pipeline memory. A device that can run a quantized model may not be capable of training the same model. Training readiness must be measured independently.

## Compatibility gates

- [ ] CPU reference forward pass and output parity test.
- [ ] Backend self-test and graceful fallback.
- [ ] Peak memory probe including context cache.
- [x] Checkpoint hash, parameter-count, and architecture mismatch rejection via the initial TOML manifest.\n- [ ] Tokenizer revision and runtime-version mismatch rejection.
- [ ] Quantized output quality regression evaluation.
- [ ] Checkpoint portability test between CPU and supported accelerator.
- [ ] Android load/inference test on named physical devices.
- [ ] No backend marked supported based only on dependency installation.
