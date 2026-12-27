struct RuntimeCapabilities
    os::String
    architecture::String
    logical_cpus::Int
    total_memory_bytes::UInt64
    free_memory_bytes::UInt64
    accelerator::String
    backend::String
end

function linux_available_memory_bytes()
    if Sys.islinux() && isfile("/proc/meminfo")
        for line in eachline("/proc/meminfo")
            if startswith(line, "MemAvailable:")
                fields = split(line)
                length(fields) >= 2 && return parse(UInt64, fields[2]) * UInt64(1024)
            end
        end
    end
    try
        UInt64(Sys.free_memory())
    catch
        UInt64(0)
    end
end

function detect_runtime()
    total = try UInt64(Sys.total_memory()) catch; UInt64(0) end
    free = linux_available_memory_bytes()
    RuntimeCapabilities(string(Sys.KERNEL), string(Sys.ARCH), Sys.CPU_THREADS,
                        total, free, "unknown", "cpu")
end

function estimate_model_parameters(config::ModelConfig)
    validate_model_config(config)
    h, v, i, layers = config.hidden_size, config.vocab_size,
                      config.intermediate_size, config.num_layers
    embedding = h * v
    output = config.tie_embeddings ? 0 : h * v
    final_norm = h
    per_layer = 4 * (h * h + h) + (i * h + i) + (h * i + h) + 2 * h
    embedding + output + final_norm + layers * per_layer
end

function estimate_model_memory(config::ModelConfig; bytes_per_parameter::Int=4,
                               context_length::Int=256, batch_size::Int=1)
    bytes_per_parameter > 0 || error("bytes_per_parameter must be positive")
    context_length > 0 && batch_size > 0 ||
        error("context_length and batch_size must be positive")
    parameters = estimate_model_parameters(config)
    weights = UInt64(parameters) * UInt64(bytes_per_parameter)
    # Conservative reference-inference workspace estimate; not a guarantee.
    workspace = UInt64(batch_size) * UInt64(context_length) *
                UInt64(config.hidden_size) * UInt64(8)
    weights + workspace
end

# Conservative FP32 training estimate. This is a planning bound, not a
# measurement of the allocations made by Flux or the Julia allocator.
function estimate_training_memory(config::ModelConfig;
                                  context_length::Int=256, batch_size::Int=1)
    context_length > 0 && batch_size > 0 ||
        error("context_length and batch_size must be positive")

    parameters = BigInt(estimate_model_parameters(config))
    h = BigInt(config.hidden_size)
    layers = BigInt(config.num_layers)
    heads = BigInt(config.num_attention_heads)
    seq = BigInt(context_length)
    batch = BigInt(batch_size)

    # FP32 weights + gradients + AdamW first/second moments.
    training_state = parameters * 16

    # Approximate retained layer activations for forward/backward.
    activations = batch * seq * h * layers * 4 * 12

    # Attention score/probability and intermediate workspace allowance.
    attention = batch * layers * heads * seq * seq * 4 * 2
    workspace = batch * seq * h * 4 * 8

    total = training_state + activations + attention + workspace
    total <= typemax(UInt64) || error("Training memory estimate overflow")
    UInt64(total)
end

function select_training_profile(config::ModelConfig, training::TrainingConfig,
                                 caps::RuntimeCapabilities=detect_runtime();
                                 reserve_bytes::UInt64=UInt64(2) * 1024^3,
                                 batch_size::Int=training.micro_batch_size)
    needed = estimate_training_memory(config;
        context_length=training.sequence_length, batch_size)
    usable = caps.free_memory_bytes > reserve_bytes ?
        caps.free_memory_bytes - reserve_bytes : UInt64(0)
    fits = usable >= needed

    (backend=:cpu, precision=:fp32, estimated_bytes=needed,
     available_bytes=caps.free_memory_bytes, reserve_bytes,
     usable_bytes=usable, fits,
     reason=fits ? "Estimated training memory fits the available budget" :
                   "Insufficient available memory after safety reserve")
end

function require_training_memory(config::ModelConfig, training::TrainingConfig;
                                  caps::RuntimeCapabilities=detect_runtime(),
                                  reserve_bytes::UInt64=UInt64(2) * 1024^3)
    profile = select_training_profile(config, training, caps; reserve_bytes)
    mib(x) = round(Float64(x) / 1024^2; digits=1)

    println("Training memory preflight:")
    println("  estimated requirement: $(mib(profile.estimated_bytes)) MiB")
    println("  available memory:      $(mib(profile.available_bytes)) MiB")
    println("  safety reserve:        $(mib(profile.reserve_bytes)) MiB")
    println("  usable memory:         $(mib(profile.usable_bytes)) MiB")

    profile.fits || error("Training stopped before model loading: $(profile.reason)")
    profile
end

function select_runtime_profile(config::ModelConfig, caps::RuntimeCapabilities=detect_runtime();
                                reserve_bytes::UInt64=UInt64(2) * 1024^3,
                                bytes_per_parameter::Int=4,
                                context_length::Int=256, batch_size::Int=1)
    needed = estimate_model_memory(config; bytes_per_parameter, context_length, batch_size)
    usable = caps.free_memory_bytes > reserve_bytes ? caps.free_memory_bytes - reserve_bytes : UInt64(0)
    fits = usable >= needed
    (backend=:cpu, precision=:fp32, estimated_bytes=needed,
     usable_bytes=usable, fits=fits,
     reason=fits ? "CPU profile fits conservative free-memory estimate" :
                   "Insufficient free memory after safety reserve")
end

function load_runtime_checkpoint(path::AbstractString, config::ModelConfig;
                                caps::RuntimeCapabilities=detect_runtime(),
                                reserve_bytes::UInt64=UInt64(2) * 1024^3)
    profile = select_runtime_profile(config, caps; reserve_bytes)
    profile.fits || error("Model does not fit this runtime's conservative memory budget: $(profile.reason)")
    saved = load_checkpoint(path)
    parameter_count(saved.model) > 0 || error("Checkpoint contains an empty model")
    saved_config = saved.model.config
    fields = (:vocab_size, :hidden_size, :num_layers, :num_attention_heads,
              :intermediate_size, :tie_embeddings)
    all(getfield(saved_config, field) == getfield(config, field) for field in fields) ||
        error("Checkpoint and requested model configurations do not match")
    (model=saved.model, tokenizer=saved.tokenizer, checkpoint=saved,
     capabilities=caps, profile=profile)
end


function checkpoint_sha256(path::AbstractString)
    isfile(path) || error("Checkpoint file not found: $path")
    open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function write_model_manifest(manifest_path::AbstractString, checkpoint_path::AbstractString)
    saved = load_checkpoint(checkpoint_path)
    model = saved.model
    config = model.config
    manifest = Dict{String,Any}(
        "manifest_version" => 1,
        "model_family" => "JuliaAI decoder-only reference transformer",
        "artifact_format" => "Julia Serialization",
        "checkpoint_file" => basename(checkpoint_path),
        "checkpoint_sha256" => checkpoint_sha256(checkpoint_path),
        "checkpoint_bytes" => filesize(checkpoint_path),
        "parameter_count" => parameter_count(model),
        "tokenizer_vocab_size" => saved.tokenizer === nothing ? 0 : length(saved.tokenizer.inverse),
        "vocab_size" => config.vocab_size,
        "hidden_size" => config.hidden_size,
        "num_layers" => config.num_layers,
        "num_attention_heads" => config.num_attention_heads,
        "intermediate_size" => config.intermediate_size,
        "tie_embeddings" => config.tie_embeddings,
        "backend" => "cpu-reference",
        "precision" => "fp32",
        "verified_accelerators" => String[]
    )
    target = abspath(manifest_path)
    mkpath(dirname(target))
    tmp, io = mktemp(dirname(target))
    try
        TOML.print(io, manifest)
        flush(io)
        close(io)
        Sys.isunix() && chmod(tmp, 0o600)
        mv(tmp, target; force=true)
    finally
        isopen(io) && close(io)
        isfile(tmp) && rm(tmp; force=true)
    end
    target
end

function validate_model_manifest(manifest_path::AbstractString, checkpoint_path::AbstractString;
                                 expected_config=nothing)
    isfile(manifest_path) || error("Model manifest not found: $manifest_path")
    manifest = TOML.parsefile(manifest_path)
    get(manifest, "manifest_version", 0) == 1 ||
        error("Unsupported model manifest version")
    get(manifest, "checkpoint_sha256", "") == checkpoint_sha256(checkpoint_path) ||
        error("Checkpoint SHA-256 does not match the model manifest")
    get(manifest, "checkpoint_bytes", -1) == filesize(checkpoint_path) ||
        error("Checkpoint size does not match the model manifest")
    saved = load_checkpoint(checkpoint_path)
    get(manifest, "parameter_count", -1) == parameter_count(saved.model) ||
        error("Checkpoint parameter count does not match the model manifest")
    config = saved.model.config
    for field in (:vocab_size, :hidden_size, :num_layers, :num_attention_heads,
                  :intermediate_size, :tie_embeddings)
        get(manifest, String(field), nothing) == getfield(config, field) ||
            error("Checkpoint configuration does not match manifest field $field")
    end
    if expected_config !== nothing
        for field in (:vocab_size, :hidden_size, :num_layers, :num_attention_heads,
                      :intermediate_size, :tie_embeddings)
            getfield(expected_config, field) == getfield(config, field) ||
                error("Checkpoint configuration does not match requested field $field")
        end
    end
    manifest
end
