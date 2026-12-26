struct RuntimeCapabilities
    os::String
    architecture::String
    logical_cpus::Int
    total_memory_bytes::UInt64
    free_memory_bytes::UInt64
    accelerator::String
    backend::String
end

function detect_runtime()
    total = try UInt64(Sys.total_memory()) catch; UInt64(0) end
    free = try UInt64(Sys.free_memory()) catch; UInt64(0) end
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
    per_layer = 4 * (h * h + h) + (i * h + i) + (h * i + h)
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

function select_runtime_profile(config::ModelConfig, caps::RuntimeCapabilities=detect_runtime();
                                reserve_bytes::UInt64=UInt64(2) * 1024^3,
                                bytes_per_parameter::Int=4)
    needed = estimate_model_memory(config; bytes_per_parameter)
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
