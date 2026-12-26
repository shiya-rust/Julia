#!/usr/bin/env julia
using JuliaAI

length(ARGS) == 1 || error("Usage: julia --project=. scripts/inspect_model_size.jl CONFIG.toml")
cfg = load_config(ARGS[1])
m = cfg.model
parameters = estimate_model_parameters(m)

function human_bytes(value::Integer)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = Float64(value)
    unit = 1
    while amount >= 1024 && unit < length(units)
        amount /= 1024
        unit += 1
    end
    string(round(amount; digits=2), " ", units[unit])
end

println("Julia model size inspection (no model allocation)")
println("name=$(m.name)")
println("architecture=decoder-only-transformer")
println("vocabulary=$(m.vocab_size)")
println("hidden=$(m.hidden_size), layers=$(m.num_layers), heads=$(m.num_attention_heads), mlp=$(m.intermediate_size)")
println("tied_embeddings=$(m.tie_embeddings)")
println("exact_parameters=$parameters")
println("configured_target=$(m.target_parameters)")
println("target_delta=$(parameters - m.target_parameters) ($(round(100 * (parameters - m.target_parameters) / m.target_parameters; digits=3))%)")
println("fp32_weights=$(human_bytes(parameters * 4))")
println("fp16_or_bf16_weights=$(human_bytes(parameters * 2))")
println("int8_weights_lower_bound=$(human_bytes(parameters))")
println("int4_weights_lower_bound=$(human_bytes(cld(parameters, 2)))")
println("fp32_weights_plus_gradients_plus_adamw_state_lower_bound=$(human_bytes(parameters * 16))")
println("inference_workspace_estimate=$(human_bytes(estimate_model_memory(m; bytes_per_parameter=4, context_length=cfg.training.sequence_length)))")
println("NOTE: estimates exclude tokenizer, metadata, runtime, activations beyond the reference estimate, allocator overhead, and Android/VPS packaging.")
println("NOTE: INT8/INT4 sizes are storage lower bounds, not implemented quantization formats.")
println("NOTE: this command does not allocate, train, or provision hardware.")
