#!/usr/bin/env julia
using JuliaAI

length(ARGS) in (1, 2) ||
    error("Usage: julia --project=. scripts/train.jl CONFIG.toml [RESUME_CHECKPOINT]")

cfg = load_config(ARGS[1])
JuliaAI.require_training_memory(cfg.model, cfg.training)

isfile(cfg.training.data_path) ||
    error("Training corpus not found: $(cfg.training.data_path)")

mkpath(cfg.training.checkpoint_dir)

resume_path = length(ARGS) == 2 ? abspath(ARGS[2]) : nothing

if isnothing(resume_path)
    tokenizer = JuliaAI.train_tokenizer_from_file(
        cfg.training.data_path;
        vocab_size=cfg.model.vocab_size
    )
    cache_path = joinpath(cfg.training.checkpoint_dir, "train.tokens.u32")
else
    isfile(resume_path) ||
        error("Resume checkpoint not found: $resume_path")

    saved = JuliaAI.load_checkpoint(resume_path)
    hasproperty(saved, :tokenizer) ||
        error("Resume checkpoint does not contain a tokenizer")

    tokenizer = saved.tokenizer
    isnothing(tokenizer) &&
        error("Resume checkpoint contains no tokenizer")

    cache_path = joinpath(dirname(resume_path), "train.tokens.u32")
    println("Resuming from: $resume_path")
    println("Reusing tokenizer and token cache from original checkpoint")
end

save_tokenizer(
    joinpath(cfg.training.checkpoint_dir, "tokenizer.jls"),
    tokenizer
)

ids = JuliaAI.load_or_build_token_cache(
    cfg.training.data_path,
    cache_path,
    tokenizer
)

model = Transformer(cfg.model; seed=cfg.training.seed)

println("Model: $(cfg.model.name)")
println("Parameters: $(parameter_count(model))")
println("Training tokens: $(length(ids))")
println("Storage: memory-mapped UInt32")
println(isnothing(resume_path) ?
        "Starting base-model training..." :
        "Continuing foundation training...")

train!(
    model,
    ids,
    cfg.training;
    tokenizer,
    resume=resume_path
)

checkpoint_path = joinpath(cfg.training.checkpoint_dir, "latest.jls")
manifest_path = joinpath(cfg.training.checkpoint_dir, "model-manifest.toml")

write_model_manifest(manifest_path, checkpoint_path)
validate_model_manifest(manifest_path, checkpoint_path;
                        expected_config=cfg.model)

println("Training completed: $checkpoint_path")
