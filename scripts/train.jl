#!/usr/bin/env julia
using JuliaAI

length(ARGS) >= 1 || error("Usage: julia --project=. scripts/train.jl CONFIG.toml [--resume CHECKPOINT]")
(length(ARGS) == 1 || (length(ARGS) == 3 && ARGS[2] == "--resume")) || error("Invalid arguments")
config_path = ARGS[1]
resume_path = length(ARGS) == 3 ? ARGS[3] : nothing
cfg = load_config(config_path)
text = load_corpus(cfg.training.data_path)
saved = resume_path === nothing ? nothing : load_checkpoint(resume_path)
tokenizer = saved === nothing ? train_tokenizer(text; vocab_size=cfg.model.vocab_size) : saved.tokenizer
ids = encode(tokenizer, text; add_bos=true, add_eos=true)
validation_ids = isfile(cfg.training.validation_data_path) ?
    encode(tokenizer, load_corpus(cfg.training.validation_data_path); add_bos=true, add_eos=true) : nothing
if validation_ids === nothing
    @warn "Validation file not found; training without periodic validation" path=cfg.training.validation_data_path
end
model = saved === nothing ? Transformer(cfg.model; seed=cfg.training.seed) : saved.model
println("Initialized $(cfg.model.name): $(parameter_count(model)) parameters")
train!(model, ids, cfg.training; tokenizer, resume=saved, validation_ids)

checkpoint_path = joinpath(cfg.training.checkpoint_dir, "latest.jls")
manifest_path = joinpath(cfg.training.checkpoint_dir, "model-manifest.toml")
write_model_manifest(manifest_path, checkpoint_path)
validate_model_manifest(manifest_path, checkpoint_path; expected_config=cfg.model)
println("Training complete; verified checkpoint: $checkpoint_path")
println("Inference manifest: $manifest_path")
