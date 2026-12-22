#!/usr/bin/env julia
using JuliaAI

length(ARGS) >= 1 || error("Usage: julia --project=. scripts/train.jl CONFIG.toml [--resume CHECKPOINT]")
(length(ARGS) == 1 || (length(ARGS) == 3 && ARGS[2] == "--resume")) || error("Invalid arguments")
config_path = ARGS[1]
resume = nothing
if length(ARGS) >= 3 && ARGS[2] == "--resume"
    resume = ARGS[3]
end
cfg = load_config(config_path)
text = load_corpus(cfg.training.data_path)
tokenizer = resume === nothing ? train_tokenizer(text; vocab_size=cfg.model.vocab_size) : load_checkpoint(resume).tokenizer
ids = encode(tokenizer, text; add_bos=true, add_eos=true)
model = Transformer(cfg.model; seed=cfg.training.seed)
println("Initialized $(cfg.model.name): $(parameter_count(model)) parameters")
train!(model, ids, cfg.training; tokenizer=tokenizer, resume=resume)
