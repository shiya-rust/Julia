#!/usr/bin/env julia
using JuliaAI

length(ARGS) >= 1 || error("Usage: julia --project=. scripts/train.jl CONFIG.toml [--resume CHECKPOINT]")
config_path = ARGS[1]
resume = nothing
if length(ARGS) >= 3 && ARGS[2] == "--resume"
    resume = ARGS[3]
end
cfg = load_config(config_path)
text = load_corpus(cfg.training.data_path)
tokenizer = train_tokenizer(text; vocab_size=cfg.model.vocab_size)
ids = encode(tokenizer, text; add_bos=true, add_eos=true)
save_tokenizer(joinpath(cfg.training.checkpoint_dir, "tokenizer.jls"), tokenizer)
model = Transformer(cfg.model; seed=cfg.training.seed)
println("Initialized $(cfg.model.name): $(parameter_count(model)) parameters")
train!(model, ids, cfg.training; tokenizer=tokenizer, resume=resume)
