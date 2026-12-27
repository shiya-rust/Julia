using JuliaAI

const FOUNDATION = "checkpoints/julia-1m-foundation-continued/latest.jls"
const CONFIG = "configs/julia-1m-code-v1.toml"

length(ARGS) <= 1 || error("Usage: julia --project=. scripts/train_code_v1.jl [--train]")
mode = isempty(ARGS) ? "--prepare" : ARGS[1]
mode in ("--prepare", "--train") || error("Unknown mode: $mode")

cfg = load_config(CONFIG)
JuliaAI.require_training_memory(cfg.model, cfg.training)

isfile(FOUNDATION) || error("Foundation checkpoint missing: $FOUNDATION")
isfile(cfg.training.data_path) || error("Training subset missing")
isfile(cfg.training.validation_data_path) || error("Validation subset missing")

mkpath(cfg.training.checkpoint_dir)

saved = load_checkpoint(FOUNDATION)
hasproperty(saved, :model) || error("Foundation checkpoint has no model")
hasproperty(saved, :tokenizer) || error("Foundation checkpoint has no tokenizer")

tokenizer = saved.tokenizer
tokenizer === nothing && error("Foundation tokenizer is missing")

model = saved.model
for field in (:vocab_size, :hidden_size, :num_layers,
              :num_attention_heads, :intermediate_size, :tie_embeddings)
    getfield(model.config, field) == getfield(cfg.model, field) ||
        error("Foundation model mismatch: $field")
end

length(tokenizer.inverse) <= cfg.model.vocab_size ||
    error("Foundation tokenizer exceeds model vocabulary")

save_tokenizer(joinpath(cfg.training.checkpoint_dir, "tokenizer.jls"), tokenizer)

train_cache = joinpath(cfg.training.checkpoint_dir, "train.tokens.u32")
val_cache = joinpath(cfg.training.checkpoint_dir, "validation.tokens.u32")

println("Preparing training token cache...")
train_ids = JuliaAI.load_or_build_token_cache(
    cfg.training.data_path, train_cache, tokenizer)

println("Preparing validation token cache...")
validation_ids = JuliaAI.load_or_build_token_cache(
    cfg.training.validation_data_path, val_cache, tokenizer)

println("Foundation checkpoint step: ", saved.step)
println("Tokenizer vocabulary: ", length(tokenizer.inverse))
println("Training tokens: ", length(train_ids))
println("Validation tokens: ", length(validation_ids))
println("Coding checkpoint directory: ", cfg.training.checkpoint_dir)

if mode == "--prepare"
    println("PREPARATION COMPLETE. Training has NOT started.")
    println("To start later: julia --project=. scripts/train_code_v1.jl --train")
else
    println("Starting coding warm-start with fresh optimizer state.")
    train!(model, train_ids, cfg.training;
           tokenizer=tokenizer, validation_ids=validation_ids)
    println("Coding training completed.")
end
