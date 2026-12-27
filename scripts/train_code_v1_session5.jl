using JuliaAI

const RESUME = "checkpoints/julia-1m-code-v1-session4/best.jls"
const CONFIG = "configs/julia-1m-code-v1-session5.toml"

length(ARGS) == 1 && ARGS[1] == "--train" ||
    error("Usage: julia --project=. scripts/train_code_v1_session5.jl --train")

cfg = load_config(CONFIG)
JuliaAI.require_training_memory(cfg.model, cfg.training)

saved = load_checkpoint(RESUME)
saved.optimizer === nothing && error("Resume checkpoint has no optimizer")
saved.tokenizer === nothing && error("Resume checkpoint has no tokenizer")
saved.step == 3500 || error("Expected step 3500, got $(saved.step)")

saved.metadata["best_validation_loss"] = Inf

tokenizer = saved.tokenizer
model = saved.model

for field in (:vocab_size, :hidden_size, :num_layers,
              :num_attention_heads, :intermediate_size, :tie_embeddings)
    getfield(model.config, field) == getfield(cfg.model, field) ||
        error("Checkpoint model mismatch: $field")
end

train_ids = JuliaAI.load_or_build_token_cache(
    cfg.training.data_path,
    "checkpoints/julia-1m-code-v1/train.tokens.u32",
    tokenizer)

validation_ids = JuliaAI.load_or_build_token_cache(
    cfg.training.validation_data_path,
    "checkpoints/julia-1m-code-v1/validation.tokens.u32",
    tokenizer)

println("Starting coding session 5")
println("Resume step: ", saved.step)
println("Target step: ", cfg.training.steps)
println("Additional steps: ", cfg.training.steps - saved.step)
println("Validation batches: ", cfg.training.validation_batches)
println("Optimizer state: restored")
flush(stdout)

train!(model, train_ids, cfg.training;
       tokenizer=tokenizer, resume=saved,
       validation_ids=validation_ids)

println("Coding session 5 completed.")
