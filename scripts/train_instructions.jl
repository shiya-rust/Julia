#!/usr/bin/env julia
using JuliaAI

length(ARGS) in (3,4,5,6) ||
    error("Usage: julia --project=. scripts/train_instructions.jl CONFIG.toml BASE_CHECKPOINT.jls TRAIN.jsonl [VALIDATION.jsonl] [--resume INSTRUCTION_CHECKPOINT.jls]")
cfg = load_config(ARGS[1])
JuliaAI.require_training_memory(cfg.model, cfg.training)
base = load_checkpoint(ARGS[2])
base.tokenizer === nothing && error("Base checkpoint does not contain a tokenizer")
length(base.tokenizer.inverse) <= cfg.model.vocab_size ||
    error("Tokenizer vocabulary is larger than model vocabulary")

train_records = load_instruction_records(ARGS[3]; expected_split="train")
validation_path = nothing
resume_path = nothing
if length(ARGS) == 4
    validation_path = ARGS[4]
elseif length(ARGS) == 5
    ARGS[4] == "--resume" || error("Expected --resume before instruction checkpoint")
    resume_path = ARGS[5]
elseif length(ARGS) == 6
    validation_path = ARGS[4]
    ARGS[5] == "--resume" || error("Expected --resume before instruction checkpoint")
    resume_path = ARGS[6]
end
validation_records = validation_path === nothing ? nothing :
    load_instruction_records(validation_path; expected_split="validation")

println("Starting supervised instruction fine-tuning from base checkpoint step $(base.step)")
resume_path === nothing ||
    println("Resuming instruction optimizer state from $resume_path")
train_instructions!(base.model, base.tokenizer, train_records, cfg.training;
                    validation_records, resume=resume_path)
