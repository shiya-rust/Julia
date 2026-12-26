#!/usr/bin/env julia
using JuliaAI
length(ARGS) in (3,4) || error("Usage: julia --project=. scripts/train_instructions.jl CONFIG.toml BASE_CHECKPOINT.jls TRAIN.jsonl [VALIDATION.jsonl]")
cfg = load_config(ARGS[1])
base = load_checkpoint(ARGS[2])
base.tokenizer === nothing && error("Base checkpoint does not contain a tokenizer")
length(base.tokenizer.inverse) <= cfg.model.vocab_size ||
    error("Tokenizer vocabulary is larger than model vocabulary")
train_records = load_instruction_records(ARGS[3]; expected_split="train")
validation_records = length(ARGS) == 4 ?
    load_instruction_records(ARGS[4]; expected_split="validation") : nothing
println("Starting supervised instruction fine-tuning from base checkpoint step $(base.step)")
# Instruction tuning is a new optimizer stage; its step counter starts at zero.
train_instructions!(base.model, base.tokenizer, train_records, cfg.training;
                    validation_records)
