#!/usr/bin/env julia
using JuliaAI
length(ARGS) in (3,4) || error("Usage: julia --project=. scripts/train_instructions.jl CONFIG.toml TOKENIZER.jls TRAIN.jsonl [VALIDATION.jsonl]")
cfg = load_config(ARGS[1])
tokenizer = load_tokenizer(ARGS[2])
train_records = load_instruction_records(ARGS[3]; expected_split="train")
validation_records = length(ARGS) == 4 ? load_instruction_records(ARGS[4]; expected_split="validation") : nothing
model = Transformer(cfg.model; seed=cfg.training.seed)
println("Julia instruction fine-tuning: $(parameter_count(model)) parameters")
train_instructions!(model, tokenizer, train_records, cfg.training; validation_records)
