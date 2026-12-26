#!/usr/bin/env julia
using JuliaAI
length(ARGS) == 1 || error("Usage: julia --project=. scripts/validate_instructions.jl FILE.jsonl")
validate_instruction_file(ARGS[1])
