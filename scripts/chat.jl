#!/usr/bin/env julia
using JuliaAI, Random

length(ARGS) >= 1 || error("Usage: julia --project=. scripts/chat.jl CHECKPOINT.jls [MAX_NEW_TOKENS]")
saved = load_checkpoint(ARGS[1])
saved.tokenizer === nothing && error("Checkpoint has no tokenizer")
max_new = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 128
max_new >= 0 || error("MAX_NEW_TOKENS must be non-negative")
println("Julia reference inference (type /exit to quit).")
while true
    print("\nYou> ")
    flush(stdout)
    line = readline(stdin; keep=true)
    prompt = strip(line)
    prompt == "/exit" && break
    isempty(prompt) && continue
    formatted = "<|user|> " * prompt * " <|assistant|>"
    output_ids = generate(saved.model, saved.tokenizer, formatted;
                          max_new_tokens=max_new, context_length=256,
                          temperature=0.7, top_k=40, rng=Random.default_rng())
    println("Julia> ", strip(decode(saved.tokenizer, output_ids)))
end
