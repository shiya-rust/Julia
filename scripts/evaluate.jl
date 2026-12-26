#!/usr/bin/env julia
using JuliaAI

function main(args)
    length(args) in (2,3) || error("Usage: julia --project=. scripts/evaluate.jl CHECKPOINT.jls TEXT_FILE [CONTEXT_LENGTH]")
    saved = load_checkpoint(args[1])
    text = strip(read(args[2], String))
    context_length = length(args) == 3 ? parse(Int, args[3]) : 256
    context_length > 0 || error("CONTEXT_LENGTH must be positive")
    ids = encode(saved.tokenizer, text)
    length(ids) > 1 || error("Evaluation text must contain at least two tokens")

    total = 0.0
    count = 0
    for i in 1:length(ids)-1
        first_context = max(1, i - context_length + 1)
        logits = saved.model(ids[first_context:i])
        column = logits[:,end]
        mx = maximum(column)
        total += log(sum(exp.(column .- mx))) + mx - column[ids[i+1]]
        count += 1
    end

    nll = total / count
    println("tokens=$count")
    println("loss=$nll")
    println("perplexity=$(exp(nll))")
end

main(ARGS)
