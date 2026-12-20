#!/usr/bin/env julia
using Random
using Serialization

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    checkpoint = get(ENV, "JULIA_AI_CHECKPOINT", joinpath(root, "checkpoints", "bigram.jls"))
    count = parse(Int, get(ENV, "JULIA_AI_TOKENS", "400"))
    isfile(checkpoint) || error("Checkpoint not found. Run scripts/train_bigram.jl first.")

    model = open(deserialize, checkpoint)
    vocab, W = model.vocab, model.weights
    rng = MersenneTwister(model.seed + 1)
    current = rand(rng, eachindex(vocab))
    print(vocab[current])

    for _ in 1:count
        logits = @view W[:, current]
        m = maximum(logits)
        probs = exp.(logits .- m)
        probs ./= sum(probs)
        r = rand(rng)
        cumulative = 0.0f0
        next = lastindex(vocab)
        for i in eachindex(probs)
            cumulative += probs[i]
            if r <= cumulative
                next = i
                break
            end
        end
        print(vocab[next])
        current = next
    end
    println()
end

main()
