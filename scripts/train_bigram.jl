#!/usr/bin/env julia

# Small character-level bigram baseline. This is a pipeline smoke test,
# not the planned ~600M-parameter Transformer.
using Random
using Serialization

function softmax!(p::Vector{Float32}, logits::Vector{Float32})
    m = maximum(logits)
    total = 0.0f0
    @inbounds for i in eachindex(logits)
        p[i] = exp(logits[i] - m)
        total += p[i]
    end
    @inbounds for i in eachindex(p)
        p[i] /= total
    end
    return p
end

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    data_path = get(ENV, "JULIA_AI_DATA", joinpath(root, "data", "raw", "alice_sample.txt"))
    out_path = get(ENV, "JULIA_AI_CHECKPOINT", joinpath(root, "checkpoints", "bigram.jls"))
    epochs = parse(Int, get(ENV, "JULIA_AI_EPOCHS", "20"))
    lr = parse(Float32, get(ENV, "JULIA_AI_LR", "0.05"))
    seed = parse(Int, get(ENV, "JULIA_AI_SEED", "1337"))

    isfile(data_path) || error("Training text not found: $data_path")
    text = read(data_path, String)
    chars = collect(text)
    length(chars) >= 2 || error("Training text must contain at least two characters.")

    vocab = sort!(unique(chars))
    stoi = Dict(c => i for (i, c) in enumerate(vocab))
    ids = [stoi[c] for c in chars]
    n = length(vocab)

    rng = MersenneTwister(seed)
    # Randomly initialized trainable parameters: next-character logits.
    W = randn(rng, Float32, n, n) .* 0.01f0
    logits = zeros(Float32, n)
    probs = similar(logits)
    grad = similar(logits)

    for epoch in 1:epochs
        total_loss = 0.0
        for t in 1:(length(ids) - 1)
            x, y = ids[t], ids[t + 1]
            @views copyto!(logits, W[:, x])
            softmax!(probs, logits)
            total_loss -= log(max(probs[y], 1.0f-9))

            copyto!(grad, probs)
            grad[y] -= 1.0f0
            @views W[:, x] .-= lr .* grad
        end
        println("epoch=$epoch/$epochs mean_loss=$(round(total_loss / (length(ids)-1), digits=4))")
    end

    mkpath(dirname(out_path))
    open(out_path, "w") do io
        serialize(io, (vocab=vocab, weights=W, seed=seed, epochs=epochs, learning_rate=lr))
    end
    println("Saved baseline checkpoint: $out_path")
    println("Vocabulary size: $n | training characters: $(length(ids))")
end

main()
