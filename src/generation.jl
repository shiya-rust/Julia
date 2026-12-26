"""
    generate(model, tokenizer, prompt; max_new_tokens=128, context_length=256,
             temperature=0.8, top_k=40, rng=MersenneTwister(0))

Generate a continuation from a trained checkpoint. This is a small reference
sampler, not a chat-alignment or safety layer.
"""
function generate(model::Transformer, tokenizer::Tokenizer, prompt::AbstractString;
                  max_new_tokens::Int=128, context_length::Int=256,
                  temperature::Real=0.8, top_k::Int=40,
                  rng::AbstractRNG=MersenneTwister(0))
    max_new_tokens >= 0 || error("max_new_tokens must be non-negative")
    context_length > 0 || error("context_length must be positive")
    isfinite(temperature) && temperature >= 0 ||
        error("temperature must be finite and non-negative")
    top_k >= 0 || error("top_k must be non-negative")
    length(tokenizer.inverse) <= model.config.vocab_size ||
        error("Tokenizer vocabulary is larger than model vocabulary")
    ids = encode(tokenizer, prompt)
    isempty(ids) && error("Prompt must contain at least one token")
    all(id -> 1 <= id <= model.config.vocab_size, ids) ||
        error("Prompt token ID is outside the model vocabulary")
    eos_id = get(tokenizer.vocab, "<eos>", 4)
    generated = Int[]
    for _ in 1:max_new_tokens
        context = ids[max(1, length(ids)-context_length+1):end]
        logits = vec(model(context)[:,end])
        next_id = if temperature == 0
            argmax(logits)
        else
            scaled = logits ./ Float32(temperature)
            candidates = if top_k == 0 || top_k >= length(scaled)
                collect(eachindex(scaled))
            else
                sortperm(scaled; rev=true)[1:top_k]
            end
            scores = scaled[candidates]
            weights = exp.(scores .- maximum(scores))
            weights ./= sum(weights)
            threshold = rand(rng)
            cumulative = 0.0
            selected = last(candidates)
            for (candidate, weight) in zip(candidates, weights)
                cumulative += weight
                if threshold <= cumulative
                    selected = candidate
                    break
                end
            end
            selected
        end
        next_id == eos_id && break
        push!(generated, next_id)
        push!(ids, next_id)
    end
    generated
end
