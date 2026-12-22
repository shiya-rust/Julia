# A deliberately small, transparent reference implementation. It is useful for
# correctness tests; the 600M profile needs optimized fused attention and
# GPU-aware batching before any serious pretraining run.
struct Linear
    weight::Matrix{Float32}
    bias::Vector{Float32}
end
Flux.@layer Linear
Linear(input::Int, output::Int) =
    Linear(randn(Float32, output, input) .* sqrt(2f0/input), zeros(Float32, output))
(l::Linear)(x) = l.weight * x .+ l.bias

struct Block
    q::Linear
    k::Linear
    v::Linear
    out::Linear
    up::Linear
    down::Linear
    heads::Int
end
Flux.@layer Block

struct Transformer trainable=(embedding, blocks, final_norm_scale, lm_head)
struct Transformer
    embedding::Matrix{Float32}
    blocks::Vector{Block}
    final_norm_scale::Vector{Float32}
    lm_head::Linear
    config::ModelConfig
end
Flux.@layer Transformer trainable=(embedding, blocks, final_norm_scale, lm_head)

function Transformer(c::ModelConfig; seed::Int=1337)
    Random.seed!(seed)
    h, v = c.hidden_size, c.vocab_size
    blocks = [Block(Linear(h,h), Linear(h,h), Linear(h,h), Linear(h,h),
                    Linear(h,c.intermediate_size), Linear(c.intermediate_size,h),
                    c.num_attention_heads) for _ in 1:c.num_layers]
    Transformer(randn(Float32,h,v) .* sqrt(1f0/h), blocks,
                ones(Float32,h), Linear(h,v), c)
end

function rmsnorm(x, scale)
    x ./ sqrt.(sum(abs2, x; dims=1) ./ size(x,1) .+ 1f-5) .* scale
end

function gelu(x)
    0.5f0 .* x .* (1f0 .+ tanh.(0.79788456f0 .* (x .+ 0.044715f0 .* x.^3)))
end

function (m::Transformer)(ids::AbstractVector{<:Integer})
    h = m.embedding[:, Int.(ids)]
    for b in m.blocks
        x = rmsnorm(h, ones(Float32, size(h,1)))
        q, k, v = b.q(x), b.k(x), b.v(x)
        # Causal attention, reference path. No key/value cache in training.
        n, d = size(q,2), div(size(q,1), b.heads)
        attended = similar(q)
        for head in 0:b.heads-1, t in 1:n
            rows = (head*d+1):((head+1)*d)
            scores = vec(transpose(q[rows,t]) * k[rows,1:t]) ./ sqrt(Float32(d))
            weights = exp.(scores .- maximum(scores))
            weights ./= sum(weights)
            attended[rows,t] = v[rows,1:t] * weights
        end
        h = h .+ b.out(attended)
        h = h .+ b.down(gelu.(b.up(rmsnorm(h, ones(Float32,size(h,1))))))
    end
    m.lm_head(rmsnorm(h, m.final_norm_scale))
end

function parameter_count(m::Transformer)
    n = length(m.embedding) + length(m.final_norm_scale)
    for b in m.blocks, l in (b.q,b.k,b.v,b.out,b.up,b.down)
        n += length(l.weight) + length(l.bias)
    end
    n + length(m.lm_head.weight) + length(m.lm_head.bias)
end
