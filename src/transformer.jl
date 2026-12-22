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
(l::Linear)(x) = l.weight * x .+ reshape(l.bias, :, 1)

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

struct Transformer
    embedding::Matrix{Float32}
    blocks::Vector{Block}
    final_norm_scale::Vector{Float32}
    config::ModelConfig
end
Flux.@layer Transformer trainable=(embedding, blocks, final_norm_scale)

function Transformer(c::ModelConfig; seed::Int=1337)
    Random.seed!(seed)
    h, v = c.hidden_size, c.vocab_size
    blocks = [Block(Linear(h,h), Linear(h,h), Linear(h,h), Linear(h,h),
                    Linear(h,c.intermediate_size), Linear(c.intermediate_size,h),
                    c.num_attention_heads) for _ in 1:c.num_layers]
    Transformer(randn(Float32,h,v) .* sqrt(1f0/h), blocks,
                ones(Float32,h), c)
end

function rmsnorm(x, scale)
    x ./ sqrt.(sum(abs2, x; dims=1) ./ size(x,1) .+ 1f-5) .* reshape(scale, :, 1)
end

function apply_rope(x, heads)
    head_dim = div(size(x, 1), heads)
    iseven(head_dim) || error("Rotary attention requires an even head dimension")
    half = div(head_dim, 2)
    columns = [vcat([begin
        rows = (head * head_dim + 1):((head + 1) * head_dim)
        part = x[rows, t]
        angle = Float32.(0:half-1) .* (-2f0 * log(10000f0) / head_dim) .* (t - 1)
        c, s = cos.(angle), sin.(angle)
        even, odd = part[1:2:end], part[2:2:end]
        vec(permutedims(hcat(even .* c .- odd .* s,
                             even .* s .+ odd .* c)))
    end for head in 0:heads-1]...) for t in 1:size(x, 2)]
    hcat(columns...)
end

function gelu(x)
    0.5f0 .* x .* (1f0 .+ tanh.(0.79788456f0 .* (x .+ 0.044715f0 .* x.^3)))
end

function (m::Transformer)(ids::AbstractVector{<:Integer})
    h = m.embedding[:, Int.(ids)]
    for b in m.blocks
        x = rmsnorm(h, ones(Float32, size(h,1)))
        q, k, v = apply_rope(b.q(x), b.heads), apply_rope(b.k(x), b.heads), b.v(x)
        # Causal attention, reference path. No key/value cache in training.
        n, d = size(q,2), div(size(q,1), b.heads)
        columns = [vcat([begin
            rows = (head*d+1):((head+1)*d)
            scores = vec(transpose(q[rows,t]) * k[rows,1:t]) ./ sqrt(Float32(d))
            weights = exp.(scores .- maximum(scores))
            weights ./ sum(weights)
            v[rows,1:t] * weights
        end for head in 0:b.heads-1]...) for t in 1:n]
        attended = hcat(columns...)
        h = h .+ b.out(attended)
        h = h .+ b.down(gelu.(b.up(rmsnorm(h, ones(Float32,size(h,1))))))
    end
    transpose(m.embedding) * rmsnorm(h, m.final_norm_scale)
end

function parameter_count(m::Transformer)
    n = length(m.embedding) + length(m.final_norm_scale)
    for b in m.blocks, l in (b.q,b.k,b.v,b.out,b.up,b.down)
        n += length(l.weight) + length(l.bias)
    end
    n
end
