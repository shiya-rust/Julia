# Transparent reference implementation. Optimize only after correctness tests pass.
struct Linear
    weight::Matrix{Float32}
    bias::Vector{Float32}
end
Flux.@layer Linear
Linear(rng::AbstractRNG, input::Int, output::Int) =
    Linear(randn(rng, Float32, output, input) .* sqrt(2f0/input), zeros(Float32, output))
(l::Linear)(x) = l.weight * x .+ reshape(l.bias, :, 1)

struct Block
    q::Linear
    k::Linear
    v::Linear
    out::Linear
    up::Linear
    down::Linear
    attn_norm_scale::Vector{Float32}
    mlp_norm_scale::Vector{Float32}
    heads::Int
end
Flux.@layer Block

struct Transformer
    embedding::Matrix{Float32}
    blocks::Vector{Block}
    final_norm_scale::Vector{Float32}
    output_projection::Union{Nothing,Matrix{Float32}}
    config::ModelConfig
end
Flux.@layer Transformer trainable=(embedding, blocks, final_norm_scale, output_projection)

function validate_model_config(c::ModelConfig)
    all(>(0), (c.vocab_size, c.hidden_size, c.num_layers,
               c.num_attention_heads, c.intermediate_size, c.target_parameters)) ||
        error("Model dimensions and target_parameters must be positive")
    c.hidden_size % c.num_attention_heads == 0 ||
        error("hidden_size must be divisible by num_attention_heads")
    iseven(div(c.hidden_size, c.num_attention_heads)) ||
        error("Each attention head must have an even dimension for rotary embeddings")
    true
end

function Transformer(c::ModelConfig; seed::Int=1337)
    validate_model_config(c)
    rng = MersenneTwister(seed)
    h, v = c.hidden_size, c.vocab_size
    blocks = [Block(
        Linear(rng,h,h), Linear(rng,h,h), Linear(rng,h,h), Linear(rng,h,h),
        Linear(rng,h,c.intermediate_size), Linear(rng,c.intermediate_size,h),
        ones(Float32,h), ones(Float32,h), c.num_attention_heads
    ) for _ in 1:c.num_layers]
    embedding = randn(rng, Float32, h, v) .* sqrt(1f0/h)
    output_projection = c.tie_embeddings ? nothing :
        randn(rng, Float32, v, h) .* sqrt(1f0/h)
    Transformer(embedding, blocks, ones(Float32,h), output_projection, c)
end

function rmsnorm(x, scale)
    x ./ sqrt.(sum(abs2, x; dims=1) ./ size(x,1) .+ 1f-5) .* reshape(scale, :, 1)
end

function apply_rope(x, heads)
    hidden, sequence = size(x)
    hidden % heads == 0 || error("Attention width must be divisible by head count")
    head_dim = div(hidden, heads)
    iseven(head_dim) || error("Rotary attention requires an even head dimension")
    half = div(head_dim, 2)
    inverse_frequencies = exp.(Float32.(0:half-1) .* (-2f0 * log(10000f0) / head_dim))
    # Build immutable per-position/per-head outputs so reverse-mode AD can trace this path.
    columns = [vcat([begin
        rows = (head * head_dim + 1):((head + 1) * head_dim)
        part = x[rows, position]
        angle = inverse_frequencies .* (position - 1)
        cosine, sine = cos.(angle), sin.(angle)
        even, odd = part[1:2:end], part[2:2:end]
        vec(permutedims(hcat(even .* cosine .- odd .* sine,
                             even .* sine .+ odd .* cosine)))
    end for head in 0:heads-1]...) for position in 1:sequence]
    hcat(columns...)
end

function gelu(x)
    0.5f0 .* x .* (1f0 .+ tanh.(0.79788456f0 .* (x .+ 0.044715f0 .* x.^3)))
end

function (m::Transformer)(ids::AbstractVector{<:Integer})
    isempty(ids) && error("Input token sequence cannot be empty")
    all(id -> 1 <= id <= size(m.embedding, 2), ids) ||
        error("Input token ID is outside the model vocabulary")
    h = m.embedding[:, Int.(ids)]
    for b in m.blocks
        x = rmsnorm(h, b.attn_norm_scale)
        q, k, v = apply_rope(b.q(x), b.heads), apply_rope(b.k(x), b.heads), b.v(x)
        # Reference causal attention; deliberately favors clarity over speed.
        n, d = size(q,2), div(size(q,1), b.heads)
        columns = [vcat([begin
            rows = (head*d+1):((head+1)*d)
            scores = vec(transpose(q[rows,t]) * k[rows,1:t]) ./ sqrt(Float32(d))
            weights = exp.(scores .- maximum(scores))
            weights ./ sum(weights)
            v[rows,1:t] * weights
        end for head in 0:b.heads-1]...) for t in 1:n]
        h = h .+ b.out(hcat(columns...))
        h = h .+ b.down(gelu.(b.up(rmsnorm(h, b.mlp_norm_scale))))
    end
    normalized = rmsnorm(h, m.final_norm_scale)
    m.output_projection === nothing ?
        transpose(m.embedding) * normalized :
        m.output_projection * normalized
end

function parameter_count(m::Transformer)
    n = length(m.embedding) + length(m.final_norm_scale)
    m.output_projection === nothing || (n += length(m.output_projection))
    for b in m.blocks
        n += length(b.attn_norm_scale) + length(b.mlp_norm_scale)
        for l in (b.q,b.k,b.v,b.out,b.up,b.down)
            n += length(l.weight) + length(l.bias)
        end
    end
    n
end
