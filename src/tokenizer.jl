struct Tokenizer
    vocab::Dict{String,Int}
    inverse::Vector{String}
    unk_id::Int
end

function train_tokenizer(text::AbstractString; vocab_size::Int=32000)
    # Deterministic whitespace-token vocabulary. This is a baseline tokenizer,
    # not BPE; replace only after its serialization and corpus tests pass.
    counts = Dict{String,Int}()
    for token in split(text)
        counts[token] = get(counts, token, 0) + 1
    end
    ranked = sort!(collect(keys(counts)); by=x -> (-counts[x], x))
    reserved = ["<pad>", "<unk>", "<bos>", "<eos>",
                "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"]
    words = vcat(reserved, filter(x -> !(x in reserved), ranked)[1:min(length(ranked), max(0, vocab_size-length(reserved)))])
    vocab = Dict(word => i for (i, word) in enumerate(words))
    Tokenizer(vocab, words, vocab["<unk>"])
end

function encode(tok::Tokenizer, text::AbstractString; add_bos::Bool=false, add_eos::Bool=false)
    ids = [get(tok.vocab, word, tok.unk_id) for word in split(text)]
    add_bos && pushfirst!(ids, get(tok.vocab, "<bos>", 3))
    add_eos && push!(ids, get(tok.vocab, "<eos>", 4))
    ids
end

function decode(tok::Tokenizer, ids)
    join((1 <= id <= length(tok.inverse) ? tok.inverse[id] : "<unk>" for id in ids), " ")
end

function save_tokenizer(path::AbstractString, tok::Tokenizer)
    mkpath(dirname(path))
    open(path, "w") do io
        serialize(io, tok)
    end
end
load_tokenizer(path::AbstractString) = open(deserialize, path)
