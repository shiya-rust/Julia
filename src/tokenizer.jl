struct Tokenizer
    vocab::Dict{String,Int}
    inverse::Vector{String}
    unk_id::Int
end

byte_token(value::UInt8) = "<0x" * uppercase(string(value; base=16, pad=2)) * ">"

function train_tokenizer(text::AbstractString; vocab_size::Int=32000)
    # Word-level vocabulary with a complete UTF-8 byte fallback when capacity allows.
    # This is deterministic and OOV-safe, but is not a BPE/subword tokenizer.
    base_reserved = ["<pad>", "<unk>", "<bos>", "<eos>",
                     "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"]
    vocab_size >= length(base_reserved) ||
        error("vocab_size must fit all reserved chat tokens")
    byte_tokens = vocab_size >= length(base_reserved) + 256 ?
        [byte_token(UInt8(i)) for i in 0:255] : String[]
    reserved = vcat(base_reserved, byte_tokens)
    counts = Dict{String,Int}()
    for token in split(text)
        token in reserved && continue
        counts[token] = get(counts, token, 0) + 1
    end
    ranked = sort!(collect(keys(counts)); by=x -> (-counts[x], x))
    available = max(0, vocab_size - length(reserved))
    words = vcat(reserved, ranked[1:min(length(ranked), available)])
    vocab = Dict(word => i for (i, word) in enumerate(words))
    Tokenizer(vocab, words, vocab["<unk>"])
end

function encode(tok::Tokenizer, text::AbstractString; add_bos::Bool=false, add_eos::Bool=false)
    ids = Int[]
    previous_was_byte_fallback = false
    for word in split(text)
        if haskey(tok.vocab, word)
            push!(ids, tok.vocab[word])
            previous_was_byte_fallback = false
        else
            bytes = codeunits(word)
            byte_ids = [get(tok.vocab, byte_token(byte), tok.unk_id) for byte in bytes]
            if !isempty(bytes) && all(!=(tok.unk_id), byte_ids)
                # Consecutive OOV words otherwise merge into one byte run during decoding.
                if previous_was_byte_fallback
                    push!(ids, tok.vocab[byte_token(UInt8(' '))])
                end
                append!(ids, byte_ids)
                previous_was_byte_fallback = true
            else
                push!(ids, tok.unk_id)
                previous_was_byte_fallback = false
            end
        end
    end
    add_bos && pushfirst!(ids, get(tok.vocab, "<bos>", 3))
    add_eos && push!(ids, get(tok.vocab, "<eos>", 4))
    ids
end

function decode(tok::Tokenizer, ids)
    parts = String[]
    byte_buffer = UInt8[]
    function flush_bytes!()
        if !isempty(byte_buffer)
            push!(parts, String(copy(byte_buffer)))
            empty!(byte_buffer)
        end
    end
    for id in ids
        token = 1 <= id <= length(tok.inverse) ? tok.inverse[id] : "<unk>"
        if startswith(token, "<0x") && endswith(token, ">") && ncodeunits(token) == 6
            parsed = tryparse(UInt8, token[4:5]; base=16)
            if parsed === nothing
                flush_bytes!()
                push!(parts, "<unk>")
            else
                push!(byte_buffer, parsed)
            end
        else
            flush_bytes!()
            push!(parts, token)
        end
    end
    flush_bytes!()
    join(parts, " ")
end

function save_tokenizer(path::AbstractString, tok::Tokenizer)
    mkpath(dirname(path))
    open(path, "w") do io
        serialize(io, tok)
    end
end
load_tokenizer(path::AbstractString) = open(deserialize, path)
