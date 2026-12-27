function load_corpus(path::AbstractString)
    isfile(path) || error("Prepared corpus not found: $path. Run scripts/prepare_corpus.jl first.")
    text = strip(read(path, String))
    isempty(text) && error("Prepared corpus is empty")
    text
end

function make_windows(ids::AbstractVector{<:Integer}, sequence_length::Int)
    sequence_length > 0 || error("sequence_length must be positive")
    length(ids) >= sequence_length + 1 ||
        error("Corpus needs at least sequence_length + 1 tokens")
    [(Int.(ids[i:i+sequence_length-1]), Int.(ids[i+1:i+sequence_length]))
     for i in 1:sequence_length:length(ids)-sequence_length]
end

# Build a tokenizer from a bounded prefix sample instead of loading the
# complete training corpus into memory.
function train_tokenizer_from_file(path::AbstractString;
                                   vocab_size::Int=32000,
                                   sample_bytes::Int=16 * 1024 * 1024)
    isfile(path) || error("Corpus not found: $path")
    sample = IOBuffer()
    bytes_read = 0

    open(path, "r") do io
        while !eof(io) && bytes_read < sample_bytes
            line = readline(io; keep=true)
            write(sample, line)
            bytes_read += ncodeunits(line)
        end
    end

    text = String(take!(sample))
    isempty(strip(text)) && error("Tokenizer sample is empty")
    train_tokenizer(text; vocab_size)
end

function corpus_file_sha256(path::AbstractString)
    open(path, "r") do io
        bytes2hex(sha256(io))
    end
end

function tokenizer_sha256(tok::Tokenizer)
    buffer = IOBuffer()
    serialize(buffer, tok)
    bytes2hex(sha256(take!(buffer)))
end

function build_token_cache(path::AbstractString, cache_path::AbstractString,
                           tok::Tokenizer, source_hash::String)
    mkpath(dirname(cache_path))
    tmp_path = cache_path * ".tmp"
    token_count = 0
    buffer = UInt32[]
    sizehint!(buffer, 1_000_000)

    open(tmp_path, "w") do out
        write(out, UInt32(get(tok.vocab, "<bos>", 3)))
        token_count += 1

        open(path, "r") do input
            for line in eachline(input)
                line_ids = encode(tok, line)
                for id in line_ids
                    push!(buffer, UInt32(id))
                end
                token_count += length(line_ids)

                if length(buffer) >= 1_000_000
                    write(out, buffer)
                    empty!(buffer)
                end
            end
        end

        if !isempty(buffer)
            write(out, buffer)
            empty!(buffer)
        end

        write(out, UInt32(get(tok.vocab, "<eos>", 4)))
        token_count += 1
        flush(out)
    end

    mv(tmp_path, cache_path; force=true)

    metadata = Dict(
        "format_version" => 1,
        "source_sha256" => source_hash,
        "tokenizer_sha256" => tokenizer_sha256(tok),
        "token_count" => token_count,
        "token_type" => "UInt32"
    )

    metadata_path = cache_path * ".toml"
    open(metadata_path * ".tmp", "w") do io
        TOML.print(io, metadata)
    end
    mv(metadata_path * ".tmp", metadata_path; force=true)

    println("Created token cache: $cache_path")
    println("Cached tokens: $token_count")
    cache_path
end

function load_or_build_token_cache(path::AbstractString,
                                   cache_path::AbstractString,
                                   tok::Tokenizer)
    source_hash = corpus_file_sha256(path)
    tok_hash = tokenizer_sha256(tok)
    metadata_path = cache_path * ".toml"

    valid_cache = false
    if isfile(cache_path) && isfile(metadata_path)
        try
            metadata = TOML.parsefile(metadata_path)
            valid_cache =
                get(metadata, "format_version", 0) == 1 &&
                get(metadata, "source_sha256", "") == source_hash &&
                get(metadata, "tokenizer_sha256", "") == tok_hash &&
                get(metadata, "token_type", "") == "UInt32" &&
                filesize(cache_path) == 4 * get(metadata, "token_count", 0)
        catch
            valid_cache = false
        end
    end

    if !valid_cache
        println("Building or refreshing token cache...")
        build_token_cache(path, cache_path, tok, source_hash)
    else
        println("Using existing compatible token cache.")
    end

    metadata = TOML.parsefile(metadata_path)
    token_count = Int(metadata["token_count"])
    token_count > 1 || error("Token cache is empty")

    open(cache_path, "r") do io
        Mmap.mmap(io, Vector{UInt32}, (token_count,); shared=false)
    end
end
