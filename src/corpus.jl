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
