#!/usr/bin/env julia
using SHA, TOML

length(ARGS) in (1,2) || error("Usage: julia scripts/prepare_corpus.jl RAW_DIR [OUTPUT_DIR]")
raw_dir = abspath(ARGS[1])
out_dir = abspath(length(ARGS) == 2 ? ARGS[2] : "data/prepared")
isdir(raw_dir) || error("Raw data directory does not exist: $raw_dir")
files = sort([joinpath(root, f) for (root, _, names) in walkdir(raw_dir) for f in names if isfile(joinpath(root, f))])
isempty(files) && error("No input files found in $raw_dir")

seen = Set{String}()
documents = Tuple{String,String}[]
splits = Dict("train"=>String[], "validation"=>String[], "test"=>String[])
sources = Any[]
for path in files
    raw = read(path, String)
    docs = filter(x -> !isempty(x), strip.(split(replace(raw, "\r\n"=>"\n"), r"\n\s*\n")))
    accepted = 0
    for doc in docs
        normalized = join(split(doc), " ")
        isempty(normalized) && continue
        digest = bytes2hex(sha256(codeunits(normalized)))
        digest in seen && continue
        push!(seen, digest)
        push!(documents, (digest, normalized))
        accepted += 1
    end
    push!(sources, Dict("path"=>relpath(path, raw_dir),
        "sha256"=>bytes2hex(sha256(read(path))), "unique_documents"=>accepted))
end

# Rank documents by stable content hash. Keep at least one document in each
# holdout for tiny smoke corpora; fail rather than silently emit empty splits.
sort!(documents; by=first)
count_documents = length(documents)
count_documents >= 3 || error("Need at least three unique paragraphs to create train/validation/test splits; found $count_documents")
test_count = max(1, floor(Int, count_documents * 0.05))
validation_count = max(1, floor(Int, count_documents * 0.05))
train_count = count_documents - validation_count - test_count
train_count > 0 || error("Not enough unique paragraphs after reserving validation and test splits")
for (index, (_, doc)) in enumerate(documents)
    split = index <= train_count ? "train" :
            index <= train_count + validation_count ? "validation" : "test"
    push!(splits[split], doc)
end

mkpath(out_dir)
for name in ("train", "validation", "test")
    open(joinpath(out_dir, name * ".txt"), "w") do io
        for doc in splits[name]
            println(io, doc, "\n")
        end
    end
end
manifest = Dict("format_version"=>1,
    "split_policy"=>"stable SHA-256 rank with 90/5/5 targets and minimum one document per split",
    "deduplication"=>"SHA-256 of normalized paragraph", "sources"=>sources,
    "document_counts"=>Dict(k=>length(v) for (k,v) in splits))
open(joinpath(out_dir, "manifest.toml"), "w") do io
    TOML.print(io, manifest)
end
println("Prepared corpus at $out_dir")
println("Document counts: ", Dict(k=>length(v) for (k,v) in splits))
