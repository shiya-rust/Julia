#!/usr/bin/env julia
using SHA, TOML

length(ARGS) in (1,2) || error("Usage: julia scripts/prepare_corpus.jl RAW_DIR [OUTPUT_DIR]")
raw_dir = abspath(ARGS[1])
out_dir = abspath(length(ARGS) == 2 ? ARGS[2] : "data/prepared")
isdir(raw_dir) || error("Raw data directory does not exist: $raw_dir")
files = sort([joinpath(root, f) for (root, _, names) in walkdir(raw_dir) for f in names if isfile(joinpath(root, f))])
isempty(files) && error("No input files found in $raw_dir")

seen = Set{String}()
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
        bucket = mod(parse(UInt, digest[1:8]; base=16), UInt(100))
        name = bucket < 90 ? "train" : bucket < 95 ? "validation" : "test"
        push!(splits[name], normalized)
        accepted += 1
    end
    push!(sources, Dict("path"=>relpath(path, raw_dir),
        "sha256"=>bytes2hex(sha256(read(path))), "unique_documents"=>accepted))
end

mkpath(out_dir)
for name in ("train", "validation", "test")
    open(joinpath(out_dir, name * ".txt"), "w") do io
        for doc in splits[name]
            println(io, doc, "\n")
        end
    end
end
manifest = Dict("format_version"=>1, "split_policy"=>"stable SHA-256 bucket 90/5/5",
    "deduplication"=>"SHA-256 of normalized paragraph", "sources"=>sources,
    "document_counts"=>Dict(k=>length(v) for (k,v) in splits))
open(joinpath(out_dir, "manifest.toml"), "w") do io
    TOML.print(io, manifest)
end
println("Prepared corpus at $out_dir")
println("Document counts: ", Dict(k=>length(v) for (k,v) in splits))
