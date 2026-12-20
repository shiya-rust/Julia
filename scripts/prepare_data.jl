#!/usr/bin/env julia
# Normalize and deduplicate line-based text into a prepared corpus.
using Unicode

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    input = get(ENV, "JULIA_AI_INPUT", joinpath(root, "data", "raw", "alice_sample.txt"))
    output = get(ENV, "JULIA_AI_OUTPUT", joinpath(root, "data", "prepared", "train.txt"))
    isfile(input) || error("Input text not found: $input")

    raw = read(input, String)
    normalized = Unicode.normalize(raw; compose=true, stable=true)
    seen = Set{String}()
    lines = String[]
    for line in split(normalized, '\n')
        cleaned = strip(replace(line, '\r' => ' '))
        isempty(cleaned) && continue
        key = lowercase(cleaned)
        key in seen && continue
        push!(seen, key)
        push!(lines, cleaned)
    end

    mkpath(dirname(output))
    open(output, "w") do io
        for line in lines
            println(io, line)
        end
    end
    println("Prepared $(length(lines)) unique non-empty lines.")
    println("Output: $output")
end

main()
