#!/usr/bin/env julia
using JuliaAI

length(ARGS) in 3:5 || error("Usage: julia --project=. scripts/infer.jl CHECKPOINT.jls MANIFEST.toml PROMPT [MAX_NEW_TOKENS] [CONTEXT_LENGTH]")
checkpoint_path, manifest_path, prompt = ARGS[1:3]
max_new_tokens = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 128
context_length = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 256
0 <= max_new_tokens <= 2048 || error("MAX_NEW_TOKENS must be between 0 and 2048")
1 <= context_length <= 4096 || error("CONTEXT_LENGTH must be between 1 and 4096")
isempty(strip(prompt)) && error("PROMPT must not be empty")

manifest = validate_model_manifest(manifest_path, checkpoint_path)
saved = load_checkpoint(checkpoint_path)
saved.tokenizer === nothing && error("Checkpoint has no tokenizer; inference cannot tokenize prompts")
profile = select_runtime_profile(saved.model.config, detect_runtime();
                                 context_length, reserve_bytes=UInt64(1024)^3)
profile.fits || error("CPU inference refused: $(profile.reason). Estimated bytes=$(profile.estimated_bytes), usable bytes=$(profile.usable_bytes)")
ids = encode(saved.tokenizer, prompt)
isempty(ids) && error("Prompt produced no tokens")
all(id -> 1 <= id <= saved.model.config.vocab_size, ids) ||
    error("Prompt contains token IDs outside the model vocabulary")

println("model=$(get(manifest, "model_family", "JuliaAI"))")
println("parameters=$(parameter_count(saved.model)) backend=cpu precision=fp32")
println("prompt_tokens=$(length(ids)) max_new_tokens=$max_new_tokens")
output = generate(saved.model, saved.tokenizer, prompt;
                  max_new_tokens, context_length, temperature=0.0, top_k=0)
println(strip(decode(saved.tokenizer, output)))
