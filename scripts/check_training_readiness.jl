#!/usr/bin/env julia
using JuliaAI

length(ARGS) == 1 || error("Usage: julia --project=. scripts/check_training_readiness.jl CONFIG.toml")
cfg = load_config(ARGS[1])
paths = (
    train=cfg.training.data_path,
    validation=cfg.training.validation_data_path,
    test="data/prepared/test.txt"
)
for (split, path) in pairs(paths)
    isfile(path) || error("Missing $split corpus: $path. Prepare a licensed corpus first.")
    filesize(path) > 0 || error("$split corpus is empty: $path")
end

train_text = load_corpus(paths.train)
validation_text = load_corpus(paths.validation)
test_text = load_corpus(paths.test)
tokenizer = train_tokenizer(train_text; vocab_size=cfg.model.vocab_size)
train_ids = encode(tokenizer, train_text; add_bos=true, add_eos=true)
validation_ids = encode(tokenizer, validation_text; add_bos=true, add_eos=true)
test_ids = encode(tokenizer, test_text; add_bos=true, add_eos=true)
for (split, ids) in ((:train, train_ids), (:validation, validation_ids), (:test, test_ids))
    length(ids) > cfg.training.sequence_length ||
        error("$split corpus has $(length(ids)) tokens; needs more than sequence_length=$(cfg.training.sequence_length)")
end

caps = detect_runtime()
parameters = estimate_model_parameters(cfg.model)
weights_bytes = UInt64(parameters) * 4
adam_training_state_bytes = UInt64(parameters) * 16
println("Julia training readiness report")
println("model=$(cfg.model.name)")
println("parameters=$parameters (target=$(cfg.model.target_parameters))")
println("tokenizer_vocab=$(length(tokenizer.inverse)) / configured=$(cfg.model.vocab_size)")
println("train_tokens=$(length(train_ids)) bytes=$(filesize(paths.train))")
println("validation_tokens=$(length(validation_ids)) bytes=$(filesize(paths.validation))")
println("test_tokens=$(length(test_ids)) bytes=$(filesize(paths.test))")
println("cpu_threads=$(caps.logical_cpus)")
println("total_memory_bytes=$(caps.total_memory_bytes)")
println("free_memory_bytes=$(caps.free_memory_bytes)")
println("fp32_weight_bytes_lower_bound=$weights_bytes")
println("fp32_weights_plus_AdamW_state_lower_bound=$adam_training_state_bytes")
println("checkpoint_dir=$(cfg.training.checkpoint_dir)")
if length(train_ids) < 1_000_000
    println("WARNING: fewer than 1M training tokens; treat this as a pipeline experiment, not meaningful general-purpose pretraining.")
elseif length(train_ids) < 20 * parameters
    println("WARNING: training tokens are below the rough 20-tokens-per-parameter compute-optimal heuristic. This is not a hard rule, but capability will be data-limited.")
end
println("IMPORTANT: memory lower bounds exclude activations, temporary tensors, Julia runtime, and OS use.")
println("IMPORTANT: This script does not start training or provision cloud resources.")
