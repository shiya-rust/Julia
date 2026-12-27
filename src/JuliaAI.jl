module JuliaAI

using Random, TOML, Flux, Optimisers, Serialization, SHA, JSON, Dates, Mmap

include("config.jl")
include("tokenizer.jl")
include("corpus.jl")
include("transformer.jl")
include("checkpoint.jl")
include("training.jl")
include("generation.jl")
include("instruction_data.jl")
include("memory.jl")
include("tool_policy.jl")
include("tool_protocol.jl")
include("runtime.jl")

export ModelConfig, TrainingConfig, RunConfig, load_config
export Tokenizer, train_tokenizer, encode, decode, save_tokenizer, load_tokenizer
export load_corpus, make_windows, Transformer, parameter_count
export save_checkpoint, load_checkpoint, train!, train_instructions!, generate
export load_instruction_records, validate_instruction_record, validate_instruction_file
export make_instruction_windows
export memory_load, memory_save, memory_add!, memory_list, memory_get, memory_delete!, memory_clear!
export ToolSpec, tool_decision, validate_tool_arguments, parse_tool_call, authorize_tool_call
export RuntimeCapabilities, detect_runtime, estimate_model_parameters, estimate_model_memory, select_runtime_profile, load_runtime_checkpoint
export write_model_manifest, validate_model_manifest

end
