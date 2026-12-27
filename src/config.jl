Base.@kwdef struct ModelConfig
    name::String = "Julia-600M"
    vocab_size::Int = 32000
    hidden_size::Int = 1280
    num_layers::Int = 28
    num_attention_heads::Int = 20
    intermediate_size::Int = 5120
    target_parameters::Int = 600_000_000
    tie_embeddings::Bool = true
end

Base.@kwdef struct TrainingConfig
    data_path::String = "data/prepared/train.txt"
    validation_data_path::String = "data/prepared/validation.txt"
    validation_every_steps::Int = 100
    validation_batches::Int = 8
    checkpoint_dir::String = "checkpoints"
    steps::Int = 1000
    sequence_length::Int = 256
    micro_batch_size::Int = 1
    gradient_accumulation_steps::Int = 1
    learning_rate::Float64 = 3e-4
    weight_decay::Float64 = 0.1
    gradient_clip::Float64 = 1.0
    checkpoint_every_steps::Int = 100
    seed::Int = 1337
end

struct RunConfig
    model::ModelConfig
    training::TrainingConfig
end

function validate_training_config(t::TrainingConfig)
    all(>(0), (t.validation_every_steps, t.validation_batches, t.steps,
               t.sequence_length, t.checkpoint_every_steps)) ||
        error("Training counts and intervals must be positive")
    t.micro_batch_size > 0 ||
        error("micro_batch_size must be positive")
    t.gradient_accumulation_steps > 0 ||
        error("gradient_accumulation_steps must be positive")
    isfinite(t.learning_rate) && t.learning_rate > 0 ||
        error("learning_rate must be finite and positive")
    isfinite(t.weight_decay) && t.weight_decay >= 0 ||
        error("weight_decay must be finite and non-negative")
    isfinite(t.gradient_clip) && t.gradient_clip > 0 ||
        error("gradient_clip must be finite and positive")
    true
end

function load_config(path::AbstractString)
    raw = TOML.parsefile(path)
    m = get(raw, "model", Dict{String,Any}())
    t = get(raw, "training", Dict{String,Any}())
    model = ModelConfig(
        name=get(m, "name", "Julia-600M"),
        vocab_size=get(m, "vocab_size", 32000),
        hidden_size=get(m, "hidden_size", 1280),
        num_layers=get(m, "num_layers", 28),
        num_attention_heads=get(m, "num_attention_heads", 20),
        intermediate_size=get(m, "intermediate_size", 5120),
        target_parameters=get(m, "target_parameters", 600_000_000),
        tie_embeddings=get(m, "tie_embeddings", true))
    training = TrainingConfig(
        data_path=get(t, "data_path", "data/prepared/train.txt"),
        validation_data_path=get(t, "validation_data_path", "data/prepared/validation.txt"),
        validation_every_steps=get(t, "validation_every_steps", 100),
        validation_batches=get(t, "validation_batches", 8),
        checkpoint_dir=get(t, "checkpoint_dir", "checkpoints"),
        steps=get(t, "steps", 1000),
        sequence_length=get(t, "sequence_length", 256),
        micro_batch_size=get(t, "micro_batch_size", 1),
        gradient_accumulation_steps=get(t, "gradient_accumulation_steps", 1),
        learning_rate=get(t, "learning_rate", 3e-4),
        weight_decay=get(t, "weight_decay", 0.1),
        gradient_clip=get(t, "gradient_clip", 1.0),
        checkpoint_every_steps=get(t, "checkpoint_every_steps", 100),
        seed=get(t, "seed", 1337))
    all(>(0), (model.vocab_size, model.hidden_size, model.num_layers,
        model.num_attention_heads, model.intermediate_size, model.target_parameters)) ||
        error("Model dimensions and target_parameters must be positive")
    model.hidden_size % model.num_attention_heads == 0 ||
        error("hidden_size must be divisible by num_attention_heads")
    iseven(div(model.hidden_size, model.num_attention_heads)) ||
        error("Each attention head must have an even dimension for rotary embeddings")
    validate_training_config(training)
    RunConfig(model, training)
end
