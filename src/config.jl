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
        learning_rate=get(t, "learning_rate", 3e-4),
        weight_decay=get(t, "weight_decay", 0.1),
        gradient_clip=get(t, "gradient_clip", 1.0),
        checkpoint_every_steps=get(t, "checkpoint_every_steps", 100),
        seed=get(t, "seed", 1337))
    model.hidden_size % model.num_attention_heads == 0 ||
        error("hidden_size must be divisible by num_attention_heads")
    all(>(0), (model.vocab_size, model.hidden_size, model.num_layers,
        model.num_attention_heads, model.intermediate_size, training.steps,
        training.sequence_length, training.checkpoint_every_steps,
        training.validation_every_steps, training.validation_batches)) ||
        error("Model dimensions and training counts must be positive")
    training.learning_rate > 0 || error("learning_rate must be positive")
    RunConfig(model, training)
end
