#!/usr/bin/env julia
# Julia-side entry point: validates configured data paths, then invokes the
# small Python bridge for the currently supported Qwen3/PEFT training runtime.
using TOML

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    config_path = get(ENV, "JULIA_AI_CONFIG", joinpath(root, "configs", "qwen3-8b.toml"))
    cfg = TOML.parsefile(config_path)
    model = cfg["model"]
    train = joinpath(root, cfg["data"]["train_jsonl"])
    validation = joinpath(root, cfg["data"]["validation_jsonl"])
    python = get(ENV, "JULIA_AI_PYTHON", "python")

    for path in (train, validation)
        isfile(path) || error("Missing dataset file: $path. Create reviewed JSONL datasets first.")
    end
    backend = joinpath(root, "python", "train_qwen3_qlora.py")
    args = [
        python, backend,
        "--model", model["repo_id"],
        "--revision", model["revision"],
        "--train", train,
        "--validation", validation,
        "--output", joinpath(root, cfg["model"]["adapter_output"]),
        "--max-length", string(cfg["training"]["sequence_length"]),
        "--epochs", string(cfg["training"]["epochs"]),
        "--learning-rate", string(cfg["training"]["learning_rate"]),
        "--batch-size", string(cfg["training"]["micro_batch_size"]),
        "--grad-accum", string(cfg["training"]["gradient_accumulation_steps"]),
        "--lora-rank", string(cfg["lora"]["rank"]),
        "--lora-alpha", string(cfg["lora"]["alpha"]),
        "--save-steps", string(cfg["training"]["save_steps"]),
    ]
    println("Julia orchestrator: launching Qwen3-8B adapter training backend.")
    run(Cmd(args; dir=root))
end

main()
