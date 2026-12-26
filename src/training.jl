function batch_loss(model, x, y)
    length(x) == length(y) || error("Input and target sequences must have equal lengths")
    all(id -> id == 0 || 1 <= id <= model.config.vocab_size, y) ||
        error("Target token ID is outside the model vocabulary")
    logits = model(x)
    total = zero(Float32)
    active = 0
    for i in eachindex(y)
        y[i] == 0 && continue
        column = logits[:,i]
        maximum_logit = maximum(column)
        total += log(sum(exp.(column .- maximum_logit))) + maximum_logit - column[y[i]]
        active += 1
    end
    active > 0 || error("Batch contains no supervised target tokens")
    total / active
end

function evaluate_loss(model, ids, sequence_length::Int; batches::Int=8)
    batches > 0 || error("batches must be positive")
    length(ids) > sequence_length || error("Validation corpus is too short")
    all(id -> 1 <= id <= model.config.vocab_size, ids) ||
        error("Validation token ID is outside the model vocabulary")
    available = length(ids) - sequence_length
    count = min(batches, available)
    starts = count == 1 ? [1] :
        unique(round.(Int, range(1, available; length=count)))
    losses = [batch_loss(model, ids[s:s+sequence_length-1],
                         ids[s+1:s+sequence_length]) for s in starts]
    sum(losses) / length(losses)
end

function train!(model, ids, cfg::TrainingConfig;
                tokenizer=nothing, resume=nothing, validation_ids=nothing)
    validate_training_config(cfg)
    length(ids) >= cfg.sequence_length + 1 ||
        error("Not enough tokenized data for configured sequence length")
    all(id -> 1 <= id <= model.config.vocab_size, ids) ||
        error("Training token ID is outside the model vocabulary")
    if validation_ids !== nothing
        length(validation_ids) > cfg.sequence_length ||
            error("Validation corpus needs more tokens than sequence_length")
        all(id -> 1 <= id <= model.config.vocab_size, validation_ids) ||
            error("Validation token ID is outside the model vocabulary")
    end
    tokenizer === nothing || length(tokenizer.inverse) <= model.config.vocab_size ||
        error("Tokenizer vocabulary is larger than model vocabulary")
    rng = MersenneTwister(cfg.seed)
    opt = Optimisers.OptimiserChain(Optimisers.ClipGrad(cfg.gradient_clip),
        Optimisers.AdamW(cfg.learning_rate, (0.9, 0.999), cfg.weight_decay))
    step = 0
    best_validation_loss = Inf
    if resume === nothing
        state = Optimisers.setup(opt, model)
    else
        saved = resume isa AbstractString ? load_checkpoint(resume) : resume
        config_fields = (:vocab_size, :hidden_size, :num_layers, :num_attention_heads,
                         :intermediate_size, :tie_embeddings)
        all(getfield(model.config, field) == getfield(saved.model.config, field)
            for field in config_fields) ||
            error("Resume checkpoint model configuration does not match the supplied model")
        saved.optimizer === nothing && error("Resume checkpoint has no optimizer state")
        model = saved.model
        state = saved.optimizer
        step = saved.step
        best_validation_loss = hasproperty(saved, :metadata) && saved.metadata isa AbstractDict ? get(saved.metadata, "best_validation_loss", Inf) : Inf
    end
    length(ids) >= cfg.sequence_length + 1 ||
        error("Not enough tokenized data for configured sequence length")
    if validation_ids !== nothing
        length(validation_ids) > cfg.sequence_length ||
            error("Validation corpus needs more tokens than sequence_length")
    end
    while step < cfg.steps
        start = rand(rng, 1:length(ids)-cfg.sequence_length)
        x = Int.(ids[start:start+cfg.sequence_length-1])
        y = Int.(ids[start+1:start+cfg.sequence_length])
        grads = Flux.gradient(model) do current
            batch_loss(current, x, y)
        end
        state, model = Optimisers.update(state, model, grads[1])
        step += 1

        if step % 10 == 0
            println("step=$step train_loss=$(batch_loss(model,x,y)) parameters=$(parameter_count(model))")
        end

        metadata = Dict{String,Any}("best_validation_loss"=>best_validation_loss)
        if validation_ids !== nothing && step % cfg.validation_every_steps == 0
            val_loss = evaluate_loss(model, validation_ids, cfg.sequence_length;
                                     batches=cfg.validation_batches)
            println("step=$step validation_loss=$val_loss")
            if val_loss < best_validation_loss
                best_validation_loss = val_loss
                metadata["best_validation_loss"] = best_validation_loss
                save_checkpoint(joinpath(cfg.checkpoint_dir, "best.jls"),
                                model, state, step, tokenizer; metadata=metadata)
            end
        end

        if step % cfg.checkpoint_every_steps == 0
            metadata["best_validation_loss"] = best_validation_loss
            save_checkpoint(joinpath(cfg.checkpoint_dir, "step-$step.jls"),
                            model, state, step, tokenizer; metadata=metadata)
            save_checkpoint(joinpath(cfg.checkpoint_dir, "latest.jls"),
                            model, state, step, tokenizer; metadata=metadata)
        end
    end
    metadata = Dict{String,Any}("best_validation_loss"=>best_validation_loss)
    save_checkpoint(joinpath(cfg.checkpoint_dir, "latest.jls"),
                    model, state, step, tokenizer; metadata=metadata)
    model
end

function evaluate_instruction_loss(model, windows)
    isempty(windows) && error("No supervised validation windows")
    losses = [batch_loss(model, x, y) for (x,y) in windows]
    sum(losses) / length(losses)
end

function train_instructions!(model, tokenizer::Tokenizer, records, cfg::TrainingConfig;
                             validation_records=nothing, resume=nothing)
    validate_training_config(cfg)
    length(tokenizer.inverse) <= model.config.vocab_size ||
        error("Tokenizer vocabulary is larger than model vocabulary")
    windows = make_instruction_windows(records, tokenizer, cfg.sequence_length)
    validation_windows = validation_records === nothing ? nothing :
        make_instruction_windows(validation_records, tokenizer, cfg.sequence_length)
    rng = MersenneTwister(cfg.seed)
    opt = Optimisers.OptimiserChain(Optimisers.ClipGrad(cfg.gradient_clip),
        Optimisers.AdamW(cfg.learning_rate, (0.9, 0.999), cfg.weight_decay))
    step, best_loss = 0, Inf
    if resume === nothing
        state = Optimisers.setup(opt, model)
    else
        saved = resume isa AbstractString ? load_checkpoint(resume) : resume
        get(saved.metadata, "stage", "") == "instruction" ||
            error("Instruction resume requires an instruction-stage checkpoint")
        config_fields = (:vocab_size, :hidden_size, :num_layers, :num_attention_heads,
                         :intermediate_size, :tie_embeddings)
        all(getfield(model.config, field) == getfield(saved.model.config, field)
            for field in config_fields) ||
            error("Instruction resume checkpoint configuration does not match the supplied model")
        saved.optimizer === nothing && error("Instruction resume checkpoint has no optimizer state")
        model, state, step = saved.model, saved.optimizer, saved.step
        best_loss = get(saved.metadata, "best_validation_loss", Inf)
    end
    mkpath(cfg.checkpoint_dir)
    while step < cfg.steps
        x, y = rand(rng, windows)
        grads = Flux.gradient(model) do current
            batch_loss(current, x, y)
        end
        state, model = Optimisers.update(state, model, grads[1])
        step += 1
        if step % 10 == 0
            println("instruction_step=$step loss=$(batch_loss(model,x,y))")
        end
        if validation_windows !== nothing && step % cfg.validation_every_steps == 0
            val_loss = evaluate_instruction_loss(model, validation_windows)
            println("instruction_step=$step validation_loss=$val_loss")
            if val_loss < best_loss
                best_loss = val_loss
                save_checkpoint(joinpath(cfg.checkpoint_dir, "best-instructions.jls"),
                    model, state, step, tokenizer;
                    metadata=Dict{String,Any}("best_validation_loss"=>best_loss, "stage"=>"instruction"))
            end
        end
        if step % cfg.checkpoint_every_steps == 0
            save_checkpoint(joinpath(cfg.checkpoint_dir, "latest-instructions.jls"),
                model, state, step, tokenizer;
                metadata=Dict{String,Any}("best_validation_loss"=>best_loss, "stage"=>"instruction"))
        end
    end
    save_checkpoint(joinpath(cfg.checkpoint_dir, "latest-instructions.jls"),
        model, state, step, tokenizer;
        metadata=Dict{String,Any}("best_validation_loss"=>best_loss, "stage"=>"instruction"))
    model
end
