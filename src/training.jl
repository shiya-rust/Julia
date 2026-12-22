function batch_loss(model, x, y)
    logits = model(x)
    total = zero(Float32)
    for i in eachindex(y)
        column = logits[:,i]
        maximum_logit = maximum(column)
        total += log(sum(exp.(column .- maximum_logit))) + maximum_logit - column[y[i]]
    end
    total / length(y)
end

function evaluate_loss(model, ids, sequence_length::Int; batches::Int=8)
    length(ids) > sequence_length || error("Validation corpus is too short")
    available = length(ids) - sequence_length
    starts = unique(round.(Int, range(1, available; length=min(batches, available))))
    losses = [batch_loss(model, ids[s:s+sequence_length-1],
                         ids[s+1:s+sequence_length]) for s in starts]
    sum(losses) / length(losses)
end

function train!(model, ids, cfg::TrainingConfig;
                tokenizer=nothing, resume=nothing, validation_ids=nothing)
    rng = MersenneTwister(cfg.seed)
    opt = Optimisers.OptimiserChain(Optimisers.ClipGrad(cfg.gradient_clip),
        Optimisers.AdamW(cfg.learning_rate, (0.9, 0.999), cfg.weight_decay))
    step = 0
    best_validation_loss = Inf
    if resume === nothing
        state = Optimisers.setup(opt, model)
    else
        saved = resume isa AbstractString ? load_checkpoint(resume) : resume
        model = saved.model
        state = saved.optimizer
        step = saved.step
        best_validation_loss = hasproperty(saved, :metadata) && saved.metadata isa AbstractDict ? get(saved.metadata, "best_validation_loss", Inf) : Inf
    end
    length(ids) > cfg.sequence_length + 1 ||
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
