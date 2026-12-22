function batch_loss(model, x, y)
    logits = model(x)
    # Stable next-token cross entropy, averaged across sequence positions.
    total = zero(Float32)
    for i in eachindex(y)
        column = logits[:,i]
        maximum_logit = maximum(column)
        total += log(sum(exp.(column .- maximum_logit))) + maximum_logit - column[y[i]]
    end
    total / length(y)
end

function train!(model::Transformer, ids, cfg::TrainingConfig; tokenizer=nothing, resume=nothing)
    rng = MersenneTwister(cfg.seed)
    opt = Optimisers.OptimiserChain(Optimisers.ClipGrad(cfg.gradient_clip),
        Optimisers.AdamW(cfg.learning_rate, (0.9, 0.999), cfg.weight_decay))
    state = Optimisers.setup(opt, model)
    step = 0
    if resume !== nothing
        saved = load_checkpoint(resume)
        model = saved.model
        state = saved.optimizer
        step = saved.step
    end
    length(ids) > cfg.sequence_length + 1 || error("Not enough tokenized data for configured sequence length")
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
            println("step=$step loss=$(batch_loss(model,x,y)) parameters=$(parameter_count(model))")
        end
        if step % cfg.checkpoint_every_steps == 0
            save_checkpoint(joinpath(cfg.checkpoint_dir, "step-$step.jls"), model, state, step, tokenizer)
            save_checkpoint(joinpath(cfg.checkpoint_dir, "latest.jls"), model, state, step, tokenizer)
        end
    end
    save_checkpoint(joinpath(cfg.checkpoint_dir, "latest.jls"), model, state, step, tokenizer)
    model
end
