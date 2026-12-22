function save_checkpoint(path::AbstractString, model, opt_state, step::Int, tokenizer; metadata=Dict{String,Any}())
    mkpath(dirname(path))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        serialize(io, (model=model, optimizer=opt_state, step=step, tokenizer=tokenizer, metadata=metadata))
        flush(io)
    end
    mv(tmp, path; force=true)
    path
end

load_checkpoint(path::AbstractString) = open(deserialize, path)
