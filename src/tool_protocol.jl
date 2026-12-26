function parse_tool_call(payload::AbstractString, registry::AbstractDict{<:AbstractString,ToolSpec})
    call = try
        JSON.parse(payload)
    catch err
        error("Invalid tool-call JSON: $(sprint(showerror, err))")
    end
    call isa AbstractDict || error("Tool call must be a JSON object")
    Set(String.(keys(call))) == Set(["tool", "arguments"]) ||
        error("Tool call must contain exactly tool and arguments")
    call["tool"] isa AbstractString || error("Tool name must be a string")
    name = String(call["tool"])
    haskey(registry, name) || error("Tool is not registered: $name")
    args = call["arguments"]
    args isa AbstractDict || error("Tool arguments must be an object")
    all(key -> key isa AbstractString, keys(args)) ||
        error("Tool argument names must be strings")
    spec = registry[name]
    validate_tool_arguments(args, spec)
    (spec=spec, arguments=Dict{String,Any}(String(k)=>v for (k,v) in args))
end

function authorize_tool_call(call; user_confirmed::Bool=false, permission_granted::Bool=false)
    tool_decision(call.spec; user_confirmed, permission_granted)
end
