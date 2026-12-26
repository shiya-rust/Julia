const MAX_TOOL_PAYLOAD_BYTES = 16 * 1024
const MAX_TOOL_VALUE_DEPTH = 8
const MAX_TOOL_VALUE_NODES = 256
const MAX_TOOL_STRING_BYTES = 4096
const MAX_TOOL_COLLECTION_ITEMS = 64

function validate_tool_value(value, depth::Int, nodes::Base.RefValue{Int})
    depth <= MAX_TOOL_VALUE_DEPTH || error("Tool argument nesting is too deep")
    nodes[] += 1
    nodes[] <= MAX_TOOL_VALUE_NODES || error("Tool arguments contain too many values")
    if value === nothing || value isa Bool
        return true
    elseif value isa AbstractString
        ncodeunits(value) <= MAX_TOOL_STRING_BYTES ||
            error("Tool argument string is too long")
    elseif value isa Real
        isfinite(value) || error("Tool arguments must contain finite numbers")
    elseif value isa AbstractVector
        length(value) <= MAX_TOOL_COLLECTION_ITEMS ||
            error("Tool argument array contains too many items")
        foreach(item -> validate_tool_value(item, depth + 1, nodes), value)
    elseif value isa AbstractDict
        length(value) <= MAX_TOOL_COLLECTION_ITEMS ||
            error("Tool argument object contains too many fields")
        for (key, item) in value
            key isa AbstractString || error("Tool argument object keys must be strings")
            ncodeunits(key) <= 128 || error("Tool argument key is too long")
            validate_tool_value(item, depth + 1, nodes)
        end
    else
        error("Tool arguments must use JSON-compatible values")
    end
    true
end

function parse_tool_call(payload::AbstractString, registry::AbstractDict{<:AbstractString,ToolSpec})
    ncodeunits(payload) <= MAX_TOOL_PAYLOAD_BYTES ||
        error("Tool-call payload exceeds the 16 KiB limit")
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
    validate_tool_value(args, 0, Ref(0))
    spec = registry[name]
    validate_tool_arguments(args, spec)
    (spec=spec, arguments=Dict{String,Any}(String(k)=>v for (k,v) in args))
end

function authorize_tool_call(call; user_confirmed::Bool=false, permission_granted::Bool=false)
    tool_decision(call.spec; user_confirmed, permission_granted)
end
