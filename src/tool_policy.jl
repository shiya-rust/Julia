struct ToolSpec
    name::String
    risk_class::Symbol
    description::String
    enabled::Bool
    allowed_arguments::Vector{String}
    required_arguments::Vector{String}
end

const TOOL_RISK_LEVELS = Set([:read_only, :reversible_local, :external_communication,
                              :sensitive_destructive, :prohibited])
const TOOL_NAME_PATTERN = r"^[a-z][a-z0-9_.-]*$"
const TOOL_ARGUMENT_PATTERN = r"^[a-z][a-z0-9_]*$"

function ToolSpec(name::AbstractString, risk_class::Symbol, description::AbstractString;
                  enabled::Bool=true,
                  allowed_arguments::AbstractVector{<:AbstractString}=String[],
                  required_arguments::AbstractVector{<:AbstractString}=String[])
    normalized_name = String(strip(name))
    normalized_description = String(strip(description))
    isempty(normalized_name) && error("Tool name cannot be empty")
    occursin(TOOL_NAME_PATTERN, normalized_name) || error("Invalid tool name: $normalized_name")
    isempty(normalized_description) && error("Tool description cannot be empty")
    risk_class in TOOL_RISK_LEVELS || error("Unknown tool risk class: $risk_class")
    allowed = unique(String.(allowed_arguments))
    required = unique(String.(required_arguments))
    all(key -> occursin(TOOL_ARGUMENT_PATTERN, key), allowed) ||
        error("Tool argument names must use lowercase letters, digits, and underscores")
    all(key -> key in allowed, required) ||
        error("Every required tool argument must also be allowlisted")
    ToolSpec(normalized_name, risk_class, normalized_description, enabled, allowed, required)
end

function tool_decision(spec::ToolSpec; user_confirmed::Bool=false, permission_granted::Bool=false)
    !spec.enabled && return (allowed=false, requires_confirmation=false, reason="Tool is disabled")
    spec.risk_class == :prohibited &&
        return (allowed=false, requires_confirmation=false, reason="This action class is prohibited")
    !permission_granted &&
        return (allowed=false, requires_confirmation=false, reason="Required permission has not been granted")
    if spec.risk_class in (:external_communication, :sensitive_destructive)
        return user_confirmed ?
            (allowed=true, requires_confirmation=false, reason="Explicit confirmation supplied") :
            (allowed=false, requires_confirmation=true, reason="Show exact action and obtain user confirmation")
    end
    (allowed=true, requires_confirmation=false, reason="Allowed within granted scope")
end

function validate_tool_arguments(args::AbstractDict, allowed_keys::AbstractVector{<:AbstractString})
    unknown = setdiff(Set(String.(keys(args))), Set(String.(allowed_keys)))
    isempty(unknown) || error("Unexpected tool arguments: $(join(sort!(collect(unknown)), ", "))")
    true
end

function validate_tool_arguments(args::AbstractDict, spec::ToolSpec)
    validate_tool_arguments(args, spec.allowed_arguments)
    missing = setdiff(Set(spec.required_arguments), Set(String.(keys(args))))
    isempty(missing) || error("Missing required tool arguments: $(join(sort!(collect(missing)), ", "))")
    true
end
