const MEMORY_FORBIDDEN_KEYS = Set([
    "password", "passphrase", "token", "api_key", "access_key", "secret",
    "recovery_code", "private_key", "credential", "cookie", "authorization",
    "auth", "session", "bearer", "jwt", "oauth", "refresh_token",
    "client_secret", "secret_key"
])

function memory_load(path::AbstractString)
    isfile(path) || return Dict{String,Any}("version"=>1, "items"=>Any[])
    data = TOML.parsefile(path)
    get(data, "version", 0) == 1 || error("Unsupported memory store version")
    get!(data, "items", Any[])
    data
end

function memory_save(path::AbstractString, data::AbstractDict)
    target = abspath(path)
    directory = dirname(target)
    mkpath(directory)
    tmp, io = mktemp(directory)
    try
        TOML.print(io, data)
        flush(io)
        close(io)
        Sys.isunix() && chmod(tmp, 0o600)
        mv(tmp, target; force=true)
    finally
        isopen(io) && close(io)
        isfile(tmp) && rm(tmp; force=true)
    end
    path
end

function memory_add!(path::AbstractString, key::AbstractString, value::AbstractString;
                     source::AbstractString="user", confidence::Real=1.0)
    normalized = lowercase(replace(strip(key), ' ' => '_'))
    occursin(r"^[a-z0-9]+(?:_[a-z0-9]+)*$", normalized) ||
        error("Memory keys must contain only letters, digits, and single underscores")
    ncodeunits(normalized) <= 64 || error("Memory keys must be at most 64 bytes")
    isempty(strip(source)) && error("Memory source cannot be empty")
    ncodeunits(value) <= 16384 || error("Memory values must be at most 16 KiB")
    segments = Set(split(normalized, r"[^a-z0-9]+"))
    compact = replace(normalized, "_" => "")
    any(term -> (occursin("_", term) ? occursin(replace(term, "_" => ""), compact) : term in segments),
        MEMORY_FORBIDDEN_KEYS) &&
        error("Credential-like memory keys are not allowed")
    isempty(strip(key)) && error("Memory key cannot be empty")
    isempty(strip(value)) && error("Memory value cannot be empty")
    0 <= confidence <= 1 || error("confidence must be between 0 and 1")
    data = memory_load(path)
    items = data["items"]
    filter!(item -> get(item, "key", "") != normalized, items)
    push!(items, Dict{String,Any}("key"=>normalized, "value"=>String(value),
        "source"=>String(source), "confidence"=>Float64(confidence),
        "updated_at"=>string(Dates.now(Dates.UTC))))
    memory_save(path, data)
    normalized
end

function memory_list(path::AbstractString)
    memory_load(path)["items"]
end

function memory_get(path::AbstractString, key::AbstractString)
    normalized = lowercase(replace(strip(key), ' ' => '_'))
    for item in memory_list(path)
        get(item, "key", "") == normalized && return item
    end
    nothing
end

function memory_delete!(path::AbstractString, key::AbstractString)
    normalized = lowercase(replace(strip(key), ' ' => '_'))
    data = memory_load(path)
    before = length(data["items"])
    filter!(item -> get(item, "key", "") != normalized, data["items"])
    memory_save(path, data)
    length(data["items"]) != before
end

function memory_clear!(path::AbstractString)
    memory_save(path, Dict{String,Any}("version"=>1, "items"=>Any[]))
    true
end
