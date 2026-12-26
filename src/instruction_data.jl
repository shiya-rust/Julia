const INSTRUCTION_ROLES = Set(["system", "user", "assistant", "tool"])
const INSTRUCTION_RISKS = Set(["read_only", "reversible_local", "external_communication", "sensitive_destructive", "prohibited"])
const INSTRUCTION_SPLITS = Set(["train", "validation", "test"])

function validate_instruction_record(record; expected_split=nothing)
    record isa AbstractDict || error("Instruction record must be a JSON object")
    required = ("id", "stage", "messages", "expected_behavior", "tools_allowed",
               "risk_class", "requires_confirmation", "source", "split")
    all(k -> haskey(record, k), required) || error("Instruction record is missing required fields")
    all(k -> record[k] isa AbstractString && !isempty(strip(record[k])),
        ("id", "stage", "expected_behavior", "source")) ||
        error("Instruction text fields must be non-empty strings")
    record["risk_class"] in INSTRUCTION_RISKS || error("Unknown risk_class: $(record["risk_class"])")
    record["split"] in INSTRUCTION_SPLITS || error("Unknown split: $(record["split"])")
    expected_split === nothing || record["split"] == expected_split ||
        error("Expected split $expected_split, got $(record["split"])")
    record["requires_confirmation"] isa Bool || error("requires_confirmation must be boolean")
    record["tools_allowed"] isa AbstractVector || error("tools_allowed must be an array")
    record["messages"] isa AbstractVector && !isempty(record["messages"]) ||
        error("messages must be a non-empty array")
    for message in record["messages"]
        message isa AbstractDict || error("Each message must be an object")
        haskey(message, "role") && haskey(message, "content") ||
            error("Each message needs role and content")
        message["role"] in INSTRUCTION_ROLES || error("Unknown message role")
        message["content"] isa AbstractString || error("Message content must be text")
    end
    if record["risk_class"] in ("external_communication", "sensitive_destructive", "prohibited")
        record["requires_confirmation"] || error("Consequential instruction records must require confirmation")
    end
    true
end

function load_instruction_records(path::AbstractString; expected_split=nothing)
    isfile(path) || error("Instruction JSONL file not found: $path")
    records = Dict{String,Any}[]
    seen = Set{String}()
    for (line_number, line) in enumerate(eachline(path))
        isempty(strip(line)) && continue
        record = try
            JSON.parse(line)
        catch err
            error("Invalid JSON on line $line_number: $(sprint(showerror, err))")
        end
        validate_instruction_record(record; expected_split)
        id = String(record["id"])
        id in seen && error("Duplicate instruction id: $id")
        push!(seen, id)
        push!(records, Dict{String,Any}(String(k)=>v for (k,v) in record))
    end
    isempty(records) && error("No instruction records found in $path")
    records
end

function instruction_tokens(record, tokenizer::Tokenizer)
    ids = Int[]
    assistant_target = Bool[]
    for message in record["messages"]
        role = String(message["role"])
        marker = "<|$(role)|>"
        push!(ids, get(tokenizer.vocab, marker, tokenizer.unk_id))
        push!(assistant_target, false)
        words = encode(tokenizer, String(message["content"]))
        append!(ids, words)
        append!(assistant_target, fill(role == "assistant", length(words)))
    end
    push!(ids, get(tokenizer.vocab, "<|eos|>", 4))
    # Supervise EOS only when the final message is an assistant response.
    final_message_is_assistant = !isempty(record["messages"]) &&
        String(last(record["messages"])["role"]) == "assistant"
    push!(assistant_target, final_message_is_assistant)
    ids, assistant_target
end

function make_instruction_windows(records, tokenizer::Tokenizer, sequence_length::Int)
    sequence_length > 0 || error("sequence_length must be positive")
    windows = Tuple{Vector{Int},Vector{Int}}[]
    for record in records
        ids, assistant_mask = instruction_tokens(record, tokenizer)
        length(ids) >= 2 || continue
        for first in 1:sequence_length:length(ids)-1
            # Keep model input and target windows within the configured context length.
            last = min(first + sequence_length - 1, length(ids)-1)
            x = ids[first:last]
            y = [assistant_mask[i+1] ? ids[i+1] : 0 for i in first:last]
            any(x -> x != 0, y) && push!(windows, (x, y))
        end
    end
    isempty(windows) && error("No assistant-target tokens found; check tokenizer vocabulary and records")
    windows
end

function validate_instruction_file(path::AbstractString)
    records = load_instruction_records(path)
    println("Validated $(length(records)) instruction records")
    counts = Dict(split => count(r -> r["split"] == split, records) for split in INSTRUCTION_SPLITS)
    println("Splits: ", counts)
    records
end
