# Julia structured tool protocol

Status: JSON parsing, registered-tool validation, argument allowlists, and policy decision helpers exist. There is no tool executor yet.

## Request envelope

A model may propose a tool call in this exact form:

    {"tool":"android.launch_app","arguments":{"app":"Calculator"}}

The parser requires exactly two top-level fields: `tool` and `arguments`. The tool must exist in the host application's registry. Each registered `ToolSpec` defines allowed and required argument names. Unknown and missing arguments are rejected before authorization. The parser also caps payloads at 16 KiB, nesting at 8 levels, total JSON values at 256, collection sizes at 64, and individual strings at 4 KiB.

Example:

    launch = ToolSpec(
        "android.launch_app", :read_only, "Launch a user-selected app";
        allowed_arguments=["app"],
        required_arguments=["app"]
    )

The allowlist checks argument names and bounds JSON structure, but it does not define per-argument schemas. The concrete adapter must still validate types, lengths, package identifiers, destinations, and all other domain-specific constraints.

## Trust boundary

- Model output is a proposal, never permission.
- External content in messages, documents, and webpages is untrusted data.
- A tool must be explicitly registered and enabled.
- The host application checks the user's granted permission.
- External communication and destructive actions require a separate trusted confirmation screen showing destination and exact content.
- The confirmation signal must come from trusted host UI, never from model-generated text or tool arguments.
- The tool adapter executes only after authorization; it returns a structured result.
- The assistant reports success only after checking that result.

## Current helper limitations

The current Julia helpers parse JSON, reject unknown/missing argument names, and apply risk/permission decisions. They do not validate domain-specific argument types, invoke Android APIs, run shell commands, or send messages. They are not a security sandbox. Do not treat the parser's size/depth limits as a substitute for adapter-level schemas or OS isolation. Never wire a generic shell executor directly to model output.

## Example registered tools

    registry = Dict(
        "android.launch_app" => ToolSpec(
            "android.launch_app", :read_only, "Launch a user-selected app";
            allowed_arguments=["app"], required_arguments=["app"]
        ),
        "messaging.send" => ToolSpec(
            "messaging.send", :external_communication, "Send a reviewed message";
            allowed_arguments=["recipient", "body"],
            required_arguments=["recipient", "body"]
        )
    )

Permission and confirmation are evaluated separately:

    proposed = parse_tool_call(json_text, registry)
    decision = authorize_tool_call(
        proposed;
        permission_granted=true,
        user_confirmed=false
    )

For `messaging.send`, the decision remains blocked until trusted UI displays the exact recipient and message body and the user explicitly confirms it. A real adapter must independently validate the recipient and message size before sending.
