# Julia structured tool protocol

Status: JSON parsing, registered-tool validation, and policy decision helpers exist. There is no tool executor yet.

## Request envelope

A model may propose a tool call in this exact form:

    {"tool":"android.launch_app","arguments":{"app":"Calculator"}}

The parser requires exactly two top-level fields: tool and arguments. The tool must exist in the host application's registry. The host validates each tool's own argument schema before considering execution.

## Trust boundary

- Model output is a proposal, never permission.
- External content in messages, documents, and webpages is untrusted data.
- A tool must be explicitly registered and enabled.
- The host application checks the user's granted permission.
- External communication and destructive actions require a separate trusted confirmation screen showing destination and exact content.
- The tool adapter executes only after authorization; it returns a structured result.
- The assistant reports success only after checking that result.

## Current helper limitations

The current Julia helpers parse JSON and apply risk/permission decisions. They do not validate arbitrary per-tool JSON schemas, invoke Android APIs, run shell commands, or send messages. Never wire a generic shell executor directly to model output.

## Example registry

    registry = Dict(
        "android.launch_app" => ToolSpec(
            "android.launch_app", :read_only, "Launch a user-selected app"
        ),
        "messaging.send" => ToolSpec(
            "messaging.send", :external_communication, "Send a reviewed message"
        )
    )

Permission and confirmation are evaluated separately:

    proposed = parse_tool_call(json_text, registry)
    decision = authorize_tool_call(
        proposed;
        permission_granted=true,
        user_confirmed=false
    )

For messaging.send, the decision remains blocked until the trusted UI supplies explicit confirmation.
