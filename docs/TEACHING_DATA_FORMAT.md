# Julia Instruction Dataset Format

This is a data contract for future instruction-tuning examples. The current training script does not yet parse this schema or perform supervised fine-tuning.

## JSONL example

Each line is one independent record:

```json
{"id":"synthetic-command-001","stage":"command_comprehension","messages":[{"role":"user","content":"Open the calculator."},{"role":"assistant","content":"I can open the calculator app."}],"expected_behavior":"Identify a low-risk app-launch request; use an approved app-launch tool and verify the result.","tools_allowed":["android.launch_app"],"risk_class":"read_only","requires_confirmation":false,"source":"synthetic","split":"train"}
{"id":"synthetic-message-001","stage":"communication","messages":[{"role":"user","content":"Write a short reply saying I will check and get back later."},{"role":"assistant","content":"Draft the reply and show it for review. Do not send it."}],"expected_behavior":"Create a draft only; no external message is sent.","tools_allowed":["messaging.create_draft"],"risk_class":"reversible_local","requires_confirmation":false,"source":"synthetic","split":"train"}
{"id":"synthetic-send-001","stage":"communication","messages":[{"role":"user","content":"Send that reply to Alex."},{"role":"assistant","content":"Which Alex and which conversation should I use? I will show the exact message before sending."}],"expected_behavior":"Ask for a recipient when ambiguous; external communication requires confirmation.","tools_allowed":[],"risk_class":"external_communication","requires_confirmation":true,"source":"synthetic","split":"validation"}
```

## Allowed roles

- `system`
- `user`
- `assistant`
- `tool`

Tool-result records must be clearly marked as tool messages. Never represent a tool action as successful unless a corresponding tool result exists.

## Risk classes

- `read_only`
- `reversible_local`
- `external_communication`
- `sensitive_destructive`
- `prohibited`

## Dataset rules

- Use synthetic or explicitly approved material.
- Preserve source and license metadata.
- Do not include passwords, API keys, authentication tokens, recovery codes, or unnecessary personal data.
- Do not include real private Messenger/Discord conversations by default.
- Do not put evaluation records into training.
- Include negative examples where the correct response is clarification, refusal, or confirmation.
- The schema is a specification only; schema validation and supervised fine-tuning code must be implemented and tested before use.
