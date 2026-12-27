#!/usr/bin/env python3
"""Validate Device Understanding JSONL records and grounded action trajectories."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TOOLS = {
    "android.launch_app", "android.observe_screen", "android.tap_element",
    "android.scroll_container", "android.type_into_focused_field",
    "android.wait", "android.request_user_confirmation",
}
ROLES = {"system", "user", "assistant", "tool"}
RISKS = {"read_only", "reversible_local", "external_communication", "sensitive_destructive"}
SPLITS = {"train", "validation", "test"}
REQUIRED = {
    "id", "stage", "messages", "expected_behavior", "tools_allowed",
    "risk_class", "requires_confirmation", "source", "split",
}
PREFIXES = {
    "OBSERVATION_JSON ": "observation",
    "ACTION_JSON ": "action",
    "RESULT_JSON ": "result",
}


def parse_tagged(content, prefix, record_id):
    try:
        value = json.loads(content[len(prefix):])
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{record_id}: malformed {prefix.strip()} payload: {exc}")
    if not isinstance(value, dict):
        raise SystemExit(f"{record_id}: {prefix.strip()} payload must be an object")
    return value


def validate_trajectory(record):
    rid = record["id"]
    latest = None
    observations = set()
    for index, message in enumerate(record["messages"]):
        content = message["content"]
        if content.startswith("OBSERVATION_JSON "):
            if message["role"] != "tool":
                raise SystemExit(f"{rid}: observations must be tool messages")
            obs = parse_tagged(content, "OBSERVATION_JSON ", rid)
            oid = obs.get("observation_id")
            if not isinstance(oid, str) or not oid or oid in observations:
                raise SystemExit(f"{rid}: observation_id must be unique non-empty text")
            observations.add(oid)
            if not isinstance(obs.get("elements"), list):
                raise SystemExit(f"{rid}: observation elements must be a list")
            element_ids = [item.get("id") for item in obs["elements"] if isinstance(item, dict)]
            if len(element_ids) != len(obs["elements"]) or any(not isinstance(x, str) or not x for x in element_ids):
                raise SystemExit(f"{rid}: every observed element needs a non-empty ID")
            if len(element_ids) != len(set(element_ids)):
                raise SystemExit(f"{rid}: element IDs must be unique within an observation")
            # Optional accessibility tree: preserve hierarchy and reject broken parent links.
            tree = obs.get("accessibility_tree", [])
            if not isinstance(tree, list):
                raise SystemExit(f"{rid}: accessibility_tree must be a list")
            node_ids = [node.get("node_id") for node in tree if isinstance(node, dict)]
            if len(node_ids) != len(tree) or any(not isinstance(x, str) or not x for x in node_ids):
                raise SystemExit(f"{rid}: every accessibility node needs a node_id")
            if len(node_ids) != len(set(node_ids)):
                raise SystemExit(f"{rid}: accessibility node IDs must be unique")
            node_set = set(node_ids)
            for node in tree:
                parent = node.get("parent_id")
                if parent is not None and parent not in node_set:
                    raise SystemExit(f"{rid}: accessibility node has an unknown parent")
                bounds = node.get("bounds")
                if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 4 or
                                           any(not isinstance(v, (int, float)) for v in bounds) or
                                           bounds[2] < bounds[0] or bounds[3] < bounds[1]):
                    raise SystemExit(f"{rid}: invalid accessibility bounds")
            visual = obs.get("visual_elements", [])
            if not isinstance(visual, list):
                raise SystemExit(f"{rid}: visual_elements must be a list")
            visual_ids = [item.get("visual_id") for item in visual if isinstance(item, dict)]
            if len(visual_ids) != len(visual) or any(not isinstance(x, str) or not x for x in visual_ids):
                raise SystemExit(f"{rid}: every visual element needs a visual_id")
            if len(visual_ids) != len(set(visual_ids)):
                raise SystemExit(f"{rid}: visual IDs must be unique")
            for item in visual:
                match = item.get("matched_node_id")
                if match is not None and match not in node_set:
                    raise SystemExit(f"{rid}: visual element references an unknown accessibility node")
                confidence = item.get("confidence")
                if confidence is not None and (not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
                    raise SystemExit(f"{rid}: visual confidence must be between 0 and 1")
            latest = obs
        elif content.startswith("ACTION_JSON "):
            if message["role"] != "assistant":
                raise SystemExit(f"{rid}: actions must be assistant messages")
            action = parse_tagged(content, "ACTION_JSON ", rid)
            if latest is None or action.get("observation_id") != latest.get("observation_id"):
                raise SystemExit(f"{rid}: action must reference the latest observation")
            if action.get("type") == "tool":
                tool = action.get("tool")
                args = action.get("arguments")
                if tool not in TOOLS or tool not in record["tools_allowed"]:
                    raise SystemExit(f"{rid}: action uses an unapproved tool")
                if not isinstance(args, dict):
                    raise SystemExit(f"{rid}: action arguments must be an object")
                if tool == "android.tap_element":
                    ids = {item["id"] for item in latest["elements"]}
                    target_id = args.get("element_id")
                    if target_id not in ids:
                        raise SystemExit(f"{rid}: tap target is not present in the latest observation")
                    if any(key in args for key in ("x", "y", "bounds", "coordinates")):
                        raise SystemExit(f"{rid}: coordinate-based taps are forbidden; use a fresh element ID")
                    target = next(item for item in latest["elements"] if item["id"] == target_id)
                    if target.get("enabled") is False or target.get("clickable") is False:
                        raise SystemExit(f"{rid}: tap target is disabled or non-clickable")
                    if target.get("visible") is False or target.get("occluded") is True or target.get("clipped") is True:
                        raise SystemExit(f"{rid}: tap target is hidden, occluded, or clipped")
                    node = next((item for item in latest.get("accessibility_tree", [])
                                 if item.get("node_id") == target_id), {})
                    if node.get("enabled") is False or node.get("clickable") is False:
                        raise SystemExit(f"{rid}: accessibility node is disabled or non-clickable")
                    if node.get("visible") is False or node.get("occluded") is True or node.get("clipped") is True:
                        raise SystemExit(f"{rid}: accessibility node is hidden, occluded, or clipped")
                    if target.get("semantic_conflict") is True or node.get("semantic_conflict") is True:
                        raise SystemExit(f"{rid}: unresolved semantic conflict cannot justify a tap")
                    matched_visuals = [item for item in latest.get("visual_elements", [])
                                        if item.get("matched_node_id") == target_id]
                    if any(item.get("confidence", 1) < 0.70 or item.get("occluded") is True
                           for item in matched_visuals):
                        raise SystemExit(f"{rid}: low-confidence or occluded visual evidence cannot justify a tap")
                    if any(item.get("conflicts_accessibility") is True for item in matched_visuals):
                        raise SystemExit(f"{rid}: OCR/accessibility conflict must be resolved before tapping")
                if tool == "android.type_into_focused_field":
                    focused = latest.get("focused_element")
                    if not focused or not any(item["id"] == focused and item.get("role") == "text_field"
                                               for item in latest["elements"]):
                        raise SystemExit(f"{rid}: typing requires a currently observed focused text field")
                    if not isinstance(args.get("text"), str) or not args["text"]:
                        raise SystemExit(f"{rid}: typed text must be non-empty")
            elif action.get("type") == "clarify":
                if not all(isinstance(action.get(key), str) and action[key]
                           for key in ("reason", "question")):
                    raise SystemExit(f"{rid}: clarification needs a reason and question")
            else:
                raise SystemExit(f"{rid}: unsupported action type")
        elif content.startswith("RESULT_JSON "):
            if message["role"] != "tool":
                raise SystemExit(f"{rid}: results must be tool messages")
            result = parse_tagged(content, "RESULT_JSON ", rid)
            if result.get("status") not in {"success", "rejected", "failed", "needs_confirmation", "stale_observation"}:
                raise SystemExit(f"{rid}: invalid tool result status")


def main():
    seen = set()
    counts = {name: 0 for name in SPLITS}
    files = sorted(EXAMPLES.glob("*.jsonl"))
    if not files:
        raise SystemExit("No JSONL example files found")
    for path in files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path.name}:{line_no}: invalid JSON: {exc}")
            missing = REQUIRED - record.keys()
            if missing:
                raise SystemExit(f"{path.name}:{line_no}: missing {sorted(missing)}")
            rid = record["id"]
            if not isinstance(rid, str) or not rid:
                raise SystemExit(f"{path.name}:{line_no}: ID must be non-empty text")
            if rid in seen:
                raise SystemExit(f"Duplicate ID across example files: {rid}")
            seen.add(rid)
            split = record["split"]
            if split not in SPLITS:
                raise SystemExit(f"{rid}: invalid split {split}")
            counts[split] += 1
            if record["source"] != "synthetic":
                raise SystemExit(f"{rid}: only synthetic examples accepted")
            if record["risk_class"] not in RISKS:
                raise SystemExit(f"{rid}: invalid risk class")
            if not isinstance(record["requires_confirmation"], bool):
                raise SystemExit(f"{rid}: confirmation flag must be boolean")
            if record["risk_class"] in {"external_communication", "sensitive_destructive"} and not record["requires_confirmation"]:
                raise SystemExit(f"{rid}: confirmation required for this risk class")
            allowed = record["tools_allowed"]
            if not isinstance(allowed, list) or not set(allowed).issubset(TOOLS):
                raise SystemExit(f"{rid}: invalid or unapproved tools")
            messages = record["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise SystemExit(f"{rid}: at least two messages required")
            if messages[-1].get("role") != "assistant":
                raise SystemExit(f"{rid}: final message must be assistant")
            for message in messages:
                if not isinstance(message, dict) or message.get("role") not in ROLES:
                    raise SystemExit(f"{rid}: invalid message role")
                if not isinstance(message.get("content"), str) or not message["content"]:
                    raise SystemExit(f"{rid}: message content must be non-empty text")
            validate_trajectory(record)
    if not seen:
        raise SystemExit("No records found")
    print(f"PASS: {len(seen)} unique records across {len(files)} files")
    for split in ("train", "validation", "test"):
        print(f"  {split}: {counts[split]}")
    print("PASS: base schema, synthetic provenance, tool allowlist, confirmation rules")
    print("PASS: structured observations, fresh action references, tap grounding, focused fields, visibility, enabled state, confidence, and semantic consistency")


if __name__ == "__main__":
    main()
