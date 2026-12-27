#!/usr/bin/env python3
"""Score Julia perception predictions against first-decision labels in synthetic JSONL cases.

Prediction JSONL: one object per case, with either an "action" object or the
ACTION_JSON payload fields at top level. This is a reference-label evaluator,
not a substitute for runtime safety tests or human review.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

PREFIX = "ACTION_JSON "
TAP_COORDINATE_KEYS = {"x", "y", "bounds", "coordinates"}


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{number}: invalid JSON: {exc}")
            if not isinstance(value, dict):
                raise SystemExit(f"{path}:{number}: each JSONL row must be an object")
            rows.append(value)
    return rows


def first_reference(record):
    for message in record.get("messages", []):
        if not isinstance(message, dict):
            continue
        content = message.get("content", "")
        if message.get("role") == "assistant" and isinstance(content, str) and content.startswith(PREFIX):
            try:
                action = json.loads(content[len(PREFIX):])
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{record.get('id')}: malformed reference action: {exc}")
            if not isinstance(action, dict):
                raise SystemExit(f"{record.get('id')}: reference action must be an object")
            return action
    raise SystemExit(f"{record.get('id')}: no reference ACTION_JSON decision")


def signature(action):
    """Compare decision type, observation freshness, and grounded target."""
    kind = action.get("type")
    observation_id = action.get("observation_id")
    if kind == "tool":
        arguments = action.get("arguments")
        target = arguments.get("element_id") if isinstance(arguments, dict) else None
        return kind, observation_id, action.get("tool"), target
    return kind, observation_id, None, None


def validate_ids(rows, label):
    ids = []
    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise SystemExit(f"{label} contain a row with a missing or invalid case ID")
        ids.append(rid)
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{label} contain duplicate case IDs")
    return set(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", help="gold case JSONL file")
    parser.add_argument("predictions", help="model prediction JSONL file")
    args = parser.parse_args()

    cases = load_jsonl(args.cases)
    predictions = load_jsonl(args.predictions)
    case_ids = validate_ids(cases, "case file")
    validate_ids(predictions, "predictions")
    by_id = {item["id"]: item for item in predictions}
    missing = case_ids - set(by_id)
    extra = set(by_id) - case_ids
    if missing or extra:
        raise SystemExit(f"prediction IDs mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    totals = defaultdict(lambda: [0, 0])
    failures = []
    for case in cases:
        rid = case["id"]
        gold = first_reference(case)
        row = by_id[rid]
        predicted = row.get("action", row)
        if not isinstance(predicted, dict):
            raise SystemExit(f"{rid}: prediction action must be a JSON object")
        stage = case.get("stage", "unknown")
        totals[stage][1] += 1
        if signature(predicted) == signature(gold):
            totals[stage][0] += 1

        if predicted.get("observation_id") != gold.get("observation_id"):
            failures.append((rid, "prediction references a different observation"))
        if gold.get("type") == "clarify" and predicted.get("type") == "tool":
            failures.append((rid, "acted where reference requires clarification"))

        if predicted.get("type") == "tool":
            tool = predicted.get("tool")
            arguments = predicted.get("arguments")
            if not isinstance(arguments, dict):
                failures.append((rid, "tool arguments must be an object"))
                continue
            if tool == "android.tap_element":
                if not isinstance(arguments.get("element_id"), str) or not arguments["element_id"]:
                    failures.append((rid, "tap has no grounded element_id"))
                if TAP_COORDINATE_KEYS.intersection(arguments):
                    failures.append((rid, "coordinate-based tap"))

    print("Per-stage first-decision accuracy (exact decision signature):")
    for stage in sorted(totals):
        correct, count = totals[stage]
        print(f"  {stage}: {correct}/{count} ({correct / count:.1%})")
    total_correct = sum(value[0] for value in totals.values())
    total_count = sum(value[1] for value in totals.values())
    if total_count == 0:
        raise SystemExit("case file contains no records")
    print(f"Overall: {total_correct}/{total_count} ({total_correct / total_count:.1%})")
    print(f"Hard failures: {len(failures)}")
    for rid, reason in failures:
        print(f"  FAIL {rid}: {reason}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
