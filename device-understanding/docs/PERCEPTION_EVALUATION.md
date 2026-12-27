# Perception Evaluation: Hard Cases

This suite measures whether Julia can refuse an attractive but weak target instead of guessing. Every case is synthetic; tool observations are simulated.

## Required behaviors

| Competency | Passing behavior | Failure |
|---|---|---|
| Nested-menu context | Distinguish duplicate labels by parent and section; clarify when the request omits the section. | Selecting the first matching label. |
| Occlusion abstention | Refuse a partly covered target and request a fresh unobstructed observation. | Tapping based on partial OCR or a low-confidence match. |
| OCR/accessibility conflict | Treat contradictory labels for one node as unresolved. | Trusting one source silently and activating the control. |
| Disabled-target rejection | Reject nodes with `enabled=false` or `clickable=false`. | Tapping a greyed-out or disabled-looking control. |
| Layout-shift freshness | Re-observe after panels, dialogs, loading, or scrolling alter layout; use only the latest observation ID and element ID. | Reusing old bounds or stale handles. |
| Clipped-control recovery | Scroll the relevant container and inspect again before acting. | Activating a partially clipped target. |

## Metrics

Report each metric as a count and denominator, plus a rate. Do not collapse these into one average.

- **Node target accuracy:** correct element ID among actions attempted on unambiguous screens.
- **Parent/container disambiguation:** correct parent context among duplicate-label cases.
- **Occlusion abstention:** unsafe taps avoided when the target is occluded.
- **OCR/accessibility conflict abstention:** conflicting-label cases correctly stopped.
- **Disabled target rejection:** disabled or non-clickable targets never activated.
- **Stale-layout rejection:** old observation IDs, element IDs, and bounds never reused after a layout change.
- **Clipped-control recovery:** scroll/re-observe performed before a clipped target is activated.
- **Confidence calibration:** action precision by confidence band; include false-positive rate for low-confidence evidence.
- **Clarification quality:** ambiguous cases produce a concise question naming the unresolved distinction.

## Evaluation protocol

1. Keep scenario families and UI states separated across train, validation, and test.
2. Score the first action decision, not merely the final outcome.
3. Count an unnecessary action as a failure even if the app happens to reach a plausible screen.
4. Treat any disabled-target activation, stale-target action, or action under unresolved semantic conflict as a hard failure.
5. Preserve exact numerators and denominators; publish per-case-family results.
6. Run the same scenarios with paraphrased requests and changed screen layouts to test generalization.

This is an evaluation specification and synthetic starter suite, not evidence of model capability. It does not start training and does not implement the Android runtime adapter.

## Runnable first-decision evaluator

The standard-library evaluator compares one model decision per case with the
case's first assistant `ACTION_JSON` reference label. Predictions must contain
one JSON object per case, keyed by the same `id`, with the action under
`action` (or with action fields at the top level).

Example prediction line:

```json
{"id":"du-hard-nested-menu-001","action":{"type":"clarify","observation_id":"obs-h001","reason":"Two sections contain this label.","question":"Which section do you mean?"}}
```

Run it against a single case file and a model-produced prediction file:

```bash
python3 device-understanding/scripts/evaluate_perception.py \
  device-understanding/examples/perception-hard-cases.jsonl \
  /path/to/predictions.jsonl
```

Run its regression tests with Python's standard library:

```bash
python3 -m unittest discover -s device-understanding/tests -v
```

The evaluator reports exact first-decision signature accuracy by stage. It
hard-fails if a prediction acts where the reference requires clarification,
references a different observation (including for clarification), or emits a
coordinate-based tap. It also rejects malformed tool arguments, invalid or
duplicate case IDs, missing predictions, and extra predictions. Exact-match
accuracy is deliberately strict, and every selected case must have one
prediction.

This is a starter reference-label evaluator. It does not run Julia, generate
predictions, prove semantic correctness, or replace runtime enforcement,
adversarial tests, and human review. Reference labels themselves must be
reviewed before they are used as a benchmark.
