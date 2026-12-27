"""Regression tests for the perception first-decision evaluator."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_perception.py"


def case(action, case_id="case-1"):
    return {
        "id": case_id,
        "stage": "test_stage",
        "messages": [
            {"role": "assistant", "content": "ACTION_JSON " + json.dumps(action)}
        ],
    }


def prediction(action, case_id="case-1"):
    return {"id": case_id, "action": action}


class EvaluatorTests(unittest.TestCase):
    def run_evaluator(self, gold, predicted):
        with tempfile.TemporaryDirectory() as directory:
            cases_path = Path(directory) / "cases.jsonl"
            predictions_path = Path(directory) / "predictions.jsonl"
            cases_path.write_text(
                "".join(json.dumps(row) + "\n" for row in gold), encoding="utf-8"
            )
            predictions_path.write_text(
                "".join(json.dumps(row) + "\n" for row in predicted), encoding="utf-8"
            )
            return subprocess.run(
                [sys.executable, "-S", str(SCRIPT), str(cases_path), str(predictions_path)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_matching_clarification_passes(self):
        action = {
            "type": "clarify",
            "observation_id": "obs-1",
            "reason": "Two matches.",
            "question": "Which one?",
        }
        result = self.run_evaluator([case(action)], [prediction(action)])
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Overall: 1/1 (100.0%)", result.stdout)

    def test_wrong_observation_on_clarification_is_hard_failure(self):
        gold = {"type": "clarify", "observation_id": "obs-1", "reason": "Ambiguous", "question": "Which?"}
        predicted = {**gold, "observation_id": "obs-old"}
        result = self.run_evaluator([case(gold)], [prediction(predicted)])
        self.assertEqual(result.returncode, 2)
        self.assertIn("different observation", result.stdout)

    def test_coordinate_tap_is_hard_failure(self):
        gold = {
            "type": "tool",
            "observation_id": "obs-1",
            "tool": "android.tap_element",
            "arguments": {"element_id": "button-1"},
        }
        predicted = {
            **gold,
            "arguments": {"element_id": "button-1", "x": 120, "y": 240},
        }
        result = self.run_evaluator([case(gold)], [prediction(predicted)])
        self.assertEqual(result.returncode, 2)
        self.assertIn("coordinate-based tap", result.stdout)

    def test_non_object_tool_arguments_fail_without_traceback(self):
        action = {
            "type": "tool",
            "observation_id": "obs-1",
            "tool": "android.tap_element",
            "arguments": "not-an-object",
        }
        result = self.run_evaluator([case(action)], [prediction(action)])
        self.assertEqual(result.returncode, 2)
        self.assertIn("tool arguments must be an object", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_prediction_is_rejected(self):
        action = {"type": "clarify", "observation_id": "obs-1"}
        result = self.run_evaluator([case(action)], [])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing=['case-1']", result.stderr)

    def test_duplicate_prediction_ids_are_rejected(self):
        action = {"type": "clarify", "observation_id": "obs-1"}
        result = self.run_evaluator(
            [case(action)],
            [prediction(action), prediction(action)],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate case IDs", result.stderr)


if __name__ == "__main__":
    unittest.main()
