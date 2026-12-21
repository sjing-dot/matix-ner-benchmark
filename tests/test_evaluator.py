import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation.evaluator import (
    InvalidPrediction, build_input, build_report, evaluate, load_dataset,
    run_inference, validate_prediction,
)
from models.base import BaseNERModel, NERInput, PreviousValue


from evaluation.development import development


class Dummy(BaseNERModel):
    name = "dummy"

    def __init__(self, *outputs):
        self.outputs = outputs
        self.calls = []

    def predict(self, inputs):
        output = self.outputs[len(self.calls) % len(self.outputs)]
        self.calls.append(inputs)
        if isinstance(output, Exception):
            raise output
        return output


def record():
    return {
        "id": "01-01", "file": "01_test", "message": "  الأحد  ",
        "to_extract": ["date", "time"], "input_types": {"date": "date", "time": "time"},
        "previously_extracted": {"place": {"value": {"coordinates": [24, 46]}, "source": "focus"}},
        "expected": {"date": "الأحد"}, "absent": ["time"],
        "language": "ar", "kind": "single", "agent": "Calendar", "task": "schedule",
        "hard": False, "notes": "private", "after_question": "When?",
    }


class EvaluatorTests(unittest.TestCase):
    def test_utf8_order_and_parse_location(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            data = '{"id": 2, "text": "مكة"}\n{"id": 1}\n'
            path.write_text(data, encoding="utf-8")
            self.assertEqual(load_dataset(path), [{"id": 2, "text": "مكة"}, {"id": 1}])
            self.assertEqual(path.read_text(encoding="utf-8"), data)
            path.write_text(data + "{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"cases.jsonl:3:"):
                load_dataset(path)

    def test_input_isolation(self):
        original = record()
        inputs = build_input(original)
        self.assertIsInstance(inputs, NERInput)
        self.assertIsInstance(inputs.previously_extracted["place"], PreviousValue)
        self.assertEqual(asdict(inputs), {k: original[k] for k in (
            "message", "to_extract", "input_types", "previously_extracted"
        )})
        inputs.input_types.clear()
        inputs.to_extract.clear()
        inputs.previously_extracted["place"].value["coordinates"].clear()
        inputs.previously_extracted.clear()
        self.assertEqual(original, record())

    def test_prediction_contract(self):
        for value in [{}, {" other ": "  raw  ", "people": ["A", "A"]}]:
            self.assertIs(validate_prediction(value), value)
        for invalid in [None, True, 1, [], "ok", {"": "a"}, {" ": "a"}, {1: "a"},
                        {"x": None}, {"x": 2}, {"x": False}, {"x": {}}, {"x": ""},
                        {"x": " "}, {"x": []}, {"x": ["a", 1]}, {"x": [" "]},
                        {"x": [[]]}, {"x": [True]}, {"x": [None]}, {"x": ("a",)}]:
            with self.subTest(invalid=invalid), self.assertRaises(InvalidPrediction):
                validate_prediction(invalid)

    def test_timing_and_invalid_snapshot(self):
        raw = {"x": [1]}
        with patch("evaluation.evaluator.time.perf_counter", side_effect=[1, 1.125]):
            call = run_inference(Dummy(raw), build_input(record()))
        raw["x"].clear()
        self.assertEqual(call.latency_ms, 125)
        self.assertEqual(call.invalid_raw_output, {"x": [1]})
        self.assertEqual(call.error_type, "InvalidPrediction")
        self.assertIsNone(call.prediction)
        unsafe = run_inference(Dummy({"x": object()}), build_input(record()))
        self.assertIsNone(unsafe.invalid_raw_output)
        self.assertEqual(unsafe.error_type, "InvalidPrediction")
        wrong_key = run_inference(Dummy({1: "text"}), build_input(record()))
        self.assertEqual(wrong_key.invalid_raw_output, {1: "text"})

    def test_continue_after_failures_and_time_successes_only(self):
        model = Dummy(RuntimeError("offline"), None, {}, {"date": "  الأحد "})
        with patch("evaluation.evaluator.time.perf_counter", side_effect=[0, 5, 5, 9, 9, 10, 10, 12]):
            results = evaluate(model, [record()] * 4, dataset="personal")
        self.assertEqual(results[0].inference.error_message, "offline")
        self.assertEqual(results[2].inference.prediction, {})
        self.assertFalse(results[2].strict.failed)
        self.assertFalse(results[3].strict.exact_match)
        self.assertTrue(results[3].normalised.exact_match)
        self.assertEqual(results[3].inference.prediction, {"date": "  الأحد "})
        overall = build_report(results)["overall"]
        self.assertEqual(len(model.calls), 4)
        self.assertEqual(overall["failure_types"], {"RuntimeError": 1, "InvalidPrediction": 1})
        self.assertEqual(overall["latency"], {"mean_ms": 1500, "median_ms": 1500, "p95_ms": 2000})

    def test_scoring_errors_propagate(self):
        with patch("evaluation.evaluator.score_sample", side_effect=RuntimeError("scoring bug")):
            with self.assertRaisesRegex(RuntimeError, "scoring bug"):
                evaluate(Dummy({}), [record()], dataset="personal")

    def test_grouping_and_unrequested_slots(self):
        model = Dummy({"date": "الأحد", "extra": ["a", "b"]}, {"time": "1"})
        results = evaluate(model, [record()], dataset="personal")
        results += evaluate(model, [record()], dataset="site")
        self.assertEqual([r.sample_id for r in results], [("personal", "01-01"), ("site", "01-01")])
        report = build_report(results)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        groups = report["breakdowns"]
        self.assertEqual(set(groups["task"]), {"personal/01_test", "site/01_test"})
        self.assertEqual(groups["input_type"]["unrequested"]["strict"]["fp"], 2)
        self.assertEqual(groups["slot_name"]["date"]["strict"]["fp"], 0)
        self.assertEqual(groups["slot_name"]["time"]["strict"]["unexpected_slot_count"], 1)
        self.assertNotIn("latency", groups["slot_name"]["time"])
        self.assertNotIn("sample_count", groups["input_type"]["date"]["strict"])
        self.assertEqual(len(model.calls), 2)


class DevelopmentTests(unittest.TestCase):
    def run_baseline(self, model):
        results = []
        for dataset in ("personal", "site"):
            rows = [r for r in development() if r["dataset"]==dataset]
            before = deepcopy(rows)
            results.extend(evaluate(model, rows, dataset=dataset))
            self.assertEqual(rows, before)
        report = build_report(results)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(model.calls), 273)
        self.assertEqual(len(results), 273)
        self.assertEqual(len({r.sample_id for r in results}), 273)
        for inputs, result in zip(model.calls, results):
            self.assertEqual(asdict(inputs), {key: result.record[key] for key in (
                "message", "to_extract", "input_types", "previously_extracted"
            )})
        groups = report["breakdowns"]
        self.assertEqual(set(groups), {"dataset", "language", "kind", "difficulty", "agent",
                                      "conversation", "task", "input_type", "slot_name"})
        for mode in ("strict", "normalised"):
            overall = report["overall"][mode]
            self.assertEqual(overall["sample_count"], 273)
            self.assertEqual(overall["expected_slot_count"], 493)
            self.assertEqual(overall["tp"] + overall["fn"], 516)
            for dimension, buckets in groups.items():
                slot_level = dimension in {"input_type", "slot_name"}
                if slot_level:
                    self.assertEqual(sum(b["slot_count"] for b in buckets.values()),
                                     1262 + overall["unrequested_slot_count"])
                else:
                    self.assertEqual(sum(b["failure_count"] for b in buckets.values()),
                                     report["overall"]["failure_count"])
                for key in overall:
                    if not (key.endswith("_count") or key in {"tp", "fp", "fn"}):
                        continue
                    if slot_level and ("sample" in key or key in {"inference_failure_count","nonempty_request_count","correct_nonempty_request_count"}):
                        continue
                    self.assertEqual(sum(b[mode][key] for b in buckets.values()), overall[key],
                                     (mode, dimension, key))
        return report["overall"]

    def test_always_empty(self):
        overall = self.run_baseline(Dummy({}))
        for mode in ("strict", "normalised"):
            m = overall[mode]
            self.assertEqual((m["tp"], m["fp"], m["fn"]), (0, 0, 516))
            self.assertEqual(m["sample_exact_match_accuracy"], 19 / 273)
            self.assertEqual(m["false_empty_sample_count"], 254)
            self.assertEqual(m["observed_absent_slot_count"], 769)
            for key in ("micro_precision", "micro_recall", "micro_f1", "exact_slot_accuracy",
                        "absent_slot_fpr", "incorrect_value_rate", "inference_failure_rate"):
                self.assertEqual(m[key], 0)
            for key in ("missing_slot_rate", "correct_empty_prediction_rate", "false_empty_prediction_rate"):
                self.assertEqual(m[key], 1)

    def test_always_failing(self):
        overall = self.run_baseline(Dummy(RuntimeError("offline")))
        self.assertEqual(overall["failure_types"], {"RuntimeError": 273})
        self.assertTrue(all(v is None for v in overall["latency"].values()))
        for mode in ("strict", "normalised"):
            m = overall[mode]
            self.assertEqual(m["inference_failure_rate"], 1)
            self.assertEqual(m["sample_exact_match_accuracy"], 0)
            self.assertEqual(m["failed_populated_slot_count"], 493)
            self.assertEqual(m["failed_absent_slot_count"], 769)
            self.assertIsNone(m["absent_slot_fpr"])

    def test_mixed(self):
        overall = self.run_baseline(Dummy({"date": " Tomorrow "}, {"date": []}, {}))
        self.assertEqual(overall["failure_types"], {"InvalidPrediction": 91})
        for mode in ("strict", "normalised"):
            self.assertEqual(overall[mode]["inference_failure_count"], 91)
            self.assertEqual(overall[mode]["tp"] + overall[mode]["fp"], 91)
