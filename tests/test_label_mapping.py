import unittest
from pathlib import Path

from evaluation.evaluator import load_dataset
from models.label_mapping import build_labels


class LabelTests(unittest.TestCase):
    def test_raw(self):
        schema = {"event_date": "date", "business_type": "category", "cc": "list<person>"}
        self.assertEqual(build_labels(list(schema), schema, "raw"), {s: s for s in schema})

    def test_roles_and_order(self):
        schema = {"date": "date", "event_date": "date", "event_time": "time", "time": "time"}
        self.assertEqual(list(build_labels(list(schema), schema, "readable").values()), [
            "proposed new event date", "existing event date",
            "existing event time", "proposed new event time",
        ])
        self.assertEqual(build_labels(["date", "time"], schema, "readable"), {"date": "date", "time": "time"})

    def test_readable_and_fallback(self):
        schema = {"cc": "list<person>", "due": "due", "new_slot": "text", "query": "text"}
        self.assertEqual(build_labels(list(schema), schema, "readable"), {
            "cc": "copied email recipient", "due": "due date",
            "new_slot": "new slot", "query": "search phrase",
        })
        self.assertEqual(build_labels(["query"], {"query": "title"}, "readable")["query"], "task search title")

    def test_collision_and_unknown_strategy(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_labels(["due", "due_date"], {}, "readable")
        with self.assertRaises(ValueError):
            build_labels([], {}, "unknown")

    def test_all_schemas(self):
        pairs = set()
        for dataset in ("personal", "site"):
            path = Path(__file__).resolve().parents[1] / "data" / "slot_eval" / dataset / "all.jsonl"
            for record in load_dataset(path):
                pairs.update(record["input_types"].items())
                for strategy in ("raw", "readable"):
                    names = record["to_extract"]
                    labels = build_labels(names, record["input_types"], strategy)
                    self.assertEqual(list(labels), names)
                    self.assertEqual(len(set(labels.values())), len(names))
        self.assertEqual(len(pairs), 63)
        self.assertEqual(len({key for key, _ in pairs}), 62)
