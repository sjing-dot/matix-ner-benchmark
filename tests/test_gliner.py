import unittest
from unittest.mock import patch

from models.base import NERInput, PreviousValue
from models.gliner import GLiNERModel


def span(label, start, end):
    return {"label": label, "start": start, "end": end, "text": "ignored", "score": 0.8}


class GLiNERTests(unittest.TestCase):
    def setUp(self):
        loader = patch("models.gliner.GLiNER.from_pretrained")
        self.load = loader.start()
        self.addCleanup(loader.stop)
        self.adapter = GLiNERModel(label_strategy="raw")
        self.predict = self.load.return_value.predict_entities

    def extract(self, message, schema, spans):
        self.predict.return_value = spans
        return self.adapter.predict(NERInput(message, list(schema), schema, {}))

    def test_empty(self):
        self.assertEqual(self.extract("Hi", {}, []), {})
        self.predict.assert_not_called()
        self.assertEqual(self.extract("Hi", {"person": "person"}, []), {})

    def test_context_free_and_single_load(self):
        self.predict.return_value = [span("person", 0, 4)]
        inputs = NERInput("Nora", ["person"], {"person": "person"}, {})
        self.assertEqual(self.adapter.predict(inputs), {"person": "Nora"})
        inputs.previously_extracted["person"] = PreviousValue(["Omar"], "turn")
        self.assertEqual(self.adapter.predict(inputs), {"person": "Nora"})
        self.assertEqual(self.predict.call_args_list[0], self.predict.call_args_list[1])
        self.predict.assert_called_with("Nora", ["person"], threshold=0.5, flat_ner=False, multi_label=True)
        self.load.assert_called_once()

    def test_singleton_arabic_and_mixed_offsets(self):
        result = self.extract("Meet نور at 3PM.", {"people": "list<person>", "time": "time"},
                              [span("people", 5, 8), span("time", 12, 15)])
        self.assertEqual(result, {"people": ["نور"], "time": "3PM"})

    def test_repeated_distinct_and_duplicate(self):
        spans = [span("people", 9, 12), span("people", 4, 8), span("people", 0, 3), span("people", 0, 3)]
        self.assertEqual(self.extract("Sam Anna Sam", {"people": "list<person>"}, spans),
                         {"people": ["Sam", "Anna", "Sam"]})

    def test_scalar_multiple_and_overlap(self):
        result = self.extract("3pm-5pm", {"time": "time", "duration": "duration", "event_time": "time"},
                              [span("time", 4, 7), span("duration", 0, 7),
                               span("event_time", 0, 3), span("time", 0, 3)])
        self.assertEqual(result, {"time": ["3pm", "5pm"], "duration": "3pm-5pm", "event_time": "3pm"})

    def test_reverse_mapping(self):
        self.adapter.label_strategy = "readable"
        self.assertEqual(self.extract("by Tue", {"due": "due"}, [span("due date", 0, 6)]), {"due": "by Tue"})

    def test_bad_native_output(self):
        for entity in (span("unknown", 0, 1), span("title", -1, 1), span("title", 0, 10)):
            with self.assertRaises(ValueError):
                self.extract("Hello", {"title": "title"}, [entity])

    def test_exception_propagates(self):
        self.predict.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.extract("Hi", {"person": "person"}, [])
