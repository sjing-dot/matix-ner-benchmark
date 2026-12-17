import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers import BatchEncoding

from evaluation.evaluator import run_inference
from models.base import NERInput, PreviousValue
from models.extractive_qa import ExtractiveQA, decode, question


def inputs(message, *slots):
    return NERInput(message, list(slots), {z: "list<person>" if z == "people" else "text"
                                           for z in slots}, {"person": PreviousValue("Past", "turn")})


class SpanTests(unittest.TestCase):
    def test_roles(self):
        for name in ("date", "time"):
            other = "event_" + name
            self.assertIn("original", question(other, [name, other]))
            self.assertIn("new", question(name, [name, other]))

    def test_invalid_offsets_and_reversed_maxima(self):
        s = decode("A B", [(0,0),(-1,1),(0,1),(2,3),(0,4)], [1,2,3,4], 0,
                   [0,100,2,5,100], [0,100,6,1,100])
        self.assertEqual(s["answer"], "A")
        with self.assertRaises(ValueError):
            decode("A", [(0,0)], [0], 0, [0], [0])

    def test_long_span(self):
        text = "a"*100
        logits = [0]*101
        s = decode(text, [(0,0)]+[(i,i+1) for i in range(100)], range(1,101), 0,
                   [0,4]+logits[2:], logits[:-1]+[4])
        self.assertEqual(s["answer"], text)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            decode("a", [(0,0),(0,1)], [1], 0, [0,float("nan")], [0,1])


class AdapterTests(unittest.TestCase):
    def fixture(self, message, answer, null=0):
        # High scores on question, special and padding positions must be ignored.
        start = message.rindex(answer)
        qa = ExtractiveQA.__new__(ExtractiveQA)
        qa.limit = 512
        qa.forward_calls = 0

        def tokenize(questions, contexts, **kwargs):
            self.assertEqual(contexts, [message]*len(questions))
            self.assertFalse(kwargs["truncation"])
            def rows(row):
                return torch.tensor([row]*len(questions))
            return BatchEncoding(dict(input_ids=rows([1,2,3,4,5,0]),
                attention_mask=rows([1,1,1,1,1,0]), special_tokens_mask=rows([1,0,1,0,1,1]),
                offset_mapping=rows([(0,0),(0,1),(0,0),(start,start+len(answer)),(0,0),(0,1)])),
                encoding=[SimpleNamespace(n_sequences=2, sequence_ids=[None,0,None,1,None,None])]*len(questions))

        def forward(input_ids, attention_mask):
            self.assertTrue(torch.is_inference_mode_enabled())
            logits = torch.tensor([[null,100,100,4,100,100]]*len(input_ids))
            return SimpleNamespace(start_logits=logits, end_logits=logits)
        qa.tokenizer = Mock(side_effect=tokenize, cls_token_id=1)
        qa.model = Mock(side_effect=forward)
        return qa

    def test_grounding(self):
        for text,answer in [("Ask Alex", "Alex"), ("أين بالرياض؟", "بالرياض"),
                            ("📅 meet سارة، غداً", "سارة"), ("Alex or Alex", "Alex")]:
            with self.subTest(message=text):
                qa = self.fixture(text, answer)
                self.assertEqual(qa.predict(inputs(text,"person")), {"person":answer})
                self.assertEqual(qa.trace["person"]["start"], text.rindex(answer))

    def test_batched_and_singleton_list(self):
        qa = self.fixture("Call Sara","Sara")
        both = qa.predict(inputs("Call Sara","person","people"))
        qa.model.assert_called_once()
        self.assertEqual(both, {"person":"Sara","people":["Sara"]})
        self.assertEqual(both, {k:qa.predict(inputs("Call Sara",k))[k] for k in both})

    def test_null_and_tie(self):
        for null in (4,5):
            qa = self.fixture("No name","name",null)
            self.assertEqual(qa.predict(inputs("No name","person")), {})
            self.assertLessEqual(qa.trace["person"]["margin"], 0)

    def test_empty(self):
        qa = self.fixture("A","A")
        self.assertEqual(qa.predict(inputs("A")), {})
        self.assertEqual(qa.predict(inputs("", "person")), {})
        qa.model.assert_not_called()

    def test_overflow_and_exception(self):
        qa = self.fixture("A","A")
        qa.limit = 5
        self.assertRaises(ValueError, qa.predict, inputs("A","person"))
        qa.model.assert_not_called()
        qa.limit = 512
        qa.model.side_effect = RuntimeError("failed")
        call = run_inference(qa,inputs("A","person"))
        self.assertIsNone(call.prediction)
        self.assertEqual(call.error_type, "RuntimeError")
