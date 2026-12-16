import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from experiments.partition import split
from experiments.runner import Config, Trial, current, mapping, prepare, run
from models.base import NERInput, PreviousValue
from models.gliner import GLiNERModel


def record(i):
    return dict(id=str(i), message=f"Example {chr(65+i)}", expected={}, hard=False,
                language="en", kind="single", file="test", agent="example", absent=["person"],
                previously_extracted={}, to_extract=["person"], input_types={"person":"person"})


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.x = NERInput("Sam and Sam", ["people"], {"people":"list<person>"},
                          {"people":PreviousValue({"names":["Sam"]}, "turn")})
        self.adapter = Mock()
        self.adapter.format_spans = GLiNERModel.format_spans
        self.adapter.model.config.max_len = 384
        self.adapter.model.data_processor.words_splitter = str.split

    def test_split(self):
        rows = {("p",str(i)):record(i) for i in range(20)}
        rows["p","0"]["chain"] = rows["p","8"]["chain"] = "a"
        rows["p","4"]["message"] = "EXAMPLE A!"
        rows["p","6"]["message"] = "Pick an office today"
        rows["p","9"]["message"] = "Pick an office today!"
        rows["p","10"]["message"] = "Pick an office todayy"
        s = split(rows)
        self.assertEqual(s, split(dict(reversed(list(rows.items())))))
        self.assertEqual(set(s["dev"]+s["test"]), set(rows))
        self.assertFalse(set(s["dev"]) & set(s["test"]))
        for group in (("0","4","8"), ("6","9","10")):
            self.assertEqual(len({("p",k) in s["dev"] for k in group}), 1)

    def test_collision_and_routing(self):
        x = NERInput("قارن", ["place","places"], {"place":"location","places":"list<location>"}, {})
        for language in ("english","arabic","both","separate"):
            labels = mapping(x,Config("simple",language=language))
            self.assertEqual(set(labels.values()),set(x.to_extract))
            self.assertEqual(len(labels),4 if language=="separate" else 2)
        self.assertIn("موقع",mapping(x,Config("simple",language="arabic")))
        self.assertEqual(mapping(self.x,Config("simple",language="arabic")),{"person":"people"})

    def test_alias_order_and_isolation(self):
        self.adapter.model.predict_entities.return_value = [
            dict(start=8,end=11,label="شخص"),dict(start=0,end=3,label="person"),
            dict(start=8,end=11,label="person")]
        c = Config("simple",language="separate")
        trial = Trial(self.adapter,c)
        self.assertEqual(trial.predict(self.x), {"people":["Sam","Sam"]})
        self.x.message = "Sam and Eva"
        self.assertEqual(trial.predict(self.x), {"people":["Sam","Eva"]})
        other = Trial(self.adapter,replace(c,decoder="A"))
        self.assertEqual(other.trace,[])
        self.assertEqual(trial.config.decoder,"D")

    def test_context_boundaries(self):
        text, start = prepare(self.x,"prepend",str.split,384)
        self.assertIn('{"names":["Sam"]}',text)
        self.assertEqual(text[start:],self.x.message)
        spans = [dict(start=i,end=j) for i,j in [(0,3),(start-1,start+1),
                                                (start,start+3),(start+9,start+13)]]
        self.assertEqual(current(spans,start,11),[dict(start=0,end=3)])
        self.assertEqual(prepare(self.x,"append",str.split,3), (self.x.message,0))
        tail,_ = prepare(self.x,"append",str.split,384)
        self.assertTrue(tail.startswith(self.x.message))
        self.assertEqual(current([dict(start=11,end=13)],0,11),[])

    def test_persistence(self):
        self.adapter.model.predict_entities.return_value = []
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.runner.OUT",Path(tmp)):
            c = Config()
            args = self.adapter,c,{("personal","1"):record(1)},"dev",{}
            result = run(*args)
            folder = Path(tmp)/"dev"/c.name()
            self.assertEqual(json.loads((folder/"report.json").read_text())["overall"],result)
            self.assertEqual(json.loads((folder/"predictions.jsonl").read_text())["prediction"],{})
            self.assertEqual(json.loads((folder/"native.jsonl").read_text())["native"],[])
            with self.assertRaises(FileExistsError):
                run(*args)

    def test_aware_uses_presence_only(self):
        c = Config("simple",context="aware")
        first = mapping(self.x,c)
        self.x.previously_extracted["people"].value = "Other"
        self.assertEqual(first,mapping(self.x,c))
        self.assertEqual(first,{"updated person":"people"})
        self.x.previously_extracted.clear()
        self.assertEqual(mapping(self.x,c),{"person":"people"})

    def test_qualified_chain_ids(self):
        rows = {(d,str(i)):record(i) for i,d in enumerate(["p","s"])}
        for row in rows.values():
            row["chain"] = "shared"
        self.assertEqual(split(rows)["groups"],2)

    def test_rank_priorities(self):
        from experiments.runner import rank

        def score(failures=0,f1=.6,fpr=.1,exact=.2,mean=20):
            return rank({"normalised":dict(inference_failure_count=failures,micro_f1=f1,
                                           absent_slot_fpr=fpr,sample_exact_match_accuracy=exact),
                         "latency":{"mean_ms":mean}})
        self.assertGreater(score(),score(failures=1,f1=.9))
        self.assertGreater(score(),score(f1=.59,fpr=.01))
        self.assertGreater(score(),score(fpr=.11,exact=.8))
        self.assertGreater(score(),score(exact=.19,mean=1))
        self.assertGreater(score(),score(mean=21))
