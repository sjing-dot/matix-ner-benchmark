import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.gliner2_study import measure, records, search
from experiments.partition import ROOT
from models.base import NERInput, PreviousValue
from models.gliner2 import GLiNER2Model, Settings, schema_fields
from run import parse_args


def span(text, start=0):
    return dict(start=start, end=start+len(text), text=text, confidence=.84)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("gliner2.AutoExtractor.from_pretrained")
        self.load = patcher.start()
        self.addCleanup(patcher.stop)
        self.adapter = GLiNER2Model()
        self.model = self.adapter.model
        self.model.config.max_len = 4096
        self.x = NERInput("نور met نور", ["people"], {"people":"list<person>"}, {})

    def test_init_and_empty_schema(self):
        self.load.assert_called_once()
        self.assertTrue(self.load.call_args.kwargs["local_files_only"])
        self.assertEqual(self.adapter.predict(NERInput("Hello",[],{},{})),{})
        self.model.extract_entities.assert_not_called()

    def test_repeated_arabic_and_duplicate_offsets(self):
        self.model.extract_entities.return_value = {
            "entities":{"person":[span("نور",8),span("نور"),span("نور")]}}
        self.assertEqual(self.adapter.predict(self.x),{"people":["نور","نور"]})
        self.assertEqual(self.adapter.trace["duplicates"],1)

    def test_nested_and_unrequested(self):
        self.model.extract_entities.return_value = {
            "entities":{"person":[span("نور")],"extra":[span("نور met")]}}
        self.assertEqual(self.adapter.predict(self.x),{"people":["نور"],"extra":"نور met"})

    def test_structure_and_confidence(self):
        self.adapter.settings = Settings("structured","native",.65,"nested")
        self.model.extract.return_value = {"request":[{"people":[span("نور")]}]}
        self.assertEqual(self.adapter.predict(self.x),{"people":["نور"]})
        field = self.model.create_schema.return_value.structure.return_value.field
        self.assertEqual(field.call_args.args,("people",))
        self.assertTrue(field.call_args.kwargs["description"])
        args = self.model.extract.call_args.kwargs
        self.assertEqual(args["threshold"],.65)
        self.assertEqual(args["overlap_policy"],"nested")
        self.assertTrue(args["include_confidence"] and args["include_spans"])

    def test_structured_scalar_multiple_records(self):
        self.adapter.settings = Settings("structured","raw")
        self.x.input_types["people"] = "person"
        self.model.extract.return_value = {"request":[{"people":[span("نور",8)]},
                                                      {"people":[span("نور")]}]}
        self.assertEqual(self.adapter.predict(self.x),{"people":["نور","نور"]})

    def test_empty_failure_invalid(self):
        self.model.extract_entities.return_value = {"entities":{"person":[]}}
        self.assertEqual(self.adapter.predict(self.x),{})
        for invalid in (None,{"entities":{"person":[span("other")]}},
                        {"entities":{"person":["invented"]}}):
            self.model.extract_entities.return_value = invalid
            with self.assertRaises(ValueError):
                self.adapter.predict(self.x)
        self.model.extract_entities.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            self.adapter.predict(self.x)

    def test_history(self):
        self.x.previously_extracted["people"] = PreviousValue({"names":["نور"]},"turn")
        for context in ("prepend","append"):
            self.adapter.settings = Settings(context=context)

            def extract(text, labels, **kwargs):
                pos = text.index(self.x.message)
                old = text.index("نور") if pos else text.rindex("نور")
                edge = pos if pos else len(self.x.message)
                return {"entities":{"person":[span("نور",old),span("نور",pos),
                                              span(text[edge-1:edge+1],edge-1)]}}

            self.model.extract_entities.side_effect = extract
            self.assertEqual(self.adapter.predict(self.x),{"people":["نور"]})
            self.assertEqual(len(self.adapter.trace["rejected"]),2)
            self.assertEqual(self.adapter.trace["kept"][0]["start"],0)

    def test_schema_collision(self):
        x = NERInput("Hello",["people","cc"],{"people":"list<person>","cc":"list<person>"},{})
        fields = schema_fields(x,Settings(language="arabic"))
        self.assertEqual(len(fields),2)
        self.assertIn("شخص",fields)
        self.assertEqual({v[0] for v in fields.values()},set(x.to_extract))

    def test_persistence(self):
        self.model.extract_entities.return_value = {"entities":{}}
        rows = dict(list(records("dev").items())[:1])
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)/"run"
            args = self.adapter,{},Settings(),rows,"dev",folder
            result = measure(*args)
            self.assertEqual(json.loads((folder/"report.json").read_text())["overall"],result)
            self.assertTrue((folder/"native.jsonl").exists())
            with self.assertRaises(FileExistsError):
                measure(*args)


class RunnerTests(unittest.TestCase):
    def test_cli(self):
        original = parse_args(["--no-flat-ner","--multi-label"])
        self.assertEqual(original.model,"urchade/gliner_multi-v2.1")
        self.assertEqual(original.partition,"all")
        new = parse_args(["--model-family","gliner2","--extraction-mode","structured"])
        self.assertEqual(new.model,"fastino/gliner2.5-multi-v1")
        self.assertEqual(new.partition,"dev")
        self.assertEqual(new.extraction_mode,"structured")

    def test_frozen_ids(self):
        path = ROOT/"results/study/split.json"
        manifest = json.loads(path.read_text())
        for part,n in (("dev",273),("test",117)):
            self.assertEqual(len(records(part)),n)
            self.assertEqual(set(records(part)),set(map(tuple,manifest[part])))

    def test_search_no_safe_config(self):
        calls = []
        def run(c):
            calls.append(c)
            return {"normalised":dict(micro_f1=.2,absent_slot_fpr=.1,
                                       inference_failure_count=0,sample_exact_match_accuracy=.1),
                    "latency":{"mean_ms":42}}
        winners,_ = search(run)
        self.assertNotIn("low",winners)
        self.assertEqual(len(set(calls)),48)
        self.assertEqual(len(calls),48)

    def test_paired_cluster_intervals(self):
        from experiments.paired import bootstrap
        from evaluation.metrics import score_sample
        from types import SimpleNamespace

        def scored(value):
            m = score_sample({"slot":"x"}, {"slot":value}, [], dataset="site", mode="normalised")
            return SimpleNamespace(normalised=m)
        a = {0:scored("x"),1:scored("y"),2:scored("x")}
        b = {k:scored("x") for k in a}
        owners = {0:"chain",1:"chain",2:"single"}
        self.assertEqual(bootstrap(a,a,owners),(2,0,0))
        first = bootstrap(a,b,owners)
        self.assertEqual(first,bootstrap(a,b,owners))
        self.assertEqual(first,(2,0,.5))

    def test_family_specific_flags(self):
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parse_args(["--model-family","gliner2","--multi-label"])
            with self.assertRaises(SystemExit):
                parse_args(["--overlap-policy","allow"])
