import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from experiments.saudi_study import (PARENT, SAUDI, SHA, Settings, measure, read,
                                     records, search, use_saudi)
from models.base import NERInput, PreviousValue
from models.gliner2 import GLiNER2Model, schema_fields
from models.text_offsets import preprocess, source_span


class SaudiTests(unittest.TestCase):
    def setUp(self):
        self.x = NERInput("Meet وَخـالِدٌ at ١٢", ["people"], {"people":"list<person>"}, {})

    def test_cleanup_and_original_offsets(self):
        text, intervals = preprocess(self.x.message,"card_digits")
        self.assertEqual(text,"Meet وخالد at 12")
        for word,raw in [("وخالد","وَخـالِدٌ"),("12","١٢")]:
            i = text.index(word)
            a,b = source_span(intervals,i,i+len(word))
            self.assertEqual(self.x.message[a:b],raw)
        self.assertEqual(preprocess("س\u200fـارة ۱۲","card")[0],"سارة ۱۲")
        self.assertEqual(preprocess("فِي ۱۲","digits")[0],"فِي 12")
        text, offsets = preprocess("ا\u0654حمد","card")
        self.assertEqual(text,"أحمد")
        self.assertEqual(source_span(offsets,0,1),(0,2))

    def test_language(self):
        def keys(lang):
            return list(schema_fields(self.x,Settings(language=lang)))
        self.assertEqual(keys("english"),["person"])
        self.assertEqual(keys("arabic"),["شخص"])
        self.assertEqual(keys("script"),["شخص"])
        self.assertEqual(keys("ar_first"),["شخص / person"])
        self.assertEqual(keys("separate"),["person","شخص"])
        self.x.to_extract.append("cc")
        self.x.input_types["cc"]="list<person>"
        self.assertEqual(len(keys("separate")),4)
        self.assertEqual(len(keys("ar_first")),2)

    def test_message_only_routing(self):
        for text,expected in [("Riyadh ١", (False,False)),("الرياض 14",(True,True)),
                              ("Meet عمر",(False,True)),("123",(False,False))]:
            self.assertEqual(tuple(use_saudi(text,p) for p in ("arabic","arabic_mixed")),expected)

    @patch("gliner2.AutoExtractor.from_pretrained")
    def test_adapter_and_history(self,loader):
        adapter = GLiNER2Model(SAUDI,revision=SHA,language="separate",context_strategy="prepend",
                               preprocessing="card_digits")
        loader.assert_called_once_with(SAUDI,revision=SHA,local_files_only=True)
        adapter.model.config.max_len=4096
        self.x.previously_extracted["people"]=PreviousValue(["وخالد"],"turn")

        def extract(text, labels, **kwargs):
            def mention(i):
                return dict(text="وخالد",start=i,end=i+5,confidence=.9)
            old,new = mention(text.index("وخالد")),mention(text.rindex("وخالد"))
            return {"entities":{"person":[old,new],"شخص":[new]}}
        adapter.model.extract_entities.side_effect=extract
        self.assertEqual(adapter.predict(self.x),{"people":["وَخـالِدٌ"]})
        self.assertEqual(len(adapter.trace["rejected"]),1)
        self.assertEqual(adapter.trace["duplicates"],1)

    def test_frozen_settings_and_repeatable_selection(self):
        reference = {k:Settings(**v) for k,v in read(PARENT/"frozen.json").items()}
        self.assertEqual(reference["baseline"],Settings())
        def simulate():
            calls=[]
            def run(c):
                calls.append(c)
                result=dict(normalised=dict(inference_failure_count=0,micro_f1=c.threshold,
                            absent_slot_fpr=.05,sample_exact_match_accuracy=.4),latency=dict(mean_ms=35))
                return dict(overall=result,breakdowns=dict(language={"ar":result}))
            winners,stages=search(run,reference)
            self.assertEqual(len(set(calls)),len(calls))
            self.assertEqual(winners["arabic_low"].threshold,.95)
            return calls,stages
        self.assertEqual(simulate(),simulate())

    @patch("gliner2.AutoExtractor.from_pretrained")
    def test_save_and_partition(self,loader):
        adapter=GLiNER2Model(SAUDI,revision=SHA)
        adapter.model.extract_entities.return_value={"entities":{}}
        rows=records("dev")
        self.assertEqual(len(rows),273)
        self.assertFalse(set(rows)&set(records("test")))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"output"
            c=Settings(preprocessing="card")
            key=next(iter(rows))
            measure(adapter,{},c,{key:rows[key]},"dev",path)
            self.assertEqual(read(path/"config.json")["settings"]["preprocessing"],"card")
            self.assertEqual(tuple(read(path/"native.jsonl")["key"]),key)
