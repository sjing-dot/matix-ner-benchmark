import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from gliner.data_processing.tokenizer import WordsSplitter

from experiments.gliner_x_study import BASE, FIXED, SHA, X, search
from experiments.runner import FLAGS, Trial, mapping
from models.base import NERInput, PreviousValue
from models.gliner import GLiNERModel, MODEL_ID, REVISION
from run import parse_args


class XLTests(unittest.TestCase):
    def test_explicit_splitter_is_local_and_isolated(self):
        with (patch("models.gliner.GLiNER.from_pretrained") as loader,
              patch("gliner.model.UniEncoderSpanGLiNER") as cls,
              patch("huggingface_hub.hf_hub_download") as download,
              patch("transformers.AutoTokenizer.from_pretrained") as tokenizer):
            splitter = WordsSplitter()
            GLiNERModel(X,revision=SHA,words_splitter=splitter)
            download.assert_called_once_with(X,"gliner_config.json",revision=SHA,local_files_only=True)
            tokenizer.assert_called_once_with(X,revision=SHA,local_files_only=True)
            self.assertIs(cls.data_processor_class.call_args.args[2],splitter)
            self.assertIs(loader.call_args.kwargs["data_processor"],cls.data_processor_class.return_value)
            GLiNERModel()
            loader.assert_called_with(MODEL_ID,revision=REVISION,map_location="cpu",local_files_only=True)

    def test_native_offsets_and_overlaps(self):
        x = NERInput("نور، نور ١٢",["people","cc"],{"people":"list<person>","cc":"list<person>"},
                     {"people":PreviousValue("نور","user")})
        self.assertEqual(list(WordsSplitter()(x.message)),
                         [("نور",0,3),("،",3,4),("نور",5,8),("١٢",9,11)])
        adapter = Mock(name="local")
        adapter.model.config.max_len = 1024
        adapter.model.data_processor.words_splitter = WordsSplitter()
        adapter.format_spans = GLiNERModel.format_spans
        c = replace(BASE,language="separate",context="prepend")
        labels = mapping(x,c)
        self.assertEqual(list(labels.values()),["people","people","cc","cc"])
        def predict(text,names,**kw):
            start = text.index(x.message)
            return [dict(start=a,end=b,label=names[i]) for a,b,i in
                    [(0,3,0),(start-1,start+3,0),(start+5,start+8,0),
                     (start,start+3,0),(start,start+3,1),(start,start+3,2)]]
        adapter.model.predict_entities.side_effect = predict
        for d,(flat,multi) in FLAGS.items():
            trial = Trial(adapter,replace(c,decoder=d))
            self.assertEqual(trial.predict(x),dict(people=["نور","نور"],cc=["نور"]))
            kwargs = adapter.model.predict_entities.call_args.kwargs
            self.assertEqual((kwargs["flat_ner"],kwargs["multi_label"]),(flat,multi))
            self.assertEqual(len(trial.trace[0]["kept"]),4)

    def test_search_is_reproducible(self):
        def repeat():
            calls = []
            def score(c):
                calls.append(c)
                m = dict(inference_failure_count=int(c.threshold==.5),
                         micro_f1=1-abs(.5-c.threshold),absent_slot_fpr=1-c.threshold,
                         sample_exact_match_accuracy=.2)
                return dict(normalised=m,latency=dict(mean_ms=1))
            winners,stages = search(score)
            self.assertEqual(calls[:3],FIXED)
            self.assertEqual(len(calls),48)
            self.assertEqual(len(set(calls)),48)
            self.assertEqual(len(stages["threshold"]),19)
            self.assertNotEqual(winners["best"].threshold,.5)
            self.assertNotIn("low",winners)
            return calls,winners
        self.assertEqual(repeat(),repeat())

    def test_cli(self):
        args = parse_args(["--model",X,"--label-strategy","hybrid","--language","script",
                           "--flat-ner","--no-multi-label","--context-strategy","aware"])
        self.assertEqual((args.model,args.language,args.flat_ner,args.multi_label),(X,"script",True,False))
