import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.development import ROOT, MODELS
config = MODELS["XLM-R"]
CHECKPOINT = ROOT/"models/cache"/config["checkpoint"]/config["revision"]
from models import extractive_qa as qa
from models.base import NERInput


class CompatibilityTests(unittest.TestCase):
    def test_limits(self):
        for arch,positions in [("xlm-roberta",514),("deberta-v2",512)]:
            tokenizer = Mock(is_fast=True,cls_token_id=0,model_max_length=512)
            model = Mock(config=SimpleNamespace(model_type=arch,max_position_embeddings=positions,pad_token_id=1))
            with patch.object(qa.AutoTokenizer,"from_pretrained",return_value=tokenizer), patch.object(
                qa.AutoModelForQuestionAnswering,"from_pretrained",
                return_value=(model,dict(missing_keys=[],mismatched_keys=[]))):
                adapter = qa.ExtractiveQA()
                self.assertEqual(adapter.limit,512)
                tokenizer.return_value.input_ids.size.return_value=513
                with self.assertRaises(ValueError):
                    adapter.encode(["When?"],"tomorrow")

    def test_default_questions(self):
        adapter = qa.ExtractiveQA.__new__(qa.ExtractiveQA)
        slots = ["date","event_date"]
        self.assertEqual(adapter.questions(NERInput("",slots,{},{})),[qa.question(z,slots) for z in slots])
        self.assertEqual(adapter.name,"timpal0l/mdeberta-v3-base-squad2")

    def test_cls_and_context(self):
        message = "قابل علي"
        offsets = [(0,0),(0,3),(0,0),(0,0),(0,4),(5,8),(0,0)]
        logits = [5,100,100,100,1,5,100]
        span = qa.decode(message,offsets,[4,5],0,logits,logits)
        self.assertEqual(span["answer"],"علي")
        self.assertEqual(span["margin"],0)
        self.assertFalse(span["margin"] > 0)

    @unittest.skipUnless((CHECKPOINT/"tokenizer.json").exists(),"Requires pinned tokenizer")
    def test_live_offsets(self):
        tok = qa.AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True,trust_remote_code=False)
        text = "قابل علي في الرياض"
        enc = tok("من؟",text,return_offsets_mapping=True)
        self.assertEqual(enc.input_ids[0],0)
        context = [i for i,s in enumerate(enc.sequence_ids()) if s==1]
        self.assertEqual(enc.input_ids[context[0]-2:context[0]],[2,2])
        self.assertTrue(any(text[enc.offset_mapping[i][0]:enc.offset_mapping[j][1]]=="علي"
                            for i in context for j in context if i<=j))
