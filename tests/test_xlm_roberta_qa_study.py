import csv
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments import xlm_roberta_qa_study as study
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
        self.assertFalse(study.c.decide(span))

    @unittest.skipUnless((study.CHECKPOINT/"tokenizer.json").exists(),"Requires pinned tokenizer")
    def test_live_offsets(self):
        tok = study.AutoTokenizer.from_pretrained(study.CHECKPOINT,local_files_only=True,trust_remote_code=False)
        text = "قابل علي في الرياض"
        enc = tok("من؟",text,return_offsets_mapping=True)
        self.assertEqual(enc.input_ids[0],0)
        context = [i for i,s in enumerate(enc.sequence_ids()) if s==1]
        self.assertEqual(enc.input_ids[context[0]-2:context[0]],[2,2])
        self.assertTrue(any(text[enc.offset_mapping[i][0]:enc.offset_mapping[j][1]]=="علي"
                            for i in context for j in context if i<=j))

    def test_trim(self):
        self.assertEqual(study.c.trim("  علي ",2,8),("علي",4,7))

    def test_oracle(self):
        r = {0:dict(items=[dict(slot="time",type="time",expected="9",answer="10",margin=-1),
                          dict(slot="city",type="city",expected=None,answer="here",margin=2)])}
        self.assertEqual(study.c.reconstruct(r,"D"),{0:{"time":"10"}})


@unittest.skipUnless((study.OUT/"summary.csv").exists(),"Requires local development archive")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = study.c.load_development()
        for a in study.load_dataset(study.OUT/"predictions.jsonl"):
            r = cls.rows[study.c.key(a)]
            r.update(message=a["context"],task=a["task"],to_extract=list(r["input_types"]))

    def test_frozen_mapping(self):
        maps = study.mappings(self.rows)
        for n in study.NAMES:
            for k,r in self.rows.items():
                _,table = study.q.questions(maps,n,study.inputs(r),r["task"])
                self.assertEqual(table.keys(),r["input_types"].keys())
        for a in study.load_dataset(study.OUT/"diagnostics.jsonl"):
            r = self.rows[study.c.key(a)]
            _,table = study.q.questions(maps,a["name"],study.inputs(r),r["task"])
            self.assertEqual(a["question"],table[a["slot"]])

    def test_replay(self):
        with (study.OUT/"summary.csv").open() as f:
            for a in csv.DictReader(f):
                run,_,s,o = study.replay(self.rows,a["model"],a["name"])
                m = study.c.summary(s)
                for z in ("tp","fp","fn","exact_sample_count","unexpected_slot_count","nonempty_exact_count","micro_f1"):
                    self.assertEqual(str(m[z]),a[z])
                oracle = study.c.summary(o)
                self.assertEqual(oracle["tp"]+oracle["fp"],493)
                self.assertEqual(oracle["unexpected_slot_count"],0)

    def test_train_only(self):
        folds = study.q.assignment(self.rows)
        for n in study.NAMES:
            run,_,_,_ = study.replay(self.rows,study.X,n)
            with (study.OUT/"calibration_folds.csv").open() as f:
                for a in csv.DictReader(f):
                    if a["name"]!=n or a["method"]=="zero":
                        continue
                    train,valid = study.c.split(run,folds,int(a["fold"])-1)
                    saved = study.json.loads(a["thresholds"])
                    fit = study.c.fit(train,saved["dimension"],saved["budget"])
                    self.assertEqual(fit,saved)
                    s = study.c.scored(valid,study.c.apply_model(valid,fit))
                    self.assertEqual(study.c.summary(s)["micro_f1"],float(a["micro_f1"]))

    def test_reference_coverage(self):
        with (study.OUT/"coverage.csv").open() as f:
            by_pool = {a["pool"]:(int(a["request"]),int(a["slot"])) for a in csv.DictReader(f) if a["name"]=="C"}
        self.assertEqual(by_pool["NER"],(131,151))
        self.assertEqual(by_pool["NER+M"],(143,180))

