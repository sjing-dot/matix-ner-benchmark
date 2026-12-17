import unittest
from dataclasses import fields

from experiments import qa_question_study as q
from models.base import NERInput


class TemplateTests(unittest.TestCase):
    def test_interface(self):
        self.assertEqual([f.name for f in fields(NERInput)],
                         ["message","to_extract","input_types","previously_extracted"])
        rows = {1:dict(task="create",input_types={"title":"title"},expected={"title":"SECRET"})}
        m = q.mapping(rows)
        rows[1].update(expected={},agent="other",language="ar",message="different",id="new")
        self.assertEqual(m,q.mapping(rows))
        self.assertNotIn("SECRET",str(m))

    def test_arabic(self):
        self.assertEqual(q.route("موعد الساعة ٣"),"ar")
        self.assertEqual(q.route("call علي"),"en")
        self.assertEqual(set(q.AR),set(q.qa.QUESTIONS))
        for z in q.AR:
            for s in ("B-ar","H-ar"):
                self.assertTrue(q.wording(s,z,{z:"text"}).endswith("؟"))

    def test_cache(self):
        x = dict(question="Who?",answer="Sam",start=0,end=3,margin=1)
        self.assertTrue(q.equivalent(x,dict(x,margin=1.000001)))
        for change in [dict(start=4),dict(answer="Sam "),dict(margin=0),dict(question="When?")]:
            self.assertFalse(q.equivalent(x,dict(x,**change)))

    def test_oracle(self):
        row = dict(items=[dict(slot="city",type="city",expected="Paris",answer="Rome",margin=-2),
                          dict(slot="time",type="time",expected=None,answer="now",margin=4)])
        self.assertEqual(q.c.reconstruct({1:row},"D"),{1:{"city":"Rome"}})


@unittest.skipUnless((q.OUT/"summary.csv").exists(),"Local development study required")
class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = q.c.load_development()
        cls.calls = q.load_dataset(q.OUT/"predictions.jsonl")
        cls.maps = q.c.read(q.OUT/"questions.json")

    def test_frozen_questions(self):
        self.assertEqual(len(self.calls),14*273)
        self.assertEqual(len(q.GENERIC),29)
        for a in self.calls:
            r = self.rows[q.c.key(a)]
            r["task"] = a["task"]
            inputs = NERInput(a["context"],list(r["input_types"]),r["input_types"],{})
            lang,m = q.questions(self.maps,a["name"],inputs,a["task"])
            self.assertEqual(lang,a["question_language"])
            self.assertEqual(set(m),set(inputs.to_extract))
            if a["name"]=="B":
                self.assertEqual(m,{x["slot"]:x["question"] for x in r["items"]})
        self.assertEqual(q.frozen(self.rows),q.mapping(self.rows))

    def test_folds(self):
        assignment = q.assignment(self.rows)
        for i in range(5):
            train,valid = q.c.split(self.rows,assignment,i)
            self.assertFalse({q.c.cluster(k,r) for k,r in train.items()} &
                             {q.c.cluster(k,r) for k,r in valid.items()})
            self.assertEqual(len(train)+len(valid),273)

    def test_offsets_cache_and_decisions(self):
        cache = {}
        diagnostics = q.load_dataset(q.OUT/"diagnostics.jsonl")
        self.assertEqual(len(diagnostics),14*1262)
        for x in diagnostics:
            pair = x["context"],x["question"]
            self.assertEqual(x["answer"],x["context"][x["start"]:x["end"]])
            self.assertTrue(q.equivalent(x,cache.setdefault(pair,x)))
            self.assertEqual(x["prediction"],q.c.candidate(x) if x["margin"]>0 else None)
            self.assertLessEqual(x["tokens"],512)

    def test_reconciliation(self):
        with (q.OUT/"summary.csv").open() as f:
            for a in q.csv.DictReader(f):
                p = {q.c.key(x):x["prediction"] for x in self.calls if x["name"]==a["name"]}
                self.assertEqual(p.keys(),self.rows.keys())
                m = q.c.summary(q.c.scored(self.rows,p))
                for z,v in m.items():
                    self.assertEqual(str(v),a[z],(a["name"],z))
                if a["name"]=="B":
                    self.assertEqual(p,q.c.reconstruct(self.rows))
                    self.assertEqual((m["tp"],m["exact_sample_count"]),(184,31))

    def test_oof(self):
        folds = q.assignment(self.rows)
        saved = q.load_dataset(q.OUT/"oof.jsonl")
        for a in saved:
            self.assertEqual(a["fold"],folds[q.c.key(a)]+1)
        with (q.OUT/"calibration.csv").open() as f:
            for row in q.csv.DictReader(f):
                pred = {q.c.key(a):a["prediction"] for a in saved
                        if a["name"]==row["name"] and a["method"]==row["method"]}
                self.assertEqual(pred.keys(),self.rows.keys())
                m = q.c.summary(q.c.scored(self.rows,pred))
                self.assertEqual(m["micro_f1"],float(row["micro_f1"]))

