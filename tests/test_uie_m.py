import csv
import json
import sys
import unittest

from experiments import uie_m_study as study
from models import uie_m as u


class UIEMTests(unittest.TestCase):
    def test_prompt_collisions_and_routes(self):
        i=u.NERInput("الأحد",["event_date","date"],dict(event_date="date",date="date"),{})
        self.assertEqual(set(study.labels("A",i).values()),{"date"})
        self.assertEqual(len(set(study.labels("B",i).values())),2)
        self.assertRaises(ValueError,study.labels,"D",i)
        self.assertEqual(study.q.route(i.message),"ar")
        self.assertEqual(study.q.route("Meet أحمد tomorrow"),"en")

    def test_native_pairing(self):
        text="John أحمد"
        row=dict(first=1,offsets=[[0,0],[0,4],[5,9],[0,0]],
                 start=[0,.8,.4,0],end=[0,.5,.9,0])
        self.assertEqual(u.decode(row,text,.5)[0]["text"],text)
        self.assertEqual([v["text"] for v in u.decode(row,text,.3)],["John","أحمد"])
        row["end"][1]=0
        hit=u.decode(row,text,.3)[0]
        self.assertEqual(hit["start"],5)
        self.assertAlmostEqual(hit["probability"],.36)
        self.assertEqual(u.decode(row,text,.9),[])
        row["offsets"][2][1]=20
        self.assertRaises(ValueError,u.decode,row,text)

    def test_structures_and_overlap(self):
        inp=u.NERInput("A B",["x","y"],dict(x="list<person>",y="person"),{})
        hits={"person":[dict(text="A",probability=.6),dict(text="B",probability=.9)]}
        labels=dict.fromkeys(inp.to_extract,"person")
        self.assertEqual(u.convert(inp,labels,hits),dict(x=["A","B"],y=["A","B"]))
        self.assertEqual(u.convert(inp,labels,hits,"schema"),dict(x=["A","B"],y="B"))
        self.assertEqual(u.convert(inp,labels,{"person":[]}),{})

    def test_fold_isolation(self):
        rows=study.c.load_development()
        folds=study.q.assignment(rows)
        for i in range(5):
            train,valid=study.c.split(rows,folds,i)
            self.assertEqual(len(train)+len(valid),273)
            self.assertFalse(set(train)&set(valid))
        def point(fpr,f1):
            return dict(absent_slot_fpr=fpr,micro_f1=f1,unexpected_slot_count=1,tp=2)
        grid={("D",):point(0,1),("A",):point(.06,.9),("B",):point(.05,.7)}
        self.assertEqual(study.choose(grid,"F15"),("B",))

    @unittest.skipUnless((study.OUT/"infer_runtime.json").exists(),"requires local run")
    def test_loading_and_isolation(self):
        self.assertNotEqual(str(u.ENV),sys.prefix)
        self.assertNotIn("paddle",sys.modules)
        data=study.c.read(study.OUT/"infer_runtime.json")
        self.assertEqual(data["parameters"],278044418)
        self.assertEqual(data["device"],"cpu")
        self.assertIn("include-system-site-packages = false",(u.ENV/"pyvenv.cfg").read_text())

    @unittest.skipUnless((study.OUT/"smoke.json").exists(),"requires smoke archive")
    def test_smoke_grounding_and_replay(self):
        for a in study.c.read(study.OUT/"smoke.json"):
            for p,r in a["rows"].items():
                self.assertEqual(u.decode(r,a["message"]),a["hits"][p])
                for h in a["hits"][p]:
                    self.assertEqual(a["message"][h["start"]:h["end"]],h["text"])
        self.assertTrue(all(x["matches"]>0 and x["max_abs"]<.001
                            for x in study.c.read(study.OUT/"parity.json")))

    @unittest.skipUnless((study.OUT/"summary.csv").exists(),"requires development archive")
    def test_reconciliation(self):
        rows=study.c.load_development()
        predictions={}
        for a in study.load_dataset(study.OUT/"predictions.jsonl"):
            predictions.setdefault(a["config"],{})[study.c.key(a)]=a["prediction"]
        with (study.OUT/"summary.csv").open() as f:
            for a in csv.DictReader(f):
                p=predictions[a["config"]]
                self.assertEqual(p.keys(),rows.keys())
                m=study.metrics(study.c.scored(rows,p))
                for k,v in m.items():
                    self.assertEqual(a[k],"" if v is None else str(v))

    @unittest.skipUnless((u.ENV/"bin/python").exists() and (u.WEIGHTS/"model_state.pdparams").exists(),
                         "requires the local Paddle installation and verified checkpoint")
    def test_live_worker(self):
        model=u.UIEMModel(fold_padding=True)
        try:
            self.assertEqual(model.info["device"],"cpu")
            inp=u.NERInput("Schedule a meeting with أحمد tomorrow in الرياض.",
                           ["person","city"],{"person":"person","city":"city"},{})
            first=model.predict(inp)
            self.assertEqual(first,model.predict(inp))
            self.assertEqual(first,dict(person="أحمد",city="الرياض"))
            self.assertRaises(RuntimeError,model.predict,u.NERInput("hello "*600,["city"],{"city":"city"},{}))
            self.assertEqual(model.predict(u.NERInput("Hi",[],{},{})),{})
        finally:
            model.close()

    @unittest.skipUnless((study.OUT/"oof.jsonl").exists(),"requires saved out-of-fold results")
    def test_pooled_predictions(self):
        rows=study.c.load_development()
        folds=study.q.assignment(rows)
        records=study.load_dataset(study.OUT/"oof.jsonl")
        with (study.OUT/"selection.csv").open() as f:
            for row in csv.DictReader(f):
                if row["scope"]!="OOF":
                    continue
                out={}
                for item in records:
                    if item["objective"]!=row["objective"]:
                        continue
                    k=study.c.key(item)
                    self.assertNotIn(k,out)
                    self.assertFalse(item["config"].startswith("D/"))
                    self.assertEqual(folds[k]+1,item["fold"])
                    out[k]=item["prediction"]
                self.assertEqual(out.keys(),rows.keys())
                scores=study.metrics(study.c.scored(rows,out))
                self.assertEqual(scores["micro_f1"],float(row["micro_f1"]))
