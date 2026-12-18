"""Stage 4.1.3 development archive and leakage regression checks."""
import inspect
import json
import unittest
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path
import numpy as np

from experiments import schema_reranking_study as study
from experiments import schema_reranking_analysis as review

OUT=study.OUT

class Contracts(unittest.TestCase):
    def test_candidate_contract(self):
        self.assertEqual(list(inspect.signature(study.make_pool).parameters),["a","z","message"])
        banned={"expected","gold","absent","group","id","task","intent","fold","language","dataset"}
        for function in (study.legacy.feature_rows,study.feature_extra):
            self.assertFalse(set(inspect.signature(function).parameters)&banned)

    def test_list_and_empty(self):
        hs=[dict(rank=1,chars=(2,3),text="b",accepted=False),dict(rank=2,chars=(0,1),text="a",accepted=True)]
        self.assertEqual(study.sel.decode(hs,[.9,.7],.4,3,True),("a","b"))
        self.assertEqual(study.sel.decode(hs,[.9,.7],.4,3,True,True),("a",))
        self.assertFalse(study.sel.decode(hs,[.9,.7],.95,3,True))
        self.assertIsNone(study.legacy.shape("text",[]))
        self.assertEqual(study.legacy.shape("list<text>",["a"]),["a"])

    def test_recovery_and_verification(self):
        hs=[dict(rank=1,chars=(0,1),text="x",accepted=False)]
        def call(mode,orig):
            return study.sel.field_decision("R3",mode,3,.5,.4,hs,[.95],orig,None,"text")
        self.assertEqual(call("A","y"),"y")
        self.assertEqual(call("A",None),"x")
        self.assertIsNone(call("B",None))
        self.assertIsNone(call("B","y"))
        self.assertEqual(call("C","y"),"x")

    def test_alias_and_union(self):
        item=dict(chars=[1,2],words=[0,1],text="x",rank=1,prob=.7,logit=1.,decision="other",valid=True)
        hs=study.legacy.dedup([item,dict(item,rank=2,decision="selected")])
        self.assertEqual(len(hs),1)
        self.assertTrue(hs[0]["accepted"])
        self.assertEqual(len(study.legacy.union(hs,hs)),1)

@unittest.skipUnless((OUT/"model_metrics.csv").exists(),"local Stage 4.1.3 study required")
class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st=study.state()
        cls.metrics={(x["model"],x["config"]):x for x in study.records(OUT/"model_metrics.csv")}
        cls.p=review.main_predictions(cls.st)

    def test_schema_and_data(self):
        study.check_plan()
        for name,h in study.read(OUT/"schema_manifest.json")["hashes"].items():
            self.assertEqual(study.digest(study.ARCH/name),h)
        rows=study.records(OUT/"candidate_inventory.csv")
        self.assertEqual(len(rows),36*1262)
        self.assertEqual(sum(int(x["unique"]) for x in rows if x["schema"]=="A"),138614)
        self.assertTrue(all(int(x["raw"])==sum(int(x[k]) for k in ("unique","invalid","aliases")) for x in rows))
        self.assertEqual(set(x["state"] for x in rows),set(review.STATES))

    def test_grouping(self):
        groups=defaultdict(set)
        for k,r in self.st.rows.items():
            meta=self.st.meta[k]
            pos=(self.st.group[k],self.st.fold[k])
            groups["text",r["message"]].add(pos)
            if meta["chain"]:groups["chain",k[0],meta["chain"]].add(pos)
            for family in meta["source"]:groups["document",family].add(pos)
        self.assertTrue(all(len(s)==1 for s in groups.values()))
        self.assertEqual(len(set(self.st.group.values())),202)
        self.assertEqual(sum(r["overlap"] for r in self.st.meta.values()),80)
        self.assertEqual(sum(r["clean"] for r in self.st.meta.values()),189)

    def test_oof_coverage(self):
        seen=defaultdict(set)
        for x in study.lines(OUT/"out_of_fold_predictions.jsonl"):
            k=study.key(x["id"])
            r=self.st.rows[k]
            run=x["model"],x["config"]
            self.assertNotIn(k,seen[run])
            seen[run].add(k)
            self.assertEqual(x["outer"],self.st.fold[k])
            self.assertEqual(x["group"],self.st.group[k])
            self.assertTrue(x["prediction"].keys()<=r["types"].keys())
            for z,value in x["prediction"].items():
                self.assertTrue(all(s in r["message"] for s in study.vals(value)))
                if r["types"][z].startswith("list<"):self.assertIsInstance(value,list)
        self.assertEqual(seen.keys(),self.metrics.keys())
        self.assertTrue(all(s==self.st.rows.keys() for s in seen.values()))

    def test_original_scorer(self):
        for m in study.MODELS:
            for c in "ABCD":
                s=study.old.summary(study.old.evaluate(self.st.rows,self.p[m,c]))
                self.assertAlmostEqual(s["micro_f1"],float(self.metrics[m,c]["f1"]))
                self.assertEqual(s["expected_slot_count"],493)
                if c=="A":
                    self.assertEqual((s["tp"],s["exact_sample_count"],s["unexpected_slot_count"]),
                                     (277,91,67) if m=="Saudi" else (251,77,69))

    def test_candidates_and_witnesses(self):
        st=study.state()
        caches=[]
        for m,a in (("Saudi","A"),("Saudi","N"),("Multi","A")):
            study.populate(st,m,a)
            caches.append(st.pools[m])
            for i,(k,z) in enumerate(st.fields):
                r=st.rows[k]
                pool=st.pools[m][i]
                self.assertEqual(study.legacy.chosen(pool,r["types"][z]),st.pred[m][k].get(z))
                for h in pool[:5]:
                    self.assertEqual(h["text"],r["message"][slice(*h["chars"])])
                    self.assertEqual(bool(study.legacy.label(r,z,h)),bool(study.legacy.score_slot(
                        r["expected"].get(z),h["text"],slot_name=z,dataset=k[0],mode="normalised").tp))
                result=study.legacy.witness(r,z,pool[:5])
                self.assertTrue(set(result)<={h["text"] for h in pool[:5]})
        for left,right in ((caches[0],caches[1]),(caches[0],caches[2])):
            for a,b in zip(left,right):
                union=study.legacy.union(a,b)
                self.assertEqual({x["chars"] for x in union},{x["chars"] for x in a+b})

    def test_fold_isolation(self):
        for x in study.records(OUT/"training.csv"):
            test=set(json.loads(x["excluded"]))
            self.assertEqual(set(json.loads(x["training"])),set(study.FOLDS)-test)
            self.assertIn(len(test),(1,2))
            self.assertEqual(int(x["train_groups"])+int(x["val_groups"]),202)
            self.assertEqual(int(x["rows"]),int(x["positive"])+int(x["negative"]))
        for m in study.MODELS:
            folds=np.array([self.st.fold[k] for k,z in self.st.fields])
            with np.load(OUT/f"{m}_A_historical_scores.npz") as arch:
                for task in ("presence","pool5"):
                    np.testing.assert_array_equal(np.isnan(arch[task+"1"]),np.arange(1,6)[:,None]==folds)

    @unittest.skipUnless(find_spec("sklearn"),"requires existing statistical environment")
    def test_training_only_transforms_and_threshold(self):
        from experiments import candidate_reranking_ml
        import pickle
        st=study.state()
        study.populate(st,"Saudi","A")
        b=study.legacy.make_features(st,"Saudi",dual=False)
        f=1
        mask=b.folds[b.ids]==f
        fit=pickle.loads((OUT/"Saudi_A_historical_R3_1.pkl").read_bytes())
        np.testing.assert_allclose(fit.scaler.mean_,b.X[~mask][:,fit.cols].mean(0),atol=1e-10)
        for i,cat in enumerate(fit.encoder.categories_):
            self.assertEqual(set(cat),set(b.cats[~mask,i]))
        with np.load(OUT/"Saudi_A_historical_scores.npz") as archive:
            cache={"R3":(archive["R30"],archive["R31"])}
        np.testing.assert_array_equal(np.isnan(cache["R3"][1][0]),mask)
        def selected():
            menu=study.sel.tune(st,b,cache,f)
            return study.sel.select([x for x in menu if x["mode"]=="C"],"f1")
        initial=selected()
        for k,r in st.rows.items():
            if st.fold[k]==f:r["expected"]={}
        self.assertEqual(initial,selected())
        saved=next(r for r in study.records(OUT/"selection.csv") if r["model"]=="Saudi" and r["config"]=="A_R3_C" and r["outer"]=="1")
        self.assertEqual(float(saved["accepted"]),initial["accepted"])

    def test_transitions(self):
        for r in study.records(OUT/"value_transitions.csv"):
            self.assertEqual(int(r["tp"]),int(r["initial"])+int(r["gain"])-int(r["lost"]))
            self.assertEqual(int(r["tp"])+int(r["fn"]),516)
            self.assertEqual(int(r["delta_fp"]),int(r["new_fp"])-int(r["removed_fp"]))
        for r in study.records(OUT/"request_transitions.csv"):
            self.assertEqual(sum(int(r[k]) for k in ("preserved","damaged","recovered","remaining")),273)

    def test_interaction(self):
        for r in study.records(OUT/"interaction_effects.csv"):
            if r["metric"]=="recovery":continue
            a,b,c,d=[float(self.metrics[r["model"],x][r["metric"]]) for x in "ABCD"]
            self.assertAlmostEqual(d-c-b+a,float(r["delta"]))

    def test_historical_integrity(self):
        original=study.read(OUT/"protected.json")
        current=study.protected()
        # The new runner was being authored during the input snapshot.
        source=str(Path(study.__file__).resolve())
        self.assertEqual([p for p,h in original.items() if p!=source and current.get(p)!=h],[])
        self.assertEqual(len(study.read(study.HIST/"archive_hashes.json")),207)

