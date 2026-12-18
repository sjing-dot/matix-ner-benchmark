"""Stage 3.5. Tests use archived development data exclusively."""
import inspect
import json
import unittest
from unittest.mock import patch
from collections import defaultdict
from importlib.util import find_spec

import numpy as np
from experiments import candidate_reranking_study as s
from experiments.candidate_reranking_selection import decode,field_decision,select
from experiments.candidate_reranking_study import OUT,MODELS,old,records,lines


@unittest.skipUnless((OUT/"model_metrics.csv").exists(),"Stage 3.5 archive required")
class RerankingStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Loading the development fixtures normally re-exports the historical folds.
        # Check that exact payload without touching the archived file.
        with patch.object(s, "write") as output:
            cls.st = s.load()
        output.assert_called_once_with("fold_assignments.json", s.read(OUT/"fold_assignments.json"))
        cls.b = s.make_features(cls.st,"Saudi")
        cls.outputs = defaultdict(dict)
        for a in lines(OUT/"out_of_fold_predictions.jsonl"):
            key = tuple(a["key"])
            bucket = cls.outputs[a["source"],a["run"]]
            assert key not in bucket and a["fold"]==cls.st.fold[key]
            bucket[key] = a["prediction"]

    def test_reference(self):
        for m in MODELS:
            self.assertEqual(self.st.pred[m],self.st.names[m])
            self.assertEqual(len(self.st.pred[m]),273)

    def test_dedup_and_rank(self):
        for m in MODELS:
            for pool in self.st.pools[m]:
                self.assertEqual(len({h["chars"] for h in pool}),len(pool))
                self.assertEqual([h["rank"] for h in pool],sorted(min(h["aliases"]) for h in pool))
                self.assertEqual([h["p"] for h in pool],sorted((h["p"] for h in pool),reverse=True))

    def test_independent_pool(self):
        for item in lines(s.SRC/"candidate_diagnostics.jsonl"):
            raw = item["candidates"]
            self.assertEqual(s.dedup(raw),s.dedup([{k:v for k,v in x.items() if k!="correct"} for x in raw]))

    def test_union(self):
        for a,b,u in zip(*(self.st.pools[m] for m in s.SOURCES)):
            for k in s.DECODE:
                self.assertEqual({h["chars"] for h in u if h["rank"]<=k},
                                 {h["chars"] for h in a+b if h["rank"]<=k})

    def test_labels(self):
        for i,h,y in zip(self.b.ids,self.b.hits,self.b.y):
            k,z = self.st.fields[i]
            r = self.st.rows[k]
            result = s.score_slot(r["expected"].get(z),h["text"],dataset=k[0],slot_name=z,mode="normalised")
            self.assertEqual(result.tp,y)

    def test_absence_and_missing_pool(self):
        available = np.maximum.reduceat(self.b.y*(self.b.ranks<=5),self.b.first)
        self.assertEqual(int(self.b.present.sum()),493)
        self.assertTrue(np.all(available<=self.b.present))
        self.assertTrue(np.any(self.b.present>available))

    def test_null(self):
        i = next(i for i in range(len(self.b.first)) if not self.b.present[i])
        k,z = self.st.fields[i]
        hs = self.st.pools["Saudi"][i][:5]
        p = [h["p"] for h in hs]
        self.assertIsNone(field_decision("R4","N",5,.05,.05,hs,p,None,None,self.st.rows[k]["types"][z],
                                        exists=0.))
        self.assertEqual(decode(hs,p,1.01,5,True),())

    def test_lists(self):
        seen = 0
        for (k,z),pool in zip(self.st.fields,self.st.pools["Saudi"]):
            r = self.st.rows[k]
            g = s.vals(r["expected"].get(z))
            if len(g)>1:
                out = s.oracle(r,z,pool,None,"A")
                self.assertEqual(len(out),len(g))
                self.assertEqual(s.score_slot(g,out,slot_name=z,dataset=k[0],mode="normalised").status,"exact")
                seen += 1
        self.assertEqual(seen,21)

    def test_feature_boundary(self):
        params = set(inspect.signature(s.feature_rows).parameters)
        self.assertFalse(params & {"language","expected","id","agent","task","dataset","group","fold","gold"})
        self.assertTrue(all(x[0] in "PRSCDME" for x in self.b.names))
        single = s.make_features(self.st,"Saudi",dual=False)
        np.testing.assert_array_equal(single.X,self.b.X[:,:len(single.names)])

    def test_group_isolation(self):
        folds = defaultdict(set)
        for x in s.read(OUT/"fold_assignments.json"):
            folds[tuple(x["group"])].add(x["fold"])
        self.assertEqual(len(folds),218)
        self.assertTrue(all(len(x)==1 for x in folds.values()))

    def test_nested_predictions(self):
        for model in s.SOURCES:
            data = np.load(OUT/f"{model}_scores.npz")
            b = self.b if model=="Saudi" else s.make_features(self.st,model)
            for f in range(1,6):
                for name in data.files:
                    if name.endswith("1"):
                        fold = b.folds if len(data[name][0])==1262 else b.folds[b.ids]
                        np.testing.assert_array_equal(np.isnan(data[name][f-1]),fold==f)
        for x in records(OUT/"fits.csv"):
            self.assertEqual(set(json.loads(x["training"])),set(range(1,6))-set(json.loads(x["excluded"])))

    @unittest.skipUnless(find_spec("sklearn"),"Run this test in the local statistical environment")
    def test_training_only_transforms(self):
        from experiments.candidate_reranking_ml import Fit
        b = self.b
        idx = np.flatnonzero(b.folds[b.ids]!=1)
        fit = Fit(b,idx,b.y[idx],"R3")
        np.testing.assert_allclose(fit.scaler.mean_,b.X[idx][:,fit.cols].mean(axis=0),atol=1e-10)
        self.assertEqual(set(fit.encoder.categories_[0]),set(b.cats[idx,0]))
        self.assertTrue(np.isfinite(fit.score(b,np.flatnonzero(b.folds[b.ids]==1))).all())

    def test_threshold_selection(self):
        for x in records(OUT/"selection.csv"):
            self.assertNotIn(int(x["outer"]),json.loads(x["training"]))
            if x["run"].endswith(("f1_5","em5","recall5")) and x["feasible"]=="True":
                self.assertLessEqual(float(x["fpr"]),.05)
        self.assertIsNone(select([],"f1_5"))

    def test_modes(self):
        for (source,name),p in self.outputs.items():
            if name not in ("R4_A.f1","R4_B.f1","R4_L.f1"):
                continue
            base = self.st.low[source] if "_L." in name else self.st.pred[source]
            for k in p:
                if "_B." in name:
                    self.assertFalse(p[k].keys()-base[k].keys())
                    for z,v in p[k].items():
                        self.assertTrue(all(x in s.vals(base[k][z]) for x in s.vals(v)))
                else:
                    self.assertTrue(all(p[k][z]==v for z,v in base[k].items()))

    def test_oracle_spans(self):
        for (k,z),hs in zip(self.st.fields,self.st.pools["Multi"]):
            allowed = [h for h in hs if h["rank"]<=5]
            result = s.oracle(self.st.rows[k],z,allowed,None,"A")
            self.assertTrue(set(s.vals(result))<={h["text"] for h in allowed})

    def test_pooled_metrics(self):
        summary = {(a["source"],a["run"]):a for a in records(OUT/"model_metrics.csv")}
        self.assertEqual(len(self.outputs),175)
        for key,p in self.outputs.items():
            self.assertEqual(p.keys(),self.st.rows.keys())
            score = old.summary(old.evaluate(self.st.rows,p))
            self.assertAlmostEqual(float(summary[key]["f1"]),score["micro_f1"])
            self.assertEqual(int(summary[key]["extra"]),score["unexpected_slot_count"])

    def test_integrity(self):
        original = s.read(OUT/"archive_hashes.json")
        current = s.snapshot()
        # Only explicitly reviewed, post-snapshot experiment sources may be added.
        additions = {
            str(s.ROOT.parent / "experiments" / name) for name in (
                "business_schema_reconstruction.py",
                "schema_enriched_extraction.py", "schema_enriched_analysis.py", "schema_enriched_reports.py",
                "schema_reranking_study.py", "schema_reranking_runtime.py",
                "schema_reranking_analysis.py", "schema_reranking_reports.py",
            )
        }
        self.assertFalse((current.keys() - original.keys()) - additions)
        self.assertEqual({path: current.get(path) for path in original}, original)

