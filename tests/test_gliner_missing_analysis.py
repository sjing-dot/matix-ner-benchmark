"""Offline development regression tests. No model loading or test partition access."""
import json
import unittest
from collections import Counter, defaultdict

from experiments import gliner_missing_analysis as study
from experiments.gliner_missing_analysis import OUT, MODELS, cap, old, lines, records, read


@unittest.skipUnless((OUT/"configuration_manifest.json").exists(), "Run Stage 3.4 development analysis first")
class MissingAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = study.data()
        cls.manifest = read(OUT/"configuration_manifest.json")
        cls.captures = {m:old.index(lines(OUT/f"{m}_best.jsonl")) for m in MODELS}

    def test_frozen(self):
        for m in MODELS:
            for group,setting in cap.settings(m).items():
                _,ref = cap.expected(m,setting)
                self.assertEqual(set(ref),set(self.rows))
                check = self.manifest[m]["checks"][group]
                self.assertEqual(check["n"],273)
                self.assertEqual(check["delta"],0.)
                old.check(old.summary(old.evaluate(self.rows,ref)),check["metrics"]["normalised"])

    def test_hooks_preserve_predictions(self):
        for m in MODELS:
            trace,p = cap.expected(m,cap.settings(m)["best"])
            for k,a in self.captures[m].items():
                self.assertEqual(a["prediction"],p[k])
                self.assertEqual(cap.observed(a),cap.observed(trace[k]))

    def test_sparse_pool(self):
        for data in self.captures.values():
            for a in data.values():
                self.assertLessEqual(len(a["spans"]),192)
                for i,j in a["spans"]:
                    self.assertIn(i,a["starts"])
                    self.assertIn(j,a["ends"])
                    self.assertLess(i,j)
                for q in a["queries"].values():
                    self.assertEqual(len(q["logits"]),len(a["spans"]))
                    self.assertEqual(len(q["p"]),len(a["spans"]))

    def test_ranking_and_offsets(self):
        lookup = {r["id"]:k for k,r in self.rows.items()}
        count = 0
        for field in lines(OUT/"candidate_diagnostics.jsonl"):
            k = lookup[field["id"]]
            a = self.captures[field["model"]][k]
            hits = field["candidates"]
            ref = cap.candidates(a,field["slot"])
            self.assertEqual([(h["prob"],*h["words"]) for h in hits],ref)
            self.assertEqual([h["rank"] for h in hits],list(range(1,len(ref)+1)))
            for h in hits:
                i,j = h["words"]
                l,b = h["chars"]
                self.assertEqual((l,b),(a["start"][i],a["end"][j-1]))
                self.assertEqual(h["text"],self.rows[k]["message"][l:b])
            count += 1
        self.assertEqual(count,2524)

    def test_native_replay(self):
        for m in MODELS:
            native = self.manifest[m]["replay"]
            self.assertEqual(len(native),170)
            self.assertEqual({v["t"] for v in native},set(cap.THRESHOLDS))
            self.assertEqual({v["policy"] for v in native},set(cap.POLICIES))
            self.assertLessEqual(max(v["delta"] for v in native),1e-5)
            for k,a in self.captures[m].items():
                p,_ = cap.decode(a,self.rows[k],cap.settings(m)["best"].threshold)
                self.assertEqual(a["prediction"],p)

    def test_overlap_witness(self):
        cases = [x for x in records(OUT/"missing_values.csv") if x["stage"]=="M8"]
        self.assertEqual(len(cases),3)
        for x in cases:
            k = tuple(x["id"].split("/",1))
            z = x["slot"]
            ranks = study.ranked(self.captures[x["model"]][k],self.rows[k],z)
            def recovers(policy):
                return any(study.hit(self.rows[k],z,x["expected"],v["text"])
                           for v in study.replay_hits(ranks,float(x["threshold"]),policy))
            self.assertTrue(recovers("allow"))
            self.assertFalse(recovers("flat"))

    def test_cardinality(self):
        for m in MODELS:
            self.assertFalse(self.manifest[m]["settings"]["adaptive_threshold"])
            checks = self.manifest["additional"][m]
            self.assertEqual(Counter(x["kind"] for x in checks if x["exact"]),{"scalar":18,"split":18})
            self.assertEqual(set(old.index(lines(OUT/f"{m}_count.jsonl"))),set(self.rows))

    def test_structured_output(self):
        for data in self.captures.values():
            for k,a in data.items():
                self.assertEqual(a["queries"].keys(),self.rows[k]["types"].keys())
                self.assertEqual(study.native_output(a,self.rows[k]),a["prediction"])

    def test_adapter_audit(self):
        rows = records(OUT/"adapter_losses.csv")
        self.assertEqual(len(rows),2524)
        self.assertTrue(all(v["lost"]=="0" and v["changed"]=="False" for v in rows))

    def test_candidate_oracle_is_grounded(self):
        for m in MODELS:
            for k,a in self.captures[m].items():
                r = self.rows[k]
                for z in r["expected"]:
                    spans = {(a["start"][i],a["end"][j-1]) for i,j in a["spans"]}
                    allowed = {r["message"][i:j] for i,j in spans}
                    chosen = study.solution(r,z,spans)
                    self.assertTrue(set(chosen)<=allowed)
                    self.assertEqual(len(chosen),len(study.matched(r,z,{z:chosen})))

    def test_reconciliation(self):
        for m in MODELS:
            prior = {(v["id"],v["slot"]) for v in records(old.OUT/"slot_errors.csv")
                     if v["model"]==m and v["outcome"]=="missing"}
            omitted = {(v["id"],v["slot"]) for v in records(OUT/"missing_slots.csv") if v["model"]==m}
            self.assertEqual(omitted,prior)
            for unit,n in zip(("fields","omitted_values","partial_fn","all_fn"),
                              (186,192,3,239) if m=="Saudi" else (197,202,2,265)):
                causes = [v for v in records(OUT/"failure_attribution.csv") if v["model"]==m and v["unit"]==unit]
                self.assertEqual(len(causes),14)
                self.assertEqual(sum(int(x["count"]) for x in causes),n)

    def test_groups(self):
        groups = defaultdict(set)
        for r in self.rows.values():
            groups[r["cluster"]].add(r["fold"])
        self.assertEqual(len(groups),218)
        self.assertTrue(all(len(f)==1 for f in groups.values()))

    def test_calibration_masks(self):
        for x in records(OUT/"selection.csv"):
            expected = set(range(1,6))-{int(x["outer"]),int(x["inner"])}
            self.assertEqual(set(json.loads(x["fit"])),expected)
            self.assertEqual(int(x["train_n"]),sum(r["fold"] in expected for r in self.rows.values()))

    def test_pooled_scorer(self):
        pooled = defaultdict(dict)
        for a in lines(OUT/"out_of_fold_predictions.jsonl"):
            k = tuple(a["key"])
            bucket = pooled[a["model"],"oof_"+a["objective"]]
            self.assertNotIn(k,bucket)
            self.assertEqual(self.rows[k]["fold"],a["fold"])
            bucket[k] = a["prediction"]
        self.assertEqual(len(pooled),16)
        for x in records(OUT/"practical_recovery.csv"):
            if x["scenario"].startswith("oof_"):
                p = pooled[x["model"],x["scenario"]]
                self.assertEqual(p.keys(),self.rows.keys())
                scores = old.summary(old.evaluate(self.rows,p))
                for key in ("tp","fp","fn","f1","recall","nonempty_em"):
                    self.assertAlmostEqual(scores["micro_"+key if key in ("f1","recall") else key],float(x[key]))
                self.assertEqual(int(x["complete"]),scores["exact_sample_count"])

    def test_hashes(self):
        # Later stages add new runners. Every file in the original snapshot must still match.
        original = read(OUT/"protected.json")
        current = cap.snapshot()
        self.assertEqual({path:current.get(path) for path in original},original)

