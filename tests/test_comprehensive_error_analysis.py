"""Regression on the frozen development archive. No inference or mixed datasets."""
from collections import Counter, defaultdict
import hashlib
import unittest

from experiments import comprehensive_error_analysis as c


@unittest.skipUnless((c.U / "comparison.csv").exists(), "requires local development archive")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.development()
        cls.runs, cls.results, cls.configs, native = c.load_runs(cls.rows)
        overlap = {a["dataset"]+"/"+a["id"] for a in c.records(c.ROOT/"slot_filling_research/overlap_cases.csv")}
        for r in cls.rows.values():
            r["features"] = c.features(r, r["id"] in overlap)
        cls.slots, cls.values, cls.requests, cls.scores = c.classify(cls.rows, cls.runs, native)
        cls.output = defaultdict(list)
        c.breakdowns(cls.rows, cls.slots, cls.requests, cls.results, cls.output)
        c.combine(cls.rows, cls.runs, cls.slots, cls.output)
        cls.adjusted = c.interventions(cls.rows, cls.runs, cls.slots, cls.scores, cls.output)

    def test_original_metrics(self):
        expected = [(254,203,262,73),(251,141,265,77),(277,119,239,91),(265,145,251,88),
                    (185,323,331,35),(83,108,433,27),(229,298,287,58)]
        for a, counts in zip(self.output["model_metrics"], expected, strict=True):
            self.assertEqual(tuple(a[z] for z in ("tp","fp","fn","complete")), counts)
            self.assertEqual(a["config"], c.CONFIGS[a["model"]])
            self.assertEqual(a["inference_failure_count"], 0)
            self.assertEqual(a["strict_tp"] + a["strict_fn"], 516)

    def test_one_to_one(self):
        for s in self.slots.values():
            pairs = s["matched"]
            self.assertEqual(len(set(pairs.values())), s["tp"])
            self.assertEqual(len(pairs), s["tp"])
            self.assertEqual(len(s["pred"]), s["tp"]+s["fp"])
            self.assertEqual(len(s["gold"]), s["tp"]+s["fn"])
        self.assertTrue(any("duplicate" in s["flags"] and s["fp"] for s in self.slots.values()))

    def test_absent_and_empty(self):
        for a in self.output["model_metrics"]:
            self.assertEqual(a["correct_absence"]+a["unexpected"], 769)
            self.assertEqual(a["empty_correct"]+a["empty_incorrect"], 19)
            self.assertEqual(a["complete"]-a["empty_correct"], a["nonempty_complete"])
            self.assertAlmostEqual(a["overall_slot"], (a["exact"]+a["correct_absence"])/1262)

    def test_wrong_value_is_presence_hit(self):
        for a in self.output["model_metrics"]:
            self.assertEqual(a["presence_tp"], a["exact"]+a["incorrect"]+a["partial_list"])
            self.assertEqual(a["presence_fn"], a["missing"])
            self.assertGreater(a["presence_tp"], a["exact"])

    def test_partial_list(self):
        partial = [s for s in self.slots.values() if s["outcome"]=="partial_list"]
        self.assertEqual(len(partial), 70)
        self.assertTrue(all(s["tp"] and (s["fp"] or s["fn"]) for s in partial))
        self.assertTrue(any(s["fn"] and len(s["gold"])>1 for s in partial))

    def test_boundary_witnesses(self):
        for flag in ("partial_span","overlong"):
            items = [s for s in self.slots.values() if flag in s["flags"]]
            self.assertTrue(items)
            for s in items:
                for i,j,flags in s["spans"]:
                    if flag in flags:
                        g,p = s["gold"][i], s["pred"][j].strip()
                        self.assertNotEqual(g,p)
                        if flag=="partial_span":
                            self.assertIn(p,g)
                        else:
                            self.assertIn(g,p)

    def test_cross_field_matches(self):
        count = 0
        for (m,k,z),s in self.slots.items():
            for j,others in s["cross"].items():
                count += 1
                self.assertNotIn(j,s["matched"].values())
                for other in others:
                    self.assertNotEqual(other,z)
                    self.assertTrue(c.aligned(self.slots[m,k,other]["gold"],[s["pred"][j]],k[0],other))
        self.assertGreater(count, 400)

    def test_overlapping_attributes(self):
        self.assertTrue(any({"free_text","boundary"} <= set(s["flags"]) for s in self.slots.values()))
        for s in self.slots.values():
            self.assertLessEqual(set(s["flags"]), c.RULES.keys())
            self.assertEqual(len(set(s["flags"]).intersection(c.BAD)), int(s["outcome"] not in c.GOOD))

    def test_reconcile_outcomes(self):
        self.assertEqual(len(self.slots),7*1262)
        self.assertEqual(len(self.requests),7*273)
        for a in self.output["model_metrics"]:
            self.assertEqual(sum(a[z] for z in (*c.GOOD,*c.BAD)),1262)
            self.assertEqual(sum(a[z] for z in ("complete","one","two","three_plus")),273)
            self.assertEqual(a["expected_values"],516)
            events = Counter(v["result"] for v in self.values if v["model"]==a["model"])
            self.assertEqual(events,dict(TP=a["tp"],FP=a["fp"],FN=a["fn"]))

    def test_counterfactuals(self):
        for m in c.MODELS:
            stats = {code:c.summary(self.adjusted[m,code]) for code in c.SCENARIOS}
            self.assertEqual(stats["A"]["unexpected_slot_count"],0)
            self.assertEqual(stats["B"]["missing_slot_count"],0)
            self.assertEqual(stats["GI"]["exact_slot_count"],493)
            self.assertEqual(stats["C"]["missing_slot_count"],stats["A"]["missing_slot_count"])
            if m in c.NER or m==c.UI:
                self.assertEqual(stats["A"],stats["J"])
            self.assertEqual(c.evaluate(self.rows,self.runs[m,"selected"]),self.scores[m])
        self.assertEqual(c.summary(self.adjusted["Saudi","AB"])["exact_sample_count"],224)

    def test_presence_only_uses_archived_answers(self):
        for m in c.QA:
            for k,r in self.rows.items():
                items = {z:self.slots[m,k,z] for z in r["types"]}
                pred = c.intervene(r,self.runs[m,"selected"][k],items,"J")
                self.assertEqual(pred.keys(), r["expected"].keys())
                for z,v in pred.items():
                    self.assertEqual(c.vals(v), [items[z]["options"][0]["text"]])

    def test_reviewed_distractors(self):
        for m in c.MODELS:
            before = c.summary(self.scores[m])
            after = c.summary(self.adjusted[m,"K"])
            self.assertEqual(before["tp"],after["tp"])
            self.assertLessEqual(after["fp"],before["fp"])

    def test_group_isolation(self):
        groups = c.groups_for(self.rows)
        owner = {k:i for i,g in enumerate(groups) for k in g}
        self.assertEqual(len(owner),sum(map(len,groups)))
        chains = defaultdict(set)
        for k,r in self.rows.items():
            if "chain" in r:
                chains[k[0],r["chain"]].add(owner[k])
        self.assertTrue(chains)
        self.assertTrue(all(len(v)==1 for v in chains.values()))
        self.assertEqual(len(groups),225)

    def test_oracles(self):
        for row,expected in zip(self.output["oracle"],[(137,168,141,180),(137,165,141,178),
                                                     (145,182,148,186)],strict=True):
            self.assertEqual(tuple(row[z] for z in ("request6","whole6","request7","whole7")), expected)
        self.assertEqual(Counter(x["minimum"] for x in self.output["universally_unsolved_requests"]),
                         {1:80,2:11,3:4})

        keys = sorted(x["id"] for x in self.output["universally_unsolved_requests"])
        self.assertEqual(hashlib.sha256(c.js(keys).encode()).hexdigest(),
                         "d23b95b21caaa4d47d504be87d4e958b0bf3e1ed1e50225354ffd708ff7087a6")

    def test_levels_and_scope(self):
        self.assertEqual(len(self.output["slot_reliability"]),62*7)
        self.assertEqual(len(self.output["semantic_type_reliability"]),29*7)
        self.assertEqual([a["n"] for a in self.output["agreement_summary"][:5]],[516,493,769,1262,273])
        self.assertEqual(len(self.values),7*516+sum(a["fp"] for a in self.output["model_metrics"]))


if __name__ == "__main__":
    unittest.main()
