"""Offline regression tests using only archived development answers."""
import copy
import math
import unittest

from experiments import qa_calibration as qa


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = qa.load_development()
        qa.enrich(cls.rows)
        cls.points = qa.sweep(cls.rows)

    def test_replay(self):
        predictions = qa.reconstruct(self.rows)
        self.assertEqual(len(predictions),273)
        for x in qa.load_dataset(qa.BASE/"predictions.jsonl"):
            self.assertEqual(predictions[qa.key(x)],x["prediction"])
        result = qa.summary(qa.scored(self.rows,predictions))
        self.assertEqual((result["tp"],result["fp"],result["fn"]),(184,341,332))

    def test_tied_boundary(self):
        x = {"margin":1.25}
        self.assertFalse(qa.decide(x,threshold=1.25))
        self.assertTrue(qa.decide(x,threshold=math.nextafter(1.25,-math.inf)))
        self.assertFalse(qa.decide({"margin":0.0}))
        self.assertEqual(len(self.points),1263)

    def test_endpoints_and_reconciliation(self):
        self.assertEqual(self.points[0]["returned"],1262)
        self.assertEqual(self.points[-1]["returned"],0)
        for x in self.points[::100]+[self.points[-1]]:
            result = qa.summary(qa.scored(self.rows,qa.reconstruct(self.rows,threshold=x["threshold"])))
            self.assertEqual({**result,"threshold":x["threshold"]},x)
        self.assertEqual(self.points[-1]["exact_sample_count"],19)

    def test_oracle_uses_candidate_only(self):
        output = qa.reconstruct(self.rows,"D")
        for k,r in self.rows.items():
            self.assertEqual(output[k].keys(),r["expected"].keys())
            for x in r["items"]:
                if x["expected"] is not None:
                    self.assertEqual(output[k][x["slot"]],qa.candidate(x))
        result = qa.summary(qa.scored(self.rows,output))
        self.assertEqual((result["exact_slot_count"],result["tp"],result["exact_sample_count"]),(268,271,113))
        self.assertEqual(result["unexpected_slot_count"],0)

    def test_whitespace_boundary(self):
        text = " \tسارة،  Ali!\n"
        self.assertEqual(qa.trim(text,3,3+len(text)),("سارة،  Ali!",5,2+len(text)))
        a = qa.scored(self.rows,qa.reconstruct(self.rows))
        b = qa.scored(self.rows,qa.reconstruct(self.rows,clean=True))
        self.assertTrue(all(a[k][1]==b[k][1] for k in a))
        self.assertEqual(qa.summary(b)["strict_tp"],167)

    def test_group_isolation(self):
        assignment = qa.folds(self.rows)
        self.assertEqual(assignment,qa.folds(self.rows))
        self.assertEqual(set(assignment),self.rows.keys())
        for i in range(5):
            train,valid = qa.split(self.rows,assignment,i)
            self.assertFalse({qa.cluster(k,r) for k,r in train.items()} &
                             {qa.cluster(k,r) for k,r in valid.items()})
            self.assertIn(len(valid),(54,55))

    def test_no_validation_leakage(self):
        assignment = qa.folds(self.rows)
        rows = copy.deepcopy(self.rows)
        original,_ = qa.split(self.rows,assignment,0)
        for k,r in rows.items():
            if assignment[k]==0:
                for x in r["items"]:
                    x["margin"] = 1e4
                    x["expected"] = None
        for d in qa.STRATEGIES:
            self.assertEqual(qa.fit(original,d),qa.fit(qa.split(rows,assignment,0)[0],d))
        _,configs,preds,_ = qa.cross_validate(rows)
        for d in qa.STRATEGIES:
            self.assertEqual(configs[d]["1"],qa.fit(original,d))
        self.assertEqual(preds["OOF zero"],qa.reconstruct(rows))

    def test_limits(self):
        self.assertEqual(qa.limit(769,5),38)
        self.assertGreater(39/769,.05)
        for b in (1,2,5,10,15,20,25,30,100):
            p = qa.choose(self.points,budget=b)
            self.assertLessEqual(p["unexpected_slot_count"],769*b//100)
            self.assertEqual(p["threshold"],qa.fit(self.rows,"global",b)["global"])

    def test_separation_ties(self):
        stats,_ = qa.curves([1,1],[1,1])
        self.assertEqual(stats["auc"],.5)
        self.assertEqual(stats["ap"],.5)
        self.assertEqual(stats["overlap"],1)
