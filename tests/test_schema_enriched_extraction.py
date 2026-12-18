"""Development-only tests. Never loads a model or an original example file."""
import json
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np

from experiments import schema_enriched_extraction as study
from experiments import schema_enriched_analysis as audit

OUT=study.OUT


class DesignTests(unittest.TestCase):
    def test_connected_groups(self):
        rows={i:dict(message=str(i%3),dataset="d") for i in range(6)}
        parts=audit.partition(rows,{i:"chain" if i in (1,3) else "" for i in rows})
        self.assertEqual(len({parts[i] for i in [0,1,3,4]}),1)
        self.assertNotEqual(parts[0][0],parts[2][0])

    def test_outer_isolation(self):
        grid=np.zeros((2,10,12),int)
        grid[:,:,0]=1
        grid[0,:,2]=3
        folds=np.arange(10)%5
        self.assertEqual(audit.choose_nested(grid,folds,2,"f1"),1)
        grid[0,folds==2,0]=500
        self.assertEqual(audit.choose_nested(grid,folds,2,"f1"),1)

    def test_model_boundary(self):
        import inspect
        self.assertEqual(list(inspect.signature(study.generic).parameters),["x","z","entry","arm"])
        self.assertEqual(set(study.cap.NERInput.__dataclass_fields__),
                         {"message","input_types","to_extract","previously_extracted"})

    def test_truncation_guards(self):
        x=dict(tokens=["[C]","[SEP_TEXT]"],words=["a"],queries={"x":{}},
               schema=[["(","[P]","request","(","[C]","x",")",")"]])
        self.assertEqual(study.check_tokens(x,{"x":("x",None)},["a"])["encoder_calls"],1)
        with self.assertRaises(AssertionError):
            study.check_tokens(x,{"x":("x",None)},["a","b"])
        x["tokens"]=["[SEP_TEXT]"]
        with self.assertRaises(AssertionError):
            study.check_tokens(x,{"x":("x",None)},["a"])


@unittest.skipUnless((OUT/"configuration_manifest.json").exists(),"requires ignored frozen development assets")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=study.read(OUT/"configuration_manifest.json")
        cls.data=audit.getrows()
        cls.reg=study.read(OUT/"schema_registry.json")["slots"]
        cls.maps=study.read(OUT/"schema_mappings.json")

    def test_freeze_and_evidence(self):
        self.assertEqual(set(self.reg),{z for r in self.data.values() for z in r["types"]})
        self.assertEqual(self.reg,study.registry())
        for p,h in self.manifest["hashes"].items():
            self.assertEqual(study.digest(OUT/p),h)
        for z,v in self.reg.items():
            if v["short"]:
                self.assertTrue(v["scenario_ids"] or v["evidence"].startswith("site/"))
                self.assertTrue(study.arabic(v["arabic"]))
                for phrase in (v["short"],v["role"],v["detailed"]):
                    self.assertNotRegex(phrase,r"\d|@|(?:Saudi|Sara|Omar|Riyadh|Thursday|Monday)")
            else:
                self.assertEqual(v["availability"],"fallback")

    def test_render_independence_and_cardinality(self):
        for m in self.maps:
            cfg=study.cap.settings(m)["best"]
            for k,v in self.data.items():
                arms=self.maps[m][k]
                x=study.inputs(v)
                self.assertEqual(set(arms),set(study.ARMS))
                fake=dict(v,gold={},agent=None,task=None,language=None,fields=None)
                self.assertEqual(study.inputs(fake),x)
                for a in study.TRACKS[1]:
                    self.assertEqual(arms[a],study.render(x,cfg,arms["A"],self.reg,a))
                for a,labels in arms.items():
                    self.assertEqual([s[0] for s in labels.values()],x.to_extract)
                    for label,(z,desc) in labels.items():
                        if not self.reg[z]["short"] and a not in ("B","C"):
                            self.assertEqual(arms["A"][label],[z,desc])
                        if a=="H" and self.reg[z]["short"]:
                            self.assertIn("list of " if x.input_types[z].startswith("list<") else "single ",label)
                        if a=="D_ar" and self.reg[z]["short"]:
                            self.assertTrue(study.arabic(label))
                self.assertEqual(arms["D_script"],arms["D_ar" if study.arabic(x.message) else "D"])
                with self.assertRaises(ValueError):
                    study.render(x,cfg,arms["A"],self.reg,"D",{"task":"prohibited"})

    def test_chain_and_duplicate_isolation(self):
        info=study.csvread(OUT/"groups.csv")
        self.assertEqual(len(info),273)
        group=defaultdict(set)
        for x in info:
            r=self.data[x["id"]]
            group["message",r["message"]].add((x["group"],x["outer"]))
            if x["chain"]:group[r["dataset"],x["chain"]].add((x["group"],x["outer"]))
        self.assertTrue(all(len(v)==1 for v in group.values()))
        self.assertEqual(len({x["group"] for x in info}),225)

    def test_replay_and_original_scoring(self):
        for m in self.maps:
            threshold=self.manifest["settings"][m]["threshold"]
            ref,pred=study.cap.expected(m,study.cap.settings(m)["best"])
            for arm in study.ARMS:
                path=OUT/f"{m}_{arm}.jsonl"
                if not path.exists():self.skipTest("capture still underway")
                calls=list(study.lines(path))
                self.assertEqual([c["id"] for c in calls],list(self.data))
                for a in calls:
                    r=self.data[a["id"]]
                    cfg=self.maps[m][a["id"]][arm]
                    self.assertEqual(set(a["queries"]),set(r["types"]))
                    self.assertLessEqual(set(a["prediction"]),set(r["types"]))
                    self.assertEqual(study.cap.decode(a,r,threshold)[0],a["prediction"])
                    for h in a["kept"]:
                        value=r["message"][h["start"]:h["end"]]
                        self.assertIn(value,audit.vals(a["prediction"][h["slot"]]))
                    if arm=="A":
                        key=tuple(a["id"].split("/"))
                        self.assertEqual(a["prediction"],pred[key])
                        self.assertEqual(cfg,ref[key].get("fields",{}))
                        study.cap.verify(study.cap.observed(a),study.cap.observed(ref[key]))
                if arm=="A":
                    scores=audit.aggregate_metrics([audit.authority(self.data[c["id"]],c["prediction"]) for c in calls])
                    self.assertEqual((scores["tp"],scores["exact_sample_count"],scores["missing_slot_count"]),
                                     (277,91,186) if m=="Saudi" else (251,77,197))

    @unittest.skipUnless((OUT/"bootstrap.csv").exists(),"run offline analysis")
    def test_statistics_and_transition_totals(self):
        index=lambda file:{(r["model"],r["arm"]):r for r in study.csvread(OUT/(file+".csv"))}
        primary=index("model_metrics")
        self.assertEqual(len(primary),2*len(study.ARMS))
        for key,x in index("value_transitions").items():
            self.assertEqual(int(x["initial"])+int(x["newly_correct"])-int(x["lost"]),int(primary[key]["tp"]))
            self.assertEqual(int(primary[key]["tp"])+int(primary[key]["fn"]),516)
        self.assertEqual(len(study.csvread(OUT/"bootstrap.csv")),len(primary)*11)
        for v in study.csvread(OUT/"fold_metrics.csv"):
            self.assertNotIn(int(v["outer"]),json.loads(v["train_folds"]))
        self.assertEqual(study.protections(),self.manifest["protected"])


    def test_historical_snapshot_subset(self):
        from experiments import candidate_reranking_study as history
        original=study.read(history.OUT/"archive_hashes.json")
        current=history.snapshot()
        self.assertEqual({p:current.get(p) for p in original},original)

    @unittest.skipUnless((OUT/"oracle.csv").exists(),"requires full scoring")
    def test_oracle_and_coverage(self):
        historical={(r["source"],r["k"]):r for r in study.csvread(
            study.R/"candidate_reranking_study/oracle_metrics.csv") if r["oracle"]=="A"}
        for r in study.csvread(OUT/"oracle.csv"):
            if r["arm"]=="A":
                old=historical[r["model"],r["k"]]
                self.assertEqual(int(r["correct"]),int(old["tp"]))
                self.assertEqual(int(r["complete"]),int(old["complete"]))
        for r in study.csvread(OUT/"schema_coverage.csv"):
            self.assertEqual(int(r["fields"]),int(r["populated"])+int(r["absent"]))
        for r in study.csvread(OUT/"cost.csv"):
            self.assertEqual(int(r["schema_truncations"])+int(r["message_truncations"]),0)

    @unittest.skipUnless((OUT/"out_of_fold_predictions.jsonl").exists(),"requires full scoring")
    def test_oof_predictions(self):
        by_group=defaultdict(set)
        assignments={r["id"]:r["outer"] for r in study.csvread(OUT/"groups.csv")}
        for x in study.lines(OUT/"out_of_fold_predictions.jsonl"):
            key=(x["model"],x["menu"],x["objective"])
            self.assertNotIn(x["id"],by_group[key])
            by_group[key].add(x["id"])
            self.assertEqual(assignments[x["id"]],str(x["fold"]))
            self.assertLessEqual(set(x["prediction"]),set(self.data[x["id"]]["types"]))
        self.assertEqual(len(by_group),2*(len(study.ARMS)+3)*5)
        self.assertTrue(all(s==self.data.keys() for s in by_group.values()))
