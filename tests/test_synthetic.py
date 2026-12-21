"""Synthetic pilot invariants only. Never open raw evaluation rows."""
from collections import Counter
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training import synthetic as gen
from training import synthetic_validate as val
from training.synthetic_splitter import arabic_v2


class SyntheticContracts(unittest.TestCase):
    def test_strict_utf8_jsonl(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"pilot.jsonl"
            for bad in (b"\xff",b"{}\n\n",b"{x}\n"):
                p.write_bytes(bad)
                with self.assertRaises(ValueError):
                    gen.rows(p)

    def test_normalization(self):
        self.assertEqual(val.normalize("A  ٤!"),val.normalize("a 4"))
        self.assertEqual(val.masked("Alpha Beta",[(0,10),(0,5)]),"slot")

    def test_edge_split(self):
        for text in ("وعبير","ب20","و٢٠"):
            self.assertEqual([a for _,a,_ in arabic_v2(text)],[0,1])

    def test_detect_similarities(self):
        from unittest.mock import patch
        def item(msg,split):
            return (dict(id=split,message=msg),dict(partition=split),dict(spans=[]))
        with patch.object(val,"development",return_value={}):
            samples=[item("one two three four five","train"),item("one two three four five six","validation")]
            self.assertTrue(val.compare(samples)[1])
            samples=[item(f"please get the latest {w}",s) for w,s in zip(("asset","crate"),gen.SPLITS)]
            for r,m,a in samples:
                a["spans"]=[dict(start=22,end=27)]
            self.assertTrue(val.compare(samples)[1])


@unittest.skipUnless((gen.DATA/"generation_manifest.json").is_file(),"private synthetic pilot required")
class SyntheticPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks,cls.samples,_=val.verify(gen.DATA)

    def test_rebuild(self):
        tasks,samples=gen.assemble()
        self.assertEqual(self.tasks,tasks)
        self.assertEqual({r["id"]:(r,m,a) for r,m,a in samples},
                         {r["id"]:(r,m,a) for r,m,a in self.samples})

    def test_full_coverage(self):
        fields={(key,k) for key,h in self.tasks.items() for k in h["inputs"]}
        self.assertEqual(len(fields),145)
        for split in gen.SPLITS:
            part=[(r,m) for r,m,a in self.samples if m["partition"]==split]
            self.assertEqual(fields,{(m["task_key"],k) for r,m in part for k in r["expected"]})
            self.assertEqual(fields,{(m["task_key"],k) for r,m in part for k in r["absent"]})
            self.assertEqual(len({m["task_key"] for r,m in part}),33)
            positive=Counter(k for r,m in part for k in r["expected"])
            self.assertEqual(len(positive),62)
            self.assertEqual(set(positive),{k for r,m in part for k in r["absent"]})
            if split=="train":
                self.assertGreaterEqual(min(positive.values()),20)
                counts=Counter(k for r,m in part for k,v in m["flags"].items() if v)
                for k,n in dict(free_text=400,long=250,shared=200,hard_negative=250,
                                multiple=200,overlap=100,follow_up=150,empty=100).items():
                    self.assertGreaterEqual(counts[k],n,k)

    def test_original_checks_and_contract_fail_closed(self):
        r,m,a=self.samples[0]
        for field,bad in [("language","mixed"),("agent","missing"),("to_extract",[]),
                          ("input_types",{}),("expected",{"invented":"x"}),
                          ("absent",list(r["expected"])),("previously_extracted",["x"])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                val.validate([(dict(r,**{field:bad}),m,a),*self.samples[1:]],self.tasks)
        with self.assertRaises(KeyError):
            val.validate([({},m,a)],self.tasks)

    def test_alignment_and_cardinality(self):
        r,m,a=next(x for x in self.samples if x[1]["flags"]["multiple"])
        for key in ("value","start","end"):
            bad=copy.deepcopy(a["spans"])
            bad[0][key]="mistake" if key=="value" else -1
            with self.assertRaises(ValueError):
                val.aligned(r,bad)
        k=next(k for k,v in r["expected"].items() if isinstance(v,list) and len(v)>1)
        for bad in ([],r["expected"][k][0],r["expected"][k][::-1]):
            with self.assertRaises(ValueError):
                val.aligned(dict(r,expected={**r["expected"],k:bad}),a["spans"])

    def test_duplicate_identity_and_message(self):
        one,two=self.samples[:2]
        with self.assertRaisesRegex(ValueError,one[0]["id"]):
            val.validate([one,one],self.tasks)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            val.validate([one,(dict(two[0],message=one[0]["message"]+"!"),*two[1:])],self.tasks)

    def test_partition_family_and_history(self):
        first=next(x for x in self.samples if x[0].get("step")==1)
        second=next(x for x in self.samples if x[0].get("step")==2)
        for field in ("source_scenario","scenario_family","translation_family","batch"):
            altered=dict(second[1],partition="validation")
            altered.update({k:"different" for k in ("source_scenario","scenario_family","translation_family","batch") if k!=field})
            with self.assertRaisesRegex(ValueError,second[0]["id"]):
                val.validate([first,(second[0],altered,second[2])],self.tasks)
        with self.assertRaisesRegex(ValueError,"step"):
            val.validate([second,first],self.tasks)
        wrong=copy.deepcopy(second)
        next(iter(wrong[0]["previously_extracted"].values()))["value"]="unrelated"
        with self.assertRaises(ValueError):
            val.validate([first,wrong],self.tasks)

    def test_review_packet(self):
        review=val.reviews(self.samples)
        self.assertEqual(len({x["record"]["id"] for x in review}),150)
        packet=gen.rows(gen.DATA/"human_review.jsonl")
        self.assertEqual(packet,[x for x in review if x["human_review"]])
        self.assertEqual(Counter(x["record"]["language"] for x in packet),dict(en=30,ar=30,mixed=30))
