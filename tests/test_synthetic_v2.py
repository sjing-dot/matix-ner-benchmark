"""No model weights or evaluation rows required."""
import unittest
from collections import Counter

from training import synthetic_validate as val
from training.synthetic import DATA, SPLITS, read, rows, sha
from generate_dataset import DEST, SOURCE, assemble
from training.synthetic_splitter import arabic_v2

NATIVE = DEST.parent/'native'


class Clitics(unittest.TestCase):
    def test_coordination_and_lexical_waw(self):
        for phrase in ("وعبير", "وكريم", "وهشام", "وخليل", "وسوق الجملة", "ب٢٠", "بالرياض", "وNorth"):
            pieces = list(arabic_v2(phrase, False))
            self.assertEqual(pieces[0], (phrase[0], 0, 1))
            self.assertEqual(pieces[1][1], 1)
            self.assertEqual(phrase[pieces[1][1]:pieces[-1][2]], phrase[1:])
        for word in ("وليد", "وائل", "وفاء", "وزارة", "وقت", "ورشة", "كتاب", "فهد"):
            self.assertEqual(list(arabic_v2(word)), [(word,0,len(word))])

    def test_surface_and_offsets(self):
        from gliner2.processing.word_splitter import WhitespaceTokenSplitter
        msg = "No. ٢، وعبير\tوسوق الجملة؟\nİ x-ray 18:30!"
        tokens = list(arabic_v2(msg, False))
        self.assertEqual([(msg[i:j],i,j) for _,i,j in tokens],tokens)
        self.assertEqual("".join(w for w,_,_ in tokens),"".join(msg.split()))
        self.assertEqual([(w.lower(),i,j) for w,i,j in tokens],list(arabic_v2(msg)))
        en = "Please CC Liz, 8:00 pm! A-B 3.75"
        self.assertEqual(list(arabic_v2(en)),list(WhitespaceTokenSplitter()(en)))

    def test_same_message_with_changed_or_missing_labels(self):
        message = "Invite وليد وعبير، and copy وائل"
        def split(item):
            return list(arabic_v2(item["message"]))
        bare = {"message":message}
        for fields in ({"expected":{"people":["عبير"]}}, {"expected":{"people":["وعبير"]}},
                       {"absent":["people"],"spans":[],"expected":{},"id":"unrelated"}):
            self.assertEqual(split(bare),split({**bare,**fields}))


@unittest.skipUnless((DEST/"generation_manifest.json").exists(),"requires local V2")
class Revision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks,cls.data = val.load(DEST)
        cls.manifest = read(DEST/"generation_manifest.json")

    def test_replay_and_traceability(self):
        _,original = val.load(DATA)
        data,log = assemble(self.tasks,original)
        self.assertEqual(self.data,data)
        entries = rows(DEST/"changes_from_v1.jsonl")
        self.assertEqual(len(log),len(entries))
        for item in log:
            item["validation_status"]="automated_pass_human_pending"
        self.assertEqual(entries,log)
        self.assertEqual(sum(a!=b for a,b in zip(data,original,strict=True)),len(entries))
        for (r,m,a),(old,meta,_) in zip(data,original,strict=True):
            for k in ("partition","translation_family","scenario_family","task_key"):
                self.assertEqual(m[k],meta[k])
            self.assertEqual(r.get("chain"),old.get("chain"))
            self.assertEqual(r["language"],old["language"])

    def test_integrity_and_reviews(self):
        for root,key in [(DEST,"files"),(NATIVE,"native"),(SOURCE,"sources")]:
            for f,h in self.manifest[key].items():
                if f!="compatibility.csv":
                    self.assertEqual(sha(root/f),h)
        self.assertEqual(sha(DATA/"generation_manifest.json"),self.manifest["base_manifest_sha256"])
        packet=rows(DEST/"human_review.jsonl")
        self.assertEqual(Counter(x["record"]["language"] for x in packet),dict(en=40,ar=40,mixed=40))
        self.assertTrue(all(x["human_verdict"] is None for x in packet))
        self.assertTrue({"review_rule","rare","implicit_long","arabic_first","switching","correction",
                         "overlap","shared","hard_negative"} <= {t for x in packet for t in x["review_focus"]})

    def test_native_inputs(self):
        from models.text_offsets import DIGITS
        for name in ("Saudi","Multi"):
            for part in SPLITS:
                items=rows(NATIVE/f"{name}_{part}.jsonl")
                group=[r for r,m,_ in self.data if m["partition"]==part]
                self.assertEqual(len(items),sum(bool(r["to_extract"]) for r in group))
                for r,item in zip((r for r in group if r["to_extract"]),items,strict=True):
                    self.assertEqual(set(item),{"input","output"})
                    self.assertEqual(set(item["output"]),{"record_metadata","json_structures"})
                    text=r["message"]
                    self.assertEqual(item["input"],text.translate(DIGITS) if name=="Saudi" else text)
                    fields=item["output"]["json_structures"][0]["request"]
                    self.assertEqual(len(fields),len(r["to_extract"]))
                    self.assertEqual(sum(not v for v in fields.values()),len(r["absent"]))
                    alignment=next(a for row,_,a in self.data if row["id"]==r["id"])
                    self.assertEqual(sum(map(len,fields.values())),len(alignment["spans"]))
                    for values in fields.values():
                        for value in values:
                            self.assertEqual(item["input"][value["start"]:value["end"]],value["text"])
