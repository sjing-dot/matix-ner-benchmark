"""Standard-library tests. Integration checks require the ignored local review inputs."""
from collections import Counter
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

from experiments import business_schema_reconstruction as study


class ParserChecks(unittest.TestCase):
    def test_srcdoc_entities_and_hidden_content(self):
        outer = study.Tree('<iframe srcdoc="&lt;details hidden&gt;أ &amp;amp; B&lt;/details&gt;"></iframe>')
        frame = study.Tree(outer.root.all("iframe")[0].a["srcdoc"])
        self.assertEqual(frame.root.all("details")[0].t, "أ & B")

    def test_control_is_not_language(self):
        for raw in ("selected option: approve", "[event] x", "[chip x] y"):
            self.assertEqual(study.classify(raw)[2], "")
        self.assertEqual(study.classify("[voice] x")[2], "x")
        self.assertEqual(study.classify("[file id] x")[2], "x")
        self.assertEqual(study.classify("[edit] x")[0], "revision")

    def test_identity_before_similarity(self):
        self.assertEqual(study.match("", {"a": ""}), [])
        hits = study.match("A", {"a": "A", "b": "a!"})
        self.assertEqual([x[1] for x in hits], ["Exact match", "normalised"])


@unittest.skipUnless(study.SOURCE.is_file() and (study.OUT/"review.py").is_file(),
                     "Local scenario document and analyst crosswalk required")
class DocumentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        opened = set()
        original = Path.open

        def track(path, *args, **kwargs):
            opened.add(path.resolve())
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", track):
            cls.data = study.analyse()
        cls.opened = opened
        cls.events = cls.data["es"]
        cls.scenarios = cls.data["ss"]

    def test_input_boundary(self):
        allowed = {study.SOURCE, study.OUT/"review.py", study.PREV/"business_slot_inventory.csv",
                   study.PREV/"audit_counts.json", study.DEV/"configuration_manifest.json",
                   study.DEV/"request_traces.jsonl", study.DEV/"Saudi_best.jsonl", study.DEV/"Multi_best.jsonl",
                   study.ERR/"request_errors.csv", study.ERR/"slot_errors.csv",
                   study.ROOT/"models/label_mapping.py", study.ROOT/"models/questions_v1.json"}
        self.assertEqual(self.opened, {p.resolve() for p in allowed})
        self.assertEqual(len(self.data["rows"]), 273)

    def test_all_collections_and_languages(self):
        self.assertEqual(Counter(s["release"] for s in self.scenarios),
                         {"first": 29, "later": 3, "unspecified": 46})
        self.assertEqual({s["scenario"] for s in self.scenarios},
                         {k+str(i) for k,n in [("L",46),("F",32)] for i in range(1,n+1)})
        self.assertEqual(len({s["reference"] for s in self.scenarios}), 78)
        self.assertEqual(sum(bool(s["translated_from"]) for s in self.scenarios), 9)
        self.assertEqual(Counter(e["language"] for e in self.events if e["extract"]), {"en":117,"ar":21})
        for e in self.events:
            if e["message"] and e["language"]=="ar":
                self.assertRegex(e["message"], "[ء-ي]")

    def test_turns_and_flow_order(self):
        self.assertEqual(len(self.events), 201)
        self.assertEqual(sum(len(e["steps"]) for e in self.events), 981)
        self.assertEqual(sum(bool(e["message"]) for e in self.events), 152)
        self.assertEqual(sum(e["kind"]=="backend" for e in self.events), 6)
        for s in self.scenarios:
            for i,e in enumerate(s["turns"],1):
                self.assertEqual(e["index"], i)
                self.assertEqual([x["number"] for x in e["steps"]],list(range(1,len(e["steps"])+1)))
                self.assertEqual(e["kind"]=="backend", e["trigger"]=="Backend trigger")
                if e["kind"]=="chat":
                    self.assertIn(e["raw"][:12],e["header"])
                if not e["message"]:
                    self.assertFalse(e["extract"])

    def test_denominators(self):
        a=self.data
        self.assertEqual(len(a["up"]),201*48)
        self.assertEqual(len(a["maps"]),145)
        self.assertEqual(len({x["slot"] for x in a["maps"] if x["roles"]}),36)
        self.assertEqual(len({x["slot"] for x in a["maps"] if x["status"]=="Semantic match"}),33)
        self.assertEqual(len(a["mm"]),201)
        matched=[x for x in a["mm"] if x["dev_id"]]
        self.assertEqual(len(matched),88)
        self.assertEqual(len({x["dev_id"] for x in matched}),80)
        self.assertEqual(len({x["message"] for x in a["mm"] if x["candidate"] and not x["dev_id"]}),51)
        for x in matched:
            self.assertEqual(x["message"],x["dev_message"])
            self.assertEqual(set(x["requested"]),set(x["expected"])|set(x["absent"]))
        self.assertEqual(len(a["issues"]),20)
        self.assertEqual(len(a["defs"]),92)
        self.assertTrue(all(r["scenario_ids"] and r["example_surface"] in r["example_source"]
                            for r in a["defs"]))
        self.assertEqual([x["errors"] for x in a["err"] if x["indicator"]=="all_fields"], [306,333,2770])

    def test_local_artifacts(self):
        out=study.OUT
        docs=list(out.glob("*.md"))
        self.assertEqual(len(docs),19)
        self.assertEqual(len(list(out.glob("*.svg"))),8)
        for path in out.glob("*.svg"):
            self.assertTrue(ET.parse(path).getroot().tag.endswith("svg"))
        for path in docs:
            text=path.read_text()
            self.assertNotIn("{{",text)
            for link in re.findall(r"\]\(([^)]+)\)",text):
                self.assertTrue((out/link).exists(),link)
        self.assertEqual(study.lines(out/"conversation_turns.jsonl"),self.events)
        self.assertEqual(study.lines(out/"scenarios.jsonl"),self.scenarios)
        self.assertEqual(study.read(out/"reconstructed_schema.json")["fields"],self.data["defs"])
        masks=study.records(out/"observed_schemas.csv")
        self.assertEqual(len(masks),72)
        self.assertTrue(all(row["task_count"]=="1" for row in masks))
        self.assertEqual(sum(int(row["requests"]) for row in masks),273)
        self.assertTrue(all(row["status"]=="Missing from document" for row in self.data["maps"] if row["dataset"]=="site"))
        self.assertEqual(len(re.findall(r"^\d+\. ",(out/"executive_summary.md").read_text(),re.M)),20)


if __name__=="__main__":
    unittest.main()

