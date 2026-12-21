"""Development, checkpoint and error analysis regressions. No fitting, raw dataset scan or inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import benchmark
from evaluation.error_analysis import errors
from evaluation.development import development, DATA


class ContractTests(TestCase):
    def test_frozen_selection_and_asset_integrity(self):
        from unittest.mock import patch
        import compare_models as compare
        from training.finetuning import digest, save

        with TemporaryDirectory() as tmp, patch.object(compare, "ROOT", Path(tmp)):
            run = Path(tmp) / "checkpoints" / "C"
            run.mkdir(parents=True)
            config = run / "config.json"
            weights = run / "state.pt"
            selection = run / "selection.json"
            save(config, {"schema": "descriptive"})
            weights.write_bytes(b"original")
            choice = dict(weights=weights.name, calibrated=.8, config_hash=digest(config),
                          sha256=digest(weights))
            save(selection, choice)
            save(run.parent / "checksums.json", {"C": digest(selection)})
            self.assertEqual(compare.frozen(run)[2], weights)
            for file, reason in [(config, "hash mismatch"), (weights, "hash mismatch"),
                                 (selection, "threshold selection changed")]:
                original = file.read_bytes()
                file.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, reason):
                    compare.frozen(run)
                file.write_bytes(original)

    def test_request_metadata_is_scoped_to_evaluation(self):
        from types import SimpleNamespace
        from evaluation.runner import measure
        row = dict(dataset="personal", id="test", message="Meet Alex",
                   input_types={"people": "list<person>"}, to_extract=["people"],
                   previously_extracted={}, expected={"people": ["Alex"]}, absent=[],
                   questions={"people": "Who?"}, prefixes={}, uie_labels={"people": "person"})
        model = SimpleNamespace(prompts={"other": "Original"})
        seen = []

        def predict(inputs):
            seen.append(model.prompts)
            return {"people": ["Alex"]}

        model.predict = predict
        result, = measure(model, [row])
        self.assertTrue(result.normalised.exact_match)
        self.assertEqual(seen, [row["questions"], row["questions"]])
        self.assertEqual(model.prompts, {"other": "Original"})
        self.assertFalse(hasattr(model, "history_prefixes"))
        self.assertFalse(hasattr(model, "prompt_labels"))

    def test_overlap_and_order_are_preserved(self):
        gold = {"people": ["Alex", "Jo"], "title": "Meet Alex"}
        pred = {"people": ["Alex"], "title": "Meet", "cc": ["Jo"]}
        fields = {"people": "list<person>", "title": "title", "cc": "list<person>"}
        rows = {r["slot"]: r for r in errors("personal", fields, gold, pred)}
        self.assertIn("partial_list", rows["people"]["clues"])
        self.assertIn("possible_boundary", rows["title"]["clues"])
        self.assertEqual(rows["cc"]["status"], "unexpected")
        self.assertIn("possible_wrong_role", rows["cc"]["clues"])
        self.assertEqual(list(errors("personal", fields, gold, gold)), [])

    def test_failed_call_counts_empty_field_errors(self):
        rows=list(errors("site",{"city":"city"}, {}, None))
        self.assertEqual(rows[0]["status"],"failed_absent")


@skipUnless((DATA/"requests.jsonl").exists(), "private development export required")
class DevelopmentTests(TestCase):
    def test_frozen_coverage(self):
        rows = development()
        self.assertEqual(len(rows),273)
        self.assertEqual(len({r["group"] for r in rows}),202)
        self.assertEqual(len({(r["dataset"],r["file"]) for r in rows}),33)
        self.assertEqual(len({s for r in rows for s in r["input_types"]}),62)
        self.assertEqual(len({s for r in rows for s in r["input_types"].values()}),29)
        self.assertEqual(sum(len(r["absent"]) for r in rows),769)

    def test_context_rendering(self):
        from collections import Counter
        from unittest.mock import Mock
        from training.finetuning import Adapter
        from evaluation.evaluator import build_input
        counts = Counter()
        for row in development():
            counts.update(row["prefixes"].values())
        self.assertEqual(counts, {"new":171,"updated":28})
        row = next(r for r in development() if "updated" in r["prefixes"].values())
        for name in ("Multi","Saudi"):
            model = Adapter(Mock(),benchmark.MODELS[name]["settings"],.6)
            model.history_prefixes = row["prefixes"]
            model.extract = Mock(return_value={"request":[]})
            model.predict(build_input(row))
            text, fields = model.extract.call_args.args
            self.assertEqual(list(row["input_types"]),[v[0] for v in fields.values()])
            self.assertEqual(any(k.startswith("updated ") for k in fields),name=="Multi")
            self.assertTrue(all(d is None for _,d in fields.values()))
            if name=="Multi":
                self.assertEqual(text,row["message"])

    def test_checkpoints_match_controlled_plan(self):
        from compare_models import frozen, ROOT
        if not (ROOT/"checkpoints").is_dir():
            self.skipTest("private weights required")
        for group,cut in zip("ABCD",(.6,.7,.8,.8)):
            cfg,choice,path = frozen(ROOT/"checkpoints"/group)
            self.assertEqual(choice["epoch"],5)
            self.assertEqual(choice["calibrated"],cut)
            self.assertEqual(choice["fixed"],.6)
            self.assertEqual(choice["schema"],"readable" if group in "AB" else "descriptive")
            self.assertEqual(choice["model"],"saudi" if group in "AC" else "multi")
            self.assertEqual(cfg["trainable"],cfg["total"])
            if group=="C":
                self.assertEqual(choice["validation_best_epoch"],4)
                self.assertEqual(path.name,"state.pt")
