"""Local development archive regressions. No fitting, raw dataset scan or inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import benchmark
from analysis.errors import errors
import research_archive as archive


class ContractTests(TestCase):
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

    def test_incomplete_merge_cannot_truncate(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            output = folder / "predictions.jsonl"
            output.write_bytes(b"canonical")
            (folder / "Saudi_predictions.part").touch()
            with self.assertRaises(ValueError):
                archive.check_merge(folder, ("Saudi", "Multi"))
            self.assertEqual(output.read_bytes(), b"canonical")

    def test_recovery_paths(self):
        with self.assertRaises(ValueError):
            archive.checked_path(archive.ROOT, "../example")


@skipUnless(benchmark.STUDY.is_dir(), "private development archive required")
class DevelopmentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.cfg, cls.manifest = benchmark.resources()
        cls.data = cls.study.data()

    def test_split_and_groups(self):
        split = self.study.read(self.study.R / "study/split.json")
        ids = set(self.data)
        self.assertEqual(ids, {"/".join(k) for k in split["dev"]})
        self.assertTrue(ids.isdisjoint("/".join(k) for k in split["test"]))
        self.assertEqual(len(split["test"]), 117)
        self.assertEqual(len(ids), 273)
        groups = {}
        for x, _, meta, _ in self.data.values():
            self.assertEqual(groups.setdefault(meta["group"], meta["fold"]), meta["fold"])
            self.assertEqual(x.to_extract, list(x.input_types))
        self.assertEqual(len(groups), 202)

    def test_frozen_and_conservative(self):
        goals = {"v2.1": 52.21, "Multi": 55.29, "Saudi": 60.75, "X": 57.24,
                 "mDeBERTa": 36.13, "XLM-R": 23.48, "UIEM": 43.91}
        baseline = self.study.baseline()
        calibrated = {(r["model_pool"], r["arms"]): r for r in
                      self.study.rows(benchmark.STUDY / "calibrated_metrics.csv") if r["goal"] == "conservative"}
        fixed = {(r["model"], r["arm"]): r for r in self.study.rows(benchmark.STUDY / "summary.csv")}
        for model in goals:
            for arm in "ABC":
                for mode in ("baseline", "conservative"):
                    cuts = benchmark.thresholds(self.study, self.cfg, model, arm, mode)
                    calls = list(benchmark.replay(self.study, self.cfg, self.manifest, model, arm, cuts, self.data))
                    self.assertEqual([key for key, _ in calls], list(self.data))
                    result = self.study.aggregate_metrics(
                        self.study.score(key, self.data[key][0], self.data[key][1], p) for key, p in calls)
                    ref = (fixed if mode == "baseline" else calibrated)[model, arm]
                    for key in ("tp", "fp", "fn"):
                        self.assertEqual(result[key], int(ref[key]))
                    self.assertEqual(result["exact_sample_count"], int(ref["complete"]))
                    self.assertEqual(result["unexpected_slot_count"], int(ref["unexpected"]))
                    self.assertEqual(result["expected_slot_count"], 493)
                    self.assertEqual(result["observed_absent_slot_count"], 769)
                    self.assertEqual(result["tp"] + result["fn"], 516)
                    if mode == "baseline" and arm == "A":
                        self.assertEqual(dict(calls), baseline[model])
                        self.assertEqual(round(100 * result["micro_f1"], 2), goals[model])

    def test_all_historical_ranges(self):
        manifest = archive.index()
        parts = [name for name in manifest if name.endswith(".part")]
        self.assertEqual(len(parts), 10)
        self.assertEqual(sum(len(archive.read_archived(Path(p))) for p in parts), 178901219)
        self.assertEqual(archive.check_merge(archive.SCHEMA, ("Saudi", "Multi")),
                         not (archive.SCHEMA / "Saudi_predictions.part").exists())

    def test_sweep_and_archived_predictions(self):
        from experiments.tables import read

        rows = list(self.study.rows(benchmark.ROOT / "results/development_sweeps.csv"))
        self.assertEqual(len(rows), 191)
        self.assertEqual(sum(r["location"] == "history.zip" for r in rows), 176)
        for row in rows:
            path = benchmark.ROOT / "results" / row["study"] / "dev" / row["configuration"]
            self.assertEqual(read(path / "config.json")["partition"], "dev")
            result = read(path / "report.json")["overall"]["normalised"]
            self.assertAlmostEqual(float(row["micro_f1"]), result["micro_f1"])
            if row["location"] == "history.zip":
                self.assertEqual(len(archive.read_archived(path / "predictions.jsonl").splitlines()), 273)

    def test_adapter_inputs_match_recorded_renderings(self):
        import infer

        for model in benchmark.MODELS.values():
            maps = infer.loadmaps(model)
            for row in self.study.stream(benchmark.STUDY / f"{model}.jsonl"):
                if row["arm"] not in "ABC":
                    continue
                key = row["id"]
                request = self.data[key][0]
                x, native = infer.prepare(model, row["arm"], key, request, maps[key])
                self.assertEqual(request.message, x.message)
                self.assertEqual(request.to_extract, x.to_extract)
                self.assertEqual(self.study.js(row["native"]), self.study.js(native))

