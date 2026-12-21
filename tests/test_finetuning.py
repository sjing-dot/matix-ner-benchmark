"""Offline checks only. No GLiNER forward, training loop or benchmark evaluation."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import train
import compare_models as report
from evaluation import runner
from evaluation.evaluator import EvaluationResult, InferenceResult
from evaluation.metrics import score_sample
from training import finetuning as ft


def sample(i, prediction):
    gold = {"title":"send the list to accounts on Thursday","people":["A","B"]}
    r = dict(id=str(i),language="ar",input_types={"title":"title","people":"list<person>","cc":"list<person>"},
             expected=gold,absent=["cc"],group=i//2,chain_id="one",overlapping=True)
    def score(mode):
        return score_sample(gold,prediction,["cc"],dataset="personal",mode=mode)
    return EvaluationResult(("personal",str(i)),r,InferenceResult(prediction,1.25),score("strict"),score("normalised"))


class LocalPipeline(unittest.TestCase):
    def test_result_directories_are_fresh_and_private(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            a = runner.output_folder("comparison")
            b = runner.output_folder("comparison")
            self.assertNotEqual(a, b)
            self.assertEqual(a.parent, Path(tmp) / "results")
            self.assertEqual(a.stat().st_mode & 0o077, 0)

    def test_resume_cannot_switch_schema(self):
        with TemporaryDirectory() as tmp, patch.object(train, "training_inputs") as inputs:
            run = Path(tmp)
            ft.save(run / "config.json", dict(options=train.DEFAULTS, device="cpu",
                    assets={"model": "saudi"}, schema="descriptive"))
            args = train.arguments(["--resume", tmp, "--device", "cpu", "--schema", "readable"])
            with self.assertRaisesRegex(ValueError, "original schema"), redirect_stdout(StringIO()):
                train.run_training(args, run.parent, run)
            inputs.assert_not_called()

    def test_expanded_record_projection(self):
        layer = torch.nn.Linear(16, 8)
        query = torch.randn(1, 1, 192, 16, requires_grad=True)
        expanded = query.expand(2, 1, 192, 16)
        expected = layer(expanded)
        actual = train.mps_linear(layer, expanded)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        inputs = (query, layer.weight, layer.bias)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                                   torch.autograd.grad(expected, inputs, upstream))

    def test_options(self):
        opts = train.options(train.arguments([]))
        self.assertEqual(opts["batch_size"]*opts["gradient_accumulation"],8)
        self.assertEqual(opts["training_method"],"full")
        for flags in (["--batch-size","0"],["--learning-rate","nan"],["--warmup-ratio","1"],
                      ["--training-method","frozen","--gradient-checkpointing"]):
            with self.assertRaises(ValueError):
                train.options(train.arguments(flags))
        with self.assertRaisesRegex(ValueError,"differs"):
            train.options(train.arguments(["--batch-size","1"]),opts)
        other = dict(opts,training_method="lora",batch_size=1)
        self.assertEqual(train.options(train.arguments([]),other),other)

    def test_no_training_on_dry_run(self):
        with patch.object(train,"run_training") as prepare, patch.object(train,"reserve") as reserve, \
                patch.object(train.subprocess,"run") as external:
            train.main(["--dry-run","--evaluate-after-training"])
            self.assertTrue(prepare.call_args.args[0].dry_run)
            self.assertIsNone(prepare.call_args.args[-1])
            reserve.assert_not_called()
            external.assert_not_called()

    def test_dry_run_stops_at_collation(self):
        args = train.arguments(["--dry-run","--device","cpu"])
        mock_model = Mock()
        mock_model.parameters.return_value = []
        with patch.object(train,"initialise",return_value=(mock_model,Mock())), \
                patch.object(train,"training_inputs",return_value=(Path("."),{"settings":{"threshold":.65}},({},{"counts":{}}))), \
                patch.object(train,"preflight") as check, patch.object(train,"fit") as fit, \
                patch.object(train,"calibrate") as calibrate, redirect_stdout(StringIO()):
            train.run_training(args,Path.cwd(),None)
            check.assert_called_once()
            fit.assert_not_called()
            calibrate.assert_not_called()
            mock_model.assert_not_called()

    def test_device_is_explicit(self):
        with patch.object(torch.backends.mps,"is_available",return_value=False):
            self.assertEqual(ft.select_device("auto"),"cpu")
            with self.assertRaises(ValueError):
                ft.select_device("mps")
        with patch.object(torch.backends.mps,"is_available",return_value=True):
            self.assertEqual(ft.select_device("auto"),"mps")
            self.assertEqual(ft.select_device("cpu"),"cpu")

    def test_snapshot_and_rng(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"test.pt"
            original = train.random_state("cpu")
            ref = (random.random(),float(np.random.rand()),torch.rand(2).tolist())
            train.save_state(p,dict(model={"mock":torch.tensor([1])},rng=original))
            model = Mock()
            state = ft.load_weights(model,p)
            model.load_state_dict.assert_called_once()
            train.restore_random(state["rng"],"cpu")
            self.assertEqual(ref,(random.random(),float(np.random.rand()),torch.rand(2).tolist()))
            def fail(path):
                path.write_bytes(b"partial")
                raise OSError
            with self.assertRaises(OSError):
                ft.atomic(p,fail)
            self.assertEqual(ft.load_weights(model,p)["model"]["mock"].item(),1)

    def test_resume_trims_uncommitted_log_rows(self):
        with TemporaryDirectory() as tmp:
            run=Path(tmp)
            for step in (1,2,3):
                ft.append(run/"training_history.csv",dict(step=step,loss=.5))
            train.trim_uncommitted(run,2)
            self.assertEqual((run/"training_history.csv").read_text().splitlines(),
                             ["step,loss","1,0.5","2,0.5"])

    def test_run_isolation(self):
        with TemporaryDirectory() as d:
            parent = Path(d)
            a,b = train.reserve(parent),train.reserve(parent)
            self.assertNotEqual(a,b)
            for run in (a,b):
                (run/"latest_checkpoint").mkdir()
                (run/"latest_checkpoint/state.pt").touch()
            ft.save(b/"selection.json",{})
            self.assertEqual(train.resume_path(parent,"latest"),a)
            with self.assertRaises(ValueError):
                train.resume_path(parent,str(b))
            with self.assertRaisesRegex(ValueError,"frozen"):
                report.frozen(a)

    def test_threshold_and_schedule(self):
        grid = [dict(f1=f,fpr=p,threshold=t,request_accuracy=.3)
                for f,p,t in [(.8,.12,.5),(.8,.09,.6),(.75,.05,.7),(.6,0.,.9)]]
        best,safe = train.choose_thresholds(grid)
        self.assertEqual((best["threshold"],safe["threshold"]),(.6,.7))
        with self.assertRaises(ValueError):
            train.choose_thresholds(grid[:2])
        self.assertTrue(0<train.schedule(0,100,10)<train.schedule(10,100,10))
        self.assertEqual(train.schedule(100,100,10),0)

    def test_controlled_calibration_uses_final_epoch_and_validation_only(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = dict(schema="descriptive", options=train.DEFAULTS,
                          assets={"settings": {"labels": "descriptive", "threshold": .6}})
            ft.save(run / "config.json", config)
            latest = run / "latest_checkpoint" / "state.pt"
            model = torch.nn.Linear(1, 1)
            train.save_state(latest, dict(config_hash=ft.digest(run / "config.json"),
                                          progress={"epoch": 6, "best_epoch": 4},
                                          model=model.state_dict()))
            validation = [object()]

            def predict(base, settings, threshold, records):
                self.assertIs(records, validation)
                prediction = {"people": ["A", "B"]} if threshold <= .8 else {}
                if threshold < .8:
                    prediction["cc"] = ["X"]
                return [sample(0, prediction)]

            with patch.object(train, "initialise", return_value=(model, Mock())), \
                    patch.object(train, "predict", side_effect=predict), \
                    patch.object(train, "tqdm", side_effect=lambda items, **kw: items), \
                    redirect_stdout(StringIO()):
                selected = train.calibrate(run, config, run, validation)
            self.assertEqual(selected["epoch"], 5)
            self.assertEqual((selected["fixed"], selected["calibrated"]), (.6, .8))
            self.assertEqual(report.frozen(run)[2], latest)
            self.assertEqual(len(ft.read(run / "calibration.json")), 8)

    def test_report_and_matching(self):
        before=[sample(i,{"people":["A","A"],"cc":["X"]}) for i in range(4)]
        after=[sample(i,{"people":["A","B"],"title":"send the list to accounts on Thursday"}) for i in range(4)]
        diff = report.transitions(before,after)
        self.assertEqual(diff,dict(recovered=8,lost=0,new_fp=0,removed_fp=8,new_complete=4,broken=0))
        self.assertEqual(report.transitions(after,before)["broken"],4)
        stats = runner.metrics(before)
        self.assertEqual((stats["tp"],stats["fp"],stats["fn"]),(4,8,8))
        self.assertEqual(stats["all_slot_accuracy"],0.)
        ci = list(report.bootstrap(before,after))
        self.assertEqual(ci[0]["groups"],2)
        self.assertAlmostEqual(ci[0]["delta"],1-stats["f1"])
        self.assertEqual(ci[3]["high"],-1.)
        with TemporaryDirectory() as d:
            folder=Path(d)/"run"
            summary=runner.export(folder,"A",before,{})
            self.assertEqual(summary["all_slot_accuracy"],0)
            self.assertEqual(len(ft.rows(folder/"predictions.jsonl")),4)
            self.assertEqual(ft.read(folder/"report.json")["summary"],summary)
            for name in ("metrics.csv","report.md","errors.jsonl"):
                self.assertTrue((folder/name).is_file())
            with self.assertRaises(FileExistsError):
                runner.export(folder,"A",before,{})
