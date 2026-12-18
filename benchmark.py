"""Run or replay the seven frozen development controls. No test partition option."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from analysis.errors import errors
from evaluation.evaluator import validate_prediction
from evaluation.metrics import aggregate_metrics

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "results/readme_interface_study"
MODELS = {"saudi": "Saudi", "gliner2": "Multi", "gliner": "v2.1", "gliner_x": "X",
          "mdeberta": "mDeBERTa", "xlm_r": "XLM-R", "uie_m": "UIEM"}
ARMS = {"original": "A", "readme": "B", "hybrid": "C"}


def resources():
    # The private adapter package and the frozen schema are distributed together.
    if not (STUDY / "interface.py").is_file():
        raise FileNotFoundError(f"Restore the local development bundle at {STUDY}")
    sys.path.insert(0, str(STUDY))
    import interface as study
    cfg = study.read(STUDY / "experimental_configurations.json")
    run = study.read(STUDY / "run_manifest.json")
    for path, expected in [(STUDY / "experimental_configurations.json", run["config_sha256"]),
                           (STUDY / "schema_registry.json", cfg["registry"]),
                           (study.T / "fold_assignments.json", cfg["group_sha"]),
                           (ROOT / "evaluation/metrics.py", run["historical_inputs_and_scripts"]["evaluation/metrics.py"])]:
        if study.sha(path) != expected:
            raise ValueError(f"Frozen dependency changed: {path}")
    return study, cfg, run


def thresholds(study, cfg, model, arm, config):
    if config == "baseline":
        return {i: cfg["threshold"][model] for i in range(1, 6)}
    selected = [r for r in study.rows(STUDY / "fold_choices.csv")
                if (r["model_pool"], r["arms"], r["goal"]) == (model, arm, "conservative")]
    cuts = {int(r["outer"]): float(r["cut"]) for r in selected}
    if (len(selected) != 5 or set(cuts) != set(range(1, 6))
            or any(r["model"] != model or r["arm"] != arm or float(r["inner_fpr"]) > .05 for r in selected)
            or not set(cuts.values()) <= set(cfg["grid"][model])):
        raise ValueError("Invalid conservative fold choices")
    return cuts


def replay(study, cfg, manifest, model, arm, cuts, data):
    path = STUDY / f"{model}.jsonl"
    if study.sha(path) != manifest["accepted_predictions"][model]:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    for row in study.stream(path):
        if row["arm"] != arm:
            continue
        key = row["id"]
        cut = cuts[data[key][2]["fold"]]
        prediction = None
        # A row contains a change only when the decoded prediction changes.
        for value in cfg["grid"][model]:
            if value > cut:
                break
            prediction = row["changes"].get(str(value), prediction)
        if cut == cfg["threshold"][model] and prediction != row["prediction"]:
            raise ValueError(f"Replay differs at frozen cutoff for {model} {key}")
        yield key, prediction


def live(study, cfg, model, arm, cuts, data):
    import infer
    maps = infer.loadmaps(model)
    engine = infer.load(model, cfg["models"][model])
    base = cfg["threshold"][model]
    try:
        for key, (request, _, meta, _) in data.items():
            if not request.to_extract:
                yield key, {}
                continue
            inputs, native = infer.prepare(model, arm, key, request, maps[key])
            cut = cuts[meta["fold"]]
            # Always decode the original cutoff too, to check native parity.
            predictions, _ = engine.call(inputs, native, sorted({cut, base}), base)
            yield key, predictions[cut]
    finally:
        if hasattr(engine, "close"):
            engine.close()


def evaluate(study, data, predictions, cuts, output):
    normal, strict = [], []
    with (output / "predictions.jsonl").open("x") as pred, (output / "errors.jsonl").open("x") as err:
        for expected_key, (key, p) in zip(data, predictions, strict=True):
            x, gold, meta, language = data[expected_key]
            if key != expected_key or not validate_prediction(p).keys() <= set(x.to_extract):
                raise ValueError(f"Unexpected request order or slot for {key}")
            normal.append(study.score(key, x, gold, p))
            strict.append(study.score(key, x, gold, p, "strict"))
            print(study.js(dict(id=key, threshold=cuts[meta["fold"]], prediction=p)), file=pred)
            for row in errors(key.split("/")[0], x.input_types, gold, p):
                print(study.js(dict(id=key, language=language, **row)), file=err)
    return {"normalised": aggregate_metrics(normal), "strict": aggregate_metrics(strict)}


def run(args):
    study, cfg, manifest = resources()
    data = study.data()
    arm = ARMS[args.interface]
    parent = ROOT / "results/benchmark"
    parent.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="dev-", dir=parent))
    print(f"Development results in {output.relative_to(ROOT)}", flush=True)
    for name in MODELS if args.model == "all" else [args.model]:
        model = MODELS[name]
        dest = output / name
        dest.mkdir()
        cuts = thresholds(study, cfg, model, arm, args.config)
        calls = (replay(study, cfg, manifest, model, arm, cuts, data) if args.replay
                 else live(study, cfg, model, arm, cuts, data))
        metrics = evaluate(study, data, calls, cuts, dest)
        result = dict(model=model, interface=args.interface, config=args.config, replay=args.replay,
                      partition="dev", source=cfg["models"][model], thresholds=cuts, **metrics)
        (dest / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        y = metrics["normalised"]
        print(f"{model:10} F1 {y['micro_f1']:.2%}  recall {y['micro_recall']:.2%}  "
              f"FPR {y['absent_slot_fpr']:.2%}  exact {y['exact_sample_count']}/{len(data)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[*MODELS, "all"])
    parser.add_argument("--interface", choices=ARMS, default="original")
    parser.add_argument("--config", choices=("baseline", "conservative"), default="baseline")
    parser.add_argument("--replay", action="store_true", help="score stored outputs without loading weights")
    if not __debug__:
        parser.error("Use standard Python without -O to retain development safeguards")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError, ImportError) as exc:
        parser.exit(1, f"Benchmark stopped ({type(exc).__name__}): {exc}\n")
