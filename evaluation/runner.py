"""Shared development evaluation for pretrained and fine-tuned models."""
from collections import Counter, defaultdict
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import mkdtemp

from evaluation.development import ROOT
from evaluation.error_analysis import errors, values as vals, width
from evaluation.evaluator import evaluate
from evaluation.metrics import latency_metrics, score_sample
from evaluation.reporting import headline, markdown, summary


def output_folder(prefix):
    parent = ROOT / "results"
    parent.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=prefix+"-", dir=parent))


def metrics(results):
    pooled = summary((r.normalised for r in results), (r.strict for r in results))
    return pooled | latency_metrics([r.inference.latency_ms for r in results if not r.normalised.failed])


def measure(model, records):
    def call(row):
        # Frozen prompts and history flags are input metadata, separate from gold.
        model.history_prefixes = row["prefixes"]
        model.prompts = row["questions"]
        model.prompt_labels = row["uie_labels"]
        result, = evaluate(model, [row], dataset=row["dataset"])
        return result

    fields = ("history_prefixes", "prompts", "prompt_labels")
    original = {key: getattr(model, key) for key in fields if hasattr(model, key)}
    try:
        for row in [r for r in records if r["to_extract"]][:10]:
            call(row)
        return [call(row) for row in records]
    finally:
        for key in fields:
            if key in original:
                setattr(model, key, original[key])
            elif hasattr(model, key):
                delattr(model, key)


def subset(result, keys):
    r = result.record
    expected = {k:v for k,v in r["expected"].items() if k in keys}
    prediction = None if result.inference.prediction is None else {
        k:v for k,v in result.inference.prediction.items() if k in keys}
    absent = [k for k in r["absent"] if k in keys]
    def score(mode):
        return score_sample(expected,prediction,absent,dataset=result.sample_id[0],mode=mode)
    return replace(result,strict=score("strict"),normalised=score("normalised"))


def breakdowns(results):
    groups = defaultdict(list)
    for x in results:
        r = x.record
        groups["language",r["language"]].append(x)
        groups["difficulty","hard" if r.get("hard") else "normal"].append(x)
        groups["task",x.sample_id[0]+"/"+x.sample_id[1].split("-")[0]].append(x)
        for label in (x.sample_id[0],"multi_turn" if r["chain_id"] else "single_turn"):
            groups["capability",label].append(x)
        if r["overlapping"]:
            groups["capability","overlapping_spans"].append(x)
        buckets = defaultdict(list)
        counts = Counter(r["input_types"].values())
        for k,t in r["input_types"].items():
            values = vals(r["expected"].get(k))
            groups["slot",k].append(subset(x,[k]))
            buckets["free_text" if t in ("text","title") else "structured"].append(k)
            buckets["multi_value" if t.startswith("list<") else "single_value"].append(k)
            if counts[t]>1:
                buckets["shared_type"].append(k)
            if len(values)>1:
                buckets["multiple_values"].append(k)
            if any(width(v)>5 for v in values):
                buckets["long"].append(k)
        for group,keys in buckets.items():
            groups["capability",group].append(subset(x,keys))
    return groups


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(folder, name, results, configuration):
    folder.mkdir()
    overall = metrics(results)
    rows = [dict(scope="overall", group=name, **overall)]
    for (kind, label), group in sorted(breakdowns(results).items()):
        scores = metrics(group)
        if kind in ("slot","capability"):
            scores.update(latency_metrics([]))
        rows.append(dict(scope=kind,group=label,**scores))
    write_csv(folder/"metrics.csv",rows)
    document = dict(model=name, configuration=configuration, summary=overall, breakdowns=rows[1:])
    (folder/"report.json").write_text(json.dumps(document, allow_nan=False, indent=2)+"\n")
    (folder/"report.md").write_text(markdown(rows, ["scope","group","requests"])+"\n")
    with (folder/"predictions.jsonl").open("x") as preds, (folder/"errors.jsonl").open("x") as ledger:
        for result in results:
            row, call = result.record, result.inference
            item = dict(key=result.sample_id, prediction=call.prediction, latency_ms=call.latency_ms,
                        error_type=call.error_type)
            print(json.dumps(item,ensure_ascii=False),file=preds)
            for err in errors(result.sample_id[0],row["input_types"],row["expected"],call.prediction):
                print(json.dumps(dict(key=result.sample_id,language=row["language"],**err)),file=ledger)
    print(name,headline(overall),"failures",overall["inference_failure_count"],
          "mean ms",overall["mean_ms"],flush=True)
    return overall
