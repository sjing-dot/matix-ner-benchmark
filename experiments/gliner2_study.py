"""Run the fixed comparison, then a development-only search and frozen evaluation."""
import json
import platform
import resource
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version

import torch

from evaluation.evaluator import build_input, build_report, evaluate
from experiments.partition import ROOT, data, partition_ids
from experiments.runner import GRID, rank, save
from models.gliner2 import GLiNER2Model, Settings, schema_fields
from run import WARMUP

OUT = ROOT / "results/gliner2_study"
MODES = ("entity","structured")
LABELS = ("simple","raw","readable","role","descriptive","native")


def records(part, dataset="all"):
    ids = partition_ids(part) if part != "all" else None
    return {k:r for k,r in data().items() if (ids is None or k in ids)
            and (dataset=="all" or k[0]==dataset)}


def load(**kwargs):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start = time.perf_counter()
    adapter = GLiNER2Model(**kwargs)
    meta = dict(model=adapter.name,revision=adapter.revision,loading_seconds=time.perf_counter()-start,
                device=kwargs.get("device","cpu"),precision=kwargs.get("precision","fp32"),
                platform=platform.platform(),python=platform.python_version(),seed=42,threads=4,
                warmup=10,batch_size=1,mapping_version="v1",max_len=adapter.model.config.max_len,
                packages={p:version(p) for p in ("torch","transformers","gliner2","peft","gliner")})
    for _ in range(10):
        adapter.predict(WARMUP)
    return adapter,meta


def measure(adapter, meta, c, rows, part, folder):
    folder.mkdir(parents=True,exist_ok=False)
    adapter.settings = c
    mappings = [schema_fields(build_input(r),c) for r in rows.values()]
    save(folder/"mapping-v1.json",mappings)
    results = []
    start = time.perf_counter()
    with (folder/"native.jsonl").open("x") as native, (folder/"predictions.jsonl").open("x") as pred:
        for key,row in rows.items():
            result, = evaluate(adapter,[row],dataset=key[0])
            results.append(result)
            print(json.dumps(dict(key=key,**adapter.trace),ensure_ascii=False),file=native)
            print(json.dumps(dict(key=key,**asdict(result.inference)),ensure_ascii=False),file=pred)
    info = dict(meta,settings=asdict(c),experiment_id=folder.name,partition=part,
                runtime_seconds=time.perf_counter()-start,
                process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(folder/"config.json",info)
    report = build_report(results)
    save(folder/"report.json",report)
    m = report["overall"]["normalised"]
    print(part,c.name(),m["micro_f1"],m["absent_slot_fpr"],m["inference_failure_count"],flush=True)
    return report["overall"]


def single(args):
    model,meta = load(model_id=args.model,revision=args.revision,device=args.device,
                      threshold=args.threshold,label_strategy=args.label_strategy,
                      extraction_mode=args.extraction_mode,context_strategy=args.context_strategy,
                      overlap_policy=args.overlap_policy,precision=args.precision,language=args.language,
                      preprocessing=args.preprocessing)
    folder = args.output_dir / (model.settings.name()+datetime.now(timezone.utc).strftime("_%Y%m%dT%H%M%S%fZ"))
    meta["dataset"] = args.dataset
    print(measure(model,meta,model.settings,records(args.partition,args.dataset),args.partition,folder))
    print(folder)


def search(run):
    scores = {}

    def best(options):
        for c in options:
            if c not in scores:
                scores[c] = run(c)
        return max(options,key=lambda c:rank(scores[c]))

    baseline = Settings()
    best([Settings(mode) for mode in MODES])
    stages = {}
    sweeps = []
    for mode in MODES:
        label = best([Settings(mode,l) for l in LABELS])
        stages[mode] = asdict(label)
        sweeps.extend(replace(label,threshold=t) for t in GRID)
    selected = best(sweeps)
    stages["threshold"] = asdict(selected)
    selected = best([replace(selected,overlap_policy=p) for p in ("flat","nested","allow","longest")])
    stages["overlap"] = asdict(selected)
    selected = best([replace(selected,context=h) for h in ("off","prepend","append","aware")])
    stages["context"] = asdict(selected)
    best([replace(selected,language=l) for l in ("english","arabic","both")])
    winners = {"baseline":baseline,"best":best(scores)}
    safe = [c for c,s in scores.items() if s["normalised"]["absent_slot_fpr"] is not None
            and s["normalised"]["absent_slot_fpr"] <= .05]
    if safe:
        winners["low"] = best(safe)
    return winners,stages


def main():
    if (OUT/"frozen.json").exists():
        raise FileExistsError("Selection already frozen")
    dev = records("dev")
    adapter,meta = load()
    def run(c):
        return measure(adapter,meta,c,dev,"dev",OUT/"dev"/c.name())
    winners,stages = search(run)
    save(OUT/"stages.json",stages)
    save(OUT/"frozen.json",{k:asdict(c) for k,c in winners.items()})
    test = records("test")
    for c in dict.fromkeys(winners.values()):
        measure(adapter,meta,c,test,"test",OUT/"test"/c.name())


if __name__=="__main__":
    main()
