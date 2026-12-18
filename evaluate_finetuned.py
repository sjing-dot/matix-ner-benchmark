"""Evaluate a frozen local run on the allowlisted development traces only."""
import argparse
import csv
import gc
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluation.evaluator import build_input, evaluate
from evaluation.metrics import normalise_value, score_sample
from experiments.comprehensive_error_analysis import aligned, vals
from experiments.finetuning import (
    Adapter, MODELS, REFERENCE, RESULTS, ROOT, RUNS, append, assets, digest, initialise,
    load_weights, metrics, read, require, rows, save,
)
from experiments.synthetic import width
from models.gliner2 import Settings, schema_fields


def development(model):
    """Same archive and corrected groups as stage 4.1.6. Never open a combined dataset."""
    ref = read(REFERENCE)
    groups = RESULTS/"schema_reranking_study/fold_assignments.json"
    manifest = read(RESULTS/"comprehensive_error_analysis/configuration_manifest.json")
    require(digest(groups)==ref["group_sha"] and digest(ROOT/"evaluation/metrics.py")==manifest["scoring_sha256"],
            "Development grouping or scorer changed")
    ids = list(map(tuple,manifest["dev_ids"]))
    folds = {tuple(x["key"]):x for x in read(groups)}
    require(len(set(ids))==len(ids)==273 and set(ids)==set(folds)
            and len({f["group"] for f in folds.values()})==202,"Unexpected dev membership")
    series = {x["id"]:x for x in rows(RESULTS/"gliner_missing_analysis/request_traces.jsonl")
              if x["model"]=="Saudi"}
    config = ref["models"][model.title()]
    folder = (RESULTS/config["source"]).parent
    require(folder.parent.name=="dev","Expected a development archive")
    native = {tuple(x["key"]):x.get("fields",{}) for x in rows(folder/"native.jsonl")}
    archived = {tuple(x["key"]):x["prediction"] for x in rows(folder/"predictions.jsonl")}
    require(set(series)=={"/".join(k) for k in ids} and set(ids)==native.keys()==archived.keys(),
            "Development inputs or predictions incomplete")
    with (RESULTS/"slot_filling_research/overlap_cases.csv").open(encoding="utf-8") as f:
        overlap = {(z["dataset"],z["id"]) for z in csv.DictReader(f)}
    require(overlap<=set(ids),"Unknown overlap IDs")
    records = []
    for key in ids:
        domain,rid = key
        trace = series["/".join(key)]
        types,gold = trace["requested"],trace["gold"]
        fields = native[key]
        slots = [value[0] for value in fields.values()]
        require(set(slots)==types.keys() and len(slots)==len(types) and gold.keys()<=types.keys(),key)
        row = dict(id=rid,language=trace["language"],message=trace["message"],expected=gold,
                   input_types=types,to_extract=slots,absent=[k for k in slots if k not in gold],
                   previously_extracted={},group=folds[key]["group"],chain_id=folds[key]["chain"],
                   overlapping=key in overlap,native=fields)
        # History values were not archived. Only Multi's new/updated field prefixes were visible.
        raw = schema_fields(build_input(row), replace(Settings(**config["settings"]),context="off"))
        for (name,(slot,desc)),(saved,pair) in zip(raw.items(),fields.items(),strict=True):
            allowed = [name,"new "+name,"updated "+name] if model=="multi" else [name]
            require(saved in allowed and pair==[slot,desc],f"Archived mapping drift at {key}")
        records.append((domain,row))
    require(sum(len(r["to_extract"]) for _,r in records)==1262
            and sum(len(r["expected"]) for _,r in records)==493
            and sum(len(vals(v)) for _,r in records for v in r["expected"].values())==516,
            "Unexpected development supervision")
    return records, archived


class HistoricalAdapter(Adapter):
    """Apply the archived model-visible labels. Keep the existing native call and offset projection."""
    def extract(self, text, fields):
        # Aliases restore the unprefixed names expected by GLiNER2Model.predict.
        aliases = dict(zip(self.native,fields,strict=True))
        result = super().extract(text,self.native)
        records = result.get("request",result)
        for record in ([records] if isinstance(records,dict) else records):
            for label in list(record):
                if label in aliases and aliases[label]!=label:
                    record[aliases[label]] = record.pop(label)
        return result


def run_arm(base,settings,threshold,records):
    adapter = HistoricalAdapter(base,settings,threshold)
    def call(domain,row):
        adapter.native = row["native"]
        result, = evaluate(adapter,[row],dataset=domain)
        if result.inference.error_type:
            raise RuntimeError(f"{result.sample_id} {result.inference.error_message}")
        return result
    for pair in [pair for pair in records if pair[1]["to_extract"]][:10]:
        call(*pair)
    return [call(*pair) for pair in records]


def subset(result, keys):
    r = result.record
    expected = {k:v for k,v in r["expected"].items() if k in keys}
    prediction = {k:v for k,v in result.inference.prediction.items() if k in keys}
    absent = [k for k in r["absent"] if k in keys]
    def score(mode):
        return score_sample(expected,prediction,absent,dataset=result.sample_id[0],mode=mode)
    return replace(result,strict=score("strict"),normalised=score("normalised"))


def breakdowns(results):
    groups = defaultdict(list)
    for x in results:
        r = x.record
        groups["language",r["language"]].append(x)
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
            if counts[t]>1:
                buckets["shared_type"].append(k)
            if len(values)>1:
                buckets["multiple_values"].append(k)
            if any(width(v)>5 for v in values):
                buckets["long"].append(k)
        for group,keys in buckets.items():
            groups["capability",group].append(subset(x,keys))
    return groups


def witnesses(result):
    hits, errors = set(), Counter()
    row = result.record
    for k in result.normalised.slots:
        gold = vals(row["expected"].get(k))
        pred = vals(result.inference.prediction.get(k))
        match = aligned(gold,pred,result.sample_id[0],k)
        require(len(match)==result.normalised.slots[k].tp,"Inconsistent matching witnesses")
        hits.update((k,i) for i in match)
        for i,v in enumerate(pred):
            if i not in match.values():
                errors[k,normalise_value(v,dataset=result.sample_id[0],slot_name=k)] += 1
    return hits,errors


def transitions(left,right):
    counts = dict(recovered=0,lost=0,new_fp=0,removed_fp=0,new_complete=0,broken=0)
    for x,y in zip(left,right,strict=True):
        require(x.sample_id==y.sample_id,"Mismatched pairs")
        a,b = witnesses(x)
        c,d = witnesses(y)
        counts["recovered"] += len(c-a)
        counts["lost"] += len(a-c)
        counts["new_fp"] += (d-b).total()
        counts["removed_fp"] += (b-d).total()
        counts["new_complete"] += int(y.normalised.exact_match and not x.normalised.exact_match)
        counts["broken"] += int(x.normalised.exact_match and not y.normalised.exact_match)
    return counts


def bootstrap(left,right,reps=5000):
    keys = sorted({x.record["group"] for x in left})
    index = {k:i for i,k in enumerate(keys)}
    def totals(results):
        pooled = np.zeros((len(keys),9))
        for x in results:
            row = x.record
            tp=fp=fn=extra=free=free_n=0
            for k,z in x.normalised.slots.items():
                tp+=z.tp
                fp+=z.fp
                fn+=z.fn
                extra+=z.status=="unexpected"
                if row["input_types"].get(k) in ("text","title"):
                    free+=z.tp
                    free_n+=z.tp+z.fn
            pooled[index[row["group"]]] += [tp,fp,fn,x.normalised.exact_match,1,extra,len(row["absent"]),free,free_n]
        return pooled
    def rates(t):
        tp,fp,fn,correct,n,extra,absent,free,count = t.T
        with np.errstate(divide="ignore",invalid="ignore"):
            return np.array([2*tp/(2*tp+fp+fn),tp/(tp+fn),correct/n,extra/absent,free/count])
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(keys), np.full(len(keys),1/len(keys)),size=reps)
    a,b = totals(left),totals(right)
    changes = rates(draws@b)-rates(draws@a)
    point = rates(b.sum(axis=0))-rates(a.sum(axis=0))
    for metric,v,d in zip(("f1","recall","request_accuracy","fpr","free_text_recall"),point,changes):
        finite = d[np.isfinite(d)]
        if len(finite):
            low,high = np.percentile(finite,[2.5,97.5])
            yield dict(metric=metric,delta=float(v),low=float(low),high=float(high),
                       groups=len(keys),replicates=reps,valid=len(finite))


def export(folder,arms,archived,config,selection):
    comparisons,capabilities,changes,intervals = {},{},[],[]
    languages = defaultdict(dict)
    with (folder/"predictions.jsonl").open("x",encoding="utf-8") as f:
        for arm,results in arms.items():
            stats = metrics(results)
            comparisons[arm] = stats
            append(folder/"comparison.csv",dict(arm=arm,**stats))
            for (kind,name),group in breakdowns(results).items():
                sliced = metrics(group)
                if kind=="language":
                    languages[arm][name] = sliced
                else:
                    for k in ("mean_ms","median_ms","p95_ms"):
                        sliced.pop(k)
                append(folder/f"{kind}_metrics.csv",dict(arm=arm,group=name,**sliced))
                if kind=="capability":
                    capabilities[arm,name] = sliced
            for x in results:
                print(json.dumps(dict(arm=arm,key=x.sample_id,group=x.record["group"],
                      prediction=x.inference.prediction,latency_ms=x.inference.latency_ms,
                      exact=x.normalised.exact_match),ensure_ascii=False),file=f)
    mismatch = [x.sample_id for x in arms["A"] if x.inference.prediction!=archived[x.sample_id]]
    for a,b in ("AB","BC","CD","CE","AD","AE"):
        label = a+"→"+b
        row = dict(pair=label,**transitions(arms[a],arms[b]))
        changes.append(row)
        append(folder/"error_transitions.csv",row)
        for ci in bootstrap(arms[a],arms[b]):
            row = dict(pair=label,**ci)
            append(folder/"statistical_comparison.csv",row)
            if a+b in ("BC","AD"):
                intervals.append(row)
    recovery = {arm:{k:[z["tp"],z["tp"]+z["fn"]] for (name,k),z in capabilities.items()
                     if name==arm and k in ("free_text","long","shared_type")} for arm in arms}
    summary = dict(model=config["assets"]["checkpoint"],selection=selection,comparison=comparisons,
                   historical_mismatches=len(mismatch),recovery=recovery,transitions=changes,intervals=intervals)
    if (folder.parent/"validation_metrics.csv").exists():
        with (folder.parent/"validation_metrics.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        peaks = {}
        with (folder.parent/"memory_usage.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for k in ("rss_mib","mps_mib","mps_driver_mib","swap_mib"):
                    if row.get(k):
                        peaks[k] = max(peaks.get(k,0),int(row[k]))
        summary["training"] = dict(options=config["options"],device=config["device"],
            parameters=config["total"],trainable=config["trainable"],epochs=history,
            sampled_peaks=peaks,revision=config["assets"]["revision"])
    summary["languages"] = languages
    save(folder/"summary.json",summary)
    if mismatch:
        save(folder/"baseline_mismatches.json",mismatch)
    lines = ["# Retrospective development comparison","",
             "A uses the original checkpoint and splitter. B changes only the splitter. "
             "C adds fine-tuning at the original threshold. D and E use validation-selected thresholds.",
             "",f"Historical prediction differences from A = {len(mismatch)}. "
             "Any difference needs investigation before attributing gains to training.","",
             "|Arm|Cutoff|F1|Recall|Precision|Exact|FPR|CPU mean ms|Free hits|Long hits|Shared hits|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,s in comparisons.items():
        cut = selection[{"D":"calibrated","E":"conservative"}.get(arm,"original")]
        values = ["%s/%s"%tuple(recovery[arm][k]) for k in ("free_text","long","shared_type")]
        lines.append(f"|{arm}|{cut:g}|{s['f1']:.2%}|{s['recall']:.2%}|{s['precision']:.2%}|"
                     f"{s['request_accuracy']:.2%}|{s['fpr']:.2%}|{s['mean_ms']:.1f}|{'|'.join(values)}|")
    lines.extend(["","## Paired changes in percentage points","",
                  "95% grouped bootstrap intervals use 5,000 draws, seed 42 and 202 fixed groups. "
                  "Negative FPR changes are favorable. The 5% limit applies only to synthetic validation.",""])
    for x in intervals:
        lines.append(f"- {x['pair']} {x['metric']} {100*x['delta']:+.2f} "
                     f"[{100*x['low']:+.2f}, {100*x['high']:+.2f}]")
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


def selected_run(model, run):
    if run:
        return run.expanduser().resolve()
    paths = [p.parent for p in (RUNS/model).glob("run_*/selection.json") if p.parent.name[4:].isdigit()]
    require(paths, f"No completed {model} run. Specify --run-dir for a custom output location.")
    return max(paths,key=lambda x:int(x.name[4:]))


def frozen(run):
    require((run/"selection.json").is_file(), "No frozen selection. Resume training or calibration first.")
    config = read(run/"config.json")
    selection = read(run/"selection.json")
    file = run/"best_checkpoint/weights.pt"
    require(digest(run/"config.json")==selection["config_hash"] and digest(file)==selection["best_sha256"],
            "Changed configuration or best checkpoint")
    require(selection["tokenizer"]==config["options"]["tokenizer"]=="v2",
            "A–E requires a V2 training run")
    require(selection["original"]==config["assets"]["settings"]["threshold"] and selection["validation_fpr"]<=.05,
            "Invalid frozen thresholds")
    path,info = assets(config["assets"]["model"])
    require(info==config["assets"],"Pretrained checkpoint, tokenizer or schema differs from training")
    return config,selection,path,file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--run-dir",type=Path)
    args = parser.parse_args(argv)
    run = selected_run(args.model or "saudi",args.run_dir)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config,selection,path,file = frozen(run)
    model = config["assets"]["model"]
    require(args.model in (None,model),"Wrong model for this run directory")
    settings = config["assets"]["settings"]
    records,archived = development(model)
    folder = run/"evaluation"
    n = 1
    while folder.exists():
        n += 1
        folder = run/f"evaluation_{n:03}"
    folder.mkdir(mode=0o700)
    print("Frozen CPU evaluation",folder,flush=True)
    arms = {}
    for arm in "AB":
        print(f"Running {arm}",flush=True)
        original,base = initialise(path,"original" if arm=="A" else "v2","full")
        arms[arm] = run_arm(base,settings,selection["original"],records)
        del original,base
        gc.collect()
    tuned,base = initialise(path,"v2",config["options"]["training_method"])
    state = load_weights(tuned,file)
    require(state["epoch"]==selection["epoch"] and state["config_hash"]==selection["config_hash"],
            "Wrong selected model")
    del state
    tuned.eval()
    for arm,key in zip("CDE",("original","calibrated","conservative")):
        print(f"Running {arm} at {selection[key]}",flush=True)
        arms[arm] = run_arm(base,settings,selection[key],records)
    summary = export(folder,arms,archived,config,selection)
    require(not summary["historical_mismatches"],
            f"Baseline differs from historical predictions. Inspect {folder}/baseline_mismatches.json before analysis.")
    print("Finished. Summary",folder/"summary.json")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Evaluation failed. {type(exc).__name__}: {exc}")
