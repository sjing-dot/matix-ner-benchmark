"""Score frozen groups or a new local training run on development only."""
import argparse
from collections import Counter
import gc
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from evaluation.development import development
from evaluation.error_analysis import values as vals
from evaluation.metrics import aggregate_metrics, normalise_value, values_match
from evaluation.runner import export, measure, output_folder, write_csv
from training.finetuning import (ROOT, Adapter, assets, digest, initialise, load_weights,
                                 read, require)


def frozen(run):
    require((run/"selection.json").is_file(), "Missing frozen threshold selection")
    if run.parent == ROOT / "checkpoints":
        checks = read(run.parent / "checksums.json")
        require(digest(run / "selection.json") == checks.get(run.name),
                "Frozen threshold selection changed")
    cfg, choice = read(run/"config.json"), read(run/"selection.json")
    path = run/choice["weights"]
    require(digest(run/"config.json")==choice["config_hash"] and digest(path)==choice["sha256"],
            "Frozen weight or configuration hash mismatch")
    return cfg,choice,path


def restore(run):
    cfg, choice, path = frozen(run)
    source, meta = assets(cfg["assets"]["model"])
    require(meta["hashes"]==cfg["assets"]["hashes"] and meta["revision"]==cfg["assets"]["revision"]
            and meta["splitter_hash"]==cfg["assets"]["splitter_hash"], "Pretrained assets changed")
    opts = cfg["options"]
    model, base = initialise(source, opts["tokenizer"], opts["training_method"])
    state = load_weights(model,path)
    epoch = state["epoch"] if "epoch" in state else state["progress"]["epoch"]-1
    require(epoch==choice["epoch"] and state["config_hash"]==choice["config_hash"],
            "Checkpoint epoch or run mismatch")
    if "group" in choice:
        require(choice["group"]==run.name and epoch==5 and choice["step"]==925
                and cfg["assets"]["settings"]["labels"]==choice["schema"],"Unexpected controlled group")
    model.eval()
    return base, cfg, choice


def aligned(gold, pred, dataset, slot):
    """Return witnesses for the same ordered augmenting paths as metrics._match_count."""
    edges = [[j for j,p in enumerate(pred) if values_match(g,p,slot_name=slot,dataset=dataset,
                                                           mode="normalised")] for g in gold]
    owner = {}
    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or visit(owner[j], seen):
                owner[j] = i
                return True
        return False
    for i in range(len(edges)):
        visit(i, set())
    return {i:j for j,i in owner.items()}


def witnesses(result):
    hits, errors = set(), Counter()
    row = result.record
    for k in result.normalised.slots:
        gold = vals(row["expected"].get(k))
        pred = vals((result.inference.prediction or {}).get(k))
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
        pooled = np.zeros((len(keys),15))
        for x in results:
            row = x.record
            m = aggregate_metrics([x.normalised])
            free=free_n=0
            for k,z in x.normalised.slots.items():
                if row["input_types"].get(k) in ("text","title"):
                    free+=z.tp
                    free_n+=z.tp+z.fn
            pooled[index[row["group"]]] += [
                m["tp"],m["fp"],m["fn"],x.normalised.exact_match,1,m["unexpected_slot_count"],
                m["observed_absent_slot_count"],free,free_n,m["correct_populated_slot_count"],
                m["populated_slot_count"],m["correct_absent_slot_count"],m["absent_slot_count"],
                m["correct_nonempty_request_count"],m["nonempty_request_count"]]
        return pooled
    def rates(t):
        tp,fp,fn,correct,n,extra,observed,free,count,hits,pop,empty,absent,ok,nonempty = t.T
        with np.errstate(divide="ignore",invalid="ignore"):
            return np.array([2*tp/(2*tp+fp+fn),tp/(tp+fn),correct/n,extra/observed,free/count,
                             (hits+empty)/(pop+absent),hits/pop,empty/absent,ok/nonempty])
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(keys), np.full(len(keys),1/len(keys)),size=reps)
    a,b = totals(left),totals(right)
    changes = rates(draws@b)-rates(draws@a)
    point = rates(b.sum(axis=0))-rates(a.sum(axis=0))
    for metric,v,d in zip(("f1","recall","request_accuracy","fpr","free_text_recall",
                           "all_slot_accuracy","populated_slot_accuracy","absent_slot_accuracy",
                           "nonempty_request_exact_accuracy"),point,changes):
        finite = d[np.isfinite(d)]
        if len(finite):
            low,high = np.percentile(finite,[2.5,97.5])
            yield dict(metric=metric,delta=float(v),low=float(low),high=float(high),
                       groups=len(keys),replicates=reps,valid=len(finite))


def compare(runs, policies, folder):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    records = development()
    rows, paired, changes = [], [], []
    groups = {policy:{} for policy in policies}
    for run in runs:
        base, cfg, choice = restore(run)
        settings = cfg["assets"]["settings"]
        cache = {}
        for policy in policies:
            cut = choice[policy]
            if cut not in cache:
                cache[cut] = measure(Adapter(base,settings,cut), records)
            results = cache[cut]
            groups[policy][run.name] = results
            info = dict(group=run.name,model=cfg["assets"]["model"],schema=settings["labels"],
                        epoch=choice["epoch"],policy=policy,threshold=cut)
            scores = export(folder/(run.name+"-"+policy),run.name,results,info)
            rows.append(dict(**info,**scores))
        del base
        gc.collect()
    write_csv(folder/"comparison.csv",rows)
    for policy, cells in groups.items():
        for left,right in combinations(cells,2):
            info = dict(policy=policy,reference=left,comparison=right)
            pair = cells[left], cells[right]
            changes.append(dict(**info,**transitions(*pair)))
            paired.extend(dict(**info,**ci) for ci in bootstrap(*pair))
    if paired:
        write_csv(folder/"intervals.csv",paired)
        write_csv(folder/"transitions.csv",changes)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--group", choices=[*"ABCD","all"])
    source.add_argument("--run-dir",type=Path)
    parser.add_argument("--policy",choices=["fixed","calibrated","both"],default="both")
    args = parser.parse_args()
    runs = ([args.run_dir.resolve()] if args.run_dir else
            [ROOT/"checkpoints"/k for k in ("ABCD" if args.group=="all" else args.group)])
    policies = ("fixed","calibrated") if args.policy=="both" else (args.policy,)
    folder = output_folder("comparison")
    print("Development outputs",folder,flush=True)
    compare(runs, policies, folder)
