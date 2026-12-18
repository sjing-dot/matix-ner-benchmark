"""Paired diagnostics on saved benchmark outputs, without running inference."""
from collections import Counter, defaultdict
from dataclasses import replace
import json

import numpy as np

from evaluation.evaluator import EvaluationResult, InferenceResult, load_dataset, build_report
from evaluation.metrics import aggregate_metrics, score_sample, latency_metrics
from experiments.diagnostics import slices, values, assignments
from experiments.partition import conversation_groups, partition_ids
from experiments.tables import read, table

PAIRS = [("event_date","date"),("event_time","time"),("people","cc"),
         ("place","places"),("place","city")]
TEXT = {"title","subject","content","notes","query","change"}


def replay(folder, rows):
    part = folder.parent.name
    results = {}
    path = folder / "predictions.jsonl"
    if part == "dev" and not path.exists():
        from research_archive import read_archived
        calls = map(json.loads, read_archived(path).splitlines())
    else:
        calls = load_dataset(path)
    for item in calls:
        key = tuple(item.pop("key"))
        row = rows[key]
        call = InferenceResult(**item)
        scores = [score_sample(row["expected"],call.prediction,row["absent"],dataset=key[0],mode=m)
                  for m in ("strict","normalised")]
        results[key] = EvaluationResult(key,row,call,*scores)
    assert results.keys()==partition_ids(part)
    assert build_report(list(results.values()))["overall"] == read(folder/"report.json")["overall"]
    return results


def groups(result):
    row = result.record
    yield result.sample_id[0],None
    yield ("hard" if row["hard"] else "normal"),None
    yield from slices(result)
    for a,b in PAIRS:
        if a in row["to_extract"] and b in row["to_extract"]:
            yield a+"/"+b,[a,b]
    for k in row["to_extract"]:
        t = row["input_types"][k]
        yield "type "+t,[k]
        if t in {"text","title"}:
            yield "field "+(k if k in TEXT else "other"),[k]
        v = values(row["expected"].get(k,[]))
        if k=="floor_area" and len(v)>1:
            yield "multiple floor areas",[k]
        if len(v)>len(set(v)):
            yield "repeated gold string",[k]


def observations(results, grouping=groups):
    by_group = defaultdict(dict)
    slot_groups = set()
    for key,r in results.items():
        slots = defaultdict(list)
        for group,names in grouping(r):
            if names is None:
                by_group[group][key] = r
            else:
                slots[group].extend(names)
        for g,names in slots.items():
            slot_groups.add(g)
            def subset(score):
                return replace(score,slots={k:score.slots[k] for k in names})
            by_group[g][key] = replace(r,normalised=subset(r.normalised),strict=subset(r.strict))
    return by_group,slot_groups


def metrics(items,slot):
    m = aggregate_metrics(r.normalised for r in items.values())
    strict = aggregate_metrics(r.strict for r in items.values())
    stats = {k:m[k] for k in ("tp","fp","fn","micro_precision","micro_recall","micro_f1",
                              "exact_slot_accuracy","absent_slot_fpr","missing_slot_rate",
                              "incorrect_value_rate","unrequested_slot_count","unexpected_slot_count",
                              "observed_absent_slot_count","expected_slot_count")}
    stats.update({"strict_"+k:strict["micro_"+k] for k in ("precision","recall","f1")})
    stats["turns"] = len(items)
    stats["gold"] = m["tp"]+m["fn"]
    stats["slots"] = sum(len(r.normalised.slots) for r in items.values())
    if not slot:
        populated = [r.normalised for r in items.values() if not r.normalised.expected_empty]
        stats["exact_nonempty"] = aggregate_metrics(populated)["sample_exact_match_accuracy"]
        for k in ("sample_exact_match_accuracy","false_empty_prediction_rate",
                  "correct_empty_prediction_rate","inference_failure_rate","expected_empty_sample_count"):
            stats[k] = m[k]
        stats.update(latency_metrics([r.inference.latency_ms for r in items.values() if not r.normalised.failed]))
    return stats


def bootstrap(a,b,owners):
    """Resample complete paired clusters and pool TP/FP/FN within each replicate."""
    assert a.keys()==b.keys()
    counts = defaultdict(lambda:np.zeros((2,3),dtype=int))
    for key in a:
        for i,run in enumerate((a,b)):
            for slot in run[key].normalised.slots.values():
                counts[owners[key]][i] += (slot.tp,slot.fp,slot.fn)
    n = len(counts)
    if n<2:
        return n,None,None
    weights = np.random.default_rng(42).multinomial(n,[1/n]*n,size=5000)
    pooled = (weights @ np.array(list(counts.values())).reshape(n,6)).reshape(-1,2,3)
    denom = pooled.sum(axis=2)+pooled[:,:,0]
    valid = (denom>0).all(axis=1)
    if not valid.any():
        return n,None,None
    f1 = 2*pooled[valid,:,0]/denom[valid]
    return n,*np.percentile(f1[:,1]-f1[:,0],[2.5,97.5])


def compare(a,b,rows):
    owners = {k:g for g,keys in conversation_groups(rows).items() for k in keys}
    old,slots = observations(a)
    new,_ = observations(b)
    output = {}
    for g,items in old.items():
        n,lo,hi = bootstrap(items,new[g],owners)
        output[g] = (metrics(items,g in slots),metrics(new[g],g in slots),n,lo,hi)
    return output


def error_table(a,b,names):
    """Net gains and losses within each slot retain duplicate multiplicity."""
    counts = Counter()
    examples = {}
    for key,r in a.items():
        s = b[key]
        x,y = r.normalised,s.normalised
        status = ("both exact" if x.exact_match else "only second") if y.exact_match else (
            "only first" if x.exact_match else "neither exact")
        counts[status] += 1
        examples.setdefault(status,key)
        for k in x.slots.keys() | y.slots.keys():
            first,second = x.slots.get(k),y.slots.get(k)
            for metric,label in (("tp","recovered"),("fp","added FP")):
                diff = getattr(second,metric,0)-getattr(first,metric,0)
                if diff>0:
                    counts[label]+=diff
                    examples.setdefault(label,key)
        if len(list(assignments(s)))<len(list(assignments(r))) and any(
                s.normalised.slots[k].tp>v.tp for k,v in x.slots.items() if k in y.slots):
            counts["role gain"]+=1
            examples.setdefault("role gain",key)
        if any(v.tp> s.strict.slots[k].tp for k,v in r.strict.slots.items() if k in s.strict.slots):
            counts["strict loss"]+=1
            examples.setdefault("strict loss",key)
    def cell(value):
        return "`"+json.dumps(value,ensure_ascii=False)+"`"
    lines = []
    for label,key in examples.items():
        row = a[key].record
        lines.append([label,"/".join(key),cell(row["message"]),cell(row["to_extract"]),
                      cell(row["expected"]),cell(a[key].inference.prediction),cell(b[key].inference.prediction)])
    return counts,table(["Class","ID","Message","Slots","Gold",*names],lines)
