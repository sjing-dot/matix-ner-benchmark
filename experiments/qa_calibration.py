"""Development-only QA calibration. Run python -B -m experiments.qa_calibration.

Uses persisted outputs, never imports model adapters or opens original datasets.
"""
import csv
import hashlib
import json
import math
import random
import re
import statistics as st
from collections import Counter, defaultdict
from dataclasses import replace
from html import escape
from itertools import groupby, islice
from pathlib import Path

import numpy as np

from evaluation.evaluator import (EvaluationResult, InferenceResult, build_report,
                                  load_dataset)
from evaluation.metrics import aggregate_metrics, score_sample, score_slot

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE = RESULTS / "extractive_qa_baseline"
OUT = RESULTS / "extractive_qa_calibration"
SEED = 42
MODES = ("strict", "normalised")
LANGS = ("en", "ar", "mixed")
# Development schema from the Experiment 1 inventory. Check against the archived
# strict and normalised type breakdowns before fitting any thresholds.
TYPES = {
    "text": "action assistant_name change content department event focus job_title kind location note notes scope sections state status subject text thread topic value",
    "title": "title", "count": "branch_count count top_n within_days",
    "date": "date date_to event_date until", "time": "event_time time",
    "duration": "duration minutes_before shift", "list<person>": "cc people team",
    "person": "manager person", "profile_field": "field", "category": "business_type",
    "list<brand>": "brands", "area_m2": "floor_area", "location": "place",
    "list<location>": "places", "list<money_figure>": "figures", "distance": "radius",
    "datetime": "send_at", "time_range": "time_window",
}
TYPE = {slot: t for t, names in TYPES.items() for slot in names.split()}
for slot in "brand city criteria due each_meeting file_ref job_action person_role priority property_type recurrence".split():
    TYPE[slot] = slot


def read(path):
    return json.loads(path.read_text())


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def export(name, rows):
    with (OUT/(name+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def key(item):
    return tuple(item["key"])


def trim(text, start, end):
    assert end-start == len(text) and text.strip()
    return text.strip(), start+len(text)-len(text.lstrip()), end-len(text)+len(text.rstrip())


def candidate(x, clean=False):
    text = trim(x["answer"],x["start"],x["end"])[0] if clean else x["answer"]
    return [text] if x["type"].startswith("list<") else text


def decide(x, scenario="A", threshold=0):
    if scenario in ("B","D") and x["expected"] is None:
        return False
    if scenario in ("C","D") and x["expected"] is not None:
        return True
    return scenario=="E" or x["margin"] > threshold


def reconstruct(rows, scenario="A", threshold=0, clean=False):
    return {k:{x["slot"]:candidate(x,clean) for x in r["items"]
               if decide(x,scenario,threshold)} for k,r in rows.items()}


def score(k, r, pred, mode):
    return score_sample(r["expected"],pred,r["absent"],dataset=k[0],mode=mode)


def scored(rows, predictions):
    return {k:tuple(score(k,r,predictions[k],m) for m in MODES) for k,r in rows.items()}


def summary(scores):
    strict, normal = zip(*scores.values())
    s, m = aggregate_metrics(strict), aggregate_metrics(normal)
    n = len(normal)-m["expected_empty_sample_count"]
    hits = m["exact_sample_count"]-m["correct_empty_sample_count"]
    return dict(**m, strict_micro_f1=s["micro_f1"], strict_em=s["sample_exact_match_accuracy"],
                strict_exact=s["exact_sample_count"], strict_tp=s["tp"], nonempty=n,
                nonempty_exact_count=hits, nonempty_em=hits/n if n else None,
                returned=m["tp"]+m["fp"])


def load_development():
    calls = {key(p):InferenceResult(**{z:v for z,v in p.items() if z!="key"})
             for p in load_dataset(BASE/"predictions.jsonl")}
    assert len(calls)==273
    # The first block is exactly one saved development run. Never consume later blocks.
    with (RESULTS/"replacement_analysis/request_classification.csv").open() as f:
        meta = list(islice(csv.DictReader(f),len(calls)))
    assert all(x["split"]=="dev" and x["model"]=="v2.1" and x["family"]=="best" for x in meta)
    rows = {}
    for x in meta:
        k = x["dataset"],x["sample_id"]
        rows[k] = dict(items=[], input_types={}, expected={}, absent=[], language=x["language"],
                       file=x["file"],agent=x["agent"],hard=x["difficulty"]=="hard",kind="unavailable")
        if x["conversation"]=="chained":
            rows[k]["chain"] = x["file"]
    assert rows.keys()==calls.keys()
    for x in load_dataset(BASE/"diagnostics.jsonl"):
        k,z = key(x),x["slot"]
        r = rows[k]
        assert z not in r["input_types"]
        t = ("text" if r["file"]=="11_email_ask" else "title") if z=="query" else TYPE[z]
        r["input_types"][z] = t
        x.update(type=t,language=r["language"])
        if x["expected"] is None:
            r["absent"].append(z)
        else:
            r["expected"][z] = x["expected"]
        assert x["end"]-x["start"]==len(x["answer"]) and x["start"]>=0
        assert x["answer_score"]==x["start_logit"]+x["end_logit"]
        assert x["null_score"]==x["null_start"]+x["null_end"]
        assert x["margin"]==x["answer_score"]-x["null_score"] and math.isfinite(x["margin"])
        r["items"].append(x)
    pred = reconstruct(rows)
    results = []
    for k,r in rows.items():
        assert pred[k]==calls[k].prediction
        s,n = [score(k,r,pred[k],m) for m in MODES]
        for x in r["items"]:
            z = x["slot"]
            assert x["prediction"]==pred[k].get(z)
            assert (s.slots[z].status,n.slots[z].status)==(x["strict"],x["status"])
            assert (n.slots[z].tp,n.slots[z].fp,n.slots[z].fn)==(x["tp"],x["fp"],x["fn"])
        results.append(EvaluationResult(k,r,calls[k],s,n))
    report = build_report(results)
    saved = read(BASE/"report.json")
    assert saved["overall"]==report["overall"]
    for dim in saved["breakdowns"]:
        if dim!="kind":
            assert saved["breakdowns"][dim]==report["breakdowns"][dim],dim
    assert sum(len(r["items"]) for r in rows.values())==1262
    return rows


def all_items(rows):
    return [x for r in rows.values() for x in r["items"]]

def family(x):
    t = x["type"]
    if x["slot"] in {"content","change","text","notes","action"}:
        return "long-form"
    if t.startswith("list<"):
        return "list"
    if t in {"text","title"}:
        return "free"
    if t in {"location","city","person","brand"}:
        return "entity"
    if t in {"date","time","datetime","due","duration","time_range","recurrence"}:
        return "temporal"
    if t in {"count","distance","area_m2"}:
        return "numeric"
    return "other"


def enrich(rows):
    for r in rows.values():
        counts = Counter(r["input_types"].values())
        for x in r["items"]:
            x["category"] = family(x)
            x["sharing"] = "shared" if counts[x["type"]]>1 else "distinct"
            x["category_shared"] = "shared" if x["sharing"]=="shared" else x["category"]
            x["en_ar"] = x["language"]
            x["global"] = "all"
            x["forced"] = score_slot(x["expected"],candidate(x),slot_name=x["slot"],
                                     dataset=key(x)[0],mode="normalised")


def sweep(rows):
    # Change only affected requests, then pool through the original scorer.
    items = all_items(rows)
    pred = reconstruct(rows,"E")
    state = scored(rows,pred)
    cuts = defaultdict(list)
    for x in items:
        cuts[x["margin"]].append(x)
    cuts[0.0]
    cuts[math.nextafter(min(cuts), -math.inf)]
    result = []
    for t in sorted(cuts):
        for x in cuts[t]:
            k = key(x)
            del pred[k][x["slot"]]
        for k in {key(x) for x in cuts[t]}:
            state[k] = tuple(score(k,rows[k],pred[k],m) for m in MODES)
        result.append(dict(threshold=t,**summary(state)))
    return result


def limit(n,budget):
    return n*budget//100


def choose(points, objective="micro_f1", budget=100):
    allowed = (p for p in points if p["unexpected_slot_count"]<=limit(p["observed_absent_slot_count"],budget))
    return max(allowed,key=lambda p:(p[objective],p["micro_f1"],-p["unexpected_slot_count"],p["threshold"]))


def fit_one(items, budget):
    # Single-candidate TP/FP/FN from score_slot. F1 denominator is gold + returned.
    ordered = sorted(items,key=lambda x:x["margin"])
    hits = sum(x["forced"].tp for x in items)
    gold = sum(x["forced"].tp+x["forced"].fn for x in items)
    absent = sum(x["expected"] is None for x in items)
    fp,returned = absent,len(items)
    cuts = defaultdict(list)
    for x in ordered:
        cuts[x["margin"]].append(x)
    cuts[0.0]
    cuts[math.nextafter(min(cuts),-math.inf)]
    best = None
    for t in sorted(cuts):
        for x in cuts[t]:
            hits -= x["forced"].tp
            fp -= x["expected"] is None
            returned -= 1
        if fp<=limit(absent,budget):
            rank = (2*hits/(gold+returned),-fp,t)
            if best is None or rank>best:
                best = rank
    return best[-1]


def threshold_for(x, model):
    return model["local"].get(x[model["dimension"]],model["global"])


def fit(rows, dimension, budget=100):
    items = all_items(rows)
    model = {"dimension":dimension,"budget":budget,"local":{},"support":{},
             "global":fit_one(items,budget)}
    if dimension=="global":
        return model
    groups = defaultdict(list)
    for x in items:
        groups[x[dimension]].append(x)
    for name,group in sorted(groups.items()):
        n = sum(x["expected"] is not None for x in group)
        model["support"][name] = [n,len(group)-n]
        if min(n,len(group)-n)>=15 and not (dimension=="en_ar" and name=="mixed"):
            model["local"][name] = fit_one(group,budget)
    negatives = [x for x in items if x["expected"] is None]
    if sum(x["margin"]>threshold_for(x,model) for x in negatives)>limit(len(negatives),budget):
        model["local"].clear()
        model["reverted"] = True
    return model


def apply_model(rows, model):
    return {k:{x["slot"]:candidate(x) for x in r["items"] if x["margin"]>threshold_for(x,model)}
            for k,r in rows.items()}


def cluster(k,r):
    # No chain identifiers in the development archive. Co-group all chained
    # requests of each source file, including any distinct chains in that file.
    return (k[0], r["file"] if "chain" in r else k[1])


def folds(rows):
    groups = defaultdict(list)
    for k,r in rows.items():
        groups[cluster(k,r)].append(k)
    rng = random.Random(SEED)
    blocks = list(groups.values())
    rng.shuffle(blocks)
    sizes = [0]*5
    assignment = {}
    for block in sorted(blocks,key=len,reverse=True):
        i = sizes.index(min(sizes))
        sizes[i] += len(block)
        assignment.update(dict.fromkeys(block,i))
    return assignment


def split(rows,assignment,i):
    train = {k:r for k,r in rows.items() if assignment[k]!=i}
    valid = {k:r for k,r in rows.items() if assignment[k]==i}
    assert {cluster(k,r) for k,r in train.items()}.isdisjoint(cluster(k,r) for k,r in valid.items())
    return train,valid


STRATEGIES = ("global","en_ar","language","category","sharing","category_shared","slot")


def cross_validate(rows):
    assignment = folds(rows)
    configs, preds, cv = {},{},[]
    for name in ["zero",*STRATEGIES,*[d+"_5" for d in STRATEGIES]]:
        dimension = name.removesuffix("_5")
        budget = 5 if name.endswith("_5") else 100
        configs[name] = {}
        pooled = {}
        for i in [0,1,2,3,4,None]:
            train,valid = (rows,rows) if i is None else split(rows,assignment,i)
            model = fit(train,dimension,budget) if name!="zero" else None
            tag = "apparent" if i is None else str(i+1)
            configs[name][tag] = model
            out = apply_model(valid,model) if model else reconstruct(valid)
            if i is None:
                preds["apparent "+name] = out
            else:
                assert not pooled.keys() & out.keys()
                pooled.update(out)
                cv.append(dict(strategy=name,fold=tag,**summary(scored(valid,out))))
        assert pooled.keys()==rows.keys()
        preds["OOF "+name] = pooled
        cv.append(dict(strategy=name,fold="pooled",**summary(scored(rows,pooled))))
    return assignment,configs,preds,cv


def trim_diagnostic(rows):
    changes = []
    for x in all_items(rows):
        if x["margin"]<=0:
            continue
        new,i,j = trim(x["answer"],x["start"],x["end"])
        assert x["answer"][i-x["start"]:j-x["start"]]==new
        changes.append(dict(key=key(x),slot=x["slot"],start=i,end=j,answer=new,
                            changed=x["answer"]!=new))
    return changes

def curves(a,b):
    # Positive and negative margins. Group ties before updating precision.
    ordered = sorted([(v,1) for v in a]+[(v,0) for v in b], reverse=True)
    tp = fp = auc = ap = 0
    roc = [(0,0)]
    for _,group in groupby(ordered,lambda t:t[0]):
        items = list(group)
        pos = sum(y for _,y in items)
        neg = len(items)-pos
        auc += (tp+pos/2)*neg
        tp += pos
        fp += neg
        ap += pos*tp/(tp+fp)
        roc.append((fp/len(b),tp/len(a)))
    ca,cb = (Counter(math.floor(v) for v in s) for s in (a,b))
    overlap = sum(min(ca[i]/len(a),cb[i]/len(b)) for i in ca)
    return dict(positive=len(a),negative=len(b),auc=auc/(len(a)*len(b)),ap=ap/len(a),
                overlap=overlap,fp_zero=sum(v>0 for v in b),fn_zero=sum(v<=0 for v in a)),roc


def separability(rows):
    sets = defaultdict(list)
    for x in all_items(rows):
        present = x["expected"] is not None
        exact = x["forced"].status=="exact"
        for label in (["present" if present else "absent",
                       "exact candidate" if exact else "nonexact anywhere",
                       "any hit" if x["forced"].tp else "no hit anywhere"]):
            sets[label].append(x["margin"])
        if present and not exact:
            sets["inexact populated"].append(x["margin"])
        if x["margin"]>0:
            sets["returned exact" if exact else "returned wrong"].append(x["margin"])
        sets["baseline "+x["status"]].append(x["margin"])
    stats = []
    for name,vs in sets.items():
        stats.append(dict(group=name,n=len(vs),mean=st.mean(vs),sd=st.pstdev(vs),minimum=min(vs),
                          **{f"p{p}":float(np.percentile(vs,p)) for p in (5,25,50,75,95)},maximum=max(vs)))
    comparisons = {}
    rocs = {}
    for name,a,b in [("Presence","present","absent"),("Correct if present","exact candidate","inexact populated"),
                     ("Correct vs absent","exact candidate","absent"),("Returned correctness","returned exact","returned wrong"),
                     ("Correct across all","exact candidate","nonexact anywhere"),("Any hit","any hit","no hit anywhere")]:
        comparisons[name],rocs[name] = curves(sets[a],sets[b])
    return stats,comparisons,rocs,sets


def bootstrap(rows,runs):
    groups = sorted({cluster(k,r) for k,r in rows.items()})
    index = {g:i for i,g in enumerate(groups)}
    rng = np.random.default_rng(SEED)
    n = len(groups)
    w = rng.multinomial(n,[1/n]*n,size=5000)
    estimates = {}
    for name in ["zero",*STRATEGIES,*[s+"_5" for s in STRATEGIES]]:
        counts = np.zeros((n,8))
        for k,(_,s) in runs["OOF "+name].items():
            slots = list(s.slots.values())
            counts[index[cluster(k,rows[k])]] += [sum(x.tp for x in slots),sum(x.fp+x.fn for x in slots),
                s.exact_match,1,sum(x.status=="unexpected" for x in slots),len(rows[k]["absent"]),
                s.exact_match and not s.expected_empty,not s.expected_empty]
        tp,errors,solved,total,unexpected,absent,hits,ne = (w@counts).T
        estimates[name] = dict(f1=2*tp/(2*tp+errors),em=solved/total,fpr=unexpected/absent,nonempty=hits/ne)
    output = []
    for name,m in estimates.items():
        for stat,v in m.items():
            for ref in ("absolute","zero","global_5" if name.endswith("_5") else "global"):
                diff = v if ref=="absolute" else v-estimates[ref][stat]
                lo,hi = np.quantile(diff,[.025,.975])
                output.append(dict(strategy=name,metric=stat,reference=ref,low=lo,high=hi))
    return output


def field_groups(rows):
    buckets = defaultdict(list)
    for k,r in rows.items():
        for x in r["items"]:
            z,t = x["slot"],x["type"]
            names = ["all",k[0],r["language"],"slot/"+z,"type/"+t,"category/"+x["category"],
                     "free" if t in {"text","title"} else "structured"]
            if x["sharing"]=="shared":
                names.append("shared")
            if z=="content":
                names.append("content")
            v = x["expected"]
            if isinstance(v,list) and len(v)>1:
                names.append("multiple")
            if v and any(len(re.findall(r"\w+(?:[-_]\w+)*|\S",a))>5 for a in (v if isinstance(v,list) else [v])):
                names.append("long")
            for g in names:
                buckets[g].append((k,z))
    return buckets


def solved(scores):
    return {k for k,(_,n) in scores.items() if n.exact_match}


def subset_metrics(scores, pairs):
    names = defaultdict(list)
    for k,z in pairs:
        names[k].append(z)
    part = {}
    for k,zs in names.items():
        part[k] = tuple(replace(s,slots={z:s.slots[z] for z in zs},
            expected_empty=all(s.slots[z].status in {"unexpected","correct_absence"} for z in zs),
            predicted_empty=all(s.slots[z].status in {"missing","correct_absence"} for z in zs),
            exact_match=all(s.slots[z].status in {"exact","correct_absence"} for z in zs))
            for s in scores[k])
    return summary(part)


def capability_rows(runs,buckets):
    output = []
    ref = runs["A"]
    for group in ("long","content","free","shared","ar","multiple","structured"):
        pairs = buckets[group]
        keys = {k for k,_ in pairs}
        base = subset_metrics(ref,pairs)
        original = solved(ref)&keys
        for name,scores in runs.items():
            m = subset_metrics(scores,pairs)
            changes = Counter()
            for k,z in pairs:
                a,b = (run[k][1].slots[z] for run in (ref,scores))
                changes["gained"] += max(0,b.tp-a.tp)
                changes["lost"] += max(0,a.tp-b.tp)
                changes["suppressed"] += a.tp+a.fp>0 and b.tp+b.fp==0
            now = solved(scores)&keys
            output.append(dict(strategy=name,group=group,turns=len(keys),gold=m["tp"]+m["fn"],
                tp=m["tp"],retained=base["tp"]-changes["lost"],**changes,precision=m["micro_precision"],
                recall=m["micro_recall"],f1=m["micro_f1"],precision_delta=m["micro_precision"]-base["micro_precision"],
                recall_delta=m["micro_recall"]-base["micro_recall"],solved=len(now),new_turns=len(now-original),
                lost_turns=len(original-now)))
    return output


NER = {"v2.1":("study","readable_english_off_D_0.50","simple_english_off_A_0.25"),
       "Multi":("gliner2_study","entity_simple_english_off_flat_0.50","structured_descriptive_english_aware_flat_0.60"),
       "Saudi":("saudi_study","entity_simple_english_off_flat_0.50","structured_readable_english_off_flat_0.65_digits"),
       "X":("gliner_x_study","simple_english_off_A_0.50","hybrid_english_off_A_0.55")}


def ner_scores(rows):
    result = {}
    for name,(folder,baseline,best) in NER.items():
        for family,path in [("fixed",baseline),("best",best)]:
            directory = RESULTS/folder/"dev"/path
            pred = {key(x):x["prediction"] for x in load_dataset(directory/"predictions.jsonl")}
            assert rows.keys()==pred.keys()
            values = scored(rows,pred)
            saved = read(directory/"report.json")["overall"]
            for mode,obs in zip(MODES,zip(*values.values())):
                assert aggregate_metrics(obs)==saved[mode]
            result[name+" "+family] = values
    return result

def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def frac(n,d):
    return f"{n}/{d} ({pct(n/d if d else None)})"


def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def write(name,*blocks):
    (OUT/(name+".md")).write_text("\n\n".join(blocks)+"\n")


def performance(pairs):
    return table(["Run","P","R","F1","Strict F1","EM","Non-empty EM","Slot exact","Absent FPR","False empty"],
        [[name,pct(x["micro_precision"]),pct(x["micro_recall"]),pct(x["micro_f1"]),pct(x["strict_micro_f1"]),
          frac(x["exact_sample_count"],x["sample_count"]),frac(x["nonempty_exact_count"],x["nonempty"]),
          frac(x["exact_slot_count"],x["expected_slot_count"]),frac(x["unexpected_slot_count"],x["observed_absent_slot_count"]),
          frac(x["false_empty_sample_count"],x["nonempty"])] for name,x in pairs])


def plot(file,title,xlabel,series,xrange=(0,1),bars=False,ymax=1):
    colors = ["#007676","#be4b20","#4057a6","#8b3a76","#636b27","#71451e"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="565">',
           '<rect width="100%" height="100%" fill="#fafcff"/>']
    def label(x,y,t,size=14,c="#173249"):
        svg.append(f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}" fill="{c}">{escape(t)}</text>')
    label(25,32,title,22)
    for j in range(6):
        y = 450-j*66
        svg.append(f'<path d="M72 {y} H962" stroke="#d8e2eb"/>')
        label(18,y+4,f"{20*j*ymax:g}%")
        if not bars:
            label(62+j*178,475,f"{xrange[0]+(xrange[1]-xrange[0])*j/5:.2f}")
    label(330,540,xlabel,16)
    for i,(name,points) in enumerate(series.items()):
        c = colors[i]
        label(70+300*(i%3),68+23*(i//3),name,15,c)
        if bars:
            w = 890/len(points)
            for j,(text,value) in enumerate(points):
                x = 72+j*w+10+i*w*.39
                y = 450-value*330
                svg.append(f'<rect x="{x}" y="{y}" width="{w*.36}" height="{450-y}" fill="{c}"/>')
                label(x,y-5,f"{value*100:.1f}",12,c)
                if not i:
                    label(x,475,text,12)
        else:
            coords = " ".join(f"{72+890*(x-xrange[0])/(xrange[1]-xrange[0]):.2f},{450-330*y/ymax:.2f}" for x,y in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="2"/>')
    (OUT/(file+".svg")).write_text("\n".join(svg+["</svg>"]))


def charts(points,langs,rocs,sets,stats):
    for file,title,y,x in [
        ("f1_threshold","Normalised F1","micro_f1","threshold"),
        ("exact_threshold","Request exact match","sample_exact_match_accuracy","threshold"),
        ("fpr_threshold","Absent-slot false positive rate","absent_slot_fpr","threshold"),
        ("pr","Value precision","micro_precision","micro_recall"),
        ("f1_fpr","Normalised F1","micro_f1","absent_slot_fpr")]:
        plot(file,title+" · 273 development requests",{"threshold":"Answer minus null cutoff",
            "micro_recall":"Value recall (fraction)","absent_slot_fpr":"Absent FPR (fraction)"}[x],
            {title:[(p[x],p[y]) for p in points]},(-21,21) if x=="threshold" else (0,1))
    plot("language","Language behaviour · normalised F1","Answer minus null cutoff",
         {l+" · "+str(ps[0]["sample_count"]):[(p["threshold"],p["micro_f1"]) for p in ps]
          for l,ps in langs.items()},(-21,21))
    plot("roc","Margin rankings · true positive rate","False positive rate (fraction)",rocs)
    lines = {}
    for name in ("exact candidate","inexact populated","absent"):
        vs = sets[name]
        hist = Counter(math.floor(v) for v in vs)
        lines[f"{name} · {len(vs)}"] = [(i+.5,hist[i]/len(vs)) for i in range(-20,20)]
    peak = max(v for points in lines.values() for _,v in points)
    plot("margins","Share of class per logit bin · 1,262 fields","Margin (one-logit bins)",lines,(-20,20),
         ymax=math.ceil(peak*20)/20)
    for file,names in [
        ("oracle",dict(A="Zero",B="Reject absent¹",C="Force gold¹",D="Presence¹",E="All",
                       **{"OOF global":"Global CV","OOF sharing":"Sharing CV","OOF category_5":"Category 5 CV"})),
        ("ner",{"v2.1 best":"GLiNER","Multi best":"Multi","Saudi best":"Saudi","X best":"X",
                "A":"QA zero","OOF sharing":"Sharing CV","OOF category_5":"Category 5 CV","D":"Oracle¹"})]:
        plot(file,"Development · 273 requests","¹ Requires gold presence. CV uses pooled out-of-fold answers.",
             {title:[(label,stats[n][metric]) for n,label in names.items()] for title,metric in
              [("Normalised F1","micro_f1"),("Request exact","sample_exact_match_accuracy")]},bars=True)


def main():
    rows = load_development()
    print("Baseline predictions, counts, both score modes and latency reconciled",flush=True)
    enrich(rows)
    points = sweep(rows)
    langs = {l:sweep({k:r for k,r in rows.items() if r["language"]==l}) for l in LANGS}
    budgets = [1,2,5,10,15,20,25,30,100]
    objectives = ["micro_f1","sample_exact_match_accuracy","nonempty_em","micro_recall"]
    picks = {str(b):{obj:choose(points,obj,b) for obj in objectives} for b in budgets}
    assign,configs,preds,cv = cross_validate(rows)
    preds.update({n:reconstruct(rows,n) for n in "ABCDE"})
    preds["trim"] = reconstruct(rows,clean=True)
    for b in ("100","5"):
        for obj,p in picks[b].items():
            preds[f"global {b} {obj}"] = reconstruct(rows,threshold=p["threshold"])
    runs = {n:scored(rows,p) for n,p in preds.items()}
    stats = {n:summary(s) for n,s in runs.items()}
    assert stats["A"]==stats["OOF zero"]==stats["apparent zero"]
    for name,idx in (("E",0),("A",next(i for i,p in enumerate(points) if p["threshold"]==0))):
        assert all(points[idx][k]==v for k,v in stats[name].items())
    assert points[-1]["returned"]==0
    assert stats["apparent global"]==stats["global 100 micro_f1"]
    assert stats["apparent global_5"]==stats["global 5 micro_f1"]
    for b in budgets:
        for p in picks[str(b)].values():
            check = summary(scored(rows,reconstruct(rows,threshold=p["threshold"])))
            assert all(check[k]==p[k] for k in check)
    best = max(("OOF "+s for s in STRATEGIES),key=lambda n:stats[n]["micro_f1"])
    safe = max(("OOF "+s+"_5" for s in STRATEGIES if stats["OOF "+s+"_5"]["absent_slot_fpr"]<=.05),
               key=lambda n:stats[n]["micro_f1"])
    buckets = field_groups(rows)
    ner = ner_scores(rows)
    stats.update({n:summary(s) for n,s in ner.items()})
    oracle = [dict(group=g,scenario=n,**(stats[n] if g=="all" else subset_metrics(runs[n],pairs)))
              for g,pairs in buckets.items() for n in "ABCDE"]
    caps = capability_rows(runs,buckets)
    boot = bootstrap(rows,runs)
    distribution,separation,rocs,sets = separability(rows)
    changes = trim_diagnostic(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    save("baseline_audit.json",dict(reconciled=True,requests=len(rows),diagnostics=len(all_items(rows)),
        baseline_hashes={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in
                         ("diagnostics.jsonl","predictions.jsonl","report.json","questions.json","configuration.json")},
        unavailable=["per-request kind","individual chain IDs","full messages"]))
    export("schema_groups",[dict(strategy=n,group=g,**subset_metrics(run,pairs))
        for n,run in runs.items() if n in ("A","OOF category","OOF category_5","OOF sharing","OOF global")
        for g,pairs in buckets.items() if g.startswith("category/") or g=="shared"])
    export("summary",[dict(strategy=n,**s) for n,s in stats.items()])
    export("thresholds",points)
    export("budgets",[dict(budget=b,objective=z,**p) for b,d in picks.items() for z,p in d.items()])
    export("oracle",oracle)
    export("cross_validation",cv)
    export("capabilities",caps)
    export("bootstrap",boot)
    export("score_distributions",distribution)
    export("separability",[dict(task=n,**s) for n,s in separation.items()])
    export("language_thresholds",[dict(language=l,**p) for l,a in langs.items() for p in a])
    save("selected_thresholds.json",dict(global_selections=picks,models=configs,best=best,conservative=safe))
    save("fold_assignments.json",dict(seed=SEED,assignments=[
        dict(key=k,group=cluster(k,r),fold=assign[k]+1) for k,r in rows.items()]))
    save("trimmed_offsets.json",changes)
    with (OUT/"out_of_fold_predictions.jsonl").open("w") as f:
        for k in rows:
            print(json.dumps(dict(key=k,fold=assign[k]+1,predictions={
                n[4:]:p[k] for n,p in preds.items() if n.startswith("OOF ")}),ensure_ascii=False),file=f)
    charts(points,langs,rocs,sets,stats)
    documents(rows,runs,stats,oracle,picks,points,distribution,separation,configs,cv,boot,caps,ner,changes,best,safe)
    print("Verified",len(points),"global cutoffs and",len(rows),"OOF records",best,safe)

def documents(rows,runs,stats,oracle,picks,points,distribution,separation,configs,cv,boot,caps,ner,changes,best,safe):
    def perf(names):
        return performance((n,stats[n]) for n in names)

    def ci(name,metric,ref="absolute"):
        x, = [r for r in boot if r["strategy"]==name and r["metric"]==metric and r["reference"]==ref]
        return f"{100*x['low']:.2f} to {100*x['high']:.2f}"

    write("oracle_analysis","# Presence oracle · diagnostic use only",perf("ABCDE"),
          """A uses margin > 0. B blocks absent keys only. C forces populated keys only. D combines both interventions. E always answers. B, C and D require gold presence. The answer string always comes from the original top candidate. D is an upper bound on request exactness, exact populated slots and recall with these candidates. A selector that also knows candidate correctness could omit bad answers and exceed D on precision or F1.""",
          table(["Case","TP","FP","FN","Exact fields","Wrong fields","Missing","Extra","Turns gained vs A","Turns lost","Remaining wrong"],
                [[n,*[m[z] for z in ("tp","fp","fn","exact_slot_count","incorrect_slot_count","missing_slot_count","unexpected_slot_count")],
                  len(solved(runs[n])-solved(runs["A"])),len(solved(runs["A"])-solved(runs[n])),273-m["exact_sample_count"]]
                 for n in "ABCDE" for m in [stats[n]]]),
          """Of 192 rejected populated fields, 86 contain an exact answer, one a single correct member of a longer list and 105 no matching value. Thus 182 + 86 = 268/493 exact (54.36%). Adding 87 to 182 yields 54.56% by mixing individual value and complete slot units. Two other partial lists were already returned by A.

B removes 224 absent fills and recovers 42 complete turns. C restores 87 TPs but adds 105 wrong values and recovers 28 turns. D recovers 82, including 12 that require both repairs. The request effects interact. D still misses 245 values. Of these 23 are unavoidable with 44 values in 21 multi-value fields and 222 are missed first-answer opportunities. These include 18 multi-value fields with no correct member and 204 single-value errors. D's 225 inexact slots comprise 204 wrong singletons and all 21 lists. Of 160 remaining incorrect turns, 18 require multiple values. The remaining 142 fail even without that constraint.

Below, request metrics are scoped to the selected fields. oracle.csv includes every slot and type, with all five scenarios. Long and multiple are gold-defined diagnostics only.""",
          performance((x["group"],x) for x in oracle if x["scenario"]=="D" and "/" not in x["group"]),
          "![Presence oracle](oracle.svg)")
    write("threshold_analysis","# Global sweep · apparent development performance",
          f"""For each of {len(points)} thresholds return the original candidate only for margin strictly greater than the cutoff. Include every distinct observed margin (ties switch together), zero and the next representable float below the minimum. The maximum observed margin is always-abstain. All decisions use unrounded values. Maximise the stated objective then normalised micro F1, then fewer absent fills, then larger threshold. Integer budgets use floor(769 × budget / 100). Thus 38 are allowed at 5% and 39 fail. Value FP includes incorrect replacements and is distinct from absent fills.

[Full sweep](thresholds.csv) and [all budget objectives](budgets.csv). The following cutoffs optimise global micro F1 for each budget.""",
          table(["Budget","Max fills","Threshold","F1","P","R","Absent FPR","Exact","Non-empty"],
                [[b+"%",limit(769,int(b)),round(x["threshold"],6),pct(x["micro_f1"]),pct(x["micro_precision"]),
                  pct(x["micro_recall"]),frac(x["unexpected_slot_count"],769),x["exact_sample_count"],x["nonempty_exact_count"]]
                 for b,p in picks.items() for x in [p["micro_f1"]]]),
          table(["Budget","Objective","Threshold","F1","Recall","All exact","Non-empty","Absent fills"],
                [[b,z,round(x["threshold"],8),pct(x["micro_f1"]),pct(x["micro_recall"]),
                  x["exact_sample_count"],x["nonempty_exact_count"],x["unexpected_slot_count"]]
                 for b in ("100","5") for z,x in picks[b].items()]),
          """The F1 optimum accepts more wrong answers. The EM optimum completes 39/273, only eight more than zero. Under 5%, 19 of 28 successes are empty targets. The threshold that maximises recall also maximises F1 and EM there. A calibration-data constraint gives no unseen-data guarantee.""",
          *[f"![{f}]({f}.svg)" for f in ("f1_threshold","exact_threshold","fpr_threshold","pr","f1_fpr")])
    write("score_separability","# What the margin separates",
          """Scores are logit differences. Larger values favour returning an answer. Presence compares 493 populated against 769 absent keys. Correct if present compares exact against inexact candidates within those 493. Correct vs absent omits inexact populated candidates. Returned correctness restricts to 525 positive margins, counting any incomplete list as wrong. Correct across all compares exact candidates against everything else. Any hit relaxes this to one matched value, including partial lists.

ROC-AUC counts tied pairs as half. Average precision sums precision at each distinct score times its recall increment. Overlap is the sum of smaller class-relative masses in shared unit-width bins aligned at integers. It depends on binning. FP and FN here are binary errors at zero. No raw logit is a calibrated probability.""",
          table(["Contrast","+","−","ROC-AUC","AP","Overlap","FP","FN"],[[n,x["positive"],x["negative"],
            round(x["auc"],4),round(x["ap"],4),pct(x["overlap"]),x["fp_zero"],x["fn_zero"]] for n,x in separation.items()]),
          table(["Group","N","Mean","Population SD","Min","P5","P25","Median","P75","P95","Max"],
                [[round(v,3) if isinstance(v,float) else v for v in x.values()] for x in distribution]),
          """Margins separate presence better than span correctness among populated fields. High overlap and a returned-answer AUC near 0.64 limit simple thresholding. Raising the cutoff suppresses false fills but sacrifices correct answers too.""",
          "![Margins](margins.svg)\n\n![ROC](roc.svg)")
    lang_rows = []
    for name,scores in runs.items():
        for l in LANGS:
            lang_rows.append(dict(strategy=name,language=l,**summary({k:s for k,s in scores.items() if rows[k]["language"]==l})))
    export("language_metrics",lang_rows)
    write("language_analysis","# Language thresholds · annotation-only diagnostic",
          """Use recorded language only here. The model input has no language field. en_ar fits English and Arabic with global fallback for mixed. language also fits mixed if it qualifies. Fit on at least 15 populated and 15 absent training observations per group, falling back to the training global cutoff otherwise. Mixed has only 20 turns. Treat this as exploratory.""",
          table(["F1 fit","English","Arabic","Mixed","Global"],
                [[k,*[round(m["local"].get(l,m["global"]),3) for l in LANGS],round(m["global"],3)]
                 for k,m in configs["language"].items()]),
          performance((x["strategy"]+" "+x["language"],x) for x in lang_rows if x["strategy"] in
                      ("A","apparent global","apparent language","OOF global","OOF en_ar","OOF language","OOF language_5")),
          """Arabic's apparent optimum is higher than English's, but the Arabic training-fold optima vary from negative to positive. Language-specific F1 does not beat the pooled global strategy out of fold. The data do not support a stable Arabic correction. See language_metrics.csv and language_thresholds.csv.""",
          "![Language](language.svg)")
    write("category_analysis","# Schema-only threshold groups",
          """Apply a single mutually exclusive group per question. First take long-form keys action, content, change, notes and text. Next take list types, then remaining title/text, location/city/person/brand, temporal types including duration and recurrence, then count/distance/area, then other. This schema convention is independent of answer length. The free-text capability slice includes long-form fields.

Sharing uses only whether another requested key has the same semantic type. category_shared takes shared first then the schema categories. Slot fits one threshold per supported name. Each fit maximises local value F1, not whole-turn EM. Require 15 positives and 15 negatives on training rows only. Use the training global fit otherwise. Conservative variants apply a local 5% ceiling and revert to the global fit if the combined training FPR exceeds 5%. Full local supports and reversion flags are in selected_thresholds.json.""",
          table(["Group","Populated","Absent","F1 cutoff","5% cutoff"],
                [[n,*support,round(configs["category"]["apparent"]["local"][n],3),
                  round(configs["category_5"]["apparent"]["local"][n],3)]
                 for n,support in configs["category"]["apparent"]["support"].items()]),
          perf([p+s for p in ("apparent ","OOF ") for s in ("global","category","sharing","category_shared","slot","category_5")]),
          """Per-slot apparent gains shrink in validation. The binary sharing split has the best unrestricted pooled F1 but a high false-fill rate. Conservative category fits retain more recall than the global conservative fit. This result needs independent confirmation.""")
    write("cross_validation","# Grouped development validation",
          """Five folds of 55, 55, 55, 54 and 54 turns. The archive records chained status and source file but no individual chain ID. All chained turns from a given dataset and file are assigned together because chains are file-local. This coarser grouping prevents splitting those chains. Standalone turns are singleton groups. Near-duplicate matching across standalone messages is unavailable without full messages. Shuffle 218 groups with seed 42 then allocate largest first to the least populated fold. Every strategy uses identical folds and only training scores and labels to select cutoffs.

Pool all out-of-fold counts before computing metrics. Standard deviations below are population SD across five validation folds in percentage points. Paired 95% intervals use 5,000 bootstrap resamples of whole groups with fixed OOF answers and seed 42. They do not include refitting uncertainty, repeated model selection or multiplicity correction. Choosing a winner across OOF results adds selection optimism. No independent validation is claimed.""",
          table(["Fit","Apparent F1","OOF F1","Fold SD","95% F1","Δ vs zero pp","95% FPR","Max fold FPR"],
                [[n,pct(stats["apparent "+n]["micro_f1"]),pct(stats["OOF "+n]["micro_f1"]),
                  round(100*st.pstdev(x["micro_f1"] for x in parts),2),ci(n,"f1"),ci(n,"f1","zero"),
                  ci(n,"fpr"),pct(max(x["absent_slot_fpr"] for x in parts))]
                 for n in configs for parts in [[x for x in cv if x["strategy"]==n and x["fold"]!="pooled"]]]),
          perf(["OOF "+n for n in configs]),
          f"""Sharing minus global F1 has a paired interval of {ci('sharing','f1','global')} pp. Conservative category minus conservative global spans {ci('category_5','f1','global_5')} pp. Global conservative misses the pooled target with 39 fills. Category conservative passes with 32 but exceeds 5% in two validation folds. Its interval includes values above the target. See cross_validation.csv for individual validation metrics and bootstrap.csv for full paired estimates.""")

    def statuses(name,mode):
        return {(k,z) for k,s in runs[name].items() for z,x in s[mode].slots.items() if x.status=="exact"}
    assert statuses("A",0)<=statuses("trim",0)
    assert all(runs["A"][k][1]==runs["trim"][k][1] for k in rows)
    write("boundary_analysis","# Whitespace diagnostic at unchanged zero cutoff",perf(["A","trim"]),
          table(["Variant","Strict TP","Strict F1","Strict exact","Normalised exact"],
                [[n,m["strict_tp"],pct(m["strict_micro_f1"]),frac(m["strict_exact"],273),frac(m["exact_sample_count"],273)]
                 for n in ("A","trim") for m in [stats[n]]]),
          f"""Trimmed {sum(x["changed"] for x in changes)} of 525 returned slices. Advance start by the leading whitespace count, reduce exclusive end by the trailing count and verify the new string against the same substring of the original saved candidate. Internal whitespace and punctuation remain untouched. The baseline had verified all candidates against source messages. This replay preserves grounding by containment without reopening those messages.

123 additional strict value matches, {len(statuses("trim",0)-statuses("A",0))} newly exact strict fields and 13 newly exact strict turns. Zero previously correct values or turns were lost. Normalised results are identical per request. See trimmed_offsets.json. No threshold experiment uses trimmed text.""")
    write("capability_analysis","# Retention relative to the original zero margin",
          """Long means more than five Stage 1 tokens in the longest gold value for a slot. Free uses semantic types text and title. Multiple requires more than one gold value. Content means email content. These are evaluation slices only. Groups overlap. Gains/losses count matched individual values within a key. Suppressed counts formerly returned keys now omitted. New and lost turns measure complete request EM among turns containing eligible keys. Precision and recall deltas are percentage points. Full results for every strategy are in capabilities.csv.""",
          table(["Slice","Strategy","TP / gold","Kept","Lost","New","Suppressed","Δ P","Δ R","Turns + / −"],
                [[x["group"],x["strategy"],f"{x['tp']}/{x['gold']}",x["retained"],x["lost"],x["gained"],x["suppressed"],
                  round(100*x["precision_delta"],2),round(100*x["recall_delta"],2),f"{x['new_turns']} / {x['lost_turns']}"]
                 for x in caps if x["strategy"] in ("A","OOF global",best,safe,"OOF global_5","apparent global_5")]),
          """Sharing retains all five long and all five content hits. The apparent 5% global cutoff keeps two of each. The best conservative OOF category strategy keeps one of each and four free-text hits versus 30 originally. Its residual one-hit advantage over optimised NER on each narrow slice is small. Long and content hits can refer to the same value.""")
    overlaps = []
    for family in ("fixed","best"):
        union = set.union(*(solved(v) for n,v in ner.items() if n.endswith(family)))
        for name in ("A","OOF global",best,safe):
            a = solved(runs[name])
            overlaps.append(dict(family=family,strategy=name,qa_only=len(a-union),ner_only=len(union-a),
                both=len(a&union),neither=len(rows)-len(a|union),ner_union=len(union),
                combined=len(a|union),gain_pp=round(100*len(a-union)/len(rows),2)))
    export("complementarity",overlaps)
    write("comparison","# Same 273 development requests",
          """A is the untouched baseline. Apparent scores were fitted and evaluated on development. OOF scores use training folds only for each prediction. D requires gold presence. Fixed NER settings are original baselines. Best NER results were selected on development, without cross-validation. They have a selection advantage over OOF QA. X uses the built-in splitter. Replayed development metrics matched all eight archived NER runs.""",
          perf(["A","apparent global","OOF global",best,"OOF global_5",safe,"D"]+sorted(ner,key=lambda x:x.endswith("best"))),
          "## Theoretical complete-request coverage",
          table(list(overlaps[0]),[list(x.values()) for x in overlaps]),
          """QA-only gains require an omniscient selector. No field mixing or routing. Sharing still adds four turns beyond 131 optimised NER successes, bringing the union to 135/273. Conservative category adds two.""",
          "![NER comparison](ner.svg)")
    write("report","# Experiment 2 · answerability and extraction",
          """**Prioritise a bounded question-engineering study.** The global cutoff alone makes little difference. The model can complete substantially more requests when it knows which fields are present, yet also selects many incorrect spans. Keep NER as the reference and defer any deployment change.""",
          perf(["A","B","C","D","E","apparent global","OOF global",best,"apparent global_5","OOF global_5",safe]),
          """A is the zero baseline, B removes absent fills, C forces populated keys, D combines B and C, and E always answers. B–D require labels. OOF means pooled out-of-fold. The suffix _5 denotes a 5% training target.

## Findings and decision

1. Perfect presence gives 268/493 exact fields, 271/516 matched values and 113/273 complete requests, including 94/254 non-empty. This is a diagnostic ceiling for the current fixed candidates.
2. Presence errors cost 82 complete turns. Fixing absent fills alone recovers 42, forcing populated answers alone recovers 28, and both changes together recover 12 additional turns. F1 rises 18.37 percentage points from A to D.
3. Even D leaves 160 requests incomplete and 245 values missing. At least 23 misses arise from the single-answer cap. The other 222 reflect candidate selection. Presence alone cannot fix those.
4. Global calibration increases apparent F1 by 1.19 pp and pooled F1 by about 0.26 pp. Optimising EM instead peaks at 39/273 in sample. Both are weak gains.
5. Neither language nor detailed category cutoffs improve unrestricted pooled F1 over global. Sharing leads by less than one point with an inconclusive paired interval and more false fills.
6. Under 5%, the apparent global optimum has 38/769 false fills. OOF global has 39. Category calibration improves conservative F1 to 25.27% with 32/769 fills, but remains uncertain on new data.
7. Conservative category loses four of five long-span and four of five content hits. Overall free-text recall collapses. Trimming whitespace alone improves strict scoring without affecting normalised accuracy.
8. The gap between the presence oracle and realistic scores warrants a limited template experiment measuring candidate accuracy and answerability separately. Focus on confusing sibling roles and explicit scope, keeping the current candidates as controls. Better presence alone cannot recover long lists.
9. Continue with one controlled mDeBERTa question comparison before trying another checkpoint. If top-candidate quality and non-empty completion at controlled FPR remain weak, prioritise a non-generative architecture with explicit multi-span and abstention support. No next experiment was run.

## Reconciliation and limits

Run python -B -m experiments.qa_calibration from the repository root. No checkpoint, model inference, dataset file or held-out result is needed. Reconstructed predictions match the original 273 dictionaries including three zero-key requests. All 1,262 diagnostics were checked for IDs, slot, span length, offsets, endpoint sums, null sum, strict greater-than decision, returned value and both scorer outcomes. Full overall reports including original timings and all available breakdowns reconcile. Experiment 1 did not save kind per request, so its kind breakdown cannot independently be recreated.

Language, source file, agent, difficulty and chain membership come from the first 273 development records of the prior request-classification export. Semantic types were recovered from the Experiment 1 schema inventory, with query typed text for email and title for tasks. Both strict and normalised aggregates matched all 29 type buckets and all 62 slots. Only saved candidate slices are available for offset verification. Conversation validation uses conservative file-level grouping for chained turns. See [cross-validation](cross_validation.md).""",
          f"Evaluated {len(points):,} distinct global cutoffs. [Oracle](oracle_analysis.md) · [Sweep](threshold_analysis.md) · [Separation](score_separability.md) · [Language](language_analysis.md) · [Categories](category_analysis.md) · [Boundaries](boundary_analysis.md) · [Capabilities](capability_analysis.md) · [NER and complementarity](comparison.md)",
          "![Comparison](oracle.svg)")


if __name__=="__main__":
    main()
