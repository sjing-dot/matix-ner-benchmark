"""Offline language audit. Run python -B -m experiments.language_analysis from repository root."""
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from html import escape
from itertools import combinations
from xml.etree import ElementTree

import numpy as np

from evaluation.evaluator import EvaluationResult, InferenceResult, build_report, load_dataset
from evaluation.metrics import aggregate_metrics, score_sample, values_match
from experiments.partition import ROOT, conversation_groups, data, partition_ids

RESULTS = ROOT / "results"
OUT = RESULTS / "language_analysis"
STUDIES = {"v2.1": "study", "Multi": "gliner2_study", "Saudi": "saudi_study", "X": "gliner_x_study"}
MAIN = [m+" "+f for f in ("best", "low") for m in STUDIES]
LANG = ["en", "ar", "mixed", "all"]
ROWS = data()
DEV, TEST = sorted(partition_ids("dev")), sorted(partition_ids("test"))
FILES = defaultdict(list)


def read(path):
    return json.loads(path.read_text())


def replay(folder, keys):
    run = {}
    for row in load_dataset(folder / "predictions.jsonl"):
        key = tuple(row.pop("key"))
        assert key not in run
        r = ROWS[key]
        call = InferenceResult(**row)
        scores = [score_sample(r["expected"], call.prediction, r["absent"],
                               dataset=key[0], mode=mode) for mode in ("strict", "normalised")]
        run[key] = EvaluationResult(key, r, call, *scores)
    assert sorted(run) == keys, folder
    report = build_report(list(run.values()))
    archived = read(folder / "report.json")
    for item in ("overall", "breakdowns"):
        assert report[item] == archived[item], (folder, item)
    return run


def audit():
    assert set(DEV).isdisjoint(TEST) and set(DEV + TEST) == ROWS.keys()
    assert Counter(ROWS[k]["language"] for k in TEST) == dict(en=77, ar=32, mixed=8)
    runs = {"dev": {}, "test": {}}
    for model, study in STUDIES.items():
        root = RESULTS / study
        frozen = read(root / "frozen.json")
        for folder in sorted((root / "test").iterdir()):
            if not folder.is_dir():
                continue
            cfg = read(folder / "config.json")
            family, = [f for f, opts in frozen.items()
                       if all(cfg.get("settings", cfg).get(k) == v for k, v in opts.items())]
            if model == "X":
                assert cfg["splitter"] == "whitespace"
            sources = [(model, root)]
            if model == "X":
                for kind in ("builtin", "stanza", "builtin-repeat", "stanza-repeat"):
                    sources.append(("X-"+kind, RESULTS / "gliner_x_stanza_study" / kind))
            for label, source in sources:
                for part, keys in [("dev", DEV), ("test", TEST)]:
                    if part == "dev" and label.endswith("-repeat"):
                        continue
                    path = source / part / folder.name
                    name = label+" "+family
                    run = replay(path, keys)
                    runs[part][name] = run
                    FILES["audit"].append(dict(split=part, name=name, path=str(path.relative_to(ROOT)),
                                               n=len(run), reconciled=True))
    assert all(set(MAIN) <= set(x) for x in runs.values())
    return runs


def subset(keys, lang):
    return [k for k in keys if lang == "all" or ROWS[k]["language"] == lang]


def ratio(a, b):
    return a/b if b else None


def metrics(run, keys, field=None):
    scores = [run[k].normalised for k in keys]
    m = aggregate_metrics(scores)
    ne = len(keys) - m["expected_empty_sample_count"]
    correct = m["exact_sample_count"] - m["correct_empty_sample_count"]
    m.update(nonempty=ne, nonempty_correct=correct, nonempty_em=ratio(correct, ne),
             correction_count=len(keys)-m["exact_sample_count"],
             correction=ratio(len(keys)-m["exact_sample_count"], len(keys)),
             requested=sum(len(ROWS[k]["to_extract"]) for k in keys))
    if field:
        limited = [replace(s, slots={z: x for z, x in s.slots.items()
                                     if ROWS[k]["input_types"].get(z) == field})
                   for k, s in zip(keys, scores)]
        for z, x in aggregate_metrics(limited).items():
            if z in ("tp","fp","fn") or "slot" in z or z.startswith("micro") or z == "incorrect_value_rate":
                m[z] = x
        m["requested"] = sum(len(s.slots) for s in limited)
    return m


def groups(k):
    r = ROWS[k]
    t, g = r["input_types"], r["expected"]
    yield "dataset", k[0]
    for x in ("agent", "task", "file"):
        yield x, k[0]+"/"+r[x]
    yield "turn", "chained" if "chain" in r else "standalone"
    yield "difficulty", "hard" if r["hard"] else "normal"
    yield "requested", str(len(t))
    yield "populated", str(len(g))
    yield "values", "empty" if not g else "multiple" if any(
        isinstance(v,list) and len(v)>1 for v in g.values()) else "single"
    yield "fields", "free" if set(t.values()) & {"title","text"} else "structured"
    yield "semantic", "shared" if len(set(t.values())) < len(t) else "distinct"
    yield "history", "present" if r["previously_extracted"] else "none"
    length = max((len(re.findall(r"\w+(?:[-_]\w+)*|\S", v))
                  for w in g.values() for v in values(w)), default=0)
    yield "span", "empty" if not g else "short" if length<=2 else "medium" if length<=5 else "long"
    for typ in sorted(set(t.values())):
        yield "input_type", typ


def values(x):
    return x if isinstance(x,list) else [x]

def composition():
    groups_by_lang = {}
    for lang in LANG:
        keys = subset(TEST, lang)
        buckets = defaultdict(list)
        buckets["overall","all"] = keys
        for k in keys:
            for pair in groups(k):
                buckets[pair].append(k)
        groups_by_lang[lang] = buckets
        for (dim, label), ks in buckets.items():
            n = len(ks)
            pop = req = empty = 0
            for k in ks:
                r = ROWS[k]
                fields = [z for z,t in r["input_types"].items() if dim!="input_type" or t==label]
                req += len(fields)
                pop += sum(z in r["expected"] for z in fields)
                empty += not r["expected"]
            FILES["dataset_composition"].append(dict(language=lang, dimension=dim, group=label,
                n=n, fraction=n/len(keys), nonempty=n-empty, empty=empty, requested=req,
                populated=pop, absent=req-pop, mean_requested=req/n, mean_populated=pop/n))
    return groups_by_lang


def error_flags(result):
    r = result.record
    gold = r["expected"]
    pred = result.inference.prediction or {}
    flags = set()
    def match(x, z):
        return any(values_match(v,x,slot_name=z,dataset=result.sample_id[0],mode="normalised")
                   for v in values(gold.get(z,[])))

    for z,s in result.normalised.slots.items():
        if s.status in {"missing","incorrect","unexpected","failed","failed_absent"}:
            flags.add("failure" if s.status.startswith("failed") else s.status)
        if s.status in {"missing","incorrect"}:
            if r["input_types"][z] in {"title","text"}:
                flags.add("free text")
            if len(values(gold[z])) > 1:
                flags.add("multiple")
        for x in values(pred.get(z,[])):
            if match(x,z):
                continue
            if any(match(x,y) for y in gold if y!=z):
                flags.add("assignment")
            if not (s.fp and s.fn):
                continue
            for v in values(gold[z]):
                if x in v:
                    flags.add("partial span")
                if v in x:
                    flags.add("overlong span")
                # Surface probes only. Never pass these strings to the scorer.
                if any(a == prefix+b and re.match("[ء-ي]",b)
                       for a,b in [(x,v),(v,x)] for prefix in ("و","ب","ل","ال","لل","وال","بال")):
                    flags.add("particle")
                trans = str.maketrans("أإآىة", "ااايه")
                if x.translate(trans) == v.translate(trans):
                    flags.add("spelling")
                if re.sub(r"[\W_]", "", x.casefold()) == re.sub(r"[\W_]", "", v.casefold()):
                    flags.add("punctuation")
    if flags & {"particle","spelling","punctuation"}:
        flags.add("surface mismatch")
    return flags


ERRORS = ["missing","unexpected","incorrect","assignment","partial span","overlong span",
          "multiple","free text","surface mismatch","particle","spelling","punctuation","failure"]


def errors(name, run, lang):
    ks = subset(TEST,lang)
    bad = [run[k] for k in ks if not run[k].normalised.exact_match]
    counts = Counter(x for a in bad for x in error_flags(a))
    for rank,z in enumerate(sorted(ERRORS,key=lambda z:-counts[z]),1):
        FILES["error_breakdown"].append(dict(name=name,language=lang,category=z,rank=rank,
            affected=counts[z],errors=len(bad),n=len(ks),share_errors=ratio(counts[z],len(bad)),
            share_requests=counts[z]/len(ks)))
    for label, pattern in [("Indic","[٠-٩۰-۹]"),("Western","[0-9]"),
                           ("both scripts","(?=.*[ء-ي])(?=.*[a-zA-Z])")]:
        group = [k for k in ks if re.search(pattern,ROWS[k]["message"],re.S)]
        FILES["surface"].append(dict(name=name,language=lang,feature=label,n=len(group),
             exact=sum(run[k].normalised.exact_match for k in group),
             normalised_tp_gain=sum(s.tp-run[k].strict.slots[z].tp for k in group
                                    for z,s in run[k].normalised.slots.items())))


PRIMARY = ["sample_exact_match_accuracy","nonempty_em","correct_empty_prediction_rate","correction"]


def bootstrap_weights():
    # Reuse each draw for all systems. Groups include duplicate and near-duplicate messages.
    clusters = list(conversation_groups(ROWS).values())
    assert all(set(g)<=set(TEST) or set(g)<=set(DEV) for g in clusters)
    rng = np.random.default_rng(42)
    weights = {}
    for lang in LANG:
        keys = subset(TEST,lang)
        gs = [g for g in clusters if g[0] in keys]
        assert all(set(g)<=set(keys) for g in gs)
        if lang == "all":
            assert len(gs) == 96
            assert sum(any(ROWS[k]["to_extract"] for k in g) for g in gs) == 95
        owners = {k:i for i,g in enumerate(gs) for k in g}
        draws = rng.multinomial(len(gs), [1/len(gs)]*len(gs), size=5000)
        weights[lang] = draws[:,[owners[k] for k in keys]]
        print(lang, len(gs), "clusters")
    return weights


def draws(run, lang, weights):
    keys = subset(TEST,lang)
    hit = np.array([run[k].normalised.exact_match for k in keys])
    ne = np.array([bool(ROWS[k]["expected"]) for k in keys])
    def sample(mask):
        n = weights @ mask
        return np.divide(weights @ (hit & mask), n, out=np.full(len(n),np.nan), where=n>0)
    all_em = sample(np.ones(len(keys),bool))
    return dict(zip(PRIMARY,[all_em,sample(ne),sample(~ne),1-all_em]))


def interval(x):
    a = x[np.isfinite(x)]
    return np.quantile(a,[.025,.975]) if len(a) else (None,None)


def add_intervals(row, samples):
    for stat,x in samples.items():
        row[stat+"_lo"], row[stat+"_hi"] = interval(x)


def differences(label, lang, a, b, sa, sb):
    for stat in PRIMARY:
        if a[stat] is None or b[stat] is None:
            continue
        lo,hi = interval(sa[stat]-sb[stat])
        FILES["differences"].append(dict(comparison=label,language=lang,metric=stat,
            first=a[stat],second=b[stat],difference_pp=100*(a[stat]-b[stat]),lo_pp=100*lo,hi_pp=100*hi))


def adjust(run, name, weights):
    # Direct standardisation over strata with a minimum of three requests per language.
    for dims in [("dataset","difficulty"),("populated","fields"),("dataset","turn","difficulty"),
                 ("task",),("task","populated")]:
        strata = defaultdict(lambda: {"en":[], "ar":[]})
        for lang in ("en","ar"):
            for j,k in enumerate(subset(TEST,lang)):
                group = dict(groups(k))
                strata[tuple(group[d] for d in dims)][lang].append(j)
        common = {s:v for s,v in strata.items() if min(map(len,v.values()))>=3}
        n = {l:sum(len(v[l]) for v in common.values()) for l in ("en","ar")}
        est,boot = {},{}
        for lang in n:
            hits = np.array([run[k].normalised.exact_match for k in subset(TEST,lang)])
            est[lang] = boot[lang] = 0
            for s,v in common.items():
                weight = sum(map(len,v.values()))/sum(n.values())
                ix = v[lang]
                w = weights[lang][:,ix]
                with np.errstate(invalid="ignore"):
                    boot[lang] += weight*((w @ hits[ix])/w.sum(axis=1))
                est[lang] += weight*hits[ix].mean()
                FILES["strata"].append(dict(name=name,dimensions="+".join(dims),group="/".join(s),
                    language=lang,n=len(ix),exact=int(hits[ix].sum()),weight=weight))
        delta = boot["en"]-boot["ar"]
        lo,hi = interval(delta) if common else (None,None)
        FILES["adjustment"].append(dict(name=name,dimensions="+".join(dims),strata=len(common),
            en_n=n["en"],ar_n=n["ar"],en=est["en"] if common else None,ar=est["ar"] if common else None,
            gap=est["en"]-est["ar"] if common else None,lo=lo,hi=hi,
            valid_draws=int(np.isfinite(delta).sum()) if common else 0))

def routing(runs, weights):
    prior = list(csv.DictReader((RESULTS/"replacement_analysis/oracle_coverage.csv").open()))
    for family in ("best","low","eight"):
        names = [n for n in MAIN if family=="eight" or n.endswith(family)]
        def select(part,lang):
            ks = subset(DEV if part=="dev" else TEST,lang)
            # Stable tie break by declared order, with no further test optimisation.
            return max(names,key=lambda n:sum(runs[part][n][k].normalised.exact_match for k in ks))
        global_name = select("dev","all")
        choices = {"A":dict.fromkeys(LANG[:3],global_name),
                   "B":dict(en=select("dev","en"),ar=select("dev","ar"),mixed=global_name),
                   "C":{l:select("test",l) for l in LANG[:3]}, "D":{}}
        for strategy,choice in choices.items():
            run = {}
            for k in TEST:
                n = choice.get(ROWS[k]["language"],global_name)
                if strategy=="D":
                    n = next((x for x in names if runs["test"][x][k].normalised.exact_match),global_name)
                run[k] = runs["test"][n][k]
            m = metrics(run,TEST)
            s = draws(run,"all",weights["all"])
            add_intervals(m,s)
            if strategy=="A":
                base,bs = m,s
            else:
                differences(f"{family} {strategy} minus A","all",m,base,s,bs)
            if strategy=="D" and family!="eight":
                for cohort,z in [("all","exact_sample_count"),("nonempty","nonempty_correct")]:
                    ref, = [x for x in prior if x["split"]=="test" and x["family"]==family and x["group"]==cohort]
                    assert int(ref["solved"])==m[z]
            changes = {z+"_delta_pp":100*(m[z]-base[z]) for z in PRIMARY+["micro_f1","absent_slot_fpr"]}
            FILES["routing_comparison"].append(dict(family=family,strategy=strategy,
                **{l:choice.get(l,"per request") for l in LANG[:3]},**m,**changes))


def analyse():
    runs = audit()
    buckets = composition()
    weights = bootstrap_weights()
    scores, samples = {}, {}
    for name,run in runs["test"].items():
        for lang in LANG:
            ks = subset(TEST,lang)
            m = scores[name,lang] = metrics(run,ks)
            s = samples[name,lang] = draws(run,lang,weights[lang])
            add_intervals(m,s)
            FILES["language_metrics"].append(dict(name=name,primary=name in MAIN,language=lang,
                strict_tp=sum(v.tp for k in ks for v in run[k].strict.slots.values()),**m))
            errors(name,run,lang)
            if name in MAIN:
                d = subset(DEV,lang)
                FILES["development"].append(dict(name=name,language=lang,**metrics(runs["dev"][name],d)))
                for (dim,z),group in buckets[lang].items():
                    FILES["complexity_breakdown"].append(dict(name=name,language=lang,dimension=dim,
                        group=z,**metrics(run,group,z if dim=="input_type" else None)))
        for z in ("sample_count","exact_sample_count","nonempty_correct","tp","fp","fn","expected_slot_count"):
            assert sum(scores[name,l][z] for l in LANG[:3]) == scores[name,"all"][z]
        differences(name,"en minus ar",scores[name,"en"],scores[name,"ar"],samples[name,"en"],samples[name,"ar"])
        if name in MAIN:
            adjust(run,name,weights)
    for a,b in combinations(runs["test"],2):
        for l in LANG:
            differences(a+" minus "+b,l,scores[a,l],scores[b,l],samples[a,l],samples[b,l])
    routing(runs,weights)
    return runs,scores

def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def frac(n,d):
    return f"{n}/{d} ({pct(ratio(n,d))})"


def table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def chart(filename, title, subtitle, labels, series, heat=False):
    width = 980
    step = 35 if heat else 34*len(series)+13
    height = 126+step*len(labels)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="#f8fafc"/>']
    def text(x,y,s,size=15,color="#173553"):
        svg.append(f'<text font-family="sans-serif" font-size="{size}" fill="{color}" x="{x}" y="{y}">{escape(s)}</text>')
    text(22,33,title,23)
    text(22,60,subtitle)
    colors = ["#086e72","#99502b","#465b99"]
    for j,(name,_) in enumerate(series):
        text(235+j*235,92,name,15,colors[j])
    for i,label in enumerate(labels):
        y = 104+step*i
        text(20,y+21,label)
        for j,(_,points) in enumerate(series):
            x = points[i]
            if heat:
                v,n = x
                c = "#e5e7eb" if v is None else f"rgb({int(225-200*v)},{int(245-145*v)},{int(247-130*v)})"
                left = 230+235*j
                svg.append(f'<rect x="{left}" y="{y}" width="230" height="32" fill="{c}"/>')
                text(left+15,y+22,f"{pct(v)}   gold {n}",14,"white" if v and v>.64 else "#112944")
            else:
                top = y+34*j
                svg.append(f'<rect x="230" y="{top}" width="640" height="24" fill="#e1e8ef"/>')
                svg.append(f'<rect x="230" y="{top}" width="{640*x}" height="24" fill="{colors[j]}"/>')
                text(882,top+18,pct(x))
    (OUT/"charts"/(filename+".svg")).write_text("\n".join(svg+["</svg>"]))


def charts(scores):
    for field,title in [("micro_f1","Micro F1"),("sample_exact_match_accuracy","Request exact match"),
                        ("nonempty_em","Non-empty request exact match")]:
        chart(field,title,"Normalised scores · bars span 0–100% · held-out requests", MAIN,
              [(label+" · n="+str(69 if field=="nonempty_em" and l=="en" else
                31 if field=="nonempty_em" else len(subset(TEST,l))),[scores[m,l][field] for m in MAIN])
               for l,label in [("en","English"),("ar","Arabic")]])
    counts = {}
    for l in LANG[:3]:
        rows = [x for x in FILES["error_breakdown"] if x["name"] in MAIN[:4] and x["language"]==l]
        n = sum(x["errors"] for x in rows if x["category"]=="missing")
        counts[l] = (n,{e:sum(x["affected"] for x in rows if x["category"]==e) for e in ERRORS})
    chart("errors","Error prevalence among incorrect predictions",
          "Four best-F1 runs pooled · overlapping indicators · 0–100% · n counts incorrect model answers",
          ERRORS[:9],[(l+" · n="+str(n),[c[e]/n for e in ERRORS[:9]]) for l,(n,c) in counts.items()])
    matrix = {}
    for l in LANG[:3]:
        for z in sorted({v for r in ROWS.values() for v in r["input_types"].values()}):
            a = [x for x in FILES["complexity_breakdown"] if x["language"]==l and
                 x["dimension"]=="input_type" and x["group"]==z and x["name"] in MAIN[:4]]
            tp,fp,fn = [sum(x[t] for x in a) for t in ("tp","fp","fn")]
            matrix[l,z] = (ratio(2*tp,2*tp+fp+fn), (tp+fn)//4, fp+fn)
    types = sorted({z for l,z in matrix})
    chart("types","Input type · pooled normalised micro F1",
          "Best-F1 runs · darker is higher · grey is undefined · gold counts values once per request",
          types,[(l+" · n="+str(len(subset(TEST,l))),[matrix[l,z][:2] for z in types]) for l in LANG[:3]],True)
    chart("routing","Request exact match · selection strategies",
          "117 held-out requests · 0–100% · both oracles use ground truth",
          ["A  Global","B  By language","C  Language oracle","D  Request oracle"],
          [(f,[x["sample_exact_match_accuracy"] for x in FILES["routing_comparison"] if x["family"]==f])
           for f in ("best","low","eight")])
    return counts,matrix


def report(runs, scores):
    counts,matrix = charts(scores)
    extra = sorted(set(runs["test"])-set(MAIN))
    def em(names,correct,total):
        return table(["Model","Config","English EM","Arabic EM","Mixed EM","Overall EM"],
                     [[*n.split(),*[frac(scores[n,l][correct],scores[n,l][total]) for l in LANG]] for n in names])
    def primary(names):
        return "\n\n".join(["### All requests",em(names,"exact_sample_count","sample_count"),
            "### Non-empty requests",em(names,"nonempty_correct","nonempty"),
            "### Empty requests",em(names,"correct_empty_sample_count","expected_empty_sample_count"),
            "### Requiring correction",em(names,"correction_count","sample_count").replace(" EM "," correction ")])
    def ci(x):
        return f"{x['difference_pp']:+.2f} [{x['lo_pp']:+.2f}, {x['hi_pp']:+.2f}]"
    def diff(n,l):
        return next(x for x in FILES["differences"] if x["comparison"]==n and
                    x["language"]==l and x["metric"]==PRIMARY[0])
    def interval_text(x,z):
        return f"{pct(x[z])} [{pct(x[z+'_lo'])}, {pct(x[z+'_hi'])}]"
    secondary = table(["Model","Language","Precision","Recall","F1","Absent FPR","Missing","Incorrect"],
        [[n,l,frac(x["tp"],x["tp"]+x["fp"]),frac(x["tp"],x["tp"]+x["fn"]),pct(x["micro_f1"]),
          frac(x["unexpected_slot_count"],x["observed_absent_slot_count"]),
          frac(x["missing_slot_count"],x["expected_slot_count"]),
          frac(x["incorrect_slot_count"],x["expected_slot_count"])]
         for n in MAIN for l in LANG[:3] for x in [scores[n,l]]])
    examples = []
    for k,why in [(("personal","01-08"),"The title loses the verb. The due preposition is accepted."),
                  (("personal","12-01"),"The scope includes an extra noun."),
                  (("personal","12-04"),"A similar scope boundary error in Arabic."),
                  (("site","03-03"),"The count contains the noun. The attached business-type particle is accepted."),
                  (("personal","10-06"),"The duration appears under time. Code switching alone cannot explain the error.")]:
        a = runs["test"]["X best"][k]
        assert not a.normalised.exact_match
        examples.append("**"+a.record["language"]+"** · "+why+"\n\n~~~text\n"+
            a.record["message"]+"\nGold  "+json.dumps(a.record["expected"],ensure_ascii=False)+
            "\nX best  "+json.dumps(a.inference.prediction,ensure_ascii=False)+"\n~~~")
    routing_rows = FILES["routing_comparison"]
    blocks = ["""# Can NER complete English and Arabic requests?

**Both languages have low whole-request accuracy.** The highest exact match among the eight main configurations is X best in both English and Arabic. Saudi best leads Arabic value F1. Selecting by language on development adds just one correct request in the best-F1 family. The paired interval includes losses. Prioritise evaluating alternative extraction architectures in Stage 2.

## Evidence and scope

Run from the repository root with the existing benchmark Python environment and NumPy.

```sh
python -B -m experiments.language_analysis
```

The audit covers the original JSONL files, frozen split, four studies and supplemental splitter runs. All 46 prediction sets matched the stored strict and normalised overall reports and every breakdown through evaluation/evaluator.py and evaluation/metrics.py. No discrepancy or missing required prediction was found. Repeat splitter trials are test-only. See [audit](audit.csv) for folders. No model calls or threshold searches. Each turn is scored on current-message expected spans. Exact requires all slots and ordered values with no extras. {} is valid, failures never earn exact credit and failed absent observations are excluded from FPR.

Best and low denote the original best-F1 and low-FPR selections. v2.1 is GLiNER v2.1, Multi is GLiNER2.5 Multi, Saudi is Saudi Arabic and X is GLiNER-X Large with the built-in splitter. Supplemental results stay outside selection.

## Held-out composition""",
    table(["Language","Requests","Non-empty","Empty","Requested","Populated","Absent","Mean requested","Mean populated","Standalone / chain","Hard / normal"],
          [[l,len(ks),x["nonempty"],x["empty"],x["requested"],x["populated"],x["absent"],
            round(x["mean_requested"],2),round(x["mean_populated"],2),
            str(len(ks)-c)+" / "+str(c),str(h)+" / "+str(len(ks)-h)]
           for x in FILES["dataset_composition"] if x["dimension"]=="overall" for l in [x["language"]]
           for ks in [subset(TEST,l)] for c in [sum("chain" in ROWS[k] for k in ks)]
           for h in [sum(ROWS[k]["hard"] for k in ks)]]),
    """English has 28/77 chained turns versus 2/32 Arabic, more empty targets (8/77 versus 1/32), and all six long targets. Arabic has more populated fields per request, more shared schemas (10/32 versus 18/77) and more short targets (23/32 versus 33/77). Dataset shares are close (54/77 versus 23/32 personal). [Composition](dataset_composition.csv) includes qualified agents, tasks, files and types. Fractions count requests in each language. Input-type rows overlap, with slot counts limited to that type.

## Primary outcomes""",primary(MAIN),
    "![All exact](charts/sample_exact_match_accuracy.svg)\n\n![Non-empty](charts/nonempty_em.svg)",
    "## Value and slot results",secondary,"![F1](charts/micro_f1.svg)",
    """Precision and recall pool matched values over predictions and gold respectively. F1 is 2TP/(2TP+FP+FN). Missing and incorrect use populated slots. Absent FPR uses observed absent slots. [Full metrics](language_metrics.csv) include raw counts, failure counts and primary 95% intervals. Blank rates and dashes indicate unavailable denominators.

## Uncertainty

5,000 percentile cluster bootstrap draws with seed 42 resample whole conversation and near-duplicate groups. There are 57 English, 31 Arabic and 8 mixed clusters, disjoint across languages. Independent language draws estimate English minus Arabic. Same-request contrasts reuse identical weights. Undefined draws are omitted. Mixed results are descriptive. Bootstrap endpoints can collapse on tiny or unanimous groups, especially the single empty Arabic request. They convey no reliable population precision there. Exploratory intervals are unadjusted for multiple comparisons and conditional on frozen selections.""",
    table(["Config","English EM [95%]","Arabic EM [95%]","EN − AR pp [95%]"],
          [[n,*[interval_text(scores[n,l],PRIMARY[0]) for l in LANG[:2]],ci(diff(n,"en minus ar"))] for n in MAIN]),
    "Paired Saudi best minus X best in pp is "+ci(diff("Saudi best minus X best","en"))+" for English and "+ci(diff("Saudi best minus X best","ar"))+" for Arabic. [All contrasts](differences.csv).",

    """The prior GLiNER-X F1 analysis reported 95 clusters. Its experiments/paired.py bootstrap creates entries inside the slot loop. One English singleton has zero requested fields and contributes no values. Request EM includes that turn, giving 96 clusters. No frozen score changed.

## How much is composition?

For X best, free-text schemas have 13/48 (27.08%) exact English requests and 5/22 (22.73%) Arabic, versus 13/29 (44.83%) and 6/10 (60.00%) on structured-only schemas. Multiple-value requests yield 1/5 (20.00%) and 0/3 (0.00%). Short targets yield 17/33 (51.52%) and 9/23 (39.13%), compared with 5/30 (16.67%) and 2/8 (25.00%) on medium targets. Chained English turns yield 15/28 (53.57%) versus 11/49 (22.45%) standalone. Only two Arabic turns are chained. The groups overlap and vary in task mix.

[Complexity breakdown](complexity_breakdown.csv) gives within-group comparisons across the eight main configurations. Absent groups have zero support. Request EM always scores the whole request. Type rows restrict value and slot counts to that type. Free means at least one requested text or title type. Structured is its complement. Single means no populated slot contains multiple values, with empty requests separate. Shared means a repeated semantic type. Span bins use the longest expected value with the existing splitter regex, short up to two tokens, medium three to five and long above five.

Direct standardisation retains strata with at least three requests per language. Each weight is the pooled count in that stratum divided by the pooled retained count. Both languages use the same weights. Cluster draws reuse fixed weights and omit draws missing any retained cell. These are sensitivity analyses. Three cases only permit a descriptive comparison. They do not ensure balanced tasks or independent observations.""",
    table(["Model","Strata","EN support","AR support","Adjusted EN","Adjusted AR","EN − AR pp [95%]"],
          [[x["name"],x["dimensions"],frac(x["en_n"],77),frac(x["ar_n"],32),pct(x["en"]),pct(x["ar"]),
            ci(dict(difference_pp=100*x["gap"],lo_pp=100*x["lo"],hi_pp=100*x["hi"]))]
           for x in FILES["adjustment"] if x["dimensions"]=="populated+fields"]),
    """The populated-count × field comparison covers five groups. X best and Saudi best have small gaps of opposite sign with wide intervals. The English advantage persists most clearly for Multi low and v2.1 low in this adjustment. No general language penalty is established. X best varies from −3.5 pp controlling dataset and difficulty to −17.6 pp adding turn status, which retains only 37 English and 28 Arabic turns. Task matching retains just 14 English and 9 Arabic requests across three tasks. Adding populated count leaves zero qualifying strata. Task-controlled inference is inconclusive. See [adjustments](adjustment.csv) and [weights](strata.csv).

## Failure patterns

The following ranks pool four best-F1 answers per request. Denominators are incorrect model answers, including repeats of the same underlying request. Rows overlap. [Per-configuration counts](error_breakdown.csv) include low-FPR and supplemental runs.""",
    table(["Language","Rank","Indicator","Affected / incorrect answers"],
          [[l,i,z,frac(c[z],n)] for l,(n,c) in counts.items()
           for i,z in enumerate(sorted(ERRORS[:9],key=lambda z:-c[z]),1)]),
    """Missing means a whole populated key is absent. Incorrect means a populated key returned inexact values. Unexpected means filling an absent slot. Free-text and multiple errors require an incorrect or missing populated field of the relevant kind. Assignment is a possible role error when a prediction matches another field but no gold in its own. Partial and overlong spans flag literal containment in either direction on an incorrect slot with FP and FN. They are boundary clues, without partial credit. Ambiguous cases retain their scorer status.

Surface mismatch probes look for an otherwise unmatched pair differing only by an attached particle/article, common Arabic letter forms or punctuation/spacing and case. No residual pair met these narrow probes across the four best runs. The normaliser already accepts documented clitics and digit equivalents. Arabic normalisation adds 25 value matches across four runs over strict scoring, versus four English. That gain includes every allowed equivalence. It cannot be attributed solely to clitics. The probes cannot rule out tokenisation, morphology or spelling issues.

Eight Arabic requests contain Arabic-Indic or Eastern digits, none contain Western digits, and 31 English requests contain Western digits. X best completes 1/8 and 8/31 respectively. These are different tasks and languages, so numeral effects are unidentified. All eight mixed requests contain both scripts. [Surface cohorts](surface.csv) report overlapping message features and normalised minus strict TP.""",
    "![Errors](charts/errors.svg)",
    "### Highest error volumes by type",
    table(["Language","Type","Gold values per run","Pooled FP + FN","Pooled F1"],
          [[l,"`"+z+"`",gold,errors,pct(v)] for l in LANG[:3]
           for z in sorted([z for ll,z in matrix if ll==l],key=lambda z:-matrix[l,z][2])[:5]
           for v,gold,errors in [matrix[l,z]]]),
    "Ranked by total value errors across four best runs, so frequent types have more exposure. Incorrect replacements contribute both FP and FN. Text and title are prominent across languages. Arabic time extraction also contributes heavily.\n\n![Types](charts/types.svg)",
    "### Anonymised held-out examples without names or identifiers",*examples,
    """## Language selection experiment

A maximises development all-request EM globally. B maximises that metric separately on 177 English and 76 Arabic development requests, with A predefined for mixed. C maximises held-out EM per language including mixed. D uses any exact output per request, falling back to A on unsolved requests. Ties follow the main table order. C and D are retrospective ceilings for all-request EM only. Their secondary scores depend on tie breaking and fallback. Oracle intervals condition on observed outputs. Ground-truth language labels exclude automatic detection errors. No live router was built.

Best and low reproduce the original separate candidate sets. Eight allows all eight configurations. [Development scores](development.csv) document selections. B chooses X best for English and Saudi best for Arabic in the unrestricted pool. On development they scored 57/177 and 31/76 respectively, versus Saudi best globally at 91/273.""",
    table(["Pool","Strategy","EN / AR / mixed","EM","Non-empty","F1","Absent FPR","Correction","Δ EM pp [95%]"],
          [[x["family"],x["strategy"]," / ".join(x[l] for l in LANG[:3]) if x["strategy"]!="D" else "Per request",
            frac(x["exact_sample_count"],117),frac(x["nonempty_correct"],108),pct(x["micro_f1"]),
            frac(x["unexpected_slot_count"],x["observed_absent_slot_count"]),frac(x["correction_count"],117),
            ci(diff(x["family"]+" "+x["strategy"]+" minus A","all")) if x["strategy"]!="A" else "reference"]
           for x in routing_rows]),
    """[Routing comparison](routing_comparison.csv) includes absolute percentage-point changes against A for every metric. Both historical request oracles reconcile with the previous coverage file. The unrestricted oracle adds just one success over the best-F1 oracle. Low-FPR B gains three requests while increasing false fills from 17 to 19 of 337. Best-F1 B adds one overall and four non-empty successes, losing three correct empty predictions. Neither paired overall gain is conclusive.

![Selection](charts/routing.svg)

## Supplemental frozen configurations

These include each fixed baseline, Saudi Arabic-specific selections and X splitter controls plus repeats. Repeat measurements reuse requests and do not add sample support. X-stanza best reaches 27/77 English and 10/32 Arabic. X baseline ties X best on both languages. Supplemental comparisons are descriptive. The scorer retains failed calls, including Stanza failures.""",
    primary(extra),
    """## Decision for Stage 2

1. Both languages are difficult. X best completes 26/77 English and 11/32 Arabic among the eight main configurations. Excluding empty gold leaves 22/69 and 11/31. Mixed has only eight observations.
2. The model matters. Saudi best reaches 63.33% Arabic micro F1 while X best completes one more Arabic request. The paired EM comparison remains uncertain. Low-FPR settings can lose substantial Arabic coverage.
3. Language gaps vary across models and weighting schemes. Task composition and language cannot be isolated with this sample. Missing fields, free text, role confusion and span boundaries recur in both groups.
4. Development-selected language routing gains 0.85 pp overall in the unrestricted pool. Even using the answer key to choose a model for each language reaches only 41/117. No evidence here warrants deploying language routing or prioritising another broad threshold sweep.
5. Evaluate alternative extraction architectures next on complete requests, prioritising missing-field recovery, free-text boundaries, repeated roles, multiple values, Arabic time expressions and explicit abstention. Keep the frozen NER baselines. A hybrid study is worthwhile if it measures completeness, latency and residual false fills on independent, better matched multilingual examples. These results do not establish that another architecture will succeed or that further NER improvement is impossible."""]
    (OUT/"report.md").write_text("\n\n".join(blocks)+"\n")


def main():
    FILES.clear()
    runs,scores = analyse()
    assert len(FILES["audit"]) == 46
    assert len(FILES["language_metrics"]) == 104
    for name in MAIN:
        for lang in LANG:
            m = scores[name,lang]
            for dim in ("task","input_type","agent","turn","difficulty","fields","span"):
                rows = [x for x in FILES["complexity_breakdown"]
                        if (x["name"],x["language"],x["dimension"]) == (name,lang,dim)]
                for stat in ("tp","fp","fn","requested","expected_slot_count","unexpected_slot_count"):
                    assert sum(x[stat] for x in rows) == m[stat], (name,lang,dim,stat)
    for family in ("best","low","eight"):
        a,b,c,d = [x["exact_sample_count"] for x in FILES["routing_comparison"] if x["family"]==family]
        assert max(a,b) <= c <= d
    (OUT/"charts").mkdir(parents=True,exist_ok=True)
    report(runs,scores)
    for chart_path in (OUT/"charts").glob("*.svg"):
        ElementTree.parse(chart_path)
    for name,rows in FILES.items():
        with (OUT/(name+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name,len(rows))


if __name__ == "__main__":
    main()
