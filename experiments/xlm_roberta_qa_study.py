"""Experiment 4. Run with infer once and analyse for offline replay."""
import csv
import json
import math
import platform
import resource
import sys
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer

from evaluation.evaluator import load_dataset, run_inference
from evaluation.metrics import aggregate_metrics, latency_metrics, values_match
from experiments import qa_calibration as c, qa_question_study as q
from models import extractive_qa as qa
from models.base import NERInput

MODEL = "deepset/xlm-roberta-base-squad2-distilled"
REV = "c1bbfe57bc3335c37960a48c5628ba26d7e9e3b7"
SHA = "167806fd25d372590fb5247e27205182a270ddd7be2499b8894beb4fe916b8e8"
CHECKPOINT = qa.MAPPING.parent/"cache"/MODEL/REV
OUT = c.RESULTS/"xlm_roberta_qa_study"
NAMES = ("B","C","D","G","B-ar","B-route")
OLD = q.OUT
M, X = "mDeBERTa", "XLM-R"


development = q.development


def mappings(rows):
    frozen = q.frozen(rows)
    for n in NAMES:
        assert frozen[n]==c.read(OLD/f"questions_v3_{n}.json")
    return {n:frozen[n] for n in NAMES}


def inputs(r):
    return NERInput(r["message"],r["to_extract"],r["input_types"],{})


def prompts(maps,name,r):
    def generate(inp):
        lang,table = q.questions(maps,name,inp,r["task"] if name=="C" else None)
        return [table[z] for z in inp.to_extract]
    return generate


def save(file,obj):
    (OUT/file).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def infer(rows):
    maps = mappings(rows)
    assert q.digest(CHECKPOINT/"model.safetensors")==SHA
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start = perf_counter()
    model = qa.ExtractiveQA(CHECKPOINT)
    model.name = MODEL
    elapsed = perf_counter()-start
    assert type(model.model).__name__=="XLMRobertaForQuestionAnswering"
    assert model.limit==512 and not model.model.training
    assert all(p.dtype==torch.float32 and p.device.type=="cpu" for p in model.model.parameters())
    OUT.mkdir()
    config = dict(model=MODEL,revision=REV,files={p.name:q.digest(p) for p in CHECKPOINT.iterdir() if p.is_file()},
        parameters=sum(p.numel() for p in model.model.parameters()),weight_bytes=(CHECKPOINT/"model.safetensors").stat().st_size,
        loading_seconds=elapsed,threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
        seed=42,device="cpu",precision="FP32",threshold=0,max_answers=1,history=False,limit=model.limit,
        packages={p:version(p) for p in ("torch","transformers","safetensors","tokenizers")},
        python=platform.python_version(),platform=platform.platform(),tokenizer=type(model.tokenizer).__name__,
        mappings={n:q.digest(OLD/f"questions_v3_{n}.json") for n in NAMES},diagnostic=["C"],
        folds=q.digest(c.OUT/"fold_assignments.json"),source=q.digest(OLD/"predictions.jsonl"),
        warmups=10,partition="dev",runs={})
    save("configurations.json",config)
    for _ in range(10):
        model.predict(NERInput("Meet Alex tomorrow.",["person","date"],dict(person="person",date="date"),{}))
    cache = {}
    for name in NAMES:
        calls = []
        before = model.forward_calls
        same = repeated = 0
        for k,r in sorted(rows.items()):
            inp = inputs(r)
            model.questions = prompts(maps,name,r)
            info = run_inference(model,inp)
            if info.error_type:
                save("failure.json",dict(key=k,name=name,**asdict(info)))
                raise RuntimeError(k,info)
            lang,table = q.questions(maps,name,inp,r["task"])
            assert model.trace.keys()==table.keys()
            trace = {}
            for z,item in model.trace.items():
                assert item["question"]==table[z]
                assert inp.message[item["start"]:item["end"]]==item["answer"]
                assert item["tokens"]<=512 and item["prediction"]==info.prediction.get(z)
                x = {t:v for t,v in item.items() if t!="prediction"}
                pair = inp.message,x["question"]
                if pair in cache:
                    repeated += 1
                    same += cache[pair]==x
                cache.setdefault(pair,x)
                trace[z] = x
            calls.append(dict(key=k,**asdict(info),trace=trace,question_language=lang))
        config["runs"][name] = dict(forwards=model.forward_calls-before,
            questions=sum(len(a["trace"]) for a in calls),repeated=repeated,identical=same,
            peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024))
        with patch.object(q,"OUT",OUT):
            q.dump(name,calls)
        save("configurations.json",config)
        print(name,config["runs"][name],flush=True)


def replay(rows,model,name):
    with patch.object(q,"OUT",OUT if model==X else OLD):
        run,calls,s,o = q.replay(rows,name)
    for k,r in run.items():
        for x in r["items"]:
            x["status"] = s[k][1].slots[x["slot"]].status
            assert x["answer_score"]==x["start_logit"]+x["end_logit"]
            assert x["null_score"]==x["null_start"]+x["null_end"]
    return run,calls,s,o


def audit_tokenizer(rows,model,tokenizer,out):
    """Context offsets are independent of the preceding question. Check on B."""
    count = defaultdict(int)
    for k,r in rows.items():
        text = r["message"]
        if not r["items"]:
            continue
        enc = tokenizer([x["question"] for x in r["items"]],[text]*len(r["items"]),
                        truncation=False,return_offsets_mapping=True)
        for i,x in enumerate(r["items"]):
            offsets = [p for p,seq in zip(enc.offset_mapping[i],enc.sequence_ids(i)) if seq==1]
            if i==0:
                ref = offsets
            assert offsets==ref and len(enc.input_ids[i])==x["tokens"]
            assert x["start"] in {a for a,b in offsets} and x["end"] in {b for a,b in offsets}
            count["invalid"] += sum(not 0<=a<=b<=len(text) for a,b in offsets)
            count["zero_width"] += sum(a==b for a,b in offsets)
        valid = [(a,b) for a,b in ref if 0<=a<b<=len(text)]
        spans = {text[a:b] for i,(a,_) in enumerate(valid) for _,b in valid[i:] if text[a:b].strip()}
        for z,expected in r["expected"].items():
            for v in expected if isinstance(expected,list) else [expected]:
                raw = v in spans
                norm = raw or any(values_match(v,s,slot_name=z,dataset=k[0],mode="normalised") for s in spans)
                count["values"] += 1
                count["strict"] += raw
                count["normalised"] += norm
                if not raw:
                    out["unaligned"].append(dict(model=model,key=k,slot=z,value=v,normalised=norm,
                        literal=v in text,start_available=any(text.startswith(v,a) for a,b in valid),
                        end_available=any(text[:b].endswith(v) for a,b in valid)))
    assert count["values"]==516
    out["tokenisation"].append(dict(model=model,**count))


def timing(calls):
    ms = sorted(x["latency_ms"] for x in calls.values())
    n = sum(len(x["trace"]) for x in calls.values())
    return dict(**latency_metrics(ms),requests=len(ms),questions=n,p99_ms=ms[math.ceil(.99*len(ms))-1],
        total_s=sum(ms)/1000,per_question_ms=sum(ms)/n if n else None,
        max_tokens=max((t["tokens"] for a in calls.values() for t in a["trace"].values()),default=0))


def data_slices(run,s,o,calls,meta,out):
    fields = q.slices(run)
    groups = defaultdict(list)
    for k,r in run.items():
        for z in ("all",k[0],r["language"],"chained" if "chain" in r else "standalone",
                  "requested/"+str(len(r["to_extract"])),"task/"+k[0]+"/"+r["task"]):
            groups[z].append(k)
        if any("distract" in tag for tag in r["tags"]):
            groups["distractor"].append(k)
    for g,keys in groups.items():
        dest = "languages" if g in c.LANGS else "tasks" if g.startswith("task/") else "capabilities"
        latency = timing({k:calls[k] for k in keys})
        if g.startswith("requested/"):
            out["latency_by_count"].append(dict(**meta,group=g,**latency))
        for kind,sc in (("actual",s),("oracle",o)):
            out[dest].append(dict(**meta,kind=kind,group=g,mean_ms=latency["mean_ms"],
                                  **c.summary({k:sc[k] for k in keys})))
    for g,pairs in fields.items():
        if g in groups:
            continue
        dest = "slots" if g.startswith("slot/") else "types" if g.startswith("type/") else "capabilities"
        for kind,sc in (("actual",s),("oracle",o)):
            out[dest].append(dict(**meta,kind=kind,group=g,**c.subset_metrics(sc,pairs)))
    return fields


def calibration(run,fold,name,out):
    results = defaultdict(list)
    q.calibrate(run,fold,name,results)
    for i in range(5):
        _,valid = c.split(run,fold,i)
        results["calibration_folds"].append(dict(name=name,method="zero",fold=i+1,
            **c.summary(c.scored(valid,c.reconstruct(valid)))))
    results["calibration"].append(dict(name=name,method="zero",**c.summary(c.scored(run,c.reconstruct(run)))))
    for label,items in results.items():
        out[label].extend(items)
    points = c.sweep(run)
    out["thresholds"].extend(dict(name=name,**p) for p in points)
    for objective in ("micro_f1","sample_exact_match_accuracy","nonempty_em"):
        out["apparent"].append(dict(name=name,objective=objective,budget=100,**c.choose(points,objective)))
    for budget in (1,2,5,10,15,20,25,30):
        for objective in ("micro_f1","micro_recall"):
            out["apparent"].append(dict(name=name,objective=objective,budget=budget,
                **c.choose(points,objective,budget)))
    return {method:c.scored(run,{c.key(x):x["prediction"] for x in results["oof"] if x["method"]==method})
            for method in ("global","global_5","category_5")}


def sample_records(run,calls,s,o,fold,name,out):
    for k,r in run.items():
        a = calls[k]
        meta = dict(key=k,agent=r["agent"],task=r["task"],name=name,diagnostic=name=="C",
            group=c.cluster(k,r),fold=fold[k]+1,chain=r.get("chain"),context=r["message"],
            language=r["language"],question_language=a["question_language"])
        out["predictions"].append(dict(**meta,expected=r["expected"],prediction=a["prediction"],
            exact=s[k][1].exact_match,latency_ms=a["latency_ms"],error_type=a["error_type"]))
        for x in r["items"]:
            z = x["slot"]
            out["diagnostics"].append({**meta,**{t:v for t,v in x.items() if t!="forced"},
                **asdict(s[k][1].slots[z]),"prediction":a["prediction"].get(z),
                "strict":s[k][0].slots[z].status,"oracle":o[k][1].slots[z].status,
                "candidate":asdict(x["forced"])})


def paired(rows,models,name,out):
    # Experiment 3 group draw and metric definitions, with two additional slices.
    estimate = q.bootstrap(rows)
    clusters = sorted({c.cluster(k,r) for k,r in rows.items()})
    n = len(clusters)
    weights = np.random.default_rng(42).multinomial(n,[1/n]*n,size=10000)
    def values(model):
        run,calls,s,o = models[model]
        totals = np.zeros((n,4))
        for k,(_,score) in s.items():
            for z,y in score.slots.items():
                for i,use in enumerate([run[k]["input_types"][z] in ("text","title"),run[k]["language"]=="ar"]):
                    if use:
                        totals[clusters.index(c.cluster(k,run[k])),2*i:2*i+2] += [2*y.tp,2*y.tp+y.fp+y.fn]
        a = weights@totals
        return np.column_stack([estimate(s,o),a[:,0]/a[:,1],a[:,2]/a[:,3]])
    diffs = 100*(values(X)-values(M))
    for i,metric in enumerate(("micro_f1","sample_exact_match_accuracy","nonempty_em","oracle_f1","absent_slot_fpr","free","ar")):
        lo,hi = np.quantile(diffs[:,i],[.025,.975])
        out["bootstrap"].append(dict(name=name,metric=metric,low_pp=float(lo),high_pp=float(hi)))


def coverage(ner,models,name,out):
    m,x = (models[z][2] for z in (M,X))
    def exact(pool):
        return {(k,z) for s in pool for k,(_,a) in s.items() for z,y in a.slots.items()
                if y.status in ("exact","correct_absence")}
    def solved(pool):
        return set().union(*(c.solved(s) for s in pool))
    def complete(fields):
        return {k for k,(_,a) in m.items() if all((k,z) in fields for z in a.slots)}
    prior = ner+[m]
    extra = exact([x])-exact(prior)
    hits = sum(x[k][1].slots[z].status=="exact" for k,z in extra)
    for label,pool in (("M",[m]),("X",[x]),("MX",[m,x]),("NER",ner),("NER+M",prior),
                       ("NER+X",ner+[x]),("all",prior+[x])):
        f = exact(pool)
        out["coverage"].append(dict(name=name,pool=label,request=len(solved(pool)),slot=len(complete(f)),
            slot_gain=len(complete(f)-solved(pool)),populated=sum(z in models[M][0][k]["expected"] for k,z in f),
            absent=sum(z not in models[M][0][k]["expected"] for k,z in f)))
    out["complementarity"].append(dict(name=name,x_exclusive=len(c.solved(x)-solved(prior)),
        both_qa=len(c.solved(x)&c.solved(m)),qa_only=len(solved([x,m])-solved(ner)),
        neither=273-len(solved(prior+[x])),additional_populated=hits,additional_absent=len(extra)-hits,
        added_slot_requests=len(complete(exact(prior+[x]))-complete(exact(prior)))))


LOW = dict(zip(c.NER,("simple_english_off_A_0.55","structured_descriptive_english_off_flat_0.90",
                      "structured_readable_english_off_flat_0.90","hybrid_ar_first_off_A_0.55")))


def references(rows,groups,out):
    with (c.RESULTS/"gliner_x_study/efficiency.csv").open() as f:
        peaks = {a["name"]:float(a["peak_GiB"]) for a in csv.DictReader(f)}
    ner = []
    for model,(folder,base,best) in c.NER.items():
        for stage,path in (("fixed",base),("selected",best),("conservative",LOW[model])):
            source = c.RESULTS/folder/"dev"/path
            calls = load_dataset(source/"predictions.jsonl")
            pred = {c.key(a):a["prediction"] for a in calls}
            assert pred.keys()==rows.keys()
            scores = c.scored(rows,pred)
            saved = c.read(source/"report.json")["overall"]
            assert aggregate_metrics(s for _,s in scores.values())==saved["normalised"]
            ms = latency_metrics([a["latency_ms"] for a in calls])["mean_ms"]
            out["comparison"].append(dict(stage=stage,config=path,peak_GiB=peaks[model],
                **q.compare(model,scores,groups,ms)))
            if stage=="selected":
                ner.append(scores)
    return ner


def analyse(rows):
    config = c.read(OUT/"configurations.json")
    maps,fold = mappings(rows),q.assignment(rows)
    assert config["files"]["model.safetensors"]==SHA
    c.enrich(rows)
    out = defaultdict(list)
    ner = references(rows,q.slices(rows),out)
    for name in NAMES:
        pair = {}
        metrics = {}
        for model in (M,X):
            run,calls,s,o = pair[model] = replay(rows,model,name)
            for k,r in run.items():
                lang,table = q.questions(maps,name,inputs(r),r["task"])
                assert lang==calls[k]["question_language"]
                assert table=={x["slot"]:x["question"] for x in r["items"]}
            meta = dict(model=model,name=name,diagnostic=name=="C")
            if name=="B":
                tok = AutoTokenizer.from_pretrained(CHECKPOINT if model==X else qa.CHECKPOINT,
                    local_files_only=True,trust_remote_code=False,use_fast=True)
                audit_tokenizer(run,model,tok,out)
            groups = data_slices(run,s,o,calls,meta,out)
            if model==X:
                sample_records(run,calls,s,o,fold,name,out)
                oof = calibration(run,fold,name,out)
                peak = config["runs"][name]["peak_bytes"]/2**30
            else:
                old = load_dataset(OLD/"oof.jsonl")
                oof = {method:c.scored(run,{c.key(a):a["prediction"] for a in old
                    if a["name"]==name and a["method"]==method}) for method in ("global","category_5")}
                peak = c.read(c.BASE/"configuration.json")["peak_rss_bytes"]/2**30
            latency = timing(calls)
            out["efficiency"].append(dict(**meta,peak_GiB=peak,**latency))
            for stage,sc in (("fixed",s),("selected",s),("conservative",oof["category_5"]),("oracle",o)):
                if stage=="fixed" and name!="B":
                    continue
                out["comparison"].append(dict(stage=stage,config=name,diagnostic=name=="C",peak_GiB=peak,
                    **q.compare(model,sc,groups,latency["mean_ms"])))
            m = q.totals(name,s,{})
            m = {k:v for k,v in m.items() if not k.endswith("_delta_pp")}
            m.update(model=model,diagnostic=name=="C",meets_5=m["absent_slot_fpr"]<=.05,**latency)
            out["summary"].append(m)
            om = c.summary(o)
            out["oracle"].append(dict(**meta,**om,rejected=om["tp"]-m["tp"],
                rejected_rate=1-m["tp"]/om["tp"],unreachable=om["fn"]-om["fp"]))
            if name in ("B","C"):
                for scenario in "ABCDE":
                    sc = c.scored(run,c.reconstruct(run,scenario))
                    out["scenarios"].append(dict(**meta,scenario=scenario,**c.summary(sc)))
            stats,sep,roc,_ = c.separability(run)
            out["distributions"].extend(dict(**meta,**a) for a in stats)
            for target,record in sep.items():
                out["answerability"].append(dict(**meta,target=target,**record))
            out["roc"].extend(dict(**meta,fpr=f,tpr=t) for f,t in roc["Presence"])
            trimmed = c.scored(run,c.reconstruct(run,clean=True))
            assert all(s[k][1]==trimmed[k][1] for k in run)
            accepted = [x["answer"] for x in c.all_items(run) if x["margin"]>0]
            out["trim"].append(dict(**meta,leading=sum(v!=v.lstrip() for v in accepted),
                trailing=sum(v!=v.rstrip() for v in accepted),raw_f1=m["strict_micro_f1"],
                gains=sum(trimmed[k][0].slots[z].tp>a.tp for k,(v,_) in s.items() for z,a in v.slots.items()),
                losses=sum(trimmed[k][0].slots[z].tp<a.tp for k,(v,_) in s.items() for z,a in v.slots.items()),
                **aggregate_metrics(v for v,_ in trimmed.values())))
            metrics[model] = dict(m,oracle_f1=om["micro_f1"],oracle_em=om["sample_exact_match_accuracy"],
                presence_auc=sep["Presence"]["auc"],candidate_auc=sep["Correct if present"]["auc"],
                **{g:c.subset_metrics(s,groups[g])["micro_f1"] for g in ("ar","en","mixed","free","long","shared")})
        for z in q.RATES+["oracle_f1","oracle_em","presence_auc","candidate_auc","en","ar","mixed","free","long","shared","mean_ms"]:
            a,b = metrics[M][z],metrics[X][z]
            out["differences"].append(dict(name=name,metric=z,mdeberta=a,xlm=b,delta=(b-a)*(1 if z=="mean_ms" else 100)))
        paired(rows,pair,name,out)
        coverage(ner,pair,name,out)
        print(name,metrics[X]["micro_f1"],metrics[X]["exact_sample_count"],flush=True)
    for row in out["calibration"]:
        folds = [a for a in out["calibration_folds"] if a["name"]==row["name"] and a["method"]==row["method"]]
        assert len(folds)==5
        f1 = [a["micro_f1"] for a in folds]
        fpr = [a["absent_slot_fpr"] for a in folds]
        out["fold_ranges"].append(dict(name=row["name"],method=row["method"],min_f1=min(f1),max_f1=max(f1),
            min_fpr=min(fpr),max_fpr=max(fpr),folds_over_5=sum(v>.05 for v in fpr)))
    with patch.object(q,"OUT",OUT):
        for file,records in out.items():
            (q.dump if file in ("predictions","diagnostics","oof") else q.export)(file,records)
        report(out,config)


def examples(out):
    old = {(a["name"],c.key(a),a["slot"]):a for a in load_dataset(OLD/"diagnostics.jsonl") if a["name"]=="B"}
    current = {(a["name"],c.key(a),a["slot"]):a for a in out["diagnostics"]}
    ner = {m:{c.key(a):a["prediction"] for a in load_dataset(c.RESULTS/folder/"dev"/best/"predictions.jsonl")}
           for m,(folder,_,best) in c.NER.items()}
    found = {}
    for (_,k,z),b in old.items():
        if b["expected"] is None:
            continue
        x = current["B",k,z]
        alt = current["C",k,z]
        preds = {m:p[k].get(z) for m,p in ner.items()}
        wrong = all(c.score_slot(b["expected"],v,slot_name=z,dataset=k[0],mode="normalised").status!="exact"
                    for v in preds.values())
        mx,xx = b["status"]=="exact",x["status"]=="exact"
        for label,ok in [("XLM-R only among QA",xx and not mx),("mDeBERTa only among QA",mx and not xx),
                         ("Both QA correct, all NER wrong",wrong and mx and xx),
                         ("All six wrong",wrong and not mx and not xx),
                         ("Task wording changes the answer",x["answer"]!=alt["answer"] and alt["status"]=="exact" and not xx),
                         ("Rejected correct XLM-R span",x["margin"]<=0 and x["candidate"]["status"]=="exact")]:
            if ok and label not in found:
                sample = dict(key=k,message=x["context"],slot=z,expected=x["expected"],NER=preds)
                for title,item in [("mDeBERTa B",b),("XLM-R B",x),("XLM-R C diagnostic",alt)]:
                    sample[title] = {t:item[t] for t in ("question","answer","margin","prediction","status")}
                found[label] = "## "+label+"\n\n~~~json\n"+json.dumps(sample,ensure_ascii=False,indent=2)+"\n~~~"
    return list(found.values())


def page(name,title,*blocks):
    (OUT/(name+".md")).write_text("\n\n".join(["# "+title,*blocks])+"\n")


def report(out,cfg):
    def table(file,fields,where=lambda a:True):
        return q.table([a for a in out[file] if where(a)],fields)
    def compare(file,metric,title,where=lambda a:True):
        data = [a for a in out[file] if where(a)]
        series = {m:[x[metric] for x in data if x["model"]==m] for m in (M,X)}
        q.chart(title,title.replace("_"," "),list(NAMES),series)
    compare("summary","micro_f1","Normalised_F1")
    compare("languages","micro_f1","Arabic_F1",lambda a:a["kind"]=="actual" and a["group"]=="ar")
    compare("answerability","auc","Presence_AUC",lambda a:a["target"]=="Presence")
    with patch.object(c,"OUT",OUT):
        c.plot("fpr","Apparent global threshold sweeps","Absent-slot false positive rate",
               {n:[(a["absent_slot_fpr"],a["micro_f1"]) for a in out["thresholds"] if a["name"]==n]
                for n in NAMES},ymax=.6)
    bars = [a for a in out["coverage"] if a["name"] in ("B","C")]
    q.chart("coverage","Retrospective coverage", [a["name"]+" "+a["pool"] for a in bars],
            {z:[a[z]/273 for a in bars] for z in ("request","slot")})
    q.chart("latency","Mean CPU request latency (ms)",list(NAMES),
            {m:[a["mean_ms"]/100 for a in out["efficiency"] if a["model"]==m] for m in (M,X)})
    latency_file = OUT/"latency.svg"
    latency_file.write_text(latency_file.read_text().replace("%</text>"," ms</text>"))
    fixed = [a for a in out["comparison"] if a["stage"]=="fixed"]
    q.chart("fixed","Fixed development baselines",[a["name"] for a in fixed],
            {"Normalised F1":[a["micro_f1"] for a in fixed],"Non-empty EM":[a["nonempty_em"] for a in fixed]})
    note = "C requires task metadata and is diagnostic throughout. B, D, G, B-ar and B-route use only interface inputs. Rates are fractions. All runs cover development only."
    page("qa_comparison","Paired QA results",note,
         "Positive deltas mean larger XLM-R values. Changes are in percentage points except mean latency in ms. Lower false positive rates and latency are preferable. The timing runs are historical for mDeBERTa.",
         "![F1](Normalised_F1.svg)",table("differences","name metric mdeberta xlm delta"),
         "## Paired uncertainty","10,000 paired group bootstrap draws over 218 development groups, seed 42. Percentile 95% pointwise intervals. No correction for selection. Interpret as exploratory.",
         table("bootstrap","name metric low_pp high_pp"))
    parts = []
    for stage,title in [("fixed","Fixed baselines"),("selected","Selected NER and frozen QA alternatives at zero"),
                        ("conservative","Frozen conservative NER and category OOF QA"),("oracle","Retrospective perfect QA presence")]:
        parts.extend(["## "+title,table("comparison","name config micro_f1 strict_micro_f1 sample_exact_match_accuracy nonempty_em absent_slot_fpr en ar free long shared mean_ms peak_GiB",
                                       lambda a:a["stage"]==stage)])
    page("comparison","Six checkpoints",note,
         "X denotes GLiNER-X Large. Multi denotes GLiNER2.5 Multi. NER memory uses historical best-run profiles on 40 development requests. QA memory uses baseline or process peaks. Oracle and calibrated rows inherit the raw inference cost. No oracle selector was timed.","![Fixed](fixed.svg)",*parts)
    page("oracle_analysis","Candidate quality",note,
         "Retrospective forced best span on populated fields with absent fields suppressed. TP counts available correct values. FP counts incorrect candidates. FN adds 23 beyond the single-answer ceiling. Rejected includes individual list hits.",
         table("oracle","model name tp fp fn rejected rejected_rate unreachable micro_f1 sample_exact_match_accuracy nonempty_em exact_slot_accuracy"),
         "## Intervention analysis","A uses zero. B suppresses absent fields. C forces populated fields. D does both. E always answers. Scenario letters are independent of question names.",
         table("scenarios","model name scenario tp fp fn micro_f1 exact_sample_count nonempty_em unexpected_slot_count"))
    page("calibration","Calibration on saved XLM-R margins",note,
         "Every distinct margin plus zero and the boundary below the minimum. Ties abstain. Apparent optima reuse labels. Budgets constrain the integer count of false fills. See apparent.csv and thresholds.csv.",
         "![Thresholds](fpr.svg)",table("apparent","name objective budget threshold micro_f1 micro_recall exact_sample_count nonempty_em unexpected_slot_count absent_slot_fpr"),
         "## Grouped five-fold validation","Thresholds fitted exclusively on four folds. Category fits require 15 examples of each class and use Experiment 2 global fallback. No strategy selection model. See calibration_folds.csv for thresholds and individual folds.",
         table("calibration","name method micro_f1 micro_recall exact_sample_count nonempty_em unexpected_slot_count absent_slot_fpr"),
         table("fold_ranges","name method min_f1 max_f1 min_fpr max_fpr folds_over_5"))
    page("answerability_analysis","No-answer discrimination",note,
         "Margins are scores, not probabilities. Candidate correctness uses exact slots. AP groups ties. Overlap sums the smaller mass per unit margin bin. See distributions.csv for quantiles and oracle.csv for rejection rates.",
         "![AUC](Presence_AUC.svg)",table("answerability","model name target positive negative auc ap overlap fp_zero fn_zero"))
    page("language_analysis","Message and question language",note,
         "B-ar asks in Arabic and B-route selects Arabic when Arabic-block letters outnumber ASCII letters. No language labels are used for routing. Mixed has 20 requests. Oracle rows inherit actual latency.",
         "![Arabic](Arabic_F1.svg)",table("languages","model name kind group sample_count micro_precision micro_recall micro_f1 sample_exact_match_accuracy nonempty_em absent_slot_fpr false_empty_prediction_rate exact_slot_accuracy mean_ms"),
         "## Arabic diagnostics","Possible clitic marks initial و ب ل ف ك followed by an Arabic letter. This includes some names. No stripping. Small supports are descriptive.",
         table("capabilities","model name group expected_slot_count tp fp fn micro_f1",lambda a:a["kind"]=="actual" and a["name"] in ("B","B-ar") and a["group"] in {"ar/"+z for z in ("time","date","city","person","free","shared","possible_clitic")}))
    page("capability_analysis","Development slices",note,
         "Free means text or title. Shared requires repeated exact semantic types. Long uses over five Stage 1 tokens in any gold answer. Long and short are populated subsets. Multiple has 44 values on 21 slots and at most 21 possible hits. Tags containing distract identify distractors. Groups overlap. Support below 30 requests or values is small. See slots.csv, types.csv, tasks.csv and capabilities.csv for both actual and oracle results.",
         table("capabilities","model name kind group sample_count expected_slot_count tp fp fn micro_f1 exact_slot_accuracy",lambda a:a["group"] in ("free","long","short","shared","structured","multiple","distractor","chained","standalone","personal","site")))
    page("complementarity","Retrospective complete requests",note,
         "M denotes mDeBERTa and X denotes XLM-R. Each row uses one fixed question strategy per QA model. The NER pool uses four saved development-optimised configurations. Whole-slot selection chooses an existing complete value, list or omission. No fragments are combined. Additional counts measure XLM-R beyond NER plus M.",
         "![Coverage](coverage.svg)",table("complementarity","name x_exclusive both_qa qa_only neither additional_populated additional_absent added_slot_requests"),
         table("coverage","name pool request slot slot_gain populated absent"))
    page("tokenisation_analysis","Span alignment",note,
         "Enumerated valid ordered B context endpoint pairs against every expected value. Half-open Python slices. Unsupported raw starts and ends and residual normalised failures are in unaligned.csv. Zero-width offsets are excluded. Truncation disabled. All emitted slices verified.",
         table("tokenisation","model values strict normalised invalid zero_width"),
         "## Separate surrounding whitespace trim","Leading and trailing counts refer to accepted predictions. Gains and losses compare strict individual hits. Every normalised result remained unchanged.",
         table("trim","model name leading trailing raw_f1 micro_precision micro_recall micro_f1 gains losses exact_sample_count"))
    totals = [a for a in out["efficiency"] if a["model"]==X]
    page("efficiency","Uncached CPU performance",note,
        f"{cfg['parameters']:,} unique parameters. {cfg['weight_bytes']:,} bytes. Loading {cfg['loading_seconds']:.3f} seconds. Four intra-op and ten inter-op threads. Ten warmups. FP32 CPU. {sum(a['questions'] for a in totals):,} questions across {sum(a['forwards'] for a in cfg['runs'].values())} measured batches in {sum(a['total_s'] for a in totals):.2f} seconds. Three zero-field requests per policy skipped the forward pass.",
        "XLM-R timers include lookup, routing, tokenisation, forward, decoding and conversion. All requests uncached. Peak is cumulative process RSS. Historical mDeBERTa Experiment 3 lookups excluded routing preparation. Its memory is the Experiment 1 reference. P95 and P99 use nearest ranks. See latency_by_count.csv.",
        "![Timing](latency.svg)",table("efficiency","model name mean_ms median_ms p95_ms p99_ms total_s per_question_ms max_tokens peak_GiB"))
    page("error_analysis","Paired development examples",note,
         "Success means complete normalised agreement on the specified field. NER uses saved optimised outputs. Raw slices preserve leading spaces. Negative and zero margins suppress the best candidate.",*examples(out))


    page("checkpoint","Checkpoint verification",
        f"[Official card](https://huggingface.co/{MODEL}/blob/{REV}/README.md) and [pinned files](https://huggingface.co/{MODEL}/tree/{REV}). Revision {REV}. MIT. Model SHA-256 {SHA}. Only model.safetensors, config and fast-tokenizer JSON files downloaded. The alternative PyTorch binary was unnecessary. Local-only loading, remote code disabled. Existing Python {cfg['python']}, Torch {cfg['packages']['torch']} and Transformers {cfg['packages']['transformers']}.",
        "The [XLM-R base encoder](https://huggingface.co/FacebookAI/xlm-roberta-base) was pretrained on filtered multilingual Common Crawl in 100 languages. The deepset card describes distillation from deepset/xlm-roberta-large-squad2 with SQuAD 2.0 training and development evaluation, 74.07 EM and 76.40 F1. Its reported training length was 384. The card supplies no Arabic-specific fine-tuning or QA result. The configuration's English label and multilingual encoder alone cannot establish Arabic task performance.",
        "The encoder has 12 layers, 12 heads, width 768 and a two-logit QA projection. Fast SentencePiece tokenizer via tokenizer.json. Right padding ID 1. XLM-R uses <s> Q </s></s> M </s> with CLS at 0. Its 514 position embeddings allow 512 input tokens because real positions begin at 2. mDeBERTa uses a single separator and a 512-position limit. Both use sequence IDs for context, ignoring special tokens and padding.",
        "Training and evaluation on SQuAD 2.0 support unanswerable questions. The model exposes start/end logits without a separate classifier. The [Transformers SQuAD v2 decoder](https://github.com/huggingface/transformers/blob/v4.57.1/examples/pytorch/question-answering/utils_qa.py) uses the CLS logit sum for null. The card does not prescribe a production threshold. Our controlled decoder compares the best ordered nonblank context endpoint sum against CLS and abstains on ties. All valid lengths are eligible. Margins are uncalibrated.")
    links = ["checkpoint","qa_comparison","comparison","oracle_analysis","calibration","answerability_analysis",
             "language_analysis","capability_analysis","tokenisation_analysis","efficiency","complementarity","error_analysis"]
    page("report","Experiment 4 · XLM-R versus mDeBERTa",note,
         (OUT/"findings.md").read_text() if (OUT/"findings.md").exists() else "",
         "## Raw zero-threshold results","B original English, C external task context, D semantic role, G explicit presence, B-ar Arabic, B-route script routing. 273 requests, 254 non-empty, 516 gold values, 493 populated and 769 absent slots. Precision uses TP plus FP. See summary.csv for all counts and rates.",
         table("summary","model name micro_precision micro_recall micro_f1 strict_micro_precision strict_micro_recall strict_micro_f1 exact_sample_count nonempty_exact_count nonempty_em absent_slot_fpr meets_5"),
         table("summary","model name tp fp fn exact_slot_count missing_slot_count incorrect_slot_count unexpected_slot_count false_empty_sample_count inference_failure_count"),
         *[f"[{a.replace('_',' ').title()}]({a}.md)" for a in links])


if __name__=="__main__":
    {"infer":infer,"analyse":analyse}[sys.argv[1]](development())
