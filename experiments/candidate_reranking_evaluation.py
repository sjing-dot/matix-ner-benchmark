"""Paired evaluation and local error ledger. Gold enters only after predictions are frozen."""
from collections import Counter,defaultdict
import numpy as np
from experiments.candidate_reranking_study import (
    OUT,MODELS,SOURCES,anchor,metric,rate,old,vals,label,lines,records,oracle,write,load,snapshot,read,
)
from evaluation.metrics import score_slot

PRINCIPAL = ("selected.f1","selected.f1_5","single.f1","dual.f1","R3_C.f1","R4_C.f1","R4_A.f1","R4_D.f1","R5_C.f1")


def group_weights(st):
    clusters = defaultdict(list)
    for k in st.rows:
        clusters[st.group[k]].append(k)
    return old.sample_weights(list(st.rows),list(clusters.values()),np.random.default_rng(42))


def vector(st,p,base):
    before = old.evaluate(st.rows,base)
    now = old.evaluate(st.rows,p)
    rows = []
    for k,r in st.rows.items():
        s,b = now[k],before[k]
        omitted = [z for z,x in b.slots.items() if x.status=="missing"]
        rows.append([sum(x.tp for x in s.slots.values()),sum(x.fp for x in s.slots.values()),
            sum(x.fn for x in s.slots.values()),sum(x.status=="exact" for x in s.slots.values()),len(r["expected"]),
            s.exact_match,1,s.exact_match and bool(r["expected"]),bool(r["expected"]),
            sum(x.status=="unexpected" for x in s.slots.values()),len(r["absent"]),
            sum(s.slots[z].tp for z in omitted),sum(b.slots[z].fn for z in omitted)])
    return np.array(rows,dtype=float)


def draws(w,arr):
    t,p,n,c,y,e,m,h,b,a,d,r,g = np.vstack([arr.sum(0),w@arr]).T
    return dict(f1=2*t/(2*t+p+n),recall=t/(t+n),pop=c/y,em=e/m,nonempty_em=h/b,fpr=a/d,recovery=r/g)


def compare(st,source,name,draw,base,vs):
    for z,x in draw.items():
        if z=="recovery" and vs!="reference":
            continue
        for key,v in [(z,x),("delta_"+z,x-base[z])]:
            if vs!="reference" and key==z:
                continue
            lo,hi = np.percentile(v[1:],[2.5,97.5])
            st.output["intervals"].append(dict(source=source,run=name,vs=vs,metric=key,point=v[0],lower=lo,upper=hi))


def slot_delta(r,z,base,p):
    a,b = [],[]
    for pred in (base,p):
        values = vals(pred.get(z))
        pairs = old.aligned(vals(r["expected"].get(z)),values,r["dataset"],z)
        a.append(set(pairs))
        b.append(Counter(x for j,x in enumerate(values) if j not in pairs.values()))
    return len(a[1]-a[0]),len(a[0]-a[1]),sum((b[1]-b[0]).values())


def groups(st,k,z):
    r = st.rows[k]
    t = r["types"][z]
    g = vals(r["expected"].get(z))
    tags = [r["language"],k[0],r["conversation"],"free" if t in old.FREE else "structured","slot/"+z]
    if g:
        tags.append("long" if max(map(old.token_count,g))>5 else "short")
    if len(g)>1:
        tags.append("multiple")
    if list(r["types"].values()).count(t)>1:
        tags.append("shared")
    if k in st.overlap:
        tags.append("overlap")
    return tags


def details(st,source,name,p,base,choices,principal):
    m = anchor(source)
    peer = "Multi" if m=="Saudi" else "Saudi"
    now,before = old.evaluate(st.rows,p),old.evaluate(st.rows,base)
    solved = sum(v.exact_match and st.rows[k]["id"] in st.cohort[m] for k,v in now.items())
    stats = Counter()
    agg = defaultdict(list)
    sample_counts = Counter()
    for i,(key,z) in enumerate(st.fields):
        r = st.rows[key]
        g = vals(r["expected"].get(z))
        original,new = base[key],p[key]
        a,x = before[key].slots[z],now[key].slots[z]
        gain,lost,fp = slot_delta(r,z,original,new)
        added = Counter(vals(new.get(z)))-Counter(vals(original.get(z)))
        pairs = old.aligned(g,vals(new.get(z)),r["dataset"],z)
        matched_new = Counter(vals(new.get(z))[j] for j in pairs.values())
        stats["introduced"] += sum(added.values())
        stats["introduced_hits"] += sum((added & matched_new).values())
        stats["new_tp"] += gain
        stats["lost_tp"] += lost
        stats["new_fp"] += fp
        blank = z not in original
        missed = a.status=="missing"
        old_ok,new_ok = a.status in old.GOOD,x.status in old.GOOD
        pool = st.pools[source][i]
        k = choices[st.fold[key]] if choices else 20
        subset = [h for h in pool if h["rank"]<=k]
        if blank and z in new:
            stats["fills"] += 1
            stats["fill_tp"] += x.tp
            stats["fill_fp"] += x.fp
        if missed:
            stats["omissions"] += 1
            stats["missing_values"] += len(g)
            stats["recovered"] += x.tp
            stats["recovered_fields"] += new_ok
            stats["available"] += sum(any(j in label(r,z,h) for h in subset) for j in range(len(g)))
        if not principal:
            continue
        best = oracle(r,z,subset,None,"A")
        check = score_slot(r["expected"].get(z),best,slot_name=z,dataset=r["dataset"],mode="normalised")
        for tag in groups(st,key,z):
            agg[tag].append((key,bool(g),old_ok,new_ok,check.status in old.GOOD,missed,new_ok and missed,
                             x.tp if missed else 0,old_ok and not new_ok,fp))
        selected = [h for h in subset if h["text"] in vals(new.get(z))]
        matched = [h for h in subset if label(r,z,h)]
        reason = None
        if not new_ok:
            if not g:
                reason = "absent filled"
            elif not matched:
                reason = "outside K" if any(label(r,z,h) for h in pool) else "outside pool"
            elif x.tp and x.fn:
                reason = "partial list"
            elif z not in new:
                reason = "valid alternative rejected"
            elif x.fn:
                reason = "wrong selection"
            else:
                reason = "surplus or order"
            st.output["remaining_errors"].append(dict(source=source,run=name,id=r["id"],slot=z,reason=reason,
                k=k,best_rank=matched[0]["rank"] if matched else None,free=r["types"][z] in old.FREE,
                role=any(label(r,u,h) for h in selected for u in r["expected"] if u!=z),
                overlap=key in st.overlap,shared=list(r["types"].values()).count(r["types"][z])>1,
                outranked=bool(matched and matched[0]["rank"]>1),previous=a.status))
        categories = {"successful recovery":missed and new_ok,"incorrect recovery":blank and z in new and not new_ok,
            "damaged":old_ok and bool(g) and not new_ok,"successful rejection":a.status=="unexpected" and new_ok,
            "high wrong":any(h["p"]>=.9 and not label(r,z,h) for h in subset),
            "low correct":any(h["p"]<.10 for h in matched) and new_ok,
            "unavailable":bool(g) and not matched,"disagreement":st.pred[m][key].get(z)!=st.pred[peer][key].get(z)}
        for cat,ok in categories.items():
            if ok and sample_counts[cat]<2:
                st.output["recovery_examples"].append(dict(source=source,run=name,id=r["id"],message=r["message"],
                    category=cat,slot=z,type=r["types"][z],expected=g,original=original.get(z),final=new.get(z),
                    peer=st.pred[peer][key].get(z),k=k,reason=reason,candidates=subset))
                sample_counts[cat] += 1
    for tag,values in agg.items():
        keys,pop,orig,reranked,ceil,miss,restored,hits,broke,fps = zip(*values)
        count = len(keys)
        result = dict(source=source,run=name,group=tag,requests=len(set(keys)),fields=count,populated=sum(pop),
            original=sum(orig)/count,accuracy=sum(reranked)/count,oracle=sum(ceil)/count,missed=sum(miss),
            recovered=sum(restored),recovered_values=sum(hits),damaged=sum(broke),new_fp=sum(fps),
            net=sum(reranked)-sum(orig),delta=(sum(reranked)-sum(orig))/count)
        if tag.startswith("slot/"):
            st.output["slot_metrics"].append(result)
        elif tag in old.LANGS:
            st.output["language_metrics"].append(result)
        else:
            st.output["capability_metrics"].append(result)
    v = defaultdict(int,stats)
    return dict(**{k:v[k] for k in "new_tp lost_tp new_fp fills fill_tp fill_fp omissions missing_values recovered recovered_fields available".split()},
        cohort=solved,cohort_n=len(st.cohort[m]),recovery=rate(v["recovered"],v["missing_values"]),
        pool_recovery=rate(v["recovered"],v["available"]),new_precision=rate(v["introduced_hits"],v["introduced"]),
        gain_precision=rate(v["new_tp"],v["new_tp"]+v["new_fp"]),
        fill_precision=rate(v["fill_tp"],v["fill_tp"]+v["fill_fp"]),fill_accuracy=rate(v["recovered_fields"],v["fills"]),
        yield_per_fp=rate(v["new_tp"],v["new_fp"]))


def evaluate():
    st = load()
    runs = defaultdict(dict)
    choices = defaultdict(dict)
    for x in records(OUT/"selection.csv"):
        choices[x["source"],x["run"]][int(x["outer"])] = int(x["k"])
    for a in lines(OUT/"out_of_fold_predictions.jsonl"):
        k = tuple(a["key"])
        bucket = runs[a["source"],a["run"]]
        assert st.fold[k]==a["fold"] and k not in bucket
        bucket[k] = a["prediction"]
    w = group_weights(st)
    baseline = {m:draws(w,vector(st,st.pred[m],st.pred[m])) for m in MODELS}
    boot = {}
    for m in MODELS:
        runs[m,"R0"] = st.pred[m]
        runs[m,"Low"] = st.low[m]
    for (source,name),p in runs.items():
        m = anchor(source)
        low = "_L." in name
        base = st.low[m] if low else st.pred[m]
        assert p.keys()==st.rows.keys()
        data = metric(st.rows,p,base)
        principal = name in PRINCIPAL
        v = details(st,source,name,p,base,choices[source,name],principal)
        item = dict(source=source,run=name,reference="Low" if low else m,**data,**v)
        assert data["tp"]==sum(x.tp for s in old.evaluate(st.rows,base).values() for x in s.slots.values())+v["new_tp"]-v["lost_tp"]
        st.output["model_metrics"].append(item)
        for f in range(1,6):
            rows = {k:r for k,r in st.rows.items() if st.fold[k]==f}
            sub = {k:p[k] for k in rows}
            st.output["fold_metrics"].append(dict(source=source,run=name,fold=f,**metric(rows,sub,{k:base[k] for k in rows})))
        draw = draws(w,vector(st,p,base))
        boot[source,name] = draw
        compare(st,source,name,draw,draws(w,vector(st,base,base)) if low else baseline[m],"reference")
        if principal:
            compare(st,source,name,draw,baseline["Saudi"],"Saudi")
    for m in MODELS:
        compare(st,m,"dual.f1",boot[m,"dual.f1"],boot[m,"single.f1"],"single")
    compare(st,"Union","R4_C.f1",boot["Union","R4_C.f1"],boot["Saudi","R4_C.f1"],"Saudi R4")
    for row in records(OUT/"cohort.csv"):
        m,ident = row["model"],row["id"]
        key = tuple(ident.split("/",1))
        for name in PRINCIPAL:
            k = choices[m,name][st.fold[key]]
            solved = old.evaluate({key:st.rows[key]},{key:runs[m,name][key]})[key].exact_match
            st.output["cohort_results"].append(dict(**row,run=name,k=k,covered=row[f"top{k}"]=="True",solved=solved))
    for v in st.output["model_metrics"]:
        src,run = v["source"],v["run"]
        if run in PRINCIPAL or run in ("R0","Low"):
            st.output["cross_model_metrics"].append(v)
        if run.startswith(("single.","dual.","selected.")) or (src=="Union" and run.startswith("R4")):
            ref = next(x for x in st.output["model_metrics"] if x["source"]==src and x["run"]==run.split(".")[0]+".f1")
            st.output["fpr_tradeoffs"].append(dict(**v,recall_sacrificed=ref["recall"]-v["recall"]))
        st.output["recovery_metrics"].append(v)
    for name,items in st.output.items():
        write(name+(".jsonl" if name=="recovery_examples" else ".csv"),items)
    assert read(OUT/"archive_hashes.json")==snapshot()

