"""Stage 4.1.3 pooled evaluation, transition ledgers and paired inference."""
from collections import Counter,defaultdict
from itertools import product
import json
import numpy as np
from experiments.schema_reranking_study import (
    ARCH, HIST, OUT, ROOT, MODELS, PRIMARY, KS, FOLDS, ARMS, SEED, old, legacy, sel,
    vals, js, read, records, lines, save, state, populate, check_plan, protected)
from experiments import candidate_reranking_evaluation as ev

MAIN=("A","B","C","D","E","E_union","F","F_enriched","selected","adaptive","Low","R1_A","R1_B")
STATES=("exact","incorrect","partial","missing","correct_absence","unexpected")
METRICS=("f1","recall","pop","em","nonempty_em","fpr","recovery")

def name_for(m,arm,role,run):
    family,obj=run.split(".")
    if family=="single":name="C" if arm=="A" else "D" if arm==PRIMARY[m] else "D_"+arm
    elif family=="dual":name="F" if arm=="A" else "F_enriched"
    elif family=="native":name="R1_"+("A" if arm=="A" else "B")
    elif role=="ablation":name=arm+"_"+family
    elif family in ("selected","union","paired","pair_union"):
        name=dict(selected="selected",union="F_union",paired="E",pair_union="E_union")[family]
    else:name=arm+"_"+family
    return name+("@"+obj if obj!="f1" else "")

def unpack(st):
    entries={}
    choices={}
    for path in sorted(OUT.glob("*_choices.csv")):
        tag=path.name.removesuffix("_choices.csv")
        data=records(path)
        m,arm,role=tag.split("_",2)
        alias={}
        for x in data:
            name=alias[x["run"]]=name_for(m,arm,role,x["run"])
            f=int(x["outer"])
            assert (m,name,f) not in choices
            choices[m,name,f]={**x,"config":name,"outer":f,"k":int(x["k"]),"extra":int(x["extra"]),
                **{k:float(x[k]) for k in ("accepted","empty","fpr","recall","f1","em","nonempty_em")}}
        for x in lines(OUT/(tag+"_pred.jsonl")):
            k=tuple(x["key"])
            assert st.fold[k]==x["fold"]
            d=entries.setdefault((m,alias[x["run"]]),{})
            assert k not in d
            d[k]=x["prediction"]
    for m in MODELS:
        for a in ARMS:
            config="A" if a=="A" else "B" if a==PRIMARY[m] else "B_"+a
            entries[m,config]={tuple(x["id"].split("/")):x["prediction"] for x in lines(ARCH/f"{m}_{a}.jsonl")}
        entries[m,"Low"]=st.low[m]
        for obj in sel.OBJECTIVES:
            suffix="" if obj=="f1" else "@"+obj
            config="adaptive"+suffix
            pred={}
            for f in FOLDS:
                options=[choices[m,("D" if a==PRIMARY[m] else "D_"+a)+suffix,f] for a in ARMS[1:]]
                best=sel.select(options,obj)
                choices[m,config,f]={**best,"config":config}
                pred.update({k:p for k,p in entries[m,best["config"]].items() if st.fold[k]==f})
            entries[m,config]=pred
        assert all((m,c) in entries for c in MAIN)
    with (OUT/"out_of_fold_predictions.jsonl").open("w") as stream:
        for (m,c),pred in entries.items():
            assert pred.keys()==st.rows.keys()
            for k,r in st.rows.items():
                p=pred[k]
                assert p.keys()<=r["types"].keys()
                assert all(v and v in r["message"] for value in p.values() for v in vals(value))
                stream.write(js(dict(model=m,config=c,id=r["id"],outer=st.fold[k],group=st.group[k],prediction=p))+"\n")
    save("selection.csv",list(choices.values()))
    return entries,choices

def metrics(rows,pred,scores=None):
    scores=scores or old.evaluate(rows,pred)
    s=old.summary(scores)
    strict=old.summary(old.evaluate(rows,pred,"strict"))
    pos,neg=s["expected_slot_count"],s["observed_absent_slot_count"]
    mult=[x for k,a in scores.items() for z,x in a.slots.items() if len(vals(rows[k]["expected"].get(z)))>1]
    errors=[sum(x.status not in old.GOOD for x in a.slots.values()) for a in scores.values()]
    exact=s["exact_slot_count"]
    extra=s["unexpected_slot_count"]
    return dict(n=len(rows),nonempty=s["nonempty"],positive=pos,absent=neg,fields=pos+neg,values=s["tp"]+s["fn"],
        predicted=s["tp"]+s["fp"],tp=s["tp"],fp=s["fp"],fn=s["fn"],precision=s["micro_precision"],recall=s["micro_recall"],
        f1=s["micro_f1"],strict_precision=strict["micro_precision"],strict_recall=strict["micro_recall"],
        strict_f1=strict["micro_f1"],strict_tp=strict["tp"],strict_fp=strict["fp"],strict_fn=strict["fn"],
        slot=(exact+neg-extra)/(pos+neg),pop=s["exact_slot_accuracy"],exact=exact,extra=extra,absent_exact=neg-extra,
        fpr=s["absent_slot_fpr"],absent_accuracy=1-s["absent_slot_fpr"],missing=s["missing_slot_count"],
        wrong_incl_partial=s["incorrect_slot_count"],partial=sum(bool(x.tp and x.fn) for x in mult),
        multiple=len(mult),multi_exact=sum(x.status=="exact" for x in mult),
        multi_accuracy=old.ratio(sum(x.status=="exact" for x in mult),len(mult)),em=s["sample_exact_match_accuracy"],
        nonempty_em=s["nonempty_em"],nonempty_complete=s["nonempty_exact_count"],complete=s["exact_sample_count"],
        false_empty=s["false_empty_sample_count"],false_empty_rate=s["false_empty_prediction_rate"],
        one=errors.count(1),two=errors.count(2),three_plus=sum(j>=3 for j in errors))

def subset(st,pred,keys):
    return metrics({k:st.rows[k] for k in keys},{k:pred[k] for k in keys})

def status(x):
    return "partial" if x.tp and x.fn else x.status

def witnesses(r,z,p):
    gold=vals(r["expected"].get(z))
    got=vals(p.get(z))
    pairs=old.aligned(gold,got,r["dataset"],z)
    return set(pairs),Counter(x for j,x in enumerate(got) if j not in pairs.values())

def ledger(st,m,c,base,pred,before,now,out,cohort,detail=False):
    head=dict(model=m,config=c)
    moves=Counter()
    counts=Counter()
    req=Counter()
    for k,r in st.rows.items():
        req[before[k].exact_match,now[k].exact_match]+=1
        for z in r["types"]:
            a,b=before[k].slots[z],now[k].slots[z]
            u,v=status(a),status(b)
            moves[u,v]+=1
            first,left=witnesses(r,z,base[k])
            last,right=witnesses(r,z,pred[k])
            assert len(first)==a.tp and len(last)==b.tp
            counts[u]+=len(last-first)
            counts["loss"]+=len(first-last)
            counts["added_fp"]+=sum((right-left).values())
            counts["removed_fp"]+=sum((left-right).values())
            if u=="missing":
                counts["omitted"]+=a.fn
                counts["bad_fill"]+=b.fp
            if detail and (a.status not in old.GOOD or b.status not in old.GOOD):
                out["error_ledger"].append(dict(**head,id=r["id"],slot=z,original=u,current=v,
                    lost=sorted(first-last),gained=sorted(last-first),added_fp=list((right-left).elements()),
                    removed_fp=list((left-right).elements())))
    assert sum(moves.values())==1262
    for u,v in product(STATES,repeat=2):
        out["slot_transitions"].append(dict(**head,original=u,current=v,count=moves[u,v]))
    orig=old.summary(before)
    cur=old.summary(now)
    gained=sum(counts[x] for x in ("missing","incorrect","partial"))
    net=gained-counts["loss"]
    assert orig["tp"]+net==cur["tp"] and orig["fn"]-net==cur["fn"]
    assert orig["fp"]+counts["added_fp"]-counts["removed_fp"]==cur["fp"]
    assert orig["exact_sample_count"]+req[False,True]-req[True,False]==cur["exact_sample_count"]
    out["value_transitions"].append(dict(**head,initial=orig["tp"],missing=counts["missing"],incorrect=counts["incorrect"],
        partial=counts["partial"],gain=gained,lost=counts["loss"],new_fp=counts["added_fp"],removed_fp=counts["removed_fp"],
        delta_tp=net,delta_fn=-net,delta_fp=cur["fp"]-orig["fp"],tp=cur["tp"],fp=cur["fp"],fn=cur["fn"]))
    out["request_transitions"].append(dict(**head,preserved=req[True,True],damaged=req[True,False],
        recovered=req[False,True],remaining=req[False,False],net=req[False,True]-req[True,False],complete=cur["exact_sample_count"]))
    fixed=moves["missing","exact"]
    assert counts["omitted"]==(192 if m=="Saudi" else 202)
    return dict(**head,original_missing=orig["missing_slot_count"],fixed=fixed,missing_values=counts["omitted"],
        recovered=counts["missing"],recovery=counts["missing"]/counts["omitted"],fill_fp=counts["bad_fill"],
        recovery_precision=old.ratio(counts["missing"],counts["missing"]+counts["bad_fill"]),
        cohort=len(cohort),solved=sum(now[k].exact_match for k in cohort),lost=counts["loss"],net=net,
        complete_gained=req[False,True],complete_lost=req[True,False],exact_broken=sum(moves["exact",v] for v in STATES if v!="exact"),
        new_false_fills=moves["correct_absence","unexpected"])

def historical(st,entries,choices,out):
    oldstats={(x["source"],x["run"]):x for x in records(HIST/"model_metrics.csv")}
    selections={(x["source"],x["run"],int(x["outer"])):x for x in records(HIST/"selection.csv")}
    for m in MODELS:
        for name,config in [("R0","A"),("Low","Low"),("single","C"),("dual","F"),("selected","selected"),("R4_C","F_union")]:
            if config=="F_union" and m!="Saudi":continue
            source="Union" if config=="F_union" else m
            for suffix in ([""] if name in ("Low","R0") else ["f1","f1_5"]):
                c=config+("@f1_5" if suffix=="f1_5" else "")
                run=name+("."+suffix if suffix else "")
                orig=oldstats[source,run]
                new=metrics(st.rows,entries[m,c])
                row=dict(model=m,config=c,historical_run=run)
                for k in ("f1","recall","pop","em","nonempty_em","extra","fpr","tp","fp","complete"):
                    row["old_"+k]=float(orig[k])
                    row[k]=new[k]
                    row["delta_"+k]=new[k]-float(orig[k])
                out["reproduction"].append(row)
                if not suffix:continue
                for f in FOLDS:
                    a,b=selections[source,run,f],choices[m,c,f]
                    keys=("kind","mode","k","accepted","empty")
                    out["parameter_changes"].append(dict(model=m,config=c,outer=f,
                        old=[a[k] for k in keys],new=[b[k] for k in keys]))
    hist=defaultdict(dict)
    for x in lines(HIST/"out_of_fold_predictions.jsonl"):
        if x["source"] in MODELS and x["run"]=="selected.f1":hist[x["source"]][tuple(x["key"])]=x["prediction"]
    for m,p in hist.items():
        b=entries[m,"A"]
        ledger(st,m,"historical_selected",b,p,old.evaluate(st.rows,b),old.evaluate(st.rows,p),out,set())
        new=entries[m,"selected"]
        old_by_key=old.evaluate(st.rows,p)
        new_by_key=old.evaluate(st.rows,new)
        for k,r in st.rows.items():
            out["historical_requests"].append(dict(model=m,id=r["id"],old_exact=old_by_key[k].exact_match,
                 new_exact=new_by_key[k].exact_match,changed=p[k]!=new[k],duplicate=st.meta[k]["group412"]==1))

def components(st,entries,m,out):
    fixed=Counter()
    for k,r in st.rows.items():
        for z,g in r["expected"].items():
            if z in entries[m,"A"][k]:continue
            sets=[witnesses(r,z,entries[m,c][k])[0] for c in "BCD"]
            for j in range(len(vals(g))):
                code="".join(c for c,s in zip("BCD",sets) if j in s) or "none"
                fixed[code]+=1
                out["omission_members"].append(dict(model=m,id=r["id"],slot=z,index=j,hit=code))
    assert sum(fixed.values())==(192 if m=="Saudi" else 202)
    out["omission_overlap"].append(dict(model=m,**{k:fixed[k] for k in ("none","B","C","D","BC","BD","CD","BCD")}))

def compare(st,entries,out):
    weights=ev.group_weights(st)
    draws={}
    comparisons=[]
    for m in MODELS:
        names=["A","B","C","D","E","F","adaptive","selected","Low","R1_A","R1_B","F_enriched","E_union"]
        names+=["F_union"] if m=="Saudi" else []
        names+=[PRIMARY[m]+"_rich","F@em","F_enriched@em","D@em"]+["D_"+a for a in ARMS[1:] if a!=PRIMARY[m]]
        names+=[c for x,c in entries if x==m and ("@f1_" in c or c.endswith(("recall5","em5"))) and c.split("@")[0] in names]
        for c in sorted(set(names)):
            draws[m,c]=ev.draws(weights,ev.vector(st,entries[m,c],entries[m,"A"]))
            for k,x in draws[m,c].items():
                lo,hi=np.percentile(x[1:],[2.5,97.5])
                out["intervals"].append(dict(model=m,config=c,metric=k,point=x[0],low=lo,high=hi))
        for x,y in [("B","A"),("C","A"),("D","A"),("D","B"),("D","C"),("D@f1_5","C@f1_5"),
                    ("F","C"),("F","A"),("E","C"),("F_enriched","F"),("selected","A"),("adaptive","C")]:
            comparisons.append((m,x+" minus "+y,[(1,(m,x)),(-1,(m,y))]))
        comparisons.append((m,"interaction",[(1,(m,"D")),(-1,(m,"C")),(-1,(m,"B")),(1,(m,"A"))]))
    for x,y in [("D","A"),("D","D"),("F","A"),("C","A")]:
        comparisons.append(("cross","Multi "+x+" minus Saudi "+y,[(1,("Multi",x)),(-1,("Saudi",y))]))
    deviations=[]
    for m,c,terms in comparisons:
        for metric in METRICS:
            if m=="cross" and metric=="recovery":
                # Cross-checkpoint recovery uses a common Saudi omission cohort.
                d=sum(sign*ev.draws(weights,ev.vector(st,entries[idx],entries["Saudi","A"]))["recovery"] for sign,idx in terms)
                low,high=np.percentile(d[1:],[2.5,97.5])
                out["bootstrap"].append(dict(model=m,comparison=c,metric=metric,delta=d[0],low=low,high=high))
                continue
            d=sum(sign*draws[idx][metric] for sign,idx in terms)
            low,high=np.percentile(d[1:],[2.5,97.5])
            row=dict(model=m,comparison=c,metric=metric,delta=d[0],low=low,high=high)
            out["bootstrap"].append(row)
            if metric=="f1":deviations.append(abs(d[1:]-d[0]))
            if c=="interaction":out["interaction_effects"].append(row)
    band=np.percentile(np.max(deviations,axis=0),95)
    for row in out["bootstrap"]:
        if row["metric"]=="f1":row.update(sim_low=row["delta"]-band,sim_high=row["delta"]+band)


def report_rows(st,m,entries,out,choices):
    base=entries[m,"A"]
    before=old.evaluate(st.rows,base)
    cohort={tuple(x["id"].split("/")) for x in records(legacy.SRC/"recoverable_requests.csv") if x["model"]==m}
    assert len(cohort)==(81 if m=="Saudi" else 88)
    slices={g:[k for k,r in st.rows.items() if r["language"]==g] for g in ("en","ar","mixed")}
    slices.update({d:[k for k in st.rows if k[0]==d] for d in ("personal","site")})
    slices.update({g:[k for k,r in st.meta.items() if fx(r)] for g,fx in {
        "document":lambda r:r["overlap"],"other":lambda r:not r["overlap"],"clean_components":lambda r:r["clean"],
        "translated_family":lambda r:bool(r["translation_family"]),"multi_turn":lambda r:r["chain"],
        "single_turn":lambda r:not r["chain"]}.items()})
    slices["distractor"]=[k for k,r in st.rows.items() if any(r["id"]==j for j,z in old.DISTRACTORS)]
    first={g:subset(st,base,keys) for g,keys in slices.items() if keys}
    for (model,c),pred in entries.items():
        if model!=m:continue
        now=old.evaluate(st.rows,pred)
        primary=c in MAIN or c in ("F_union","C@f1_5","D@f1_5","F@em","F_enriched@em","F_enriched@em5","D@em",PRIMARY[m]+"_rich")
        row=dict(model=m,config=c,**metrics(st.rows,pred,now))
        out["model_metrics"].append(row)
        if c in ("A","B","C","D"):out["factorial_metrics"].append(row)
        for g,keys in slices.items():
            if not primary and not (c.startswith(("B_","D_")) and "@" not in c) and g not in ("en","ar","mixed"):continue
            if not keys:continue
            stats=subset(st,pred,keys)
            out["language_metrics" if g in ("en","ar","mixed") else "subsets"].append(dict(
                    model=m,config=c,group=g,**stats,**{"delta_"+z:stats[z]-first[g][z] for z in ("tp","f1","recall","pop","em","complete","extra")}))
        out["recovery_metrics"].append(ledger(st,m,c,base,pred,before,now,out,cohort,primary))
        folds=[]
        for f in FOLDS:
            keys=[k for k in st.rows if st.fold[k]==f]
            x=choices.get((m,c,f),{})
            fold=dict(model=m,config=c,outer=f,**{k:x.get(k) for k in ("tag","schema","kind","mode","k","accepted","empty")},
                **subset(st,pred,keys))
            out["fold_metrics"].append(fold)
            folds.append(fold)
        if "@f1_" in c or c.endswith(("@recall5","@em5")) or c in ("A","B","Low"):
            target=int(c.split("@f1_")[1])/100 if "@f1_" in c else .05
            out["fpr_tradeoffs"].append(dict(**row,budget=target,over=sum(t["fpr"]>target for t in folds),
                peak=max(t["fpr"] for t in folds)))
    components(st,entries,m,out)

def contributions(entries,all_stats,out):
    for m in MODELS:
        for a in ("A",PRIMARY[m]):
            tag=m+"_"+a+"_ablation"
            orig=m+"_"+a+("_historical" if a=="A" else "_single")
            ctrl=all_stats[m,a+"_R3_C"]
            controls={x["fold"]:float(x["ap"]) for x in records(OUT/(orig+"_ap.csv")) if x["kind"]=="R3"}
            for label,group in [("noPR","confidence_rank"),("noS","span"),("noC","competition"),("noM","message"),
                                ("noD","schema"),("equal","request_weighting"),("rich","additional_schema_competition")]:
                scores={x["fold"]:float(x["ap"]) for x in records(OUT/(tag+"_ap.csv")) if x["kind"]==label}
                sign=1 if label=="rich" else -1
                d=[sign*(scores[i]-v) for i,v in controls.items()]
                alt=all_stats[m,a+"_"+label]
                out["feature_importance"].append(dict(model=m,arm=a,group=group,control=ctrl["f1"],alternative=alt["f1"],
                    delta=sign*(alt["f1"]-ctrl["f1"]),mean_ap_delta=np.mean(d),positive_folds=sum(x>0 for x in d)))
    for path in sorted(OUT.glob("*_importance.csv")):
        if path.name=="feature_importance.csv":continue
        for row in records(path):out["feature_diagnostics"].append(dict(tag=path.name.split("_importance")[0],**row))
    for path in sorted(OUT.glob("*_fits.csv")):
        out["training"].extend(records(path))
    for path in sorted(OUT.glob("*_ap.csv")):
        out["candidate_ap"].extend(records(path))

def core():
    check_plan()
    st=state()
    out=defaultdict(list)
    entries,choices=unpack(st)
    historical(st,entries,choices,out)
    for m in MODELS:
        report_rows(st,m,entries,out,choices)
        print("scored",m,flush=True)
    all_stats={(x["model"],x["config"]):x for x in out["model_metrics"]}
    contributions(entries,all_stats,out)
    compare(st,entries,out)
    intervals={(x["model"],x["config"],x["metric"]):x for x in out["intervals"]}
    for x in out["fpr_tradeoffs"]:
        m,c=x["model"],x["config"]
        for metric in ("f1","fpr","recall","em"):
            if (m,c,metric) in intervals:
                for side in ("low","high"):x[metric+"_"+side]=intervals[m,c,metric][side]
        ref=all_stats[m,c.split("@")[0]]
        x.update(f1_cost=ref["f1"]-x["f1"],recall_cost=ref["recall"]-x["recall"])
    for name,seq in out.items():save(name+".csv",seq)
    print("tables",len(all_stats),flush=True)


def main_predictions(st):
    preds=defaultdict(dict)
    for x in lines(OUT/"out_of_fold_predictions.jsonl"):
        if x["config"] in MAIN+("F_union","F_enriched@em5","F@em","F_enriched@em","C@f1_5","D@f1_5",PRIMARY[x["model"]]+"_rich"):
            preds[x["model"],x["config"]][tuple(x["id"].split("/"))]=x["prediction"]
    return preds

def oracle_metrics(st,label,pools,out):
    members=[]
    for (k,z),pool in zip(st.fields,pools):
        r=st.rows[k]
        if not r["expected"].get(z):continue
        lookup=defaultdict(list)
        bad=[]
        for h in pool:
            indices=legacy.label(r,z,h)
            if not indices:bad.append(h)
            for i in indices:lookup[i].append(h)
        for i in range(len(vals(r["expected"][z]))):
            best=lookup[i][0] if lookup[i] else None
            members.append((best["rank"] if best else 999,best["p"] if best else None,bad[0]["p"] if bad else None))
    assert len(members)==516
    base="+" not in label
    ranks=np.array([v[0] for v in members])
    coverage=dict(source=label,available=int((ranks<999).sum()),targets=516,
        mrr=np.mean(np.where(ranks<999,1./ranks,0)),median_rank=np.median(ranks[ranks<999]),
        **{"r"+str(n):np.mean(ranks<=n) for n in KS})
    if base:coverage.update(median_correct=np.median([x for _,x,y in members if x is not None]),
        median_wrong=np.median([y for _,x,y in members if y is not None]),
        median_gap=np.median([x-y for _,x,y in members if x is not None and y is not None]))
    out["candidate_coverage"].append(coverage)
    oracles={}
    for n in (*KS,192):
        answers=[legacy.oracle(st.rows[k],z,[h for h in pool if h["rank"]<=n],None,"A")
                 for (k,z),pool in zip(st.fields,pools)]
        p=legacy.assemble(st,answers)
        stat=metrics(st.rows,p)
        assert stat["fp"]==stat["extra"]==0
        out["candidate_oracles"].append(dict(source=label,k=n,**stat))
        oracles[n]=p
    return oracles

def capability(st,m,preds,out):
    base=old.evaluate(st.rows,preds["A"])
    overlap={x["id"] for x in records(ROOT/"comprehensive_error_analysis/request_errors.csv") if x["overlap"]=="True"}
    for c,pred in preds.items():
        now=old.evaluate(st.rows,pred)
        groups=defaultdict(list)
        for k,z in st.fields:
            r=st.rows[k]
            t=r["types"][z]
            v=vals(r["expected"].get(z))
            names=["slot/"+z,"free" if t in old.FREE else "structured",k[0],r["language"],
                   "multi_turn" if st.meta[k]["chain"] else "single_turn"]
            if list(r["types"].values()).count(t)>1:names.append("shared")
            if len(v)>1:names.append("multiple")
            if v:names.append("long" if max(map(old.token_count,v))>5 else "short")
            if r["id"] in overlap:names.append("overlapping_request")
            if any(r["id"]==x for x,_ in old.DISTRACTORS):names.append("reviewed_distractor")
            if v:
                spans=[pos for g in v for pos in old.offsets(r["message"],g)]
                siblings=[pos for u,vs in r["expected"].items() if z!=u for g in vals(vs) for pos in old.offsets(r["message"],g)]
                if any(max(l,i)<min(b,j) for l,b in spans for i,j in siblings):names.append("overlapping_fields")
                if any((l<=i and b>=j or i<=l and j>=b) and (l,b)!=(i,j) for l,b in spans for i,j in siblings):
                    names.append("nested_fields")
            for g in names:groups[g].append((k,z))
        for g,items in groups.items():
            b=[base[k].slots[z] for k,z in items]
            s=[now[k].slots[z] for k,z in items]
            tp,fp,fn=(sum(getattr(x,field) for x in s) for field in ("tp","fp","fn"))
            keys={k for k,z in items}
            positive=sum(x.tp+x.fn>0 for x in s)
            hit=sum(x.status=="exact" for x in s)
            correct=sum(x.status in old.GOOD for x in s)
            original=sum(x.status in old.GOOD for x in b)
            fixed=sum(x.status not in old.GOOD and y.status in old.GOOD for x,y in zip(b,s))
            broken=sum(x.status in old.GOOD and y.status not in old.GOOD for x,y in zip(b,s))
            assert original+fixed-broken==correct
            out["slot_metrics" if g.startswith("slot/") else "capability_metrics"].append(dict(
                model=m,config=c,group=g.removeprefix("slot/"),requests=len(keys),complete=sum(now[k].exact_match for k in keys),
                fields=len(items),positive=positive,negative=len(items)-positive,correct=correct,original=original,
                slot=correct/len(items),exact=hit,pop=old.ratio(hit,positive),tp=tp,fp=fp,fn=fn,
                f1=old.ratio(2*tp,2*tp+fp+fn),missing=sum(x.status=="missing" for x in s),
                extra=sum(x.status=="unexpected" for x in s),fixed=fixed,broken=broken,net=fixed-broken))

def long_cases(st,m,entries,pools,out):
    for arm,c in (("A","C"),(PRIMARY[m],"D")):
        tag=f"{m}_{arm}_"+("historical" if arm=="A" else "single")
        opts={int(x["outer"]):x for x in records(OUT/(tag+"_choices.csv")) if x["run"]=="single.f1"}
        scores=np.load(OUT/(tag+"_scores.npz"))
        populate(st,m,arm)
        offset=0
        for (k,z),pool in zip(st.fields,pools[m,arm]):
            r=st.rows[k]
            a=st.raw[m][k]
            top=[h for h in pool if h["rank"]<=20]
            opt=opts[st.fold[k]]
            sc=scores[opt["kind"]+"0"][offset:offset+len(top)]
            offset+=len(top)
            for j,g in enumerate(vals(r["expected"].get(z))):
                if old.token_count(g)<=5:continue
                matched=[h for h in pool if j in legacy.label(r,z,h)]
                h=matched[0] if matched else None
                rank=h["rank"] if h else None
                score=float(sc[top.index(h)]) if h in top else None
                orig=a["prediction"].get(z)
                shorter=[x for x in pool if len(x["text"])<len(g) and not legacy.label(r,z,x)]
                limit=int(opt["k"])
                cutoff=float(opt["accepted" if orig else "empty"])
                hit=j in witnesses(r,z,entries[m,c][k])[0]
                reason=("hit" if hit else "unavailable" if not h else "preserved" if opt["mode"]=="A" and orig else
                        "verification_only" if opt["mode"]=="B" and not h["accepted"] else
                        "outside_K" if rank>limit else "below_cut" if score<cutoff else "competition")
                rs=dict(model=m,config=c,arm=arm,id=r["id"],slot=z,index=j,type=r["types"][z],source_chars=len(r["message"]),
                    source_words=len(a["words"]),answer=g,answer_chars=len(g),answer_tokens=old.token_count(g),
                    literal=bool(old.offsets(r["message"],g)),representable=bool(h),available=bool(h),rank=rank,
                    score=h["p"] if h else None,chars=h["chars"] if h else None,word_pair=h["words"] if h else None,
                    higher_shorter=sum(x["rank"]<rank for x in shorter) if h else None,
                    shorter=[[x["text"],x["rank"],x["p"]] for x in shorter[:3]],native=orig,mode=opt["mode"],
                    reranked=entries[m,c][k].get(z),k=limit,cut=cutoff,reranker_score=score,hit=hit,reason=reason,
                    training_long=sum(old.token_count(v)>5 for kk,rr in st.rows.items() if st.fold[kk]!=st.fold[k]
                                     for vs in rr["expected"].values() for v in vals(vs)))
                out["long_spans"].append(rs)
        assert offset==len(scores["R30"])
        scores.close()

def analysis():
    st=state()
    entries=main_predictions(st)
    out=defaultdict(list)
    pools={}
    oracles={}
    for m in MODELS:
        for arm in ARMS:
            populate(st,m,arm)
            orig=st.pools[m]
            oracles[m,arm]=oracle_metrics(st,m+"_"+arm,orig,out)
            if arm in ("A",PRIMARY[m]):pools[m,arm]=orig
        union=[legacy.union(a,b) for a,b in zip(pools[m,"A"],pools[m,PRIMARY[m]])]
        oracles[m,"both"]=oracle_metrics(st,m+"_A+"+PRIMARY[m],union,out)
        long_cases(st,m,entries,pools,out)
        print("diagnosed",m,flush=True)
    for variant in ("A","enriched"):
        a,b=[pools[m,"A" if variant=="A" else PRIMARY[m]] for m in MODELS]
        oracles["both",variant]=oracle_metrics(st,"Saudi+Multi_"+variant,[legacy.union(i,j) for i,j in zip(a,b)],out)
    for m in MODELS:
        p={c:v for (model,c),v in entries.items() if model==m}
        for a in ("A",PRIMARY[m]):
            for n in (5,192):p[f"oracle_{a}_{n}"]=oracles[m,a][n]
        capability(st,m,p,out)
        orig=p["A"]
        before=old.evaluate(st.rows,orig)
        for c in ("B","C","D","E","E_union","F","F_enriched","F_union"):
            if c not in p:continue
            which=(("both","A") if c=="F_union" else (m,"both") if c=="E_union" else
                   (m,PRIMARY[m]) if c in ("B","D","F_enriched") else (m,"A"))
            now=old.evaluate(st.rows,p[c])
            for n in (5,20,192):
                oracle=old.evaluate(st.rows,oracles[which][n])
                denom=sum(oracle[k].slots[z].tp for k,z in st.fields if before[k].slots[z].status=="missing")
                possible=actual=0
                for k,z in st.fields:
                    if before[k].slots[z].status!="missing":continue
                    hits,_=witnesses(st.rows[k],z,p[c][k])
                    potential,_=witnesses(st.rows[k],z,oracles[which][n][k])
                    possible+=len(potential)
                    actual+=len(potential&hits)
                assert possible==denom
                baseline=old.summary(before)["tp"]
                out["potential"].append(dict(model=m,config=c,k=n,available_omissions=possible,
                    recovered_in_pool=actual,realised=old.ratio(actual,possible),net_headroom_used=old.ratio(
                        old.summary(now)["tp"]-baseline,old.summary(oracle)["tp"]-baseline)))
    assert len(out["long_spans"])==104
    for name,rows in out.items():save(name+".csv",rows)


def supplementary():
    st=state()
    out=defaultdict(list)
    long=[(k,z,j) for k,z in st.fields for j,v in enumerate(vals(st.rows[k]["expected"].get(z))) if old.token_count(v)>5]
    assert len(long)==26 and len({k for k,z,_ in long})==24
    long_keys=defaultdict(list)
    for k,z,j in long:long_keys[st.rows[k]["id"]].append((k,z,j))
    for x in lines(OUT/"out_of_fold_predictions.jsonl"):
        for k,z,j in long_keys[x["id"]]:
            if j in witnesses(st.rows[k],z,x["prediction"])[0]:
                out["long_hits"].append(dict(model=x["model"],config=x["config"],id=x["id"],slot=z,index=j))
    train=records(OUT/"training.csv")
    offline=records(OUT/"overhead.csv")
    choices=records(OUT/"selection.csv")
    historical=records(ARCH/"cost.csv")
    from experiments.schema_reranking_runtime import policies
    for m in MODELS:
        live=records(OUT/f"live_{m}.csv")+records(OUT/f"live_rich_{m}.csv")
        latency={(x["model"],x["arm"]):float(x["mean_ms"]) for x in historical}
        for name,tag,run,arm,partner in [("A","","","A",None),("B","","",PRIMARY[m],None),*policies(m)]:
            timings=[x for x in offline if x["model"]==m and x["config"]==name]
            actual=[x for x in live if x["config"]==name]
            assert len(timings)==(273 if tag else 0)
            def avg(col):
                return float(np.mean([float(x[col]) for x in timings])) if timings else 0
            def quant(data,col,q):
                return float(np.percentile([float(x[col]) for x in data],q)) if data else None
            sizes=sorted({int(x["model_bytes"]) for x in timings})
            logs=[x for x in train if x["tag"]==tag]
            config=arm+"_rich" if name=="rich" else name
            out["efficiency"].append(dict(model=m,config=config,calls=2 if partner else 1,arm=arm,partner=partner,
                candidates=avg("candidates"),raw=avg("raw"),prepare_ms=avg("prepare_ms"),feature_ms=avg("feature_ms"),
                score_ms=avg("score_ms"),decode_ms=avg("decode_ms"),mean_ms=avg("overhead_ms"),
                median_ms=quant(timings,"overhead_ms",50),p95_ms=quant(timings,"overhead_ms",95),
                max_bytes=max(sizes,default=0),train_menu_s=sum(float(x["seconds"]) for x in logs),
                offline_peak=quant(timings,"rss_mib",100),live_peak=quant(actual,"rss_mib",100),
                estimated_ms=latency[m,arm]+(latency[partner] if partner else 0)+avg("overhead_ms"),
                live_n=len(actual),live_mean=np.mean([float(x["total_ms"]) for x in actual]) if actual else None,
                live_median=quant(actual,"total_ms",50),live_p95=quant(actual,"total_ms",95)))
    ap=records(OUT/"candidate_ap.csv")
    perms=records(OUT/"feature_diagnostics.csv")
    for m in MODELS:
        for role,kind,base,ref in [("historical","R4","historical","R3"),("paired","paired","ablation","rich")]:
            tag=m+("_A_historical" if role=="historical" else "_"+PRIMARY[m]+"_paired")
            ctrl=m+"_A_"+base
            lookup={(x["tag"],x["kind"],x["fold"]):float(x["ap"]) for x in ap}
            for f in map(str,FOLDS):
                p=lookup[tag,kind,f]
                q=lookup[ctrl,ref,f]
                drop=next(float(x["value"]) for x in perms if x["tag"]==tag and x["fold"]==f and
                      x["group"]=="E" and x["statistic"]=="permutation_AP_drop")
                out["agreement_ablation"].append(dict(model=m,group="checkpoint" if kind=="R4" else "schema",
                    fold=f,base_ap=q,agreement_ap=p,ap_delta=p-q,permutation_drop=drop))
    # Fixed secondary contrasts are descriptive. They do not change the primary comparison family.
    main=main_predictions(st)
    w=ev.group_weights(st)
    for m in MODELS:
        for config in (PRIMARY[m]+"_rich","F@em","F_enriched@em","F_enriched@em5"):
            for base in ("A","C"):
                a=ev.draws(w,ev.vector(st,main[m,config],main[m,"A"]))
                b=ev.draws(w,ev.vector(st,main[m,base],main[m,"A"]))
                for metric in METRICS:
                    d=a[metric]-b[metric]
                    lo,hi=np.percentile(d[1:],[2.5,97.5])
                    out["exploratory_contrasts"].append(dict(model=m,config=config,vs=base,metric=metric,
                        delta=d[0],low=lo,high=hi))
    for name,seq in out.items():save(name+".csv",seq)

if __name__=="__main__":
    core()
    analysis()
    supplementary()

