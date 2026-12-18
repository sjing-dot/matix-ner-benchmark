"""Stage 4.1.3. Local, development-only study of frozen sparse proposals."""
import csv
import hashlib
import itertools
import json
import pickle
import resource
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from experiments import candidate_reranking_study as legacy
from experiments import candidate_reranking_selection as sel
from experiments.candidate_reranking_study import MODELS, old, read, records, lines, vals, js

ROOT = legacy.ROOT
OUT = ROOT / "schema_reranking_study"
ARCH = ROOT / "schema_enriched_extraction"
HIST = legacy.OUT
DOC = ROOT / "business_schema_reconstruction"
PRIMARY = {"Saudi":"N", "Multi":"F"}
ARMS = "ANFEGI"
FOLDS = (1,2,3,4,5)
SEED = 42
KS = (1,3,5,10,20)
SINGLE = ("R2","R3","R5")
DUAL = ("R4","presence","pool5")
ABLATE = ("noPR","noS","noC","noD","noM","rich","equal")
PLAN = dict(stage="4.1.3",seed=SEED,bootstrap=5000,models=MODELS,primary=PRIMARY,
    arms=ARMS,folds=FOLDS,limits=legacy.DECODE,cuts=sel.CUTS,empty_grid=sel.CUTS[1::3],
    objectives=sel.OBJECTIVES,inner="four other folds, pooled cross-fitted predictions",
    factorial="A original, B fixed enriched, C/D same historical single menu R2/R3/R5 modes ABCD, objective f1",
    historical="original single, dual with NPG, selected and two-checkpoint union on corrected folds",
    ids="legacy R5 is study R4 tree, legacy R4 is study R6 dual logistic",
    alternatives="all individual A N F E G I with single menu. Joint enrichment chooses N F E G I inside outer training",
    ablation=ABLATE,control="candidate logistic R3 C, tune K/cut. Leave groups out, unweighted, augmented schema+competition",
    secondary="paired schema logistic on original anchor and paired union C. Cross-checkpoint logistic on original or fixed enriched anchor and original union. No four-pass system.",
    logistic=dict(C=.15,solver="lbfgs",max_iter=350,tol=1e-5),
    tree=dict(max_iter=45,max_leaf_nodes=9,min_samples_leaf=20,learning_rate=.1,l2_regularization=1,early_stopping=False),
    weighting="inverse training rows per request, mean one, no class weighting",
    native_thresholds=[.01,*[j/20 for j in range(1,20)],.99,1.0],
    bootstrap_family="primary F1 max absolute centered deviations",timing="first 32 nonempty schemas, four threads, ten warmups")

def save(name, data):
    with patch.object(legacy,"OUT",OUT):
        legacy.write(name,data)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def protected():
    state=legacy.snapshot()
    for d in (HIST,ARCH,DOC,ROOT/"business_data_investigation"):
        for p in d.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                state[str(p)]=digest(p)
    if (ROOT / "_recovery/417/index.json").is_file():
        from research_archive import historical_snapshot
        return historical_snapshot(state, OUT / "protected.json")
    return state

def key(x):
    return tuple(x.split("/"))

def population():
    trace={key(r["id"]):r for r in lines(legacy.SRC/"request_traces.jsonl") if r["model"]=="Saudi"}
    ids=list(map(key,read(ARCH/"configuration_manifest.json")["dev"]))
    assert set(trace)==set(ids) and len(ids)==273
    rows={}
    for k in ids:
        r=trace[k]
        rows[k]=dict(id=r["id"],message=r["message"],types=r["requested"],expected=r["gold"],
                     absent=[z for z in r["requested"] if z not in r["gold"]],language=r["language"],dataset=k[0])
    assert [sum(f(r) for r in rows.values()) for f in (lambda r:bool(r["expected"]),lambda r:len(r["types"]),
        lambda r:len(r["expected"]),lambda r:len(r["absent"]),lambda r:sum(len(vals(v)) for v in r["expected"].values()))]==[254,1262,493,769,516]
    assert len({z for r in rows.values() for z in r["types"]})==62
    assert len({t for r in rows.values() for t in r["types"].values()})==29
    return rows

def grouping(rows):
    prev={key(a["id"]):a for a in records(ARCH/"groups.csv")}
    hist={tuple(a["key"]):a for a in read(HIST/"fold_assignments.json")}
    parent={k:k for k in rows}
    edges={}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def link(k,edge):
        parent[root(k)]=root(edges.setdefault(edge,k))
    exact=defaultdict(list)
    for k,r in rows.items():
        a=prev[k]
        assert int(a["historical"])==hist[k]["fold"]
        link(k,("prior",a["group"]))
        link(k,("text",r["message"]))
        exact[r["message"]].append(k)
        if a["chain"]:link(k,("chain",k[0],a["chain"]))
    assert len({root(k) for k in rows})==225
    doc=records(DOC/"benchmark_mapping.csv")
    translated={x["translation_family"] for x in doc if x["translation_family"]}
    overlap=set()
    sources=defaultdict(set)
    for x in doc:
        if x["mapping"]!="Exact match":continue
        k=key(x["dev_id"])
        assert rows[k]["message"]==x["dev_message"]
        overlap.add(k)
        family=x["translation_family"] or x["scenario"]
        sources[k].add(family)
        link(k,("document_scenario",family))
    assert len(overlap)==80
    groups=defaultdict(list)
    for k in rows:groups[root(k)].append(k)
    # Keep the maximum number of prior assignments. Break ties by current fold size.
    counts=Counter()
    out={}
    for i,g in enumerate(sorted(groups.values(),key=lambda g:len({prev[k]["outer"] for k in g}))):
        support=Counter(int(prev[k]["outer"]) for k in g)
        fold=min(support,key=lambda f:(-support[f],counts[f],f))
        counts[fold]+=len(g)
        for k in g:
            out[k]=dict(key=k,id=rows[k]["id"],group=i,fold=fold,chain=prev[k]["chain"],
                historical_group=hist[k]["group"],historical=hist[k]["fold"],stage412=int(prev[k]["outer"]),
                group412=int(prev[k]["group"]),overlap=k in overlap,clean=not overlap.intersection(g),
                source=sorted(sources[k]),translation_family=sorted(sources[k]&translated))
    save("fold_assignments.json",[out[k] for k in rows])
    dup=[dict(ids=g,old=[hist[k]["fold"] for k in g],new=[out[k]["fold"] for k in g]) for g in exact.values() if len(g)>1]
    save("duplicates.json",dup)
    stats=[]
    for f in FOLDS:
        rs=[r for k,r in rows.items() if out[k]["fold"]==f]
        stats.append(dict(fold=f,groups=len({a["group"] for a in out.values() if a["fold"]==f}),n=len(rs),
            positive=sum(len(r["expected"]) for r in rs),negative=sum(len(r["absent"]) for r in rs),
            **Counter(r["language"] for r in rs)))
    save("fold_support.csv",stats)
    return out

def state(rows=None):
    rows=rows or population()
    folds={tuple(a["key"]):a for a in read(OUT/"fold_assignments.json")}
    fields=[(k,z) for k,r in rows.items() for z in r["types"]]
    st=SimpleNamespace(rows=rows,fields=fields,group={k:a["group"] for k,a in folds.items()},
        fold={k:a["fold"] for k,a in folds.items()},meta=folds,raw={},pools={},pred={},low={},output=defaultdict(list),
        info=read(ARCH/"configuration_manifest.json")["settings"])
    for m in MODELS:
        low="structured_"+("readable" if m=="Saudi" else "descriptive")+"_english_off_flat_0.90"
        st.low[m]={tuple(x["key"]):x["prediction"] for x in lines(ROOT/old.NER[m]/"dev"/low/"predictions.jsonl")}
        assert st.low[m].keys()==rows.keys()
    return st

def make_pool(a,z,message):
    q=a["queries"][z]
    assert len(q["p"])==len(q["logits"])==len(a["spans"])<=192
    selected={(h["start"],h["end"]) for h in a["kept"] if h["slot"]==z}
    raw=[]
    for rank,j in enumerate(sorted(range(len(a["spans"])),key=lambda i:(-q["p"][i],a["spans"][i])),1):
        i,b=a["spans"][j]
        pos=a["start"][i],a["end"][b-1]
        text=message[slice(*pos)]
        raw.append(dict(valid=bool(text.strip()),chars=pos,words=(i,b),text=text,rank=rank,
            prob=q["p"][j],logit=q["logits"][j],decision="selected" if pos in selected else "other"))
    return legacy.dedup(raw)

def populate(st,m,arm):
    data={key(x["id"]):x for x in lines(ARCH/f"{m}_{arm}.jsonl")}
    assert list(data)==list(st.rows)
    st.raw[m]=data
    st.pred[m]={k:x["prediction"] for k,x in data.items()}
    st.pools[m]=[make_pool(data[k],z,st.rows[k]["message"]) for k,z in st.fields]

def audit():
    import sklearn
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"configuration_manifest.json").exists()
    assert sklearn.__version__=="1.8.0"
    hist=read(HIST/"archive_hashes.json")
    before=protected()
    assert all(before.get(p)==v for p,v in hist.items())
    save("protected.json",before)
    manifest=read(ARCH/"configuration_manifest.json")
    for p,h in manifest["hashes"].items():assert digest(ARCH/p)==h
    strategies=manifest["tracks"]
    assert set(ARMS)<=set(strategies["1"])
    save("schema_manifest.json",{k:manifest[k] for k in ("version","hashes","tracks","settings","model_ids","design")})
    rows=population()
    grouping(rows)
    st=state(rows)
    maps=read(ARCH/"schema_mappings.json")
    diagnostics=iter(lines(ARCH/"candidate_diagnostics.jsonl"))
    evidence=iter(lines(ARCH/"field_evidence.jsonl"))
    ledger=[]
    counts=Counter()
    for m in MODELS:
        orig={tuple(x["key"]):x for x in lines(legacy.SRC/f"{m}_best.jsonl")}
        for arm in itertools.chain.from_iterable(strategies.values()):
            populate(st,m,arm)
            metrics=old.evaluate(rows,st.pred[m])
            for k,a in st.raw[m].items():
                assert list(a["queries"])==list(rows[k]["types"])
                assert {v[0]:n for n,v in maps[m][a["id"]][arm].items()}=={z:q["label"] for z,q in a["queries"].items()}
                if arm=="A":
                    for name in ("prediction","spans","queries","kept","start","end"):
                        assert orig[k].get(name)==a.get(name),(k,name)
            for (k,z),pool in zip(st.fields,st.pools[m],strict=True):
                a=st.raw[m][k]
                r=rows[k]
                assert pool and legacy.chosen(pool,r["types"][z])==a["prediction"].get(z)
                diag,ev=next(diagnostics),next(evidence)
                for item in (diag,ev):
                    assert (item["model"],item["arm"],item["id"],item["slot"])==(m,arm,r["id"],z)
                status=metrics[k].slots[z]
                kind="partial" if status.tp and status.fn else status.status
                assert ev["state"]==kind and ev["type"]==r["types"][z]
                raw=len(a["spans"])
                assert raw==len(diag["hits"])
                for h in pool:
                    rank,l,b,p,decision,_=diag["hits"][h["rank"]-1]
                    assert (rank,l,b,p)==(h["rank"],*h["chars"],h["p"])
                    assert h["accepted"]==any(diag["hits"][j-1][4]=="accepted" for j in h["aliases"])
                alias=sum(len(x["aliases"])-1 for x in pool)
                counts[m,arm,kind]+=1
                ledger.append(dict(model=m,schema=arm,id=r["id"],slot=z,state=kind,type=r["types"][z],
                    raw=raw,invalid=raw-len(pool)-alias,aliases=alias,unique=len(pool),max_rank=pool[-1]["rank"],
                    at_cap=raw==192,accepted=sum(x["accepted"] for x in pool)))
            if arm=="A":assert sum(map(len,st.pools[m]))==(69366 if m=="Saudi" else 69248)
            print("audited",m,arm,flush=True)
    assert not list(diagnostics) and not list(evidence)
    save("candidate_inventory.csv",ledger)
    save("audit_states.csv",[dict(model=m,schema=a,state=z,count=v) for (m,a,z),v in counts.items()])
    save("configuration_manifest.json",dict(**PLAN,python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,
        frozen={f:digest(OUT/f) for f in ("schema_manifest.json","fold_assignments.json","candidate_inventory.csv","protected.json")}))


def check_plan():
    plan=read(OUT/"configuration_manifest.json")
    assert all(plan[k]==json.loads(js(v)) for k,v in PLAN.items())
    for name,h in plan["frozen"].items():assert digest(OUT/name)==h

def feature_extra(z,t,query,desc,mask_tokens,own,peer,h,paired):
    p=h["chars"]
    text=desc or query["label"]
    row=dict(D_description=bool(desc),D_length=len(text),D_tokens=old.token_count(text),
             D_marker_width=mask_tokens,C_alternatives=len(own),C_widths=len({x["words"][1]-x["words"][0] for x in own[:20]}))
    if paired:
        x=next((x for x in own if x["chars"]==p),None)
        y=next((x for x in peer if x["chars"]==p),None)
        both=bool(x and y)
        row.update(E_delta=y["p"]-x["p"] if both else 0.,E_rank_change=y["rank"]-x["rank"] if both else 0,
            E_stable=both and x["rank"]==y["rank"],E_drift=abs(x["p"]-y["p"]) if both else 0.,
            E_abs_rank=abs(x["rank"]-y["rank"]) if both else 0,
            E_top5_common=len({j["chars"] for j in own[:5]} & {j["chars"] for j in peer[:5]}))
    return row

def augment(st,b,m,arm,maps,paired=False):
    other=next(x for x in MODELS if x!=m)
    extras=[]
    for h,i in zip(b.hits,b.ids):
        k,z=st.fields[i]
        a=st.raw[m][k]
        q=a["queries"][z]
        j=q["query"]
        width=(*a["markers"],a["schema_tokens"])[j+1]-a["markers"][j]
        desc=maps[m][a["id"]][arm][q["label"]][1]
        extras.append(feature_extra(z,st.rows[k]["types"][z],q,desc,width,st.pools[m][i],
                                    st.pools[other][i] if paired else None,h,paired))
    return SimpleNamespace(**{**vars(b),"names":b.names+list(extras[0]),
        "X":np.column_stack((b.X,np.array([list(x.values()) for x in extras],float)))})

def fit_scores(st,b,tag,kind,logs):
    from experiments import candidate_reranking_ml as ml
    from sklearn.metrics import average_precision_score
    problem=kind if kind in ("pool5","presence") else "candidate"
    learner="R4" if problem!="candidate" or kind=="paired" else "R3" if kind in ABLATE else kind
    if kind.startswith("no"):
        learner=kind
        ml.GROUPS[kind]="".join(x for x in ml.SINGLE if x not in kind[2:])
    indices,y=ml.task(b,problem)
    folds=b.folds[b.ids[indices]]
    oof=np.full(len(y),np.nan)
    inner=np.full((5,len(y)),np.nan)
    for excluded in [(f,) for f in FOLDS]+list(itertools.combinations(FOLDS,2)):
        test=np.isin(folds,excluded)
        train=~test
        train_keys=[k for k in st.rows if st.fold[k] not in excluded]
        val_keys=[k for k in st.rows if st.fold[k] in excluded]
        assert not {st.group[k] for k in train_keys}&{st.group[k] for k in val_keys}
        start=perf_counter()
        fit=ml.Fit(b,indices[train],y[train],learner,weight=kind!="equal")
        elapsed=perf_counter()-start
        model=pickle.dumps(fit)
        score=fit.score(b,indices[test])
        logs["fits"].append(dict(tag=tag,kind=kind,excluded=excluded,training=[f for f in FOLDS if f not in excluded],
            train_n=len(train_keys),val_n=len(val_keys),train_groups=len({st.group[k] for k in train_keys}),
            val_groups=len({st.group[k] for k in val_keys}),rows=int(train.sum()),positive=int(y[train].sum()),
            negative=int((1-y[train]).sum()),val_rows=int(test.sum()),val_positive=int(y[test].sum()),
            val_negative=int((1-y[test]).sum()),seconds=elapsed,bytes=len(model)))
        if len(excluded)==1:
            f=excluded[0]
            oof[test]=score
            (OUT/f"{tag}_{kind}_{f}.pkl").write_bytes(model)
            logs["ap"].append(dict(tag=tag,kind=kind,fold=f,ap=average_precision_score(y[test],score)))
            if kind in ("R3","R4","paired") and problem=="candidate":
                ml.importance(st,b,fit,indices[test],y[test],f,kind if kind!="paired" else "R4")
        else:
            for f in excluded:
                take=folds[test]!=f
                inner[f-1,np.flatnonzero(test)[take]]=score[take]
    assert np.isfinite(oof).all()
    assert np.array_equal(np.isnan(inner),folds[None,:]==np.array(FOLDS)[:,None])
    return oof,inner

def decide(st,b,cache,opt,fold):
    kind,mode,k,a,t=[opt[z] for z in ("kind","mode","k","accepted","empty")]
    m=legacy.anchor(b.source)
    pred={q:{} for q in st.rows if st.fold[q]==fold}
    ends=np.r_[b.first,len(b.ids)]
    for i in np.flatnonzero(b.folds==fold):
        q,z=st.fields[i]
        sl=slice(ends[i],ends[i+1])
        value=sel.field_decision(kind,mode,k,a,t,b.hits[sl],cache[kind][0][sl],st.pred[m][q].get(z),
            st.low[m][q].get(z),st.rows[q]["types"][z],cache["presence"][0][i] if "presence" in cache else 1.,
            cache["pool5"][0][i] if "pool5" in cache else 1.)
        if value:pred[q][z]=value
    return pred

def menus(menu,role):
    if role=="historical":
        for name,options,objectives in sel.searches("Saudi",menu):
            if name in ("single","dual","selected"):
                yield name,options,objectives
    if role in ("historical","single"):
        single=[x for x in menu if x["kind"] in SINGLE and x["mode"] in "ABCD"]
        if role!="historical":yield "single",single,sel.OBJECTIVES
        for kind in SINGLE:
            for mode in "ABCD":
                yield kind+"_"+mode,[x for x in single if x["kind"]==kind and x["mode"]==mode],["f1"]
        for k in legacy.DECODE:
            yield "K"+str(k),[x for x in single if x["k"]==k and x["mode"]=="C"],["f1"]
    elif role=="dual":
        yield "dual",[x for x in menu if x["kind"]=="R4" and x["mode"] in "ABCDNPG"],sel.OBJECTIVES
    elif role=="ablation":
        for kind in ABLATE:
            yield kind,[x for x in menu if x["kind"]==kind and x["mode"]=="C"],["f1"]
    else:
        yield role,[x for x in menu if x["mode"]=="C"],sel.OBJECTIVES

def trial(st,m,arm,role,maps=None):
    tag=f"{m}_{arm}_{role}"
    if (OUT/f"{tag}_choices.csv").exists():return
    print("starting",tag,flush=True)
    st.output=defaultdict(list)
    logs=defaultdict(list)
    other=next(x for x in MODELS if x!=m)
    paired=role in ("paired","pair_union")
    union=role in ("union","pair_union")
    dual=paired or role in ("historical","union","dual")
    populate(st,m,arm)
    if dual:
        if paired:populate(st,other,arm)
        else:populate(st,other,"A" if arm=="A" else PRIMARY[other])
        if paired:
            # Original as anchor. Peer is the same checkpoint with enriched labels.
            st.raw[other]=st.raw[m]
            st.pools[other]=st.pools[m]
            populate(st,m,"A")
        if union:st.pools["Union"]=[legacy.union(x,y) for x,y in zip(st.pools[m],st.pools[other])]
    if union:assert m=="Saudi" or paired
    if union and m=="Multi":
        # Stage 3.5 Union always anchors Saudi. Swap its input pool only for feature assembly.
        with patch.object(legacy,"anchor",return_value=m):
            b=legacy.make_features(st,"Union")
        b.source=m
    else:
        b=legacy.make_features(st,"Union" if union else m,dual=dual)
    if paired:b=augment(st,b,m,"A",maps,True)
    rich=augment(st,b,m,arm,maps) if role=="ablation" else None
    models={"historical":SINGLE+DUAL,"single":SINGLE,"ablation":ABLATE,"paired":("paired",),
            "pair_union":("paired",),"dual":DUAL,"union":("R4",)}[role]
    cache={kind:fit_scores(st,rich if kind=="rich" else b,tag,kind,logs) for kind in models}
    np.savez_compressed(OUT/f"{tag}_scores.npz",**{kind+str(i):x for kind,xs in cache.items() for i,x in enumerate(xs)})
    save(tag+"_fits.csv",logs["fits"])
    save(tag+"_ap.csv",logs["ap"])
    if st.output["feature_importance"]:save(tag+"_importance.csv",st.output["feature_importance"])
    print("fitted",tag,flush=True)
    choices=[]
    with (OUT/f"{tag}_pred.jsonl").open("w") as stream:
        for outer in FOLDS:
            menu=sel.tune(st,b,cache,outer)
            saved={}
            for family,options,objectives in menus(menu,role):
                for obj in objectives:
                    opt=sel.select(options,obj)
                    assert opt is not None
                    config=tuple(opt[k] for k in ("kind","mode","k","accepted","empty"))
                    if config not in saved:saved[config]=decide(st,b,cache,opt,outer)
                    run=family+"."+obj
                    choices.append(dict(tag=tag,model=m,schema=arm,role=role,outer=outer,run=run,**opt))
                    for k,p in saved[config].items():
                        stream.write(js(dict(key=k,fold=outer,run=run,prediction=p))+"\n")
    save(tag+"_choices.csv",choices)
    print("complete",tag,flush=True)

def fit_stage(stage):
    check_plan()
    st=state()
    maps=read(ARCH/"schema_mappings.json")
    if stage=="historical":
        for m in MODELS:trial(st,m,"A","historical")
        trial(st,"Saudi","A","union")
        return
    for m in MODELS:assert (OUT/f"{m}_A_historical_choices.csv").exists()
    if stage=="primary":
        for m in MODELS:trial(st,m,PRIMARY[m],"single")
        for m in MODELS:
            for arm in ARMS[1:]:trial(st,m,arm,"single")
    if stage=="secondary":
        for m in MODELS:
            for arm in ("A",PRIMARY[m]):trial(st,m,arm,"ablation",maps)
            for role in ("paired","pair_union","dual"):trial(st,m,PRIMARY[m],role,maps)

if __name__=="__main__":
    if sys.argv[1]=="audit":audit()
    else:fit_stage(sys.argv[1])

