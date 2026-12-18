"""Tune only on cross-fitted training groups. Apply selected rules to outer folds."""
from collections import defaultdict
from functools import lru_cache
import numpy as np

from evaluation.metrics import score_slot
from experiments.candidate_reranking_study import OUT, DECODE, anchor, shape

CUTS = (.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,.99,1.01)
BUDGETS = (1,2,5,10,15,20)
OBJECTIVES = ["f1","em","nonempty_em","recall5","em5"]+[f"f1_{b}" for b in BUDGETS]


def decode(pool,scores,t,limit,is_list,verify=False):
    hs = [(p,h) for h,p in zip(pool,scores) if p>=t and h["rank"]<=limit and (not verify or h["accepted"])]
    hs.sort(key=lambda item:-item[0])
    selected = []
    for p,h in hs:
        l,b = h["chars"]
        if any(a<b and l<e for a,e,_ in selected):
            continue
        selected.append((l,b,h["text"]))
        if not (is_list or verify):
            break
    return tuple(x[2] for x in sorted(selected))


def summary(v):
    tp,fp,fn,extra,absent,solved,nonempty,npos,n = map(int,v)
    return dict(f1=2*tp/(2*tp+fp+fn),em=solved/n,nonempty_em=nonempty/npos,
                recall=tp/(tp+fn),fpr=extra/absent,extra=extra)


def select(options,obj):
    if obj.startswith("f1_"):
        metric,cap = "f1",int(obj.split("_")[1])/100
    elif obj in ("recall5","em5"):
        metric,cap = obj[:-1],.05
    else:
        metric,cap = obj,1.
    eligible = [x for x in options if x["fpr"]<=cap]
    if not eligible:
        return None
    return max(eligible,key=lambda x:(x[metric],-x["extra"],x["f1"],-x["k"]))


def field_decision(kind,mode,k,ta,tb,hs,p,orig,low,slot_type,present=1.,exists=1.):
    base = low if mode=="L" else orig
    if mode in ("A","L") and base:
        return base
    if mode=="B" and not base:
        return None
    if mode=="N" and exists<.5 or mode=="P" and present<.5:
        return None
    cut = ta if base else tb
    if mode=="G" and base:
        strongest = max((v for h,v in zip(hs,p) if h["accepted"]),default=0.)
        if max((v for h,v in zip(hs,p) if h["rank"]<=k),default=0.)<=strongest+.10:
            return base
    output = decode(hs,p,cut,k,slot_type.startswith("list<"),mode=="B")
    return shape(slot_type,list(output)) if output else None


def tune(st,b,cache,outer):
    m = anchor(b.source)
    mask = b.folds!=outer
    fields = np.flatnonzero(mask)
    requests = [k for k in st.rows if st.fold[k]!=outer]
    idx = {k:i for i,k in enumerate(requests)}
    n = len(requests)
    nonempty = np.array([int(bool(st.rows[k]["expected"])) for k in requests])
    absent = sum(len(st.rows[k]["absent"]) for k in requests)
    # Memoise the authoritative slot scorer. Group exactness is an AND over all field statuses.
    @lru_cache(None)
    def score(i,values):
        key,z = st.fields[i]
        r = st.rows[key]
        v = shape(r["types"][z],list(values)) if values else None
        x = score_slot(r["expected"].get(z),v,slot_name=z,dataset=r["dataset"],mode="normalised")
        return np.array([x.tp,x.fp,x.fn,int(x.status=="unexpected"),int(x.status not in ("exact","correct_absence"))])
    def as_tuple(v):
        return tuple(v) if isinstance(v,list) else (v,) if v else ()
    menu = []
    def add(kind,mode,k,ta,tb,stats):
        solved = stats[:,4]==0
        result = summary([*stats[:,:4].sum(axis=0),absent,solved.sum(),solved@nonempty,nonempty.sum(),n])
        menu.append(dict(kind=kind,mode=mode,k=k,accepted=ta,empty=tb,**result))
    limits = np.r_[b.first,len(b.ids)]
    for kind in cache:
        if kind in ("presence","pool5"):
            continue
        p = cache[kind][1][outer-1]
        assert np.isfinite(p[mask[b.ids]]).all() and np.isnan(p[~mask[b.ids]]).all()
        # Build one cumulative score table per mode for all thresholds in one pass.
        extra = kind=="R4" and b.source!="Union"
        for k in DECODE:
            modes = ["keep","low","verify","open","filled"]
            if extra:
                modes += ["N","P","G"]
            tables = {mode:np.zeros((len(CUTS),n,5),int) for mode in modes}
            for i in fields:
                key,z = st.fields[i]
                ix = idx[key]
                base,low = st.pred[m][key].get(z),st.low[m][key].get(z)
                s = slice(limits[i],limits[i+1])
                group,probs = b.hits[s],p[s]
                multi = st.rows[key]["types"][z].startswith("list<")
                def curves(verify):
                    # Decisions can change only on a candidate score crossing.
                    positions = {0,len(CUTS)}
                    for h,u in zip(group,probs):
                        if h["rank"]<=k and (not verify or h["accepted"]):
                            positions.add(np.searchsorted(CUTS,u,side="right"))
                    points = sorted(positions)
                    result = np.empty((len(CUTS),5),int)
                    for a,e in zip(points,points[1:]):
                        result[a:e] = score(i,decode(group,probs,CUTS[a],k,multi,verify))
                    return result
                full = curves(False)
                empty = score(i,())
                frozen = score(i,as_tuple(base))
                if base:
                    tables["keep"][:,ix] += frozen
                    tables["filled"][:,ix] += full
                    tables["verify"][:,ix] += curves(True)
                else:
                    tables["open"][:,ix] += full
                    tables["verify"][:,ix] += empty
                tables["low"][:,ix] += score(i,as_tuple(low)) if low else full
                if extra:
                    for mode,task in (("N","pool5"),("P","presence")):
                        tables[mode][:,ix] += full if cache[task][1][outer-1,i]>=.5 else empty
                    strong = max((u for h,u in zip(group,probs) if h["accepted"]),default=0.)
                    best = max((u for h,u in zip(group,probs) if h["rank"]<=k),default=0.)
                    tables["G"][:,ix] += frozen if base and best<=strong+.1 else full
            for a,t in enumerate(CUTS):
                add(kind,"C",k,t,t,tables["filled"][a]+tables["open"][a])
                if kind=="R1" or b.source=="Union":
                    continue
                add(kind,"A",k,t,t,tables["keep"][a]+tables["open"][a])
                add(kind,"B",k,t,t,tables["verify"][a])
                add(kind,"L",k,t,t,tables["low"][a])
                if extra:
                    for mode in ("G","P","N"):
                        if mode!="N" or k==5:
                            add(kind,mode,k,t,t,tables[mode][a])
                for j in range(1,len(CUTS),3):
                    add(kind,"D",k,t,CUTS[j],tables["filled"][a]+tables["open"][j])
    return menu


def searches(source,menu):
    if source=="Union":
        yield "R4_C",menu,OBJECTIVES
    else:
        for name in ("R1","R2","R3","R4","R5"):
            for mode in ("C" if name=="R1" else "CABDL"+("NPG" if name=="R4" else "")):
                options = [x for x in menu if x["kind"]==name and x["mode"]==mode]
                yield name+"_"+mode,options,["f1","f1_5"] if mode not in ("A","G") else ["f1"]
        single = [x for x in menu if x["kind"] in ("R2","R3","R5") and x["mode"] in "ABCD"]
        dual = [x for x in menu if x["kind"]=="R4" and x["mode"] in "ABCDNPG"]
        yield "single",single,OBJECTIVES
        yield "dual",dual,OBJECTIVES
        yield "selected",single+dual,OBJECTIVES
    for k in DECODE:
        yield f"K{k}",[x for x in menu if x["mode"]=="C" and x["kind"]=="R4" and x["k"]==k],["f1"]


def predict(st,b):
    source = b.source
    m = anchor(source)
    data = np.load(OUT/f"{source}_scores.npz")
    cache = {name[:-1]:(data[name],data[name[:-1]+"1"]) for name in data if name.endswith("0")}
    if source!="Union":
        native = b.X[:,0]
        cache["R1"] = (native,np.where(b.folds[b.ids][None,:]==np.arange(1,6)[:,None],np.nan,native))
    outputs = defaultdict(dict)
    limits = np.r_[b.first,len(b.ids)]
    for outer in range(1,6):
        menu = tune(st,b,cache,outer)
        saved = {}
        for family,options,objectives in searches(source,menu):
            for obj in objectives:
                opt = select(options,obj)
                # Recovery from a conservative baseline can itself be infeasible for this fold.
                feasible = opt is not None
                if not feasible:
                    assert family.endswith("_L")
                    opt = min(options,key=lambda x:(x["fpr"],-x["empty"]))
                kind,mode,k,a,t = (opt[z] for z in ("kind","mode","k","accepted","empty"))
                name = family+"."+obj
                st.output["selection"].append(dict(source=source,run=name,outer=outer,feasible=feasible,
                    training=[i for i in range(1,6) if i!=outer],**opt))
                config = kind,mode,k,a,t
                if config not in saved:
                    result = {key:{} for key in st.rows if st.fold[key]==outer}
                    for i in np.flatnonzero(b.folds==outer):
                        key,z = st.fields[i]
                        s = slice(limits[i],limits[i+1])
                        value = field_decision(kind,mode,k,a,t,b.hits[s],cache[kind][0][s],
                            st.pred[m][key].get(z),st.low[m][key].get(z),st.rows[key]["types"][z],
                            cache["presence"][0][i] if "presence" in cache else 1.,
                            cache["pool5"][0][i] if "pool5" in cache else 1.)
                        if value:
                            result[key][z] = value
                    saved[config] = result
                assert outputs[name].keys().isdisjoint(saved[config])
                outputs[name].update(saved[config])
        print(source,"outer",outer,"complete",flush=True)
    assert all(p.keys()==st.rows.keys() for p in outputs.values())
    return outputs

