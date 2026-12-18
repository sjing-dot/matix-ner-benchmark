"""Stage 3.5. Offline analysis of frozen development candidates, no encoder imports."""
import csv
import hashlib
import json
import resource
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.metrics import score_slot, values_match
from experiments import comprehensive_error_analysis as old

ROOT = old.ROOT
SRC = ROOT/"gliner_missing_analysis"
OUT = ROOT/"candidate_reranking_study"
MODELS = ("Saudi","Multi")
SOURCES = (*MODELS,"Union")
KS = (1,2,3,5,10,20,50,200)
DECODE = (3,5,10,20)
SEED = 42
read, lines, records, vals, js, rate = old.read, old.lines, old.records, old.vals, old.js, old.ratio


def write(name,rows):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        if name.endswith(".jsonl"):
            for x in rows:
                print(js(x),file=f)
        elif name.endswith(".json"):
            print(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False),file=f)
        else:
            cols = list(dict.fromkeys(k for x in rows for k in x))
            writer = csv.DictWriter(f,fieldnames=cols)
            writer.writeheader()
            for x in rows:
                writer.writerow({k:js(v) if isinstance(v,(list,tuple,dict)) else v for k,v in x.items()})


def snapshot():
    files = list(SRC.glob("*.*"))+list(old.OUT.glob("*.*"))
    files += [p for d in ("models","experiments","evaluation") for p in (ROOT.parent/d).glob("*.py")
              if "candidate_rerank" not in p.name]
    manifest = read(SRC/"configuration_manifest.json")
    for m in MODELS:
        path = ROOT/old.NER[m]
        files.append(path/"frozen.json")
        for name in (old.CONFIGS[m],"structured_"+("readable" if m=="Saudi" else "descriptive")+"_english_off_flat_0.90"):
            files.extend((path/"dev"/name).glob("*.*"))
        ident = manifest[m]
        cache = Path.home()/".cache/huggingface/hub"/("models--"+ident["checkpoint"].replace("/","--"))
        files.append(cache/"snapshots"/ident["revision"]/"model.safetensors")
    state = {}
    for path in files:
        with path.open("rb") as f:
            state[str(path)] = hashlib.file_digest(f,"sha256").hexdigest()
    if (ROOT / "_recovery/417/index.json").is_file():
        from research_archive import historical_snapshot
        return historical_snapshot(state, OUT / "archive_hashes.json")
    return state


def shape(t,strings):
    return strings if t.startswith("list<") or len(strings)>1 else strings[0] if strings else None


def assemble(st,values):
    pred = {k:{} for k in st.rows}
    for (k,z),v in zip(st.fields,values,strict=True):
        if v:
            pred[k][z] = v
    return pred


@lru_cache(maxsize=250000)
def match(d,z,g,v):
    return values_match(g,v,dataset=d,slot_name=z,mode="normalised")


def label(r,z,h):
    members = vals(r["expected"].get(z))
    return [j for j,g in enumerate(members) if match(r["dataset"],z,g,h["text"])]


def dedup(raw):
    # Keep native rank gaps. A lower-ranked alias may be the one actually selected.
    unique = {}
    for h in raw:
        if not h["valid"]:
            continue
        pos = tuple(h["chars"])
        if pos not in unique:
            unique[pos] = dict(chars=pos,words=tuple(h["words"]),text=h["text"],rank=h["rank"],
                               p=h["prob"],logit=h["logit"],decision=h["decision"],aliases=[],accepted=False)
        item = unique[pos]
        item["aliases"].append(h["rank"])
        item["accepted"] |= h["decision"]=="selected"
    return list(unique.values())


def union(left,right):
    merged = {}
    for source,pool in zip(MODELS,(left,right)):
        for h in pool:
            entry = merged.setdefault(h["chars"],dict(h,origin=source,sources=[]))
            entry["sources"].append(source)
            entry["rank"] = min(entry["rank"],h["rank"])
    return sorted(merged.values(),key=lambda h:(h["rank"],h["chars"]))


def chosen(pool,t):
    hits = sorted((h["chars"],h["text"]) for h in pool if h["accepted"])
    return shape(t,[v for _,v in hits]) if hits else None


def load():
    from types import SimpleNamespace
    rows = old.development()
    fold_file = read(ROOT/"extractive_qa_calibration/fold_assignments.json")["assignments"]
    fold = {tuple(a["key"]):a["fold"] for a in fold_file}
    group = {tuple(a["key"]):tuple(a["group"]) for a in fold_file}
    assert rows.keys()==fold.keys() and len(set(group.values()))==218
    assert len(set(zip(group.values(),fold.values())))==218
    fields = [(k,z) for k,r in rows.items() for z in r["types"]]
    overlap = {(v["dataset"],v["id"]) for v in records(ROOT/"slot_filling_research/overlap_cases.csv")}
    st = SimpleNamespace(rows=rows,fields=fields,fold=fold,group=group,pools={},pred={},low={},info={},names={},
                         overlap=overlap,raw={},cohort={},output=defaultdict(list),timing={})
    write("fold_assignments.json",fold_file)
    trace = {(a["model"],a["id"]):a for a in lines(SRC/"request_traces.jsonl")}
    diagnostics = {(a["model"],a["id"],a["slot"]):a for a in lines(SRC/"candidate_diagnostics.jsonl")}
    counts = {(a["model"],a["id"],a["slot"]):int(a["volume"]) for a in records(SRC/"candidate_scores.csv") if a["mode"]=="best"}
    assert len(diagnostics)==len(counts)==2524
    manifest = read(SRC/"configuration_manifest.json")
    for m in MODELS:
        conf = manifest[m]
        st.info[m] = conf["configs"]["best"]
        assert st.info[m]=={"preprocessing":"raw",**read(ROOT/old.NER[m]/"frozen.json")["best"]}
        path = ROOT/old.NER[m]/"dev"/old.CONFIGS[m]
        st.names[m] = {tuple(a["key"]):a["prediction"] for a in lines(path/"predictions.jsonl")}
        low = "structured_"+("readable" if m=="Saudi" else "descriptive")+"_english_off_flat_0.90"
        assert conf["configs"]["low"]=={"preprocessing":"raw",**read(path.parent/low/"config.json")["settings"]}
        st.low[m] = {tuple(a["key"]):a["prediction"] for a in lines(path.parent/low/"predictions.jsonl")}
        raw = old.index(lines(SRC/f"{m}_best.jsonl"))
        assert raw.keys()==st.names[m].keys()==st.low[m].keys()==rows.keys()
        for k,r in rows.items():
            a = raw[k]
            t = trace[m,r["id"]]
            assert t["message"]==r["message"] and t["requested"]==r["types"] and t["gold"]==r["expected"]
            assert a["prediction"]==t["prediction"]==st.names[m][k] and not a["rejected"]
            assert a["queries"].keys()==r["types"].keys()
        st.raw[m] = raw
        pools = []
        for k,z in fields:
            r,a = rows[k],raw[k]
            key = m,r["id"],z
            hs = diagnostics[key]["candidates"]
            q = a["queries"][z]
            order = sorted(range(len(a["spans"])),key=lambda i:(-q["p"][i],a["spans"][i]))
            assert len(hs)==counts[key]==len(order)
            for rank,(h,i) in enumerate(zip(hs,order),1):
                l,b = h["chars"]
                assert h["words"]==a["spans"][i] and h["rank"]==rank
                assert h["prob"]==q["p"][i] and h["logit"]==q["logits"][i]
                assert r["message"][l:b]==h["text"] and h["valid"]==bool(h["text"].strip())
            pools.append(dedup(hs))
        st.pools[m] = pools
        pred = assemble(st,[chosen(pool,rows[k]["types"][z]) for (k,z),pool in zip(fields,pools)])
        assert pred==st.names[m]
        st.pred[m] = pred
        report = read(path/"report.json")["overall"]
        for mode in ("strict","normalised"):
            result = old.summary(old.evaluate(rows,pred,mode))
            old.check(result,report[mode])
        score = old.summary(old.evaluate(rows,pred))
        rates = [score["micro_f1"],score["micro_recall"],(score["exact_slot_count"]+769-score["unexpected_slot_count"])/1262,
                 score["exact_slot_accuracy"],score["sample_exact_match_accuracy"],score["absent_slot_fpr"]]
        assert [round(100*x,2) for x in rates]==([60.75,53.68,75.75,51.52,33.33,8.71] if m=="Saudi"
                                                else [55.29,48.64,73.61,46.45,28.21,8.97])
        st.output["references"].append(dict(model=m,**score,overall=rates[2],**report["latency"]))
        st.cohort[m] = {a["id"] for a in records(SRC/"recoverable_requests.csv") if a["model"]==m}
        print(m,"verified",score["tp"],score["fp"],sum(map(len,pools)),flush=True)
    st.pools["Union"] = [union(a,b) for a,b in zip(*(st.pools[m] for m in MODELS))]
    return st


def anchor(source):
    return "Multi" if source=="Multi" else "Saudi"


def inventory(st):
    with (OUT/"candidate_inventory.csv").open("w",newline="") as f,(OUT/"candidate_targets.csv").open("w",newline="") as y:
        w,v = csv.writer(f),csv.writer(y)
        w.writerow("row request group model slot type label source text start end rank aliases logit confidence cutoff accepted native adapter message_chars pool valid_pool tokens chars relative_start overlaps_top list shared_type".split())
        v.writerow("row members strict normalised correct_role other_roles incorrect absent pool_no_match".split())
        n = 0
        for m in MODELS:
            scores = old.evaluate(st.rows,st.pred[m])
            for (k,z),pool in zip(st.fields,st.pools[m]):
                r,a = st.rows[k],st.raw[m][k]
                t = r["types"][z]
                status = scores[k].slots[z]
                outcome = "partial" if status.tp and status.fn else status.status
                members = [label(r,z,h) for h in pool]
                st.output["inventory_summary"].append(dict(model=m,id=r["id"],slot=z,status=outcome,
                    raw=len(a["spans"]),valid=len(pool),correct=sum(map(bool,members))))
                for h,indices in zip(pool,members):
                    n += 1
                    l,b = h["chars"]
                    i,j = pool[0]["chars"]
                    w.writerow([n,r["id"],js(st.group[k]),m,z,t,a["queries"][z]["label"],"best",h["text"],l,b,h["rank"],
                        js(h["aliases"]),h["logit"],h["p"],st.info[m]["threshold"],int(h["accepted"]),h["decision"],
                        "kept" if h["accepted"] else "not emitted",len(r["message"]),len(a["spans"]),len(pool),
                        h["words"][1]-h["words"][0],b-l,l/len(r["message"]),l<j and i<b,t.startswith("list<"),
                        list(r["types"].values()).count(t)])
                    roles = [u for u in r["expected"] if u!=z and label(r,u,h)]
                    v.writerow([n,js(indices),h["text"] in vals(r["expected"].get(z)),bool(indices),bool(indices),
                                js(roles),not indices,z in r["absent"],not any(members)])
    assert n==138614
    with (OUT/"union_provenance.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","slot","start","end","rank","sources","saudi_rank","multi_rank"])
        for i,(key,z) in enumerate(st.fields):
            ranks = [{h["chars"]:h["rank"] for h in st.pools[m][i]} for m in MODELS]
            for h in st.pools["Union"][i]:
                w.writerow([st.rows[key]["id"],z,*h["chars"],h["rank"],js(h["sources"]),
                            *(d.get(h["chars"]) for d in ranks)])


def witness(r,z,pool):
    # Source order, distinct intervals, original one-to-one matching for multivalues.
    hs = sorted((h for h in pool if label(r,z,h)),key=lambda h:h["chars"])
    texts = [h["text"] for h in hs]
    pairs = old.aligned(vals(r["expected"].get(z)),texts,r["dataset"],z)
    return [texts[i] for i in sorted(pairs.values())]


def oracle(r,z,pool,original,kind):
    answer = witness(r,z,pool)
    found = shape(r["types"][z],answer) if answer else None
    if kind in ("A","E"):
        return found
    if kind=="B":
        return (found or original) if original else None
    if kind=="C":
        return original or (found if len(answer)==len(vals(r["expected"].get(z))) else None)
    if kind=="D":
        return found if z in r["expected"] else original
    raise ValueError(kind)


def metric(rows,pred,base):
    s = old.summary(old.evaluate(rows,pred))
    strict = old.summary(old.evaluate(rows,pred,"strict"))
    orig = old.evaluate(rows,base)
    scores = old.evaluate(rows,pred)
    pop,neg = s["expected_slot_count"],s["observed_absent_slot_count"]
    gained = sum(v.exact_match and not orig[k].exact_match for k,v in scores.items())
    lost = sum(not v.exact_match and orig[k].exact_match for k,v in scores.items())
    return dict(n=len(rows),precision=s["micro_precision"],recall=s["micro_recall"],f1=s["micro_f1"],
        strict_precision=strict["micro_precision"],strict_recall=strict["micro_recall"],strict_f1=strict["micro_f1"],
        slot=(s["exact_slot_count"]+neg-s["unexpected_slot_count"])/(pop+neg),pop=s["exact_slot_accuracy"],
        fpr=s["absent_slot_fpr"],absent_accuracy=1-s["absent_slot_fpr"],extra=s["unexpected_slot_count"],absent=neg,
        em=s["sample_exact_match_accuracy"],nonempty_em=s["nonempty_em"],false_empty=s["false_empty_prediction_rate"],
        exact=s["exact_slot_count"],missing=s["missing_slot_count"],wrong=s["incorrect_slot_count"],
        partial=sum(bool(x.tp and x.fn) for v in scores.values() for x in v.slots.values()),
        tp=s["tp"],fp=s["fp"],fn=s["fn"],complete=s["exact_sample_count"],remaining=len(rows)-s["exact_sample_count"],
        gained=gained,lost=lost,net=gained-lost,net100=100*(gained-lost)/len(rows))


def coverage(st):
    prior = {(x["model"],x["id"],x["slot"],int(x["index"])):x for x in records(SRC/"missing_values.csv")}
    for source in SOURCES:
        m = anchor(source)
        base = st.pred[m]
        ref = old.evaluate(st.rows,base)
        buckets = defaultdict(list)
        for (key,z),pool in zip(st.fields,st.pools[source]):
            r = st.rows[key]
            g = vals(r["expected"].get(z))
            t = r["types"][z]
            s = ref[key].slots[z]
            ranks = []
            wrong = next((h["p"] for h in pool if not label(r,z,h)),None)
            for j,value in enumerate(g):
                best = next((h for h in pool if j in label(r,z,h)),None)
                ranks.append(best["rank"] if best else None)
                if source!="Union" and s.status=="missing":
                    prev = prior[m,r["id"],z,j]
                    assert str(ranks[-1] or "")==prev["rank"]
                    if r["id"] in st.cohort[m]:
                        st.output["cohort_members"].append(dict(model=m,id=r["id"],slot=z,index=j,type=t,
                            rank=ranks[-1],score=best["p"] if best else None,wrong=wrong,
                            gap=best["p"]-wrong if best and wrong is not None else None,
                            span=best["chars"] if best else None,characters=len(value),free=t in old.FREE,
                            sibling=bool(json.loads(prev["sibling"])),below=bool(best and best["p"]<st.info[m]["threshold"])))
            tags = ["all",r["language"],"free" if t in old.FREE else "structured",s.status]
            if g:
                tags.append("populated")
            if s.tp and s.fn:
                tags.append("partial")
            if len(g)>1:
                tags.append("multi")
            if any(old.token_count(v)>5 for v in g):
                tags.append("long")
            if list(r["types"].values()).count(t)>1:
                tags.append("shared")
            for k in KS:
                sub = [h for h in pool if h["rank"]<=k]
                answers = witness(r,z,sub)
                ok = len(g)==len(answers)
                valid = [a for a in ranks if a and a<=k]
                top = sub and sub[0]["rank"]==1 and label(r,z,sub[0])
                wrong_rank = next((h["rank"] for h in sub if not label(r,z,h)),None)
                row = (key,len(g),len(answers),len(sub),ok,valid,int(bool(top) and not sub[0]["accepted"]),
                       sum(bool(label(r,z,h)) for h in sub),sum(a>wrong_rank for a in valid) if wrong_rank else 0)
                for tag in tags:
                    buckets[tag,k].append(row)
        for (tag,k),items in buckets.items():
            total = sum(x[1] for x in items)
            n = sum(x[1]>0 for x in items)
            hit = sum(x[2] for x in items)
            volume = sum(x[3] for x in items)
            ranks = [a for x in items for a in x[5]]
            groups = {x[0] for x in items}
            failed = {x[0] for x in items if not x[4]}
            st.output["candidate_coverage"].append(dict(source=source,k=k,group=tag,fields=len(items),populated=n,
                values=total,hits=hit,recall=rate(hit,total),hit_rate=rate(sum(x[2]>0 for x in items),n),
                mrr=rate(sum(1/a for a in ranks),total),median=float(np.median(ranks)) if ranks else None,
                correct_per_field=sum(x[7] for x in items)/len(items),mean_size=volume/len(items),
                precision=rate(hit,volume),complete=rate(sum(x[4] and x[1]>0 for x in items),n),
                complete_multi=rate(sum(x[4] and x[1]>1 for x in items),sum(x[1]>1 for x in items)),
                requests=len(groups),full=len(groups)-len(failed),request_coverage=1-len(failed)/len(groups),
                top_rejected=sum(x[6] for x in items),above=sum(a>1 for a in ranks),wrong_above=sum(x[8] for x in items)))
        for k in KS:
            pools = [[h for h in pool if h["rank"]<=k] for pool in st.pools[source]]
            for kind in "ABCDE":
                out = assemble(st,[oracle(st.rows[key],z,hs,base[key].get(z),kind)
                                   for (key,z),hs in zip(st.fields,pools)])
                v = metric(st.rows,out,base)
                st.output["oracle_metrics"].append(dict(source=source,k=k,oracle=kind,**v))
                if kind=="C" and source!="Union" and k in (5,10,200):
                    assert v["gained"]==({"Saudi":{5:51,10:59,200:80},"Multi":{5:71,10:78,200:88}}[m][k])
        if source!="Union":
            by_id = defaultdict(list)
            for row in st.output["cohort_members"]:
                if row["model"]==m:
                    by_id[row["id"]].append(row)
            assert by_id.keys()==st.cohort[m]
            for ident,members in by_id.items():
                st.output["cohort"].append(dict(model=m,id=ident,fields=len({x["slot"] for x in members}),values=len(members),
                    **{f"top{k}":all(x["rank"] and x["rank"]<=k for x in members) for k in KS},
                    free=any(x["free"] for x in members),role=any(x["sibling"] for x in members),
                    below=any(x["below"] for x in members),outranked=any(x["gap"] is not None and x["gap"]<0 for x in members)))
    for name,data in st.output.items():
        write(name+".csv",data)


def scripts(text):
    n = max(len(text),1)
    return (sum("\u0600"<=c<="\u06ff" for c in text)/n,sum("a"<=c.lower()<="z" for c in text)/n)


def feature_rows(message,types,z,pool,own,other,query,cut,filled,word_count,source):
    """All arguments are observable without gold. No IDs, dataset or language labels."""
    t = types[z]
    left = {h["chars"]:h for h in own[z]}
    peer = {h["chars"]:h for h in other[z]} if other else {}
    active = [h for h in peer.values() if h["accepted"]]
    peer_top = list(peer.values())[:5]
    native = own[z]
    scores = [h["p"] for h in native]
    high,second = scores[0],scores[1] if len(scores)>1 else 0.
    mean,std = np.mean(scores),np.std(scores)
    competitors = native[:20]
    arab,latin = scripts(message)
    n = len(message)
    for h in pool:
        l,b = h["chars"]
        v = h["text"]
        start,end = h["words"]
        size = len(v)
        primary = left.get((l,b))
        p = primary["p"] if primary else 0.
        rank = primary["rank"] if primary else 193
        overlap = [a for a in competitors if a["chars"]!=(l,b) and a["chars"][0]<b and a["chars"][1]>l]
        same = [a for u,candidates in own.items() if u!=z for a in candidates[:10] if a["chars"]==(l,b)]
        # Prefixes identify the feature group. Category values are encoded inside each fit.
        f = dict(P_prob=p,P_logit=primary["logit"] if primary else -30.,P_margin=p-cut,P_gap=p-high,
            P_second=p-second,P_top=high,P_runner=second,P_relative=p/max(high,1e-30),P_mean=mean,P_std=std,
            P_above=sum(s>=cut for s in scores),P_null=query["null"],P_count=query["count"],
            P_kept=bool(primary and primary["accepted"]),R_rank=rank,R_inverse=1/rank,R_top=rank==1,
            S_chars=size,S_words=len(v.split()),S_tokens=end-start,S_start=l,S_end=b,S_position=l/n,
            S_share=size/n,S_punct=any(not c.isalnum() and not c.isspace() for c in v),
            S_num=sum(c.isnumeric() for c in v)/size,S_alpha=sum(c.isalpha() for c in v)/size,
            S_space=sum(c.isspace() for c in v)/size,S_arabic=scripts(v)[0],S_latin=scripts(v)[1],
            C_overlap=len(overlap),C_higher=sum(a["rank"]<rank for a in overlap),
            C_near=sum(abs(a["rank"]-rank)==1 for a in overlap),
            C_contains=sum(a["chars"][0]>=l and a["chars"][1]<=b for a in overlap),
            C_inside=sum(a["chars"][0]<=l and a["chars"][1]>=b for a in overlap),
            C_start=sum(a["chars"][0]==l for a in overlap),C_end=sum(a["chars"][1]==b for a in overlap),
            C_occurrences=message.count(v),C_unique=message.count(v)==1,
            D_list=t.startswith("list<"),D_shared=list(types.values()).count(t),D_roles=len(same),
            D_accepted=sum(a["accepted"] for a in same),D_other=max((a["p"] for a in same),default=0.),
            M_chars=n,M_words=word_count,M_fields=len(types),M_filled=filled,M_candidates=len(scores),
            M_lists=sum(u.startswith("list<") for u in types.values()),M_arabic=arab,M_latin=latin,
            M_updated=query["label"].startswith("updated "))
        if other:
            x = peer.get((l,b))
            f.update(E_both=bool(x and primary),E_own=bool(primary),E_peer=bool(x),E_p=x["p"] if x else 0.,
                     E_rank=x["rank"] if x else 193,E_inverse=1/x["rank"] if x else 0.,
                     E_kept=bool(x and x["accepted"]),E_both_kept=bool(x and x["accepted"] and f["P_kept"]),
                     E_disagree=bool(x and x["accepted"])!=f["P_kept"],
                     E_normal=any(match("",z,v,a["text"]) for a in peer_top),
                     E_overlap=any(a["chars"][0]<b and a["chars"][1]>l for a in active))
        yield f


def make_features(st,source,limit=20,dual=True):
    from types import SimpleNamespace
    m = anchor(source)
    peer = "Multi" if m=="Saudi" else "Saudi"
    own,other = defaultdict(dict),defaultdict(dict)
    for i,(k,z) in enumerate(st.fields):
        own[k][z] = st.pools[m][i]
        if dual:
            other[k][z] = st.pools[peer][i]
    features,categories,hits,ids,targets = [],[],[],[],[]
    timing = Counter()
    for i,(k,z) in enumerate(st.fields):
        r,a = st.rows[k],st.raw[m][k]
        pool = [h for h in st.pools[source][i] if h["rank"]<=limit]
        start = perf_counter()
        block = list(feature_rows(r["message"],r["types"],z,pool,own[k],other[k],a["queries"][z],
                                  st.info[m]["threshold"],len(st.pred[m][k]),len(a["words"]),source))
        features.extend(block)
        categories.extend([(z,r["types"][z])]*len(pool))
        timing[k] += perf_counter()-start
        hits.extend(pool)
        ids.extend([i]*len(pool))
        targets.extend(bool(label(r,z,h)) for h in pool)
    names = list(features[0])
    ids = np.array(ids)
    first = np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    assert len(first)==1262
    return SimpleNamespace(X=np.array([list(x.values()) for x in features],dtype=float),names=names,
        cats=np.array(categories,dtype=object),y=np.array(targets,int),ids=ids,hits=hits,first=first,
        ranks=np.array([h["rank"] for h in hits]),timing=timing,
        folds=np.array([st.fold[k] for k,z in st.fields]),req=np.array([list(st.rows).index(k) for k,z in st.fields]),
        present=np.array([int(z in st.rows[k]["expected"]) for k,z in st.fields]),source=source)


def learn(st):
    from experiments.candidate_reranking_ml import crossfit
    for source in SOURCES:
        print("Training grouped models",source,flush=True)
        b = make_features(st,source)
        for k in DECODE:
            for dual in ([True,False] if source!="Union" else [True]):
                block = b if dual and k==20 else make_features(st,source,k,dual)
                for key in st.rows:
                    st.output["feature_time"].append(dict(source=source,k=k,dual=dual,id=st.rows[key]["id"],
                                                         ms=1000*block.timing[key]))
        for name in b.names+["D_slot","D_type"]:
            st.output["feature_definitions"].append(dict(source=source,name=name,group=name[0],
                available="two archives" if name.startswith("E") or source=="Union" else "one archive",
                transformation="training categories" if name in ("D_slot","D_type") else "training z-score"))
        cache = crossfit(st,b)
        np.savez_compressed(OUT/f"{source}_scores.npz",**{name+str(i):x for name,results in cache.items()
                                                          for i,x in enumerate(results)})
        for name,data in st.output.items():
            write(name+".csv",data)
        print("Completed",source,flush=True)


def prepare():
    OUT.mkdir(exist_ok=True)
    before = snapshot()
    write("archive_hashes.json",before)
    st = load()
    inventory(st)
    coverage(st)
    learn(st)
    assert before==snapshot()


def selection():
    from experiments.candidate_reranking_selection import predict
    st = load()
    with (OUT/"out_of_fold_predictions.jsonl").open("w") as stream:
        for source in SOURCES:
            runs = predict(st,make_features(st,source))
            for name,p in runs.items():
                for k,r in st.rows.items():
                    print(js(dict(source=source,run=name,key=k,fold=st.fold[k],prediction=p[k])),file=stream)
            write("selection.csv",st.output["selection"])


def finish(times):
    import sklearn
    from experiments.candidate_reranking_selection import CUTS,OBJECTIVES
    from experiments.candidate_reranking_ml import GROUPS
    info = read(SRC/"configuration_manifest.json")
    config = dict(stage="3.5",python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,
        seed=SEED,bootstrap=5000,requests=273,groups=218,folds="fold_assignments.json",
        checkpoints={m:{key:info[m][key] for key in ("checkpoint","revision","configs")} for m in MODELS},
        cuts=CUTS,objectives=OBJECTIVES,decode_k=DECODE,training_pool=20,features=GROUPS,
        logistic=dict(C=.15,solver="lbfgs",max_iter=350,tol=1e-5),
        tree=dict(max_iter=45,max_leaf_nodes=9,min_samples_leaf=20,learning_rate=.1,l2_regularization=1,early_stopping=False),
        weights="inverse rows per request, rescaled to mean one",choices="selection.csv",
        peak_analysis_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024),
        timings=times,archive_hashes="archive_hashes.json")
    write("configuration_manifest.json",config)
    conditional = defaultdict(Counter)
    with (OUT/"candidate_inventory.csv").open() as f,(OUT/"candidate_targets.csv").open() as y:
        for h,target in zip(csv.DictReader(f),csv.DictReader(y),strict=True):
            assert h["row"]==target["row"]
            for field in ("rank","confidence"):
                key = h["rank"] if field=="rank" else min(9,int(float(h["confidence"])*10))
                c = conditional[h["model"],field,key]
                c["count"] += 1
                c["correct"] += target["normalised"]=="True"
    write("conditional.csv",[dict(model=m,field=f,bucket=k,**c,precision=c["correct"]/c["count"])
                             for (m,f,k),c in conditional.items()])
    timing = records(OUT/"latency.csv")
    features = {(x["source"],x["id"],x["k"],x["dual"]):float(x["ms"]) for x in records(OUT/"feature_time.csv")}
    fits = records(OUT/"fits.csv")
    perf = []
    for s,model,k in sorted({(x["source"],x["model"],x["k"]) for x in timing}):
        block = [x for x in timing if (x["source"],x["model"],x["k"])==(s,model,k)]
        train = [x for x in fits if x["source"]==s and x["model"]==model and x["problem"]=="candidate"
                 and len(json.loads(x["excluded"]))==1]
        ms = np.array([features[s,x["id"],k,str(model=="R4")] for x in block])
        dt = np.array([float(x["overhead_ms"]) for x in block])
        avg = lambda name:float(np.mean([float(x[name]) for x in block]))
        perf.append(dict(source=s,model=model,k=int(k),rows=len(block),candidates=avg("count"),features=ms.mean(),
            mean=dt.mean(),median=np.median(dt),p95=np.percentile(dt,95),decode=avg("decode_ms"),
            replay_mean=(dt+ms).mean(),replay_median=np.median(dt+ms),replay_p95=np.percentile(dt+ms,95),
            fit_seconds=np.mean([float(x["seconds"]) for x in train]),size_kib=np.mean([int(x["size"]) for x in train])/1024))
    write("efficiency.csv",perf)
    assert read(OUT/"archive_hashes.json")==snapshot()


def main():
    from experiments.candidate_reranking_evaluation import evaluate
    if not __debug__:
        raise RuntimeError("Integrity checks require assertions enabled")
    times = {}
    for phase in (prepare,selection,evaluate):
        start = perf_counter()
        phase()
        times[phase.__name__] = perf_counter()-start
    finish(times)
    from experiments.candidate_reranking_reports import render
    render()


if __name__=="__main__":
    main()

