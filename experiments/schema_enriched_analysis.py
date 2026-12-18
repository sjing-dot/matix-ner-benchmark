"""Local scoring of frozen Stage 4.1.2 candidate archives. No model loading."""
import csv
import json
import itertools
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median
from pathlib import Path

import numpy as np
from evaluation.metrics import aggregate_metrics, score_sample, score_slot
from experiments.schema_enriched_extraction import (
    R, OUT, DOC, SEED, ARMS, TRACKS, THRESHOLDS, rows, lines, csvread, read, js, cap, protections)
from experiments import gliner_missing_analysis as replay
old=cap.prev
vals=old.vals
KS=(1,3,5,10,20)
STATES=["missing","incorrect","partial","exact","correct_absence","unexpected"]
TRACK={a:t for t,group in TRACKS.items() for a in group}
REPS=5000

def dump(name,data):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for d in data for k in d)))
        w.writeheader()
        for row in data:
            w.writerow({k:js(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})

def rate(n,d):
    return n/d if d else None

def med(seq):
    v=[x for x in seq if x is not None]
    return float(median(v)) if v else None

def getrows():
    data=rows()
    overlap={a["dev_id"] for a in csvread(DOC/"benchmark_mapping.csv") if a["mapping"]=="Exact match"}
    assert len(overlap)==80 and overlap<=data.keys()
    for k,r in data.items():
        r.update(dataset=k.split("/")[0],types=r["requested"],expected=r["gold"],
            absent=[z for z in r["requested"] if z not in r["gold"]],overlap=k in overlap)
    assert sum(bool(r["expected"]) for r in data.values())==254
    assert sum(len(r["types"]) for r in data.values())==1262
    assert sum(len(r["absent"]) for r in data.values())==769
    assert sum(len(vals(v)) for r in data.values() for v in r["gold"].values())==516
    assert len({s for r in data.values() for s in r["types"]})==62
    assert len({s for r in data.values() for s in r["types"].values()})==29
    return data

def partition(data,chains):
    parent={k:k for k in data}
    def root(k):
        while k!=parent[k]:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    first={}
    for k,r in data.items():
        edges=[("message",r["message"])]
        if chains[k]:edges.append((r["dataset"],chains[k]))
        for e in edges:
            parent[root(k)]=root(first.setdefault(e,k))
    components=defaultdict(list)
    for k in data:components[root(k)].append(k)
    random=np.random.default_rng(SEED)
    blocks=list(components.values())
    random.shuffle(blocks)
    size=[0]*5
    assignment={}
    for gid,group in enumerate(sorted(blocks,key=len,reverse=True)):
        f=size.index(min(size))
        size[f]+=len(group)
        for k in group:assignment[k]=(gid,f)
    return [assignment[k] for k in data]

def group_info(data):
    chains={x["id"]:x["chain"] for x in csvread(R/"comprehensive_error_analysis/groups.csv")}
    historical={"/".join(x["key"]):x["fold"] for x in read(R/"candidate_reranking_study/fold_assignments.json")}
    g=partition(data,chains)
    dump("groups",[dict(id=k,chain=chains[k],group=i,outer=f+1,historical=historical[k]) for k,(i,f) in zip(data,g)])
    return np.array(g).T

def state(s,g):
    return "partial" if s.status=="incorrect" and len(vals(g))>1 and s.tp and s.fn else s.status

def authority(r,p,mode="normalised"):
    return score_sample(r["gold"],p,r["absent"],dataset=r["dataset"],mode=mode)

def candidate_stats(values):
    available=[v for v in values if v['rank']]
    return dict(values=len(values),available=len(available),coverage=rate(len(available),len(values)),
        **{"hits"+str(k):sum(x['rank']<=k for x in available) for k in KS},
        **{"r"+str(k):rate(sum(x['rank']<=k for x in available),len(values)) for k in KS},
        mrr=rate(sum(1/x["rank"] for x in available),len(values)),median_rank=med(x["rank"] for x in available),
        median_correct=med(x["score"] for x in available),median_wrong=med(x["wrong"] for x in values),
        median_gap=med(x['score']-x['wrong'] for x in available if x['wrong'] is not None),
        above=sum(x["above"] for x in available),below=sum(not x["above"] for x in available),
        suppressed=sum(x["decision"]=="suppressed" for x in available),
        recovered=sum(x["hit"] and not x["old_hit"] for x in values),lost_values=sum(not x["hit"] and x["old_hit"] for x in values),
        entered5=sum(x["hit5"] and not x["before5"] for x in values),
        left5=sum(x["before5"] and not x["hit5"] for x in values),
        newly_available=sum(bool(x["rank"]) and not x["old_rank"] for x in values),
        unavailable_now=sum(not x["rank"] and bool(x["old_rank"]) for x in values))

def full_stats(samples):
    a=aggregate_metrics([x['normal'] for x in samples])
    b=aggregate_metrics([x['strict'] for x in samples])
    flds=[f for x in samples for f in x['fields']]
    multi=[f for f in flds if f['multi']]
    errors=[x["errors"] for x in samples]
    n=len(samples)
    absent=a["observed_absent_slot_count"]
    nonempty=n-a["expected_empty_sample_count"]
    ne=sum(x["normal"].exact_match and not x["normal"].expected_empty for x in samples)
    return dict(n=n,fields=len(flds),populated=a["expected_slot_count"],absent=absent,nonempty=nonempty,
        tp=a["tp"],fp=a["fp"],fn=a["fn"],precision=a["micro_precision"],recall=a["micro_recall"],f1=a["micro_f1"],
        strict_tp=b["tp"],strict_fp=b["fp"],strict_fn=b["fn"],strict_precision=b["micro_precision"],
        strict_recall=b["micro_recall"],strict_f1=b["micro_f1"],pop=a["exact_slot_accuracy"],
        exact=a["exact_slot_count"],extra=a["unexpected_slot_count"],fpr=a["absent_slot_fpr"],
        absent_accuracy=rate(absent-a["unexpected_slot_count"],absent),
        slot=rate(a["exact_slot_count"]+absent-a["unexpected_slot_count"],len(flds)),
        missing=a["missing_slot_count"],missing_rate=a["missing_slot_rate"],incorrect_including_partial=a["incorrect_slot_count"],
        incorrect=sum(f["state"]=="incorrect" for f in flds),partial=sum(f["state"]=="partial" for f in flds),
        multi=len(multi),multi_exact=sum(f["state"]=="exact" for f in multi),
        multi_accuracy=rate(sum(f["state"]=="exact" for f in multi),len(multi)),
        complete=a["exact_sample_count"],em=a["sample_exact_match_accuracy"],nonempty_exact=ne,nonempty_em=rate(ne,nonempty),
        partially_solved=sum(not x["normal"].exact_match and x["tp"]>0 for x in samples),
        missed_nonempty=sum(not x["normal"].expected_empty and x["tp"]==0 for x in samples),
        empty_failed=sum(x["normal"].expected_empty and not x["normal"].exact_match for x in samples),
        false_empty=a["false_empty_sample_count"],false_empty_rate=a["false_empty_prediction_rate"],
        one_correction=errors.count(1),mean_errors=rate(sum(errors),n),failures=a["inference_failure_count"],
        r5=rate(sum(x['hits5'] for x in samples),a["tp"]+a["fn"]),ms=rate(sum(x['ms'] for x in samples),n))

def field_stats(fields):
    c=Counter(f["state"] for f in fields)
    values=[v for f in fields for v in f["members"]]
    tp,fp,fn=(sum(f[k] for f in fields) for k in ("tp","fp","fn"))
    pos=sum(f["positive"] for f in fields)
    neg=len(fields)-pos
    ids={f["id"] for f in fields}
    complete={f["id"] for f in fields if f["complete"]}
    return dict(fields=len(fields),positive=pos,negative=neg,tp=tp,fp=fp,fn=fn,f1=rate(2*tp,2*tp+fp+fn),
        pop=rate(c["exact"],pos),exact=c["exact"],missing=c["missing"],unexpected=c["unexpected"],
        fpr=rate(c["unexpected"],neg),errors=len(fields)-c["exact"]-c["correct_absence"],
        baseline_errors=sum(f["was_bad"] for f in fields),fixed=sum(f["was_bad"] and not f["bad"] for f in fields),
        broken=sum(f["bad"] and not f["was_bad"] for f in fields),cross=sum(f["cross"] for f in fields),
        cross_fixed=sum(f["old_cross"] and not f["cross"] for f in fields),
        cross_new=sum(f["cross"] and not f["old_cross"] for f in fields),
        cross_to_correct=sum(f["old_cross"] and not f["bad"] for f in fields),
        exact_to_cross=sum(not f["was_bad"] and f["cross"] for f in fields),
        requests=len(ids),complete=len(complete),em=rate(len(complete),len(ids)),
        gained_requests=len({f["id"] for f in fields if f["gained"]}),
        lost_requests=len({f["id"] for f in fields if f["lost"]}),
        **{k:sum(k in f["flags"] for f in fields) for k in ("partial_span","overlong","action_hint","object_hint","recipient_hint","shifted_overlap")},
        **candidate_stats(values))

@lru_cache(maxsize=1)
def supported_roles():
    return {(x["code"],x["slot"]) for x in csvread(DOC/"slot_mapping.csv") if json.loads(x["support"])}

def labels_for_fields(r,z):
    t=r["types"][z]
    groups=["all",r["dataset"],r["language"],r["dataset"]+"_"+r["language"]]
    if (r["id"].split("-")[0],z) in supported_roles():groups.append("document_supported_role")
    if t in ("text","title"):groups.append("free")
    if list(r["types"].values()).count(t)>1:groups.append("shared")
    if t.startswith("list<"):groups.append("list")
    if len(vals(r["gold"].get(z)))>1:groups.append("multiple")
    if any(old.token_count(v)>5 for v in vals(r["gold"].get(z))):groups.append("long")
    for name,keys in {"original_replacement":{"event_date","event_time","date","time"},
            "start_end":{"time","time_window","duration","date_to"},"person_organiser":{"person","manager"},
            "sender_recipient":{"people","cc","person","person_role"},"title_content":{"title","content","subject"},
            "query_action":{"query","title","action"},"city_location":{"city","place","places"},
            "multiple_people":{"people","person","cc","team"},"multiple_dates":{"date","date_to","event_date","due"},
            "multiple_locations":{"places"},"multiple_money":{"figures"}}.items():
        if z not in keys:continue
        if name=="original_replacement" and not set(r["types"])&{"event_date","event_time"}:continue
        if name=="sender_recipient" and not r["task"].startswith("email"):continue
        if name.startswith("multiple_") and sum(len(vals(r["gold"].get(k))) for k in keys)<2:continue
        groups.append(name)
    return groups

def field_detail(r,z,a,normal,before,threshold,ranked):
    gold=vals(r["gold"].get(z))
    pred=vals(a["prediction"].get(z))
    pairs=old.aligned(gold,pred,r["dataset"],z)
    s=normal.slots[z]
    assert len(pairs)==s.tp
    after=state(s,gold)
    flags=set()
    cross=False
    for j,p in enumerate(pred):
        if j in pairs.values():continue
        if any(old.aligned(vals(g),[p],r["dataset"],k) for k,g in r["gold"].items() if k!=z):cross=True
        for i,g in enumerate(gold):
            if i in pairs:continue
            for h in a["kept"]:
                if h["slot"]==z and r["message"][h["start"]:h["end"]]==p:
                    flags.update(old.boundary(r["message"],g,h))
    good=[[] for _ in gold]
    bad=[]
    cutoff=float(np.float32(threshold))
    kept={h["words"] for h in replay.replay_hits(ranked,threshold)}
    for h in ranked:
        indices=[j for j,g in enumerate(gold) if h["valid"] and replay.hit(r,z,g,h["text"])]
        h["correct"]=indices
        h["decision"]="below" if h["prob"]<cutoff else "invalid" if not h["valid"] else "accepted" if h["words"] in kept else "suppressed"
        for j in indices:good[j].append(h)
        if h["valid"] and not indices:bad.append(h["prob"])
    members=[]
    for i,g in enumerate(gold):
        best=good[i][0] if good[i] else {}
        prior=before["members"][i] if before else {}
        rank=best.get("rank")
        p=best.get("prob")
        members.append(dict(index=i,value=g,hit=i in pairs,old_hit=prior.get("hit",i in pairs),rank=rank,
            old_rank=prior.get("rank",rank),score=p,old_score=prior.get("score",p),wrong=bad[0] if bad else None,
            above=p is not None and p>=cutoff,hit5=bool(rank and rank<=5),before5=prior.get("hit5",bool(rank and rank<=5)),
            long=old.token_count(g)>5,decision=best.get("decision","unavailable")))
    return dict(id=a["id"],slot=z,type=r["types"][z],state=after,previous=before["state"] if before else after,
        tp=s.tp,fp=s.fp,fn=s.fn,positive=bool(gold),multi=len(gold)>1,flags=sorted(flags),
        cross=cross,old_cross=before["cross"] if before else cross,bad=after not in old.GOOD,
        was_bad=before["bad"] if before else after not in old.GOOD,members=members,
        wrong_above=sum(p>=cutoff for p in bad),wrong_count=len(bad),max_wrong=bad[0] if bad else None,
        other_scores=bad,groups=labels_for_fields(r,z))

def oracle(r,z,ranked,k):
    seen=set()
    seq=[]
    for h in ranked:
        if h["rank"]>k:break
        if h["valid"] and h["chars"] not in seen:
            seen.add(h["chars"])
            seq.append(h["text"])
    return len(old.aligned(vals(r["gold"].get(z)),seq,r["dataset"],z))

def vector(r,p):
    s=authority(r,p)
    c=Counter(t.status for t in s.slots.values())
    return [sum(getattr(t,k) for t in s.slots.values()) for k in ("tp","fp","fn")]+[
        c["exact"],len(r["gold"]),c["unexpected"],len(r["absent"]),int(s.exact_match),
        int(s.exact_match and bool(r["gold"])),int(bool(r["gold"])),c["missing"],1]

def replay_grid(r,ranks,t,p):
    cache={}
    vectors=[]
    preds=[]
    for threshold in THRESHOLDS:
        pred=replay.output(r,ranks,threshold)
        if threshold==t:assert p==pred
        code=js(pred)
        if code not in cache:cache[code]=vector(r,pred)
        vectors.append(cache[code])
        preds.append(pred)
    return vectors,preds


def detail(model,arm,data,maps,reg,baseline,files):
    threshold=cap.settings(model)["best"].threshold
    all_hits=defaultdict(list)
    all_fields=defaultdict(list)
    samples=[]
    grid=[]
    pgrid=[]
    start=dict(model=model,arm=arm,track=TRACK[arm])
    for idx,((k,r),a) in enumerate(zip(data.items(),lines(OUT/f"{model}_{arm}.jsonl"),strict=True)):
        assert a["id"]==k and a["arm"]==arm
        src=dict(**start,id=k)
        p=a["prediction"]
        normal=authority(r,p)
        previous=baseline[idx] if baseline else None
        fields=[]
        ranks={}
        cnt=Counter()
        labels={z:[name,d] for name,(z,d) in maps[k][arm].items()}
        base_labels={z:[name,d] for name,(z,d) in maps[k]["A"].items()}
        assert list(labels)==list(r["types"])
        for z in labels:
            ranked=ranks[z]=replay.ranked(a,r,z)
            before=previous["by_slot"][z] if previous else None
            f=field_detail(r,z,a,normal,before,threshold,ranked)
            change=labels[z]!=base_labels[z]
            f.update(complete=normal.exact_match,gained=normal.exact_match and bool(previous and not previous["normal"].exact_match),
                lost=not normal.exact_match and bool(previous and previous["normal"].exact_match),
                changed=change,description=labels[z],original=base_labels[z])
            f["groups"].extend(["slot:"+z,"changed" if change else "unchanged",
               "fallback" if not reg[z]["short"] else "site_documented" if r["dataset"]=="site" else "proposed",
               "task_context" if change and arm in ("J","L") else "no_task_context",
               "exact_overlap" if r["overlap"] else "no_exact_overlap"])
            if before and not change and p.get(z)!=previous["p"].get(z):
                f["groups"].append("unchanged_interference")
            f["groups"].append("baseline_"+f["previous"])
            if f["previous"] in ("incorrect","partial"):f["groups"].append("baseline_wrong_all")
            f["new_wrong"]=0
            wrong={h["chars"] for h in ranked if not h["correct"] and h["valid"]}
            f["wrong_chars"]=wrong
            if before:f["new_wrong"]=len(wrong-before["wrong_chars"])
            for g in f["groups"]:
                all_fields[g].append(f)
                all_hits[g].extend(v for v in f["members"] if g!="long" or v["long"])
            for n in KS:cnt[n]+=oracle(r,z,ranked,n)
            fields.append(f)
            compact=[[h["rank"],*h["chars"],h["prob"],h["decision"],h["correct"]] for h in ranked]
            files["candidate_diagnostics"].write(js(dict(**src,slot=z,hits=compact))+"\n")
            files["field_evidence"].write(js(dict(**src,**{key:x for key,x in f.items()
                if key not in ("id","other_scores","wrong_chars")}))+"\n")
        vg,pg=replay_grid(r,ranks,threshold,p)
        grid.append(vg)
        pgrid.append(pg)
        cur=dict(id=k,fields=fields,normal=normal,strict=authority(r,p,"strict"),by_slot={f["slot"]:f for f in fields},
            tp=sum(f["tp"] for f in fields),errors=sum(f["bad"] for f in fields),
            hits5=sum(v["hit5"] for f in fields for v in f["members"]),ms=a["ms"],p=p,
            language=r["language"],dataset=r["dataset"],overlap=r["overlap"],exposed=any(f["changed"] for f in fields),
            labels=labels,oracle=cnt,**{name:a[name] for name in ("schema_tokens","message_tokens","total_tokens","encoder_calls","rss")},
            pool=set(map(tuple,a["spans"])),alignment=(a["words"],a.get("start"),a.get("end")))
        if labels:
            assert len(a["words"])==len(a["word_indices"]) and len(a["markers"])==len(labels)
            assert all(a["tokens"][j]=="[C]" for j in a["markers"])
            cur["message_encoding"]=a["tokens"][a["schema_tokens"]+1:]
        if previous:
            assert cur["alignment"]==previous["alignment"]
            assert cur.get("message_encoding")==previous.get("message_encoding")
        samples.append(cur)
        files["predictions"].write(js(dict(**src,labels=labels,**{key:a[key] for key in (
            "prediction","native","kept","duplicates","rejected","schema_tokens","message_tokens","total_tokens","encoder_calls","rss","ms")}))+"\n")
        if previous:
            for f in fields:
                z=f["slot"]
                for v in f["members"] or [{}]:
                    if v.get("long"):files["long_values"].write(js(dict(**src,slot=z,**v))+"\n")
    return samples,all_fields,all_hits,np.array(grid,dtype=int).transpose(1,0,2),pgrid

def tables(model,arm,data,baseline,run,storage):
    samples,subsets,hits,_,_=run
    fs=subsets["all"]
    members=hits["all"]
    base=baseline or samples
    primary=full_stats(samples)
    def put(name,**kwargs):
        storage[name].append(dict(model=model,arm=arm,track=TRACK[arm],**kwargs))
    put("model_metrics",**primary)
    best_true=[v["score"] for v in members if v["score"] is not None]
    wrong=[f["max_wrong"] for f in fs if f["max_wrong"] is not None]
    strongest=lambda f:max([v["score"] for v in f["members"] if v["score"] is not None]+[f["max_wrong"] or 0])
    positives=[strongest(f) for f in fs if f["positive"]]
    negatives=[strongest(f) for f in fs if not f["positive"]]
    def auc(pos,neg):
        diff=np.subtract.outer(pos,neg)
        return float(((diff>0)+.5*(diff==0)).mean())
    put("separation",eligible_positive=len(best_true),eligible_negative=len(wrong),candidate_auc=auc(best_true,wrong),
        presence_auc=auc(positives,negatives),median_present=med(positives),median_absent=med(negatives))
    for name in ("free","shared","long","site_documented","proposed","fallback","changed","unchanged"):
        sel=subsets.get(name,[])
        if not sel:continue
        keys={x["id"] for x in sel}
        grouped=[s for s in samples if s["id"] in keys]
        put("exposure_requests",group=name,**full_stats(grouped))
    if arm=="A":
        assert (primary["tp"],primary["missing"],primary["complete"],primary["extra"])==(
            (277,186,91,67) if model=="Saudi" else (251,197,77,69))
        assert len(subsets["document_supported_role"])==584
        assert len(hits["long"])==26 and len({f["id"] for f in subsets["long"]})==24
        assert len(hits["baseline_missing"])==(192 if model=="Saudi" else 202)
        assert sum(v["hit5"] for v in hits["baseline_missing"])==(135 if model=="Saudi" else 151)
        if model=="Saudi":
            assert sum(f["cross"] for f in fs)==35
            assert [sum(f["bad"] for f in subsets[g]) for g in ["shared","free"]]==[86,120]
    for key,subset in subsets.items():
        name="slot_metrics" if key.startswith("slot:") else "capability_metrics"
        put(name,group=key.removeprefix("slot:"),**field_stats(subset))
        if name=="slot_metrics":continue
        bad_scores=[s for f in subset for s in f["other_scores"]]
        put("candidate_metrics",group=key,**candidate_stats(hits[key]),
            median_all_wrong=med(bad_scores),wrong_candidates=len(bad_scores),
            new_wrong=sum(f["new_wrong"] for f in subset),wrong_above=sum(f["wrong_above"] for f in subset),
            absent_top=med(f["max_wrong"] for f in subset if not f["positive"]))
    for lang in ("en","ar","mixed"):
        put("language_metrics",language=lang,**full_stats([s for s in samples if s["language"]==lang]))
    for key,fn in [("personal",lambda s:s["dataset"]=="personal"),("site",lambda s:s["dataset"]=="site"),
         ("personal_without_overlap",lambda s:s["dataset"]=="personal" and not s["overlap"]),
         ("exact_overlap",lambda s:s["overlap"]),("no_exact_overlap",lambda s:not s["overlap"]),
         ("exposed",lambda s:s["exposed"]),("unchanged_requests",lambda s:not s["exposed"])]:
        ids=[i for i,s in enumerate(samples) if fn(s)]
        for label,seq in [("baseline",base),("evaluated",samples)]:
            put("subset_metrics",group=key,side=label,**full_stats([seq[i] for i in ids]))
    changed=[f for f in fs if f["changed"]]
    put("schema_coverage",unique_changes=len({(f["slot"],*f["description"]) for f in changed}),
        names=len({f["slot"] for f in changed}),fields=len(changed),populated=sum(f["positive"] for f in changed),
        absent=sum(not f["positive"] for f in changed),requests=sum(s["exposed"] for s in samples),
        fraction=len(changed)/len(fs),request_fraction=sum(s["exposed"] for s in samples)/len(samples),
        unchanged_prediction_changes=len(subsets.get("unchanged_interference",[])))
    for n in KS:
        correct=sum(s["oracle"][n] for s in samples)
        put("oracle",k=n,correct=correct,recall=correct/516,f1=2*correct/(516+correct),
            complete=sum(s["oracle"][n]==sum(len(f["members"]) for f in s["fields"]) for s in samples))
    trans=Counter((f["previous"],f["state"]) for f in fs)
    for a,b in itertools.product(STATES,repeat=2):
        put("slot_transitions",original=a,current=b,count=trans[a,b])
    def count(from_status):
        return sum(not v["old_hit"] and v["hit"] for f in fs if f["previous"] in from_status for v in f["members"])
    lost=sum(v["old_hit"] and not v["hit"] for v in members)
    added=count(STATES)
    initial=sum(v["old_hit"] for v in members)
    assert initial+added-lost==primary["tp"]
    def extra_predictions(s):
        out=Counter()
        for f in s["fields"]:
            z=f["slot"]
            keep=old.aligned(vals(data[s["id"]]["gold"].get(z)),vals(s["p"].get(z)),s['dataset'],z)
            out.update((z,t) for j,t in enumerate(vals(s["p"].get(z))) if j not in keep.values())
        return out
    added_fp=removed_fp=0
    for b,s in zip(base,samples):
        u,v=extra_predictions(b),extra_predictions(s)
        added_fp+=sum((v-u).values())
        removed_fp+=sum((u-v).values())
    assert full_stats(base)["fp"]+added_fp-removed_fp==primary["fp"]
    put("value_transitions",initial=initial,missing_recovered=count(["missing"]),incorrect_recovered=count(["incorrect"]),
        partial_recovered=count(["partial"]),partial_lists_corrected=trans["partial","exact"],
        newly_correct=added,lost=lost,net=added-lost,tp=primary["tp"],added_fp=added_fp,removed_fp=removed_fp,fp=primary["fp"])
    gain=sum(not b["normal"].exact_match and s["normal"].exact_match for b,s in zip(base,samples))
    loss=sum(b["normal"].exact_match and not s["normal"].exact_match for b,s in zip(base,samples))
    assert sum(b["normal"].exact_match for b in base)+gain-loss==primary["complete"]
    put("request_transitions",gained=gain,lost=loss,net=gain-loss,complete=primary["complete"],
        changed=sum(b["p"]!=s["p"] for b,s in zip(base,samples)))
    cohort={r["id"] for r in csvread(cap.OUT/"recoverable_requests.csv") if r["model"]==model}
    assert len(cohort)==(81 if model=="Saudi" else 88)
    put("missing_recovery",cohort=len(cohort),recovered=sum(s["normal"].exact_match for s in samples if s["id"] in cohort),
        original_missing=len(subsets["baseline_missing"]),fixed=trans["missing","exact"],partial=trans["missing","partial"],
        wrong=trans["missing","incorrect"],still_missing=trans["missing","missing"],
        newly_missing=sum(f["previous"]!="missing" and f["state"]=="missing" for f in fs),
        long_hits=sum(v["hit"] for v in hits["long"]),long_em=len({f["id"] for f in subsets["long"] if f["complete"]}))
    lat=[x["ms"] for x in samples]
    put("cost",mean_ms=np.mean(lat),median_ms=np.median(lat),p95_ms=np.percentile(lat,95),p99_ms=np.percentile(lat,99),
        peak_process_mib=max(x["rss"] for x in samples),description_chars=np.mean([len(f["description"][1] or f["description"][0]) for f in fs]),
        **{k:np.mean([x[k] for x in samples]) for k in ("schema_tokens","message_tokens","total_tokens")},
        max_tokens=max(x["total_tokens"] for x in samples),encoder_calls=sum(x["encoder_calls"] for x in samples),
        pool_changed=sum(b["pool"]!=s["pool"] for b,s in zip(base,samples)),alignment_changed=0,
        schema_truncations=0,message_truncations=0)
    return primary


def rates(v):
    def div(a,b):
        return a/np.maximum(b,1)
    d=dict(f1=div(2*v[...,0],2*v[...,0]+v[...,1]+v[...,2]),recall=div(v[...,0],v[...,0]+v[...,2]),
        pop=div(v[...,3],v[...,4]),fpr=div(v[...,5],v[...,6]),em=div(v[...,7],v[...,11]),
        nonempty_em=div(v[...,8],v[...,9]),missing_rate=div(v[...,10],v[...,4]))
    if v.shape[-1]>12:
        d["r5"]=div(v[...,12],v[...,0]+v[...,2])
        for j,name in enumerate(["free_f1","shared_f1","ar_f1"]):
            off=13+3*j
            d[name]=div(2*v[...,off],2*v[...,off]+v[...,off+1]+v[...,off+2])
    return d

def resamples(group):
    n=max(group)+1
    return np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,REPS)[:,group].astype(float)

def boot_inputs(samples,grid,t):
    extra=[]
    for s in samples:
        row=[s["hits5"]]
        for name in ["free","shared","ar"]:
            for k in ["tp","fp","fn"]:
                row.append(sum(f[k] for f in s["fields"] if name in f["groups"]))
        extra.append(row)
    return np.column_stack((grid[THRESHOLDS.index(t)],extra))

def bootstrap(pairs,weights,out):
    diffs=[]
    for (model,arm),values in pairs.items():
        ref=pairs[model,"A"]
        estimate=rates(values.sum(axis=0))
        baseline=rates(ref.sum(axis=0))
        draws=rates(weights@values)
        bd=rates(weights@ref)
        for metric,point in estimate.items():
            diff=draws[metric]-bd[metric]
            delta=point-baseline[metric]
            low,high=np.percentile(diff,[2.5,97.5])
            out.append(dict(model=model,arm=arm,metric=metric,point=point,baseline=baseline[metric],
                delta=delta,low=low,high=high,replicates=REPS,seed=SEED))
            if metric=="f1" and arm!="A":diffs.append(np.abs(diff-delta))
    band=np.percentile(np.max(diffs,axis=0),95)
    for row in out:
        if row["metric"]=="f1" and row["arm"]!="A":
            row.update(simultaneous_low=row["delta"]-band,simultaneous_high=row["delta"]+band)

OBJECTIVES=["f1","em","nonempty_em","recall_5","f1_5"]
def pick(scores,objective):
    v=rates(scores)
    goal=objective.split("_5")[0]
    # Ties prefer lower observed false fills, then earlier predeclared arm/threshold.
    ok=v["fpr"]<=.05 if objective.endswith("_5") else np.ones_like(v["fpr"],dtype=bool)
    assert np.any(ok)
    return int(np.lexsort((np.arange(len(scores)),v["fpr"],-v[goal],~ok))[0])

def choose_nested(vectors,folds,held,objective):
    # Frozen, training-free predictors. Each other fold contributes its inner validation counts once.
    inner=[q for q in range(5) if q!=held]
    pooled=sum(vectors[:,folds==q].sum(axis=1) for q in inner)
    return pick(pooled,objective)

def count_metrics(v):
    return dict(**{k:float(x) for k,x in rates(v).items()},tp=int(v[0]),fp=int(v[1]),fn=int(v[2]),
        extra=int(v[5]),absent=int(v[6]),exact=int(v[3]),populated=int(v[4]),complete=int(v[7]),
        nonempty_exact=int(v[8]),nonempty=int(v[9]),requests=int(v[11]),missing=int(v[10]))

def calibrate(m,threshold,data,grids,predictions,folds,weights,out,stream):
    ids=list(data)
    reference={}
    scenarios={a:[a] for a in ARMS}
    scenarios.update({f"track{t}":group for t,group in TRACKS.items()})
    for name,arms in scenarios.items():
        runs=[(a,t) for a in arms for t in THRESHOLDS]
        grid=np.concatenate([grids[a] for a in arms])
        sums=grid.sum(axis=1)
        if name in ARMS:
            for (arm,t),v in zip(runs,sums):
                out["threshold_grid"].append(dict(model=m,arm=arm,threshold=t,**count_metrics(v)))
        for obj in OBJECTIVES:
            key=dict(model=m,menu=name,objective=obj)
            idx=pick(sums,obj)
            arm,t=runs[idx]
            out["threshold_metrics"].append(dict(**key,scope="apparent",arm=arm,threshold=t,**count_metrics(sums[idx])))
            chosen=np.zeros_like(grid[0])
            for h in range(5):
                idx=choose_nested(grid,folds,h,obj)
                arm,t=runs[idx]
                mask=folds==h
                chosen[mask]=grid[idx,mask]
                out["fold_metrics"].append(dict(**key,outer=h+1,arm=arm,threshold=t,
                    train_folds=[j+1 for j in range(5) if j!=h],**count_metrics(grid[idx,mask].sum(axis=0))))
                for i in np.where(mask)[0]:
                    pred=predictions[arm][i][THRESHOLDS.index(t)]
                    stream.write(js(dict(**key,fold=h+1,id=ids[i],arm=arm,threshold=t,prediction=pred))+"\n")
            if name=="A":reference[obj]=chosen.copy()
            ci={}
            draws=rates(weights@chosen)
            for label,comparator in [("A_frozen",grids["A"][THRESHOLDS.index(threshold)]),("A_oof",reference[obj])]:
                base=rates(weights@comparator)
                focus=rates(chosen.sum(axis=0))
                ref=rates(comparator.sum(axis=0))
                for metric,x in draws.items():
                    lo,hi=np.percentile(x-base[metric],[2.5,97.5])
                    out["calibration_deltas"].append(dict(**key,reference=label,metric=metric,
                        delta=focus[metric]-ref[metric],low=lo,high=hi))
            for metric,x in draws.items():
                ci[metric+"_low"],ci[metric+"_high"]=np.percentile(x,[2.5,97.5])
            out["threshold_metrics"].append(dict(**key,scope="oof",**count_metrics(chosen.sum(axis=0)),**ci))

def analyse_model(m):
    from contextlib import ExitStack
    data=getrows()
    reg=read(OUT/"schema_registry.json")["slots"]
    maps=read(OUT/"schema_mappings.json")[m]
    groups,folds=group_info(data)
    t=cap.settings(m)["best"].threshold
    weights=resamples(groups)
    tables_out=defaultdict(list)
    pairs={}
    baseline=None
    grids={}
    pg={}
    with ExitStack() as stack:
        files={name:stack.enter_context((OUT/f"{m}_{name}.part").open("w")) for name in (
            "predictions","candidate_diagnostics","field_evidence","long_values","out_of_fold_predictions")}
        for arm in ARMS:
            result=detail(m,arm,data,maps,reg,baseline,files)
            summary=tables(m,arm,data,baseline,result,tables_out)
            if arm=="A":baseline=result[0]
            grids[arm]=result[3]
            pg[arm]=result[4]
            pairs[m,arm]=boot_inputs(result[0],result[3],t)
            print(m,arm,summary["f1"],summary["fpr"],flush=True)
        calibrate(m,t,data,grids,pg,folds,weights,tables_out,files["out_of_fold_predictions"])
    (OUT/f"{m}_tables.json").write_text(js(tables_out))
    np.savez(OUT/f"{m}_vectors.npz",**{a:v for (_,a),v in pairs.items()})

def combine():
    from research_archive import check_merge
    if check_merge(OUT, cap.MODELS):
        return
    from shutil import copyfileobj
    grouped=defaultdict(list)
    vectors={}
    data=getrows()
    group,_=group_info(data)
    for m in cap.MODELS:
        for key,v in read(OUT/f"{m}_tables.json").items():grouped[key]+=v
        with np.load(OUT/f"{m}_vectors.npz") as archive:
            for arm in ARMS:vectors[m,arm]=archive[arm]
    weights=resamples(group)
    bootstrap(vectors,weights,grouped["bootstrap"])
    for m in cap.MODELS:
        for lhs,rhs in [("J","I"),("K","I"),("R","I"),("L","I"),("N","D"),("D_ar","D"),
                        ("D_ar_en","D"),("D_en_ar","D"),("D_script","D")]:
            x,y=vectors[m,lhs],vectors[m,rhs]
            diff={k:v-rates(y.sum(axis=0))[k] for k,v in rates(x.sum(axis=0)).items()}
            a,b=rates(weights@x),rates(weights@y)
            for k,point in diff.items():
                l,h=np.percentile(a[k]-b[k],[2.5,97.5])
                grouped['direct_contrasts'].append(dict(model=m,arm=lhs,reference=rhs,metric=k,delta=point,low=l,high=h))
    for name,items in grouped.items():dump(name,items)
    for name in ("predictions","candidate_diagnostics","field_evidence","long_values","out_of_fold_predictions"):
        with (OUT/(name+".jsonl")).open("wb") as dst:
            for m in cap.MODELS:
                with (OUT/f"{m}_{name}.part").open("rb") as src:copyfileobj(src,dst)
    assert protections()==read(OUT/"configuration_manifest.json")["protected"]

if __name__=="__main__":
    import sys
    if len(sys.argv)>1:analyse_model(sys.argv[1])
    else:combine()

