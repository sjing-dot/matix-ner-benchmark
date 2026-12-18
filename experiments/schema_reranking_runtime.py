"""Native threshold replay, clean matched inference and offline overhead."""
import pickle
import resource
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from experiments.schema_reranking_study import (
    MODELS, PRIMARY, FOLDS, OUT, ARCH, PLAN, check_plan, state, key, read, lines, records, save, js,
    old, legacy, sel, make_pool, feature_extra)

def replay():
    from experiments import gliner_missing_analysis as ga
    st=state()
    for m in MODELS:
        for arm in ["A",PRIMARY[m]]:
            tag=m+"_"+arm+"_native"
            runs={}
            for x in lines(ARCH/f"{m}_{arm}.jsonl"):
                k=key(x["id"])
                r=st.rows[k]
                ranking={z:ga.ranked(x,r,z) for z in r["types"]}
                runs[k]={t:ga.output(r,ranking,t) for t in PLAN["native_thresholds"]}
                assert runs[k][st.info[m]["threshold"]]==x["prediction"]
            choices=[]
            with (OUT/f"{tag}_pred.jsonl").open("w") as stream:
                for f in FOLDS:
                    train={k:r for k,r in st.rows.items() if st.fold[k]!=f}
                    options=[]
                    for t in PLAN["native_thresholds"]:
                        s=old.summary(old.evaluate(train,{k:runs[k][t] for k in train}))
                        options.append(dict(k=192,accepted=t,empty=t,kind="R1",mode="native",f1=s["micro_f1"],
                            recall=s["micro_recall"],em=s["sample_exact_match_accuracy"],nonempty_em=s["nonempty_em"],
                            extra=s["unexpected_slot_count"],fpr=s["absent_slot_fpr"]))
                    for obj in sel.OBJECTIVES:
                        opt=sel.select(options,obj)
                        name="native."+obj
                        choices.append(dict(tag=tag,model=m,schema=arm,role="native",outer=f,run=name,**opt))
                        for k in runs:
                            if st.fold[k]==f:
                                stream.write(js(dict(key=k,fold=f,run=name,prediction=runs[k][opt["accepted"]]))+"\n")
            save(tag+"_choices.csv",choices)
            print(tag,flush=True)

@lru_cache(None)
def fitted(tag,kind,f):
    return pickle.loads((OUT/f"{tag}_{kind}_{f}.pkl").read_bytes())

def plans(tag,run):
    from experiments import candidate_reranking_ml
    plans={}
    for opt in records(OUT/f"{tag}_choices.csv"):
        if opt["run"]!=run:continue
        f=int(opt["outer"])
        learners=[opt["kind"]]
        if opt["mode"] in ("N","P"):learners.append("pool5" if opt["mode"]=="N" else "presence")
        plans[f]=(opt,{k:fitted(tag,k,f) for k in learners})
    for _,fits in plans.values():
        for fit in fits.values():model_size(fit)
    return plans

@lru_cache(None)
def model_size(fit):
    return len(pickle.dumps(fit))

def apply(message,types,a,cut,plan,peer=None,union=False,paired=False,desc=None,rich=False):
    opt,learners=plan
    kind,mode=opt["kind"],opt["mode"]
    start=perf_counter()
    own={z:make_pool(a,z,message) for z in types}
    other={z:make_pool(peer,z,message) for z in types} if peer else {}
    pool={z:[h for h in (legacy.union(own[z],other[z]) if union else own[z]) if h["rank"]<=20] for z in types}
    prepared=perf_counter()
    features=[]
    cats=[]
    starts=[0]
    for z,t in types.items():
        q=a["queries"][z]
        rows=list(legacy.feature_rows(message,types,z,pool[z],own,other,q,cut,len(a["prediction"]),len(a["words"]),""))
        if paired or rich:
            j=q["query"]
            width=(*a["markers"],a["schema_tokens"])[j+1]-a["markers"][j]
            for row,h in zip(rows,pool[z]):
                row.update(feature_extra(z,t,q,desc[q["label"]][1],width,own[z],other.get(z),h,paired))
        features.extend(list(row.values()) for row in rows)
        starts.append(len(features))
        cats.extend([(z,t)]*len(rows))
    b=SimpleNamespace(X=np.asarray(features,float),cats=np.asarray(cats,object))
    built=perf_counter()
    scores={k:fit.score(b,np.arange(len(features)) if k==kind else starts[:-1]) for k,fit in learners.items()} if features else {}
    scored=perf_counter()
    result={}
    for j,(z,t) in enumerate(types.items()):
        value=sel.field_decision(kind,mode,int(opt["k"]),float(opt["accepted"]),float(opt["empty"]),
            pool[z],scores[kind][starts[j]:starts[j+1]],a["prediction"].get(z),None,t,
            scores["presence"][j] if "presence" in scores else 1.,scores["pool5"][j] if "pool5" in scores else 1.)
        if value:result[z]=value
    end=perf_counter()
    return result,dict(candidates=len(features),raw=sum(len(x) for x in own.values())+sum(len(x) for x in other.values()),
        prepare_ms=1000*(prepared-start),feature_ms=1000*(built-prepared),score_ms=1000*(scored-built),
        decode_ms=1000*(end-scored),overhead_ms=1000*(end-start),model_bytes=sum(model_size(x) for x in learners.values()))

def policies(m):
    yield "C",m+"_A_historical","single.f1","A",None
    yield "D",m+"_"+PRIMARY[m]+"_single","single.f1",PRIMARY[m],None
    yield "E",m+"_"+PRIMARY[m]+"_paired","paired.f1","A",(m,PRIMARY[m])
    yield "E_union",m+"_"+PRIMARY[m]+"_pair_union","pair_union.f1","A",(m,PRIMARY[m])
    yield "rich",m+"_"+PRIMARY[m]+"_ablation","rich.f1",PRIMARY[m],None
    peer=next(x for x in MODELS if x!=m)
    yield "F",m+"_A_historical","dual.f1","A",(peer,"A")
    yield "F_enriched",m+"_"+PRIMARY[m]+"_dual","dual.f1",PRIMARY[m],(peer,PRIMARY[peer])
    if m=="Saudi":yield "F_union","Saudi_A_union","union.f1","A",(peer,"A")

def reference(tag,run):
    return {tuple(x["key"]):x["prediction"] for x in lines(OUT/f"{tag}_pred.jsonl") if x["run"]==run}

def overhead():
    st=state()
    maps=read(ARCH/"schema_mappings.json")
    logs=[]
    for m in MODELS:
        for label,tag,run,arm,partner in policies(m):
            plans_by_fold=plans(tag,run)
            ref=reference(tag,run)
            peer={x["id"]:x for x in lines(ARCH/("%s_%s.jsonl"%partner))} if partner else {}
            for a in lines(ARCH/f"{m}_{arm}.jsonl"):
                k=key(a["id"])
                r=st.rows[k]
                y,t=apply(r["message"],r["types"],a,st.info[m]["threshold"],plans_by_fold[st.fold[k]],
                    peer.get(a["id"]),label.endswith("union"),label.startswith("E"),maps[m][a["id"]][arm],label=="rich")
                assert y==ref[k],(m,label,k)
                logs.append(dict(model=m,config=label,id=a["id"],rss_mib=rss(),**t))
            print(m,label,flush=True)
    save("overhead.csv",logs)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024)

def export(holder,fields,trace,pred,separator):
    import torch
    batch,y=holder["batch"],holder["y"]
    c=y.candidates
    mask=c.valid_mask[0,0]
    prob=torch.sigmoid(c.pair_logits[0])
    queries={}
    for i,s in enumerate(holder["specs"]):
        label=s["field_name"]
        queries[fields[label][0]]=dict(label=label,query=i,p=prob[i,mask].tolist(),logits=c.pair_logits[0,i,mask].tolist(),
            null=y.null_logits[0,i].sigmoid().item(),count=y.count_log_rates[0,i].exp().round().int().item())
    return dict(queries=queries,markers=batch.query_marker_indices[0].tolist(),
                schema_tokens=batch.input_ids[0].tolist().index(separator),spans=c.indices[0,0,mask].tolist(),start=batch.start_mappings[0],end=batch.end_mappings[0],
                kept=trace["kept"],words=batch.text_tokens[0],prediction=pred)

def live(m,rich_only=False):
    from experiments import schema_enriched_extraction as prev
    cap=prev.cap
    st=state()
    maps=read(ARCH/"schema_mappings.json")[m]
    cap.torch.set_num_threads(4)
    cap.torch.manual_seed(42)
    start=perf_counter()
    name,revision=cap.IDS[m]
    adapter=cap.GLiNER2Model(name,revision=revision)
    adapter.settings=cap.settings(m)["best"]
    model=adapter.model
    assert model.boundary_settings.pair_temperature==1
    keys=[k for k,r in st.rows.items() if r["types"]][:32]
    inputs={k:cap.NERInput(st.rows[k]["message"],list(st.rows[k]["types"]),st.rows[k]["types"],{}) for k in keys}
    loaded=perf_counter()
    for k in keys[:10]:adapter.predict(inputs[k])
    warm=perf_counter()
    logs=[]
    separator=model.processor.tokenizer.convert_tokens_to_ids("[SEP_TEXT]")
    for label,tag,run,arm,_ in [x for x in policies(m) if x[0] in ({"rich"} if rich_only else {"C","D"})]:
        ps=plans(tag,run)
        ref=reference(tag,run)
        original={key(x["id"]):x["prediction"] for x in lines(ARCH/f"{m}_{arm}.jsonl")}
        for rerank in ((True,) if rich_only else (False,True)):
            holder={}
            original_encode=model._encode_core
            def observe(batch,**kwargs):
                core=original_encode(batch,**kwargs)
                holder.update(batch=batch,specs=core["ext_specs"][0])
                return core
            def head(module,args,result):
                holder["y"]=result
            if rerank:
                model._encode_core=observe
                handle=model.boundary_head.register_forward_hook(head)
            try:
                for k in keys:
                    x=inputs[k]
                    fields=maps[st.rows[k]["id"]][arm]
                    with patch("models.gliner2.schema_fields",new=lambda *_:fields):
                        start_call=perf_counter()
                        pred=adapter.predict(x)
                        before=perf_counter()
                        if rerank:
                            a=export(holder,fields,adapter.trace,pred,separator)
                            y,parts=apply(x.message,x.input_types,a,adapter.settings.threshold,ps[st.fold[k]],desc=fields,rich=label=="rich")
                        else:y=pred
                        end=perf_counter()
                    assert pred==original[k] and y==(ref[k] if rerank else pred)
                    logs.append(dict(model=m,config=label if rerank else ("A" if label=="C" else "B"),id=st.rows[k]["id"],
                        total_ms=1000*(end-start_call),
                        extraction_ms=1000*(before-start_call),rss_mib=rss(),load_s=loaded-start,warm_s=warm-loaded))
            finally:
                if rerank:
                    handle.remove()
                    model._encode_core=original_encode
    save(("live_rich_" if rich_only else "live_")+m+".csv",logs)

if __name__=="__main__":
    check_plan()
    if sys.argv[1]=="replay":replay()
    elif sys.argv[1]=="overhead":overhead()
    else:
        sys.path.append(str(Path.home()/"miniconda3/envs/comp0046/lib/python3.11/site-packages"))
        live(sys.argv[1],"rich" in sys.argv)

