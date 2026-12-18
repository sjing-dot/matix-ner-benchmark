"""Offline-only GLiNER2 boundary instrumentation. Run with python -B."""
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

for name in ("HF_HUB_OFFLINE","HF_HUB_DISABLE_TELEMETRY","TRANSFORMERS_OFFLINE"):
    os.environ[name] = "1"

import torch
import gliner2
from gliner2.models.boundary.engine import _resolve_spans
from gliner2.models.boundary.proposal import select_top_boundaries
from experiments import comprehensive_error_analysis as prev
from models.gliner2 import GLiNER2Model, NERInput, Settings, schema_fields

ROOT = prev.ROOT
OUT = ROOT/"gliner_missing_analysis"
PACKAGE = Path(gliner2.__file__).parent
MODELS = ("Saudi","Multi")
MODES = ("best","entity","wording")
POLICIES = ("flat","allow","nested","longest")
THRESHOLDS = (.01,.05,.10,.15,.20,.25,.30,.40,.50,.60,.65,.70,.80,.90)
IDS = {"Saudi":("Elafnawaf/gliner2-arabic-saudi","2e655296c38a12e7bc7c26d4762d273c4a043ede"),
       "Multi":("fastino/gliner2.5-multi-v1","7b005274e82da37dcf1f5fd9d6a2ef413c6a004c")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder(m):
    return ROOT/prev.NER[m]


def settings(m):
    return {g:Settings(**cfg) for g,cfg in prev.read(folder(m)/"frozen.json").items()
            if g in ("best","low","baseline")}


def snapshot():
    """Read package source and development assets only. Never walk test directories."""
    files = list(PACKAGE.rglob("*.py"))
    for name in ("models","evaluation","experiments"):
        files += [p for p in (ROOT.parent/name).glob("*.py") if "gliner_missing" not in p.name]
    for m in MODELS:
        files.append(folder(m)/"frozen.json")
        for cfg in settings(m).values():
            files.extend((folder(m)/"dev"/cfg.name()).glob("*.*"))
    files.extend(p for p in prev.OUT.iterdir() if p.is_file())
    if (ROOT / "_recovery/417/index.json").is_file():
        from research_archive import historical_snapshot
        return historical_snapshot({str(p): sha(p) for p in files}, OUT / "protected.json")
    return {str(p):sha(p) for p in files}


def expected(m,cfg):
    d = folder(m)/"dev"/cfg.name()
    info = prev.read(d/"config.json")
    assert info["partition"]=="dev" and Settings(**info["settings"])==cfg
    assert (info["model"],info["revision"])==IDS[m]
    n = prev.index(prev.lines(d/"native.jsonl"))
    predictions = prev.index(prev.lines(d/"predictions.jsonl"))
    for a,b in zip(n.values(),prev.read(d/"mapping-v1.json"),strict=True):
        assert a.get("fields",{})==b
    return n,{k:a["prediction"] for k,a in predictions.items()}


def inputs(r):
    # Only the schema labels depend on historical key membership in "aware".
    # Reuse the archived label mapping below, never create historical values.
    return NERInput(r["message"],list(r["types"]),r["types"],{})


def labels_for(r,cfg,archived):
    x = inputs(r)
    base = schema_fields(x,replace(cfg,context="off"))
    if cfg.context!="aware":
        return base
    # Restore exact archived prefixes by slot, including when varying wording.
    prefixes = {}
    orig = schema_fields(x,replace(cfg,context="off",labels="descriptive"))
    for (label,(slot,_)),(saved,(key,_)) in zip(orig.items(),archived.items(),strict=True):
        assert key==slot and saved.endswith(label)
        prefixes[slot] = saved[:-len(label)]
        assert prefixes[slot] in (("new ","updated ") if r["history"] else ("",))
    return {prefixes[v[0]]+name:v for name,v in base.items()}


def call(adapter,r,cfg,fields):
    adapter.settings = cfg
    if cfg.context=="aware":
        with patch("models.gliner2.schema_fields",return_value=fields):
            return adapter.predict(inputs(r))
    return adapter.predict(inputs(r))


@contextmanager
def instrument(model):
    """Keep batch routing and sparse logits for only the current call."""
    state = {}
    original = model._encode_core
    def encode(batch,**kwargs):
        core = original(batch,**kwargs)
        assert not batch.record_specs[0] and core["word_offsets"]==[0]
        state.update(batch=batch,specs=core["ext_specs"][0])
        return core

    def observe(module,args,result):
        state["out"] = result

    def endpoints(module,args,result):
        _,mask,qmask,start,end = args
        valid = (mask & qmask.any(-1,keepdim=True)).unsqueeze(1)
        for name,logits in (("starts",start),("ends",end)):
            _,idx,ok = select_top_boundaries(logits.amax(1,keepdim=True),valid,module.pool_boundary_top_k)
            state[name] = idx[ok].tolist()

    head = model.boundary_head
    handles = [head.register_forward_hook(observe),head.shared_pool_builder.register_forward_hook(endpoints)]
    try:
        with patch.object(model,"_encode_core",side_effect=encode):
            yield state
    finally:
        for h in handles:
            h.remove()
        state.clear()


def pack(state,model,r,cfg,fields):
    if not fields:
        return dict(queries={},spans=[],words=[],text=r["message"])
    batch,y = state["batch"],state["out"]
    c = y.candidates
    ids = batch.input_ids[0].tolist()
    start,end = batch.start_mappings[0],batch.end_mappings[0]
    specs = state["specs"]
    mask = c.valid_mask[0,0]
    assert c.query_mask.all() and (c.valid_mask[0]==mask).all()
    assert (c.indices[0]==c.indices[0,0]).all()
    assert batch.text_word_mask.all() and batch.query_marker_mask.all()
    assert len(specs)==len(fields) and len(start)==len(batch.text_tokens[0])
    spans = c.indices[0,0,mask].tolist()
    assert all(i in state["starts"] and j in state["ends"] and 0<=i<j<=len(start) for i,j in spans)
    assert len(spans)==len(set(map(tuple,spans)))<=192
    prob = torch.sigmoid(c.pair_logits/model.boundary_settings.pair_temperature)
    queries = {}
    for i,spec in enumerate(specs):
        label = spec["field_name"]
        z = fields[label][0]
        assert z not in queries
        queries[z] = dict(label=label,query=i,task=spec["task_type"],
            logits=c.pair_logits[0,i,mask].tolist(),p=prob[0,i,mask].tolist(),
            start=y.start_logits[0,i].tolist(),end=y.end_logits[0,i].tolist(),
            null_logit=y.null_logits[0,i].item(),null=torch.sigmoid(y.null_logits)[0,i].item(),
            log_rate=y.count_log_rates[0,i].item(),count=torch.exp(y.count_log_rates)[0,i].round().int().item())
    assert queries.keys()==r["types"].keys()
    return dict(queries=queries,words=batch.text_tokens[0],start=start,end=end,
        text=batch.original_texts[0],schema=batch.schema_tokens_list[0],tokens=model.processor.tokenizer.convert_ids_to_tokens(ids),
        word_indices=batch.text_word_indices[0].tolist(),markers=batch.query_marker_indices[0].tolist(),
        starts=state["starts"],ends=state["ends"],spans=spans,
        proposal=c.proposal_logits[0,0,mask].tolist() if c.proposal_logits is not None else None)


def candidates(a,z):
    """Native ranking including terminal zero-width candidates. Keep stable ties."""
    return sorted(((p,i,j) for p,(i,j) in zip(a["queries"][z]["p"],a["spans"],strict=True)),
                  key=lambda t:(-t[0],t[1],t[2]))


def select(a,z,t,policy="flat",scalar=False):
    q = a["queries"][z]
    if q["task"]=="entities" and q["null"]>.5:
        return []
    hits = _resolve_spans([v for v in candidates(a,z) if v[0]>=float(torch.tensor(t,dtype=torch.float32))],policy)
    hits = [h for h in hits if a["text"][a["start"][h[1]]:a["end"][h[2]-1]].strip()]
    return hits[:1] if scalar else hits


def decode(a,r,t,policy="flat",scalar=False):
    output = {}
    native = []
    for z in a["queries"]:
        spans = set()
        for p,i,j in select(a,z,t,policy,scalar):
            l,b = a["start"][i],a["end"][j-1]
            native.append((z,l,b,p))
            spans.add((l,b))
        strings = [r["message"][l:b] for l,b in sorted(spans)]
        if strings:
            output[z] = strings if len(strings)>1 or r["types"][z].startswith("list<") else strings[0]
    return output,sorted(native)


def observed(trace):
    return sorted((v["slot"],v["start"],v["end"],v["confidence"]) for v in trace["kept"])


def verify(actual,reference):
    assert len(actual)==len(reference)
    delta = 0.
    for a,b in zip(actual,reference):
        assert a[:3]==b[:3],(a,b)
        delta = max(delta,abs(a[3]-b[3]))
    assert delta<=1e-5,delta
    return delta


def capture(m,rows):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    name,rev = IDS[m]
    cfgs = settings(m)
    adapter = GLiNER2Model(name,revision=rev)
    model = adapter.model
    assert model.architecture=="boundary" and model.boundary_settings.pair_temperature==1
    assert not model.boundary_settings.adaptive_threshold and model.boundary_settings.abstention_threshold==.5
    assert model.boundary_settings.candidate_pool=="shared"
    info = dict(checkpoint=name,revision=rev,runtime=str(type(model)),splitter=str(type(model.processor.word_splitter)),
                settings=asdict(model.boundary_settings) if hasattr(model.boundary_settings,"__dataclass_fields__")
                else model.config.to_dict()["boundary_head"],checks={},configs={})
    for group,cfg in cfgs.items():
        old,ref = expected(m,cfg)
        assert old.keys()==ref.keys()==rows.keys()
        preds,delta = {},0.
        for k,r in rows.items():
            fields = labels_for(r,cfg,old[k].get("fields",{}))
            assert json.loads(prev.js(fields))==old[k].get("fields",{}),(m,k,fields)
            preds[k] = call(adapter,r,cfg,fields)
            assert preds[k]==ref[k],(m,group,k)
            delta = max(delta,verify(observed(adapter.trace),observed(old[k])))
        metrics = {}
        for mode in ("normalised","strict"):
            metrics[mode] = prev.summary(prev.evaluate(rows,preds,mode))
            prev.check(metrics[mode],prev.read(folder(m)/"dev"/cfg.name()/"report.json")["overall"][mode])
        info["checks"][group] = dict(metrics=metrics,delta=delta,n=len(rows))
        info["configs"][group] = asdict(cfg)
        print(m,group,"reproduced",delta,flush=True)
    best = cfgs["best"]
    old,ref = expected(m,best)
    trials = dict(best=best,entity=replace(best,extraction_mode="entity"),
                  wording=replace(best,labels="descriptive" if m=="Saudi" else "readable"))
    for tag,cfg in trials.items():
        info["configs"][tag] = asdict(cfg)
        delta = 0.
        with instrument(model) as state, (OUT/f"{m}_{tag}.jsonl").open("w") as f:
            for k,r in rows.items():
                fields = labels_for(r,cfg,old[k].get("fields",{}))
                pred = call(adapter,r,cfg,fields)
                a = pack(state,model,r,cfg,fields)
                trace = adapter.trace
                if tag=="best":
                    assert pred==ref[k],(m,k)
                    delta = max(delta,verify(observed(trace),observed(old[k])))
                replay,native = decode(a,r,cfg.threshold)
                assert replay==pred,(m,k,tag,replay,pred)
                assert not trace["ungrounded"] and not trace["rejected"]
                if not trace["duplicates"]:
                    verify(native,observed(trace))
                print(prev.js(dict(key=k,tag=tag,prediction=pred,native=trace.get("native",{}),
                    kept=trace["kept"],rejected=trace["rejected"],duplicates=trace["duplicates"],**a)),file=f)
                state.clear()
        print(m,tag,"captured",delta,flush=True)
        info["checks"]["instrumented_"+tag] = dict(delta=delta,n=len(rows))
    checks = []
    data = prev.index(prev.lines(OUT/f"{m}_best.jsonl"))
    # Prespecify 3 messages per language plus a long message, independent of gold.
    keys = [k for l in prev.LANGS for k in [i for i in rows if rows[i]["language"]==l and rows[i]["types"]][:3]]
    keys.append(max(rows,key=lambda k:len(rows[k]["message"])))
    for i,(t,policy) in enumerate([(t,"flat") for t in THRESHOLDS]+[(.01,p) for p in POLICIES[1:]]):
        for k in keys:
            cfg = replace(best,threshold=t,overlap_policy=policy)
            r = rows[k]
            fields = labels_for(r,cfg,old[k].get("fields",{}))
            pred = call(adapter,r,cfg,fields)
            p,native = decode(data[k],r,t,policy)
            assert p==pred,(m,k,t,policy)
            dedup = {}
            for h in native:
                dedup[h[:3]] = max(dedup.get(h[:3],0.),h[3])
            diff = verify(sorted([(*key,v) for key,v in dedup.items()]),observed(adapter.trace))
            checks.append(dict(id=r["id"],t=t,policy=policy,delta=diff))
    info["replay"] = checks
    (OUT/f"{m}_capture.json").write_text(prev.js(info))
    print(m,"verified",len(checks),flush=True)
    additional(m,rows,adapter)


def additional(m,rows,adapter=None):
    """Controlled count guidance plus native checks for scalar and field thresholds."""
    torch.set_num_threads(4)
    torch.manual_seed(42)
    name,rev = IDS[m]
    if adapter is None:
        adapter = GLiNER2Model(name,revision=rev)
    model = adapter.model
    best = settings(m)["best"]
    old,_ = expected(m,best)
    # Existing native setting adds count-based hits, never removes threshold hits.
    with patch.object(model,"boundary_settings",replace(model.boundary_settings,adaptive_threshold=True)):
        with (OUT/f"{m}_count.jsonl").open("w") as stream:
            for k,r in rows.items():
                p = call(adapter,r,best,labels_for(r,best,old[k].get("fields",{})))
                print(prev.js(dict(key=k,prediction=p)),file=stream)
    assert not model.boundary_settings.adaptive_threshold
    data = prev.index(prev.lines(OUT/f"{m}_best.jsonl"))
    checks = []
    for kind in ("scalar","split"):
        for lang in prev.LANGS:
            for k in [k for k,r in rows.items() if r["language"]==lang and r["types"]][:6]:
                r = rows[k]
                fields = labels_for(r,best,old[k].get("fields",{}))
                def extract(text,labels):
                    schema = model.create_schema()
                    builder = schema.structure("request")
                    for label,(z,desc) in labels.items():
                        cut = .10 if r["types"][z] in prev.FREE else .80
                        builder.field(label,dtype="str" if kind=="scalar" else "list",
                                      threshold=cut if kind=="split" else None,description=desc)
                    return model.extract(text,schema,threshold=best.threshold,include_spans=True,
                                         include_confidence=True,overlap_policy="flat")
                with patch.object(adapter,"extract",side_effect=extract):
                    p = call(adapter,r,best,fields)
                if kind=="scalar":
                    ref = decode(data[k],r,best.threshold,scalar=True)[0]
                else:
                    free = decode(data[k],r,.10)[0]
                    structured = decode(data[k],r,.80)[0]
                    ref = {z:v for source in (free,structured) for z,v in source.items()
                           if source is (free if r["types"][z] in prev.FREE else structured)}
                assert ref==p,(k,kind)
                checks.append(dict(key=k,kind=kind,exact=True))
    (OUT/f"{m}_additional.json").write_text(prev.js(checks))


def main():
    assert __debug__
    OUT.mkdir(exist_ok=True)
    before = snapshot()
    (OUT/"protected.json").write_text(prev.js(before))
    rows = prev.development()
    for m in MODELS:
        capture(m,rows)
    assert before==snapshot()


if __name__=="__main__":
    main()

