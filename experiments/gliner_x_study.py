"""Offline GLiNER-X development search, then a single frozen test pass."""
from collections import Counter
from dataclasses import asdict, replace

from gliner.data_processing.tokenizer import WordsSplitter

from evaluation.evaluator import build_input
from experiments.diagnostics import values
from experiments.gliner_x_profile import OUT, SHA, X, load, profile
from experiments.gliner2_study import records
from experiments.paired import replay
from experiments.partition import OUT as OLD, data
from experiments.runner import FLAGS, Config, Trial, mapping, rank, run, save
from experiments.saudi_study import GRID
from experiments.tables import read
from models.base import NERInput
from models.gliner import GLiNERModel, MODEL_ID, REVISION


def single(args):
    """Use the study's reversible labels and context handling for CLI runs."""
    from datetime import datetime, timezone
    import torch
    from run import WARMUP

    torch.manual_seed(42)
    torch.set_num_threads(4)
    is_x = args.model==X
    adapter = GLiNERModel(args.model, revision=args.revision or (SHA if is_x else None),
                          device=args.device, precision=args.precision,
                          words_splitter=WordsSplitter() if is_x else None)
    decoder = next(k for k,v in FLAGS.items() if v==(args.flat_ner,args.multi_label))
    language = {"arabic":"arabic_only","script":"arabic"}.get(args.language,args.language)
    config = Config(args.label_strategy,args.threshold,decoder,language,args.context_strategy)
    for _ in range(10):
        adapter.predict(WARMUP)
    meta = dict(model=adapter.name,revision=adapter.revision,device=args.device,
                precision=args.precision,warmup=10,threads=4,batch_size=1,seed=42,
                splitter="whitespace" if is_x else "checkpoint")
    directory = args.output_dir / "cli" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return run(adapter,config,records(args.partition,args.dataset),args.partition,meta,directory=directory)

BASE = Config("simple", .50, "A")
FIXED = [BASE, replace(BASE,threshold=.25), replace(BASE,threshold=.55)]
LABELS = ("simple","raw","readable","role","descriptive","hybrid")
LANGS = ("english","arabic_only","both","ar_first","separate","arabic")
CONTEXTS = ("off","prepend","append","aware")


def search(measure):
    reports, stages = {}, {}

    def score(c):
        if c not in reports:
            reports[c] = measure(c)
        return rank(reports[c])

    def stage(name, options):
        stages[name] = list(dict.fromkeys(options))
        return max(stages[name], key=score)

    stage("matched",FIXED)
    peak = stage("threshold",[replace(BASE,threshold=t) for t in GRID])
    decoder = stage("decoder",[replace(BASE,threshold=t,decoder=d)
                               for t in (.5,peak.threshold) for d in FLAGS])
    labels = stage("labels",[replace(decoder,labels=l) for l in LABELS])
    language = stage("language",[replace(labels,language=l) for l in LANGS])
    final = stage("context",[replace(language,context=c) for c in CONTEXTS])
    # Revisit the strongest schema around its peak and at conservative cutoffs.
    # If already swept, continue with the next highest-ranked distinct schema.
    extra = []
    for c in sorted(reports,key=score,reverse=True):
        local = sorted(GRID,key=lambda t:(abs(round(t-c.threshold,2)),t))
        for t in dict.fromkeys([*local[:5],.55,.65,.75,.85,.95,*local]):
            option = replace(c,threshold=t)
            if option not in reports and option not in extra and len(reports)+len(extra)<48:
                extra.append(option)
    stage("recalibration",extra)
    winners = dict(baseline=BASE,best=max(reports,key=score))
    safe = [c for c,m in reports.items() if m["normalised"]["absent_slot_fpr"]<=.05]
    if safe:
        winners["low"] = max(safe,key=score)
    return winners,{k:[c.name() for c in cs] for k,cs in stages.items()}


def references(dev):
    frozen = read(OLD/"frozen.json")
    assert [Config(**frozen[k]) for k in ("best","low")]==FIXED[1:]
    for c in FIXED:
        folder = OLD/"dev"/c.name()
        meta = read(folder/"config.json")
        assert all(meta[k]==v for k,v in asdict(c).items())
        assert [meta[k] for k in ("model","revision","device","precision","threads","warmup",
                                  "batch_size","flat_ner","multi_label")]==[
                                      MODEL_ID,REVISION,"cpu","FP32",4,10,1,True,False]
        old = replay(folder,dev)
        assert read(folder/"mapping-v1.json")==[mapping(build_input(r.record),c) for r in old.values()]


def audit(model):
    processor = model.data_processor
    tok = processor.transformer_tokenizer
    stats = {d:Counter() for d in ("personal","site")}
    for (d,_),row in data().items():
        s = stats[d]
        x = build_input(row)
        words = list(processor.words_splitter(x.message))
        assert all(x.message[a:b]==w for w,a,b in words)
        s["turns"]+=1
        s["max_words"]=max(s["max_words"],len(words))
        labels = list(mapping(x,BASE))
        prompt,_ = processor.prepare_inputs([[w for w,a,b in words]],labels)
        ids = tok(prompt,is_split_into_words=True,truncation=False)["input_ids"][0]
        s["max_encoded"]=max(s["max_encoded"],len(ids))
        s["unknown"]+=ids.count(tok.unk_token_id)
        assert len(words)<=model.config.max_len and len(ids)<=tok.model_max_length
        for v in row["expected"].values():
            for value in values(v):
                s["values"]+=1
                widths = [j-i+1 for i,(_,a,_) in enumerate(words) if x.message.startswith(value,a)
                          for j,(_,_,b) in enumerate(words) if b==a+len(value)]
                if value not in x.message:
                    s["nonliteral"]+=1
                elif not widths:
                    s["unaligned"]+=1
                elif min(widths)>model.config.max_width:
                    s["too_wide"]+=1
    return dict(datasets=stats,tokenizer=type(tok).__name__,tokenizer_limit=tok.model_max_length,
                max_len=model.config.max_len,max_width=model.config.max_width)


def smoke(adapter):
    text = "Meet نور and نور in Riyadh at ٣:٣٠ for SAR ١٢٥. Email a@b.com or see https://a.co/Hi."
    schema = dict(people="list<person>",city="city",time="time",figures="money",email="email",url="url")
    x = NERInput(text,list(schema),schema,{})
    trial = Trial(adapter,replace(BASE,threshold=.1,decoder="D"))
    output = trial.predict(x)
    assert output and all(text[e["start"]:e["end"]]==e["text"] for e in trial.trace[0]["native"])
    assert trial.predict(NERInput("Hi",[],{},{}))=={}
    words = list(adapter.model.data_processor.words_splitter(text))
    save(OUT/"smoke.json",dict(text=text,words=words,output=output,trace=trial.trace[0]))


def main():
    OUT.mkdir(exist_ok=True)
    dev = records("dev")
    assert len(dev)==273 and len(records("test"))==117
    references(dev)
    adapter,meta = load(X,SHA,words_splitter=WordsSplitter("whitespace"))
    meta["splitter"]="whitespace"
    smoke(adapter)
    save(OUT/"audit.json",audit(adapter.model))
    print("Preflight passed",meta["parameters"],flush=True)
    def measure(c):
        return run(adapter,c,dev,"dev",meta,directory=OUT)
    winners,stages = search(measure)
    save(OUT/"stages.json",stages)
    save(OUT/"frozen.json",{k:asdict(c) for k,c in winners.items()})
    for c in dict.fromkeys(winners.values()):
        run(adapter,c,records("test"),"test",meta,directory=OUT)
    profile(adapter,meta,winners["best"])


if __name__=="__main__":
    main()
