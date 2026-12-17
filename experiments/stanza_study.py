"""Frozen tokenizer comparison. Run audit, then builtin/stanza and reversed test repeats."""
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import resource
import sys
import time

import psutil
import torch
from gliner.data_processing.tokenizer import StanzaWordsSplitter, WordsSplitter
from gliner.model import UniEncoderSpanGLiNER
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from evaluation.evaluator import build_input
from experiments.diagnostics import values
from experiments.gliner_x_profile import OUT as OLD, SHA, X, load
from experiments.gliner2_study import records
from experiments.paired import replay
from experiments.runner import Config, mapping, run, save
from experiments.tables import read

OUT = OLD.parent/"gliner_x_stanza_study"
EXAMPLES = [
    ("Meet Sara Al-Salem in Riyadh on May 12 at 3:30 pm.",["Sara Al-Salem","Riyadh","3:30 pm"]),
    ("قابلت سارة وبالرياض وبجدة في حي الملقا الساعة ٣:٣٠.",["سارة","الرياض","جدة","الملقا","٣:٣٠"]),
    ("Book فندق in حي النرجس for SAR ١٢٬٥٠٠ on Friday.",["حي النرجس","SAR ١٢٬٥٠٠","Friday"]),
    ("المسافة ٥ كم والمساحة ٢٥٠ م² والإيجار ١٢٠٠ ريال.",["٥ كم","٢٥٠ م²","١٢٠٠ ريال"]),
    ("Don't email sara@example.com. See https://example.org/Case-X?q=5 today.",
     ["Don't","sara@example.com","https://example.org/Case-X?q=5"]),
    ("Please add a note to review all the draft agreements with the regional managers before the next board meeting.",
     ["review all the draft agreements with the regional managers before the next board meeting"]),
]


def frozen():
    choices = {k:Config(**v) for k,v in read(OLD/"frozen.json").items()}
    assert list(choices.values())==[Config("simple",.5,"A"),Config("hybrid",.55,"A"),
                                    Config("hybrid",.55,"A","ar_first")]
    return choices


def route(splitter,text):
    try:
        lang=splitter._detect(text)
    except splitter._LangDetectException:
        return "en"
    return "zh" if lang=="zh-cn" else lang


def make_splitter(kind):
    if kind=="builtin":
        return WordsSplitter("whitespace")
    if kind!="stanza":
        raise ValueError(kind)
    splitter=StanzaWordsSplitter(download_on_missing=False)
    assert splitter._pipelines["en"] is not None
    return splitter


def widths(words,text,value):
    if value not in text:
        return "nonliteral"
    candidates=[j-i+1 for i,(_,a,_) in enumerate(words) if a is not None and text.startswith(value,a)
                for j,(_,_,b) in enumerate(words) if j>=i and b==a+len(value)]
    return min(candidates) if candidates else "unaligned"


def token_info(words,text,spans):
    invalid=mismatch=0
    for w,a,b in words:
        if a is None or b is None or not 0<=a<b<=len(text):
            invalid+=1
        elif text[a:b]!=w:
            mismatch+=1
    return dict(words=words,invalid=invalid,mismatch=mismatch,widths=[widths(words,text,v) for v in spans])


def audit():
    from stanza.resources.common import DEFAULT_MODEL_DIR, DEFAULT_RESOURCES_VERSION
    root=Path(DEFAULT_MODEL_DIR)
    cache=dict(revision=SHA,local_files_only=True)
    cfg=UniEncoderSpanGLiNER.config_class.from_json_file(hf_hub_download(X,"gliner_config.json",**cache))
    assert (cfg.words_splitter_type,cfg.max_width,cfg.max_len)==("stanza",12,1024)
    tok=AutoTokenizer.from_pretrained(X,**cache)
    splitters={k:make_splitter(k) for k in ("builtin","stanza")}
    processor=UniEncoderSpanGLiNER.data_processor_class(cfg,tok,splitters["builtin"])
    result=[]
    for part,n in (("dev",273),("test",117)):
        rows=records(part)
        assert len(rows)==n
        for c in frozen().values():
            folder=OLD/part/c.name()
            info=read(folder/"config.json")
            for k,v in dict(asdict(c),model=X,revision=SHA,precision="FP32",device="cpu",threads=4,
                            batch_size=1,warmup=10,splitter="whitespace",flat_ner=True,multi_label=False).items():
                assert info[k]==v
            assert list(replay(folder,rows))==list(rows)
            assert [list(m.items()) for m in read(folder/"mapping-v1.json")]==[
                list(mapping(build_input(r),c).items()) for r in rows.values()]
        for key,row in rows.items():
            x=build_input(row)
            text=x.message
            spans=[v for val in row["expected"].values() for v in values(val)]
            sample=dict(key=key,part=part,lang=row["language"],spans=spans)
            for name,splitter in splitters.items():
                words=list(splitter(text))
                entry=token_info(words,text,spans)
                entry["lengths"]={}
                for pick,c in frozen().items():
                    labels=list(mapping(x,c))
                    prompt,_=processor.prepare_inputs([[w for w,a,b in words]],labels)
                    ids=tok(prompt,is_split_into_words=True,truncation=False)["input_ids"][0]
                    assert len(words)<=cfg.max_len and len(ids)<=tok.model_max_length
                    assert ids.count(cfg.class_token_index)==len(labels)
                    entry["lengths"][pick]=len(ids) if labels else 0
                sample[name]=entry
            lang=route(splitters["stanza"],text)
            sample["detected"]=lang
            sample["pipeline"]=lang if splitters["stanza"]._pipelines[lang] else "en"
            result.append(sample)
    save(OUT/"audit.json",result)
    save(OUT/"examples.json",[dict(text=t,spans=v,**{k:token_info(list(s(t)),t,v)
                            for k,s in splitters.items()}) for t,v in EXAMPLES])
    files={str(p.relative_to(root)):p.stat().st_size for p in root.rglob("*.pt")}
    save(OUT/"resources.json",dict(directory=str(root),version=DEFAULT_RESOURCES_VERSION,files=files))
    print(Counter(r["pipeline"] for r in result),sum(r["stanza"]["invalid"] for r in result),
          sum(r["stanza"]["mismatch"] for r in result))


class Observed:
    """Keep native splitter outputs for verification without touching the tokens."""
    def __init__(self,splitter):
        self.splitter=splitter
        self.calls=[]

    def __call__(self,text):
        words=list(self.splitter(text))
        self.calls.append((text,words))
        return iter(words)


def benchmark(kind,repeat):
    directory=OUT/(kind+("-repeat" if repeat else ""))
    directory.mkdir()
    samples=read(OUT/"audit.json")
    languages=sorted({s["detected"] for s in samples})
    rss=psutil.Process().memory_info().rss
    start=time.perf_counter()
    splitter=make_splitter(kind)
    initial=time.perf_counter()-start
    if kind=="stanza":
        for lang in languages:
            p=splitter._ensure_pipeline(lang)
            if p is None:
                assert lang in {"so","sw","tl"}
            else:
                assert p.device=="cpu" and "tokenize" in p.processors
    ready=time.perf_counter()-start
    delta=psutil.Process().memory_info().rss-rss
    observed=Observed(splitter)
    adapter,meta=load(X,SHA,words_splitter=observed)
    assert adapter.model.data_processor.words_splitter is observed and len(observed.calls)==10
    meta.update(splitter=kind,implementation=type(splitter).__name__,init_seconds=initial,
                ready_seconds=ready,splitter_rss_delta=delta,repeat=repeat)
    meta["packages"].update({p:version(p) for p in ("stanza","langdetect")})
    expected={tuple(s["key"]):s[kind]["words"] for s in samples}
    for part in (["test"] if repeat else ["dev","test"]):
        rows=records(part)
        for pick,c in frozen().items():
            observed.calls.clear()
            run(adapter,c,rows,part,meta,directory=directory)
            inputs=[(r["message"],expected[k]) for k,r in rows.items() if r["to_extract"]]
            assert len(observed.calls)==len(inputs)
            for (text,words),(msg,gold) in zip(observed.calls,inputs,strict=True):
                assert text==msg and [list(w) for w in words]==gold
    meta["peak_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    timings=[]
    rows=records("all")
    for key,r in rows.items():
        start=time.perf_counter()
        words=list(splitter(r["message"]))
        timings.append(1000*(time.perf_counter()-start))
        assert [list(w) for w in words]==expected[key]
    save(directory/"profile.json",dict(meta,token_ms=timings))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=="audit":
        audit()
    else:
        benchmark(sys.argv[1],"--repeat" in sys.argv)
