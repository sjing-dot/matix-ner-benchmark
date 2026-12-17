"""Check frozen membership, saved model inputs, original offsets and independent decodes."""
from collections import Counter
from functools import lru_cache

from gliner.data_processing.tokenizer import WordsSplitter
from gliner.model import UniEncoderSpanGLiNER
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from evaluation.evaluator import build_input, build_report, load_dataset
from experiments.diagnostics import PAIRS, decoder_counts
from experiments.gliner_x_study import OUT, SHA, X, search
from experiments.paired import replay
from experiments.partition import data, partition_ids
from experiments.runner import Config, current, mapping
from experiments.tables import read
from models.context import prepare
from models.gliner import GLiNERModel

ROLES = PAIRS+[("people","cc")]


def config(info):
    return Config(**{k:info[k] for k in Config.__annotations__})


def verify_previous(rows):
    for root in ("study","gliner2_study","saudi_study"):
        for part in ("dev","test"):
            files = list((OUT.parent/root/part).glob("*/predictions.jsonl"))
            assert files
            for f in files:
                results = replay(f.parent,rows)
                assert len(load_dataset(f))==len(results)
            print(root,part,len(files),"reconciled",flush=True)


def verify_runs(rows):
    cache = dict(local_files_only=True, revision=SHA)
    tok = AutoTokenizer.from_pretrained(X,**cache)
    cfg = UniEncoderSpanGLiNER.config_class.from_json_file(hf_hub_download(X,"gliner_config.json",**cache))
    splitter = WordsSplitter()
    processor = UniEncoderSpanGLiNER.data_processor_class(cfg,tok,splitter)

    @lru_cache(None)
    def encoded(text,labels):
        words = [w for w,a,b in splitter(text)]
        prompt,_ = processor.prepare_inputs([words],list(labels))
        ids = tok(prompt,is_split_into_words=True,truncation=False)["input_ids"][0]
        assert len(words)<=cfg.max_len and len(ids)<=tok.model_max_length
        assert ids.count(cfg.class_token_index)==len(labels)
        return len(ids),len(words),ids.count(tok.unk_token_id)

    low = OUT/"dev"/"simple_english_off_A_0.05"/"native.jsonl"
    source = {tuple(t["key"]):t for t in load_dataset(low)}
    for path in sorted(OUT.glob("*/*/report.json")):
        folder = path.parent
        part = folder.parent.name
        if part not in ("dev","test"):
            continue
        info = read(folder/"config.json")
        c = config(info)
        assert (info["model"],info["revision"],folder.name)==(X,SHA,c.name())
        results = replay(folder,rows)
        assert build_report(list(results.values()))==read(path)
        native = load_dataset(folder/"native.jsonl")
        labels = read(folder/"mapping-v1.json")
        stats = Counter(dict.fromkeys(("outside","cross_boundary","threshold_checks","threshold_mismatch",
                                       "same","nested","crossing"),0))
        assert len(load_dataset(folder/"predictions.jsonl"))==len(results)
        for (key,r),trace,frozen in zip(results.items(),native,labels,strict=True):
            x = build_input(r.record)
            assert tuple(trace["key"])==key and trace["labels"]==frozen==mapping(x,c)
            assert set(frozen.values())==set(x.to_extract)
            text,offset = prepare(x,c.context,splitter,cfg.max_len)
            assert trace["offset"]==offset
            length,words,unknown = encoded(text,tuple(frozen)) if frozen else (0,0,0)
            assert length==trace["encoded"],(key,length,trace["encoded"])
            stats["max_encoded"]=max(stats["max_encoded"],length)
            stats["max_words"]=max(stats["max_words"],words)
            stats["max_labels"]=max(stats["max_labels"],len(frozen))
            stats["unknown"]+=unknown
            for e in trace["native"]:
                a,b=e["start"],e["end"]
                assert 0<=a<b<=len(text) and text[a:b]==e["text"]
                if b<=offset or a>=offset+len(x.message):
                    stats["outside"]+=1
                elif a<offset or b>offset+len(x.message):
                    stats["cross_boundary"]+=1
            kept = current(trace["native"],offset,len(x.message))
            assert trace["kept"]==kept
            assert GLiNERModel.format_spans(x,frozen,kept)==r.inference.prediction
            if part=="dev" and c==Config("simple",c.threshold,"A") and c.threshold>.05:
                filtered = [e for e in source[key]["native"] if e["score"]>c.threshold]
                stats["threshold_checks"]+=1
                stats["threshold_mismatch"]+=int(filtered!=trace["native"])
        counts,pairs = decoder_counts(zip(results.values(),native),ROLES)
        stats.update(counts)
        yield dict(part=part,run=c.name(),**stats),pairs,results


def verify_selection():
    winners,stages=search(lambda c:read(OUT/"dev"/c.name()/"report.json")["overall"])
    assert stages==read(OUT/"stages.json")
    assert winners=={k:Config(**v) for k,v in read(OUT/"frozen.json").items()}
    assert {p.name for p in (OUT/"test").iterdir()}=={c.name() for c in winners.values()}
    assert len(list((OUT/"dev").iterdir()))==48


if __name__=="__main__":
    rows = data()
    dev,test = partition_ids("dev"),partition_ids("test")
    assert not dev & test and dev|test==rows.keys()
    verify_previous(rows)
    verify_selection()
    for stats,_,_ in verify_runs(rows):
        print(stats["part"],stats["run"],stats["max_encoded"],stats["threshold_mismatch"])
