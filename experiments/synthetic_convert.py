"""Offline native export and label round-trip. Never instantiate a model or trainer."""
import argparse
from collections import Counter
import csv
import json
from importlib.metadata import version
import os
from pathlib import Path
import re

from experiments.synthetic import ROOT, DATA, REPORT, SPLITS, read, rows, write, check, sha, width
from models.base import NERInput, PreviousValue
from models.text_offsets import DIGITS


def arabic_edges(text, lower=True):
    """Optional input-only split. Preserve Latin words and punctuation, expose Arabic clitic edges."""
    from gliner2.processing.word_splitter import WhitespaceTokenSplitter
    for word, start, end in WhitespaceTokenSplitter()(text,lower):
        if re.match(r"[وبلفك][ء-ي\d]", word):
            yield word[0], start, start+1
            word, start = word[1:], start+1
        yield word,start,end


def native(r, spans, settings):
    from gliner2.training.data import InputExample, Structure
    from models.gliner2 import schema_fields
    x=NERInput(r["message"],r["to_extract"],r["input_types"],
               {k:PreviousValue(**v) for k,v in r["previously_extracted"].items()})
    labels=schema_fields(x,settings)
    text=x.message.translate(DIGITS) if settings.preprocessing=="digits" else x.message
    fields={}
    for label,(key,_) in labels.items():
        fields[label]=[dict(text=text[s["start"]:s["end"]],start=s["start"],end=s["end"])
                       for s in spans if s["slot"]==key]
    check(len(labels)==len(x.to_extract) and {k for k,_ in labels.values()}==set(x.to_extract), r["id"])
    # One request, no universally populated anchor. Absences are explicit empty lists.
    item=InputExample(text=text,structures=[Structure("request",mode="anchorless",_field_values=fields)])
    check(not item.validate(),(r["id"],item.validate()))
    return item.to_dict(),{label:k for label,(k,_) in labels.items()}


def probe(processor, item, cfg, verify_parity=False):
    import copy
    batch=processor.collate_fn_train([(item["input"],copy.deepcopy(item["output"]))],
             max_len=None,architecture="boundary",error_policy="raise",
             max_gold_per_query=cfg["boundary_head"]["max_gold_per_query"])
    nword, length=len(batch.text_tokens[0]),int(batch.input_ids.shape[1])
    bad=[]
    if nword>cfg["max_len"] or length>512:
        bad.append("sequence_limit")
    fields=item["output"]["json_structures"][0]["request"]
    if verify_parity:
        # Only label names go into the inference schema. No annotated values.
        schema = {"json_structures":[{"request":{label:[] for label in fields}}],
                  "record_metadata":{"request":{"mode":"anchorless"}}}
        bare = processor.collate_fn_inference([(item["input"],schema)], max_len=None,
            architecture="boundary",build_targets=False,error_policy="raise")
        for attr in ("text_tokens","start_mappings","end_mappings"):
            check(getattr(bare,attr)==getattr(batch,attr),attr)
        check(bare.input_ids.equal(batch.input_ids),"different training and inference tokens")
    spec=batch.record_specs[0][0]
    target,=batch.targets.records[0]
    check([f.name for f in spec.fields]==list(fields),"schema drift")
    for fs,values in zip(spec.fields,target.fields,strict=True):
        check(fs.query_id==values.query_id,fs.name)
        actual=[(batch.start_mappings[0][a],batch.end_mappings[0][b-1])
                for choices in values.values for a,b in choices]
        wanted=[(s["start"],s["end"]) for s in fields[fs.name]]
        if actual!=wanted:
            bad.append("offset:"+fs.name)
    return length,bad


def convert(data, out, hub, splitter=arabic_edges, verify_parity=False):
    for name in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name]="1"
    from gliner2.processor import SamplingConfig, SchemaTransformer
    from gliner2.training.data import DataLoader_Factory
    from transformers import AutoTokenizer
    from models.gliner2 import Settings
    frozen=read(ROOT/"results/readme_interface_study/experimental_configurations.json")["models"]
    align={a["id"]:a["spans"] for a in rows(data/"span_alignments.jsonl")}
    out.mkdir(parents=True,exist_ok=False)
    audit=[]
    configs={}
    for name in ("Saudi","Multi"):
        info=frozen[name]
        settings=Settings(**info["settings"])
        base=hub/("models--"+info["checkpoint"].replace("/","--"))/"snapshots"/info["revision"]
        cfg=read(base/"config.json")
        check(cfg["architecture"]=="boundary" and cfg["boundary_head"]["enable_records"],name)
        encoder=cfg.get("encoder_config") or read(base/"encoder_config/config.json")
        check(encoder["max_position_embeddings"]==512,name)
        # Match gliner2.models.base for the legacy Multi tokenizer metadata.
        extra=read(base/"tokenizer_config.json").get("extra_special_tokens")
        kw={"extra_special_tokens":{}} if isinstance(extra,list) else {}
        tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True,**kw)
        configs[name]=dict(checkpoint=info["checkpoint"],revision=info["revision"],
            settings=info["settings"],architecture=cfg["architecture"],max_len=cfg["max_len"],
            head=cfg["boundary_head"],tokenizer_sha256=sha(base/"tokenizer.json"),
            config_sha256=sha(base/"config.json"),encoder_positions=512,gliner2=version("gliner2"))
        sampling=SamplingConfig(remove_json_structure_prob=0,shuffle_json_fields=False,
                                remove_json_field_prob=0,synthetic_entity_label_prob=0)
        processors=[SchemaTransformer(tokenizer=tok,sampling_config=sampling,word_splitter=splitter)
                    for splitter in ("whitespace",splitter)]
        for part in SPLITS:
            exported=[]
            for r in rows(data/f"{part}.jsonl"):
                spans=align[r["id"]]
                default=alt="no_requested_fields"
                lengths=[0,0]
                index=""
                mapping={}
                if r["to_extract"]:
                    item,mapping=native(r,spans,settings)
                    status=[]
                    for i,processor in enumerate(processors):
                        lengths[i],issues=probe(processor,item,cfg,verify_parity)
                        status.append("|".join(issues) or "ok")
                    default,alt=status
                    if alt=="ok":
                        exported.append(item)
                        index=len(exported)
                audit.append(dict(model=name,partition=part,id=r["id"],language=r["language"],
                    default=default,arabic_edges=alt,line=index,default_tokens=lengths[0],
                    edge_tokens=lengths[1],max_width=max([width(s["value"]) for s in spans],default=0),
                    label_to_slot=json.dumps(mapping,ensure_ascii=False)))
            dest=out/f"{name}_{part}.jsonl"
            write(dest,exported)
            loaded=DataLoader_Factory.load(str(dest),validate=True,shuffle=False)
            check(loaded==exported,"native loader changed examples")
            print(name,part,len(exported),flush=True)
    write(out/"configurations.json",configs,True)
    with (out/"compatibility.csv").open("x",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(audit[0]))
        table.writeheader()
        table.writerows(audit)
    print(Counter((x["model"],x["default"]=="ok",x["arabic_edges"]=="ok") for x in audit))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--out",type=Path,default=REPORT/"native")
    p.add_argument("--hub",type=Path,default=Path.home()/".cache/huggingface/hub")
    args=p.parse_args()
    convert(args.data,args.out,args.hub)

