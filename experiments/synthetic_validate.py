"""Pilot validation. Compare only to the archived, allowlisted development traces."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import re
import unicodedata

from experiments.synthetic import (ROOT, SRC, DATA, REPORT, SPLITS, DOMAINS, check, read, rows,
                                   registry, checker, qualities, sha, width, write)


def normalize(text):
    s = unicodedata.normalize("NFKC",text).casefold()
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩أإآى","0123456789اااي"))
    return " ".join(re.findall(r"\w+",re.sub("[ـً-ْ]","",s)))


def development():
    root = ROOT/"results"
    approved = {"/".join(x) for x in read(root/"comprehensive_error_analysis/configuration_manifest.json")["dev_ids"]}
    check(len(approved)==273, "unexpected development set")
    refs = {}
    for r in rows(root/"gliner_missing_analysis/request_traces.jsonl"):
        check(r["id"] in approved,"development trace mismatch")
        if r["model"]=="Saudi":
            txt=r["message"]
            intervals=[]
            for val in r["gold"].values():
                for v in val if isinstance(val,list) else [val]:
                    intervals.extend((m.start(),m.end()) for m in re.finditer(re.escape(v),txt,re.I))
            refs[r["id"]]=(txt,intervals)
    check(refs.keys()==approved,"incomplete development set")
    return refs


def masked(txt, intervals):
    # Mask each maximal span once, preserving the surrounding grammar.
    parts=[]
    end=0
    for a,b in sorted(intervals):
        if a>=end:
            parts.extend([txt[end:a]," SLOT "])
        end=max(end,b)
    return re.sub(r"\d+","NUM",normalize("".join(parts)+txt[end:]))


def compare(samples):
    refs=development()
    examples=[("dev",k,t,masked(t,i)) for k,(t,i) in refs.items()]
    for r,m,a in samples:
        text=r["message"]
        examples.append((m["partition"],r["id"],text,masked(text,[(s["start"],s["end"]) for s in a["spans"]])))
    features=[]
    for _,_,text,mask in examples:
        norm=normalize(text)
        features.append((norm,set(norm.split()),{norm[j:j+4] for j in range(len(norm)-3)},set(mask.split())))
    tallies=defaultdict(Counter)
    hits=[]
    for j,(part,k,t,mask) in enumerate(examples):
        if part=="dev":
            continue
        norm,tokens,grams,mt=features[j]
        for i in range(j):
            other,key,u,m2=examples[i]
            ref,words,chars,mu=features[i]
            pair="/".join(sorted([part,other]))
            out=tallies[pair]
            out["pairs"]+=1
            if mask==m2:
                out["same_mask"]+=1
            same=norm==ref
            if same:out["normalized"]+=1
            if t==u:out["exact"]+=1
            inter=len(tokens & words)
            jac=inter/(len(tokens)+len(words)-inter)
            dice=2*len(grams & chars)/max(1,len(grams)+len(chars))
            mi=len(mt & mu)
            mj=mi/max(1,len(mt)+len(mu)-mi)
            informative=min(len(mt-{"slot","NUM"}),len(mu-{"slot","NUM"}))>=3
            template=informative and (mask==m2 or mj>=.90)
            if template:out["template"]+=1
            if jac>=.8:out["tokens"]+=1
            if dice>=.84:out["grams"]+=1
            shared_frame = mask==m2 and bool(set(mt)-{"slot","NUM"})
            if shared_frame:
                out["same_lexical_frame"]+=1
            if same or jac>=.80 or dice>=.84 or (template or shared_frame) and part!=other:
                hits.append((k,key,pair,round(jac,3),round(dice,3),round(mj,3),template))
    return tallies,hits


def aligned(rec, spans):
    rid=rec["id"]
    found=defaultdict(list)
    last=-1
    for span in spans:
        k,a,b,v=(span[t] for t in ("slot","start","end","value"))
        check(type(a) is type(b) is int and last<=a and 0<=a<b<=len(rec["message"]),rid)
        check(v==rec["message"][a:b] and v==v.strip() and v,rid)
        last=a
        found[k].append(v)
    check(found.keys()==rec["expected"].keys(),rid)
    for k,v in rec["expected"].items():
        many=rec["input_types"][k].startswith("list<")
        check(isinstance(v,list)==many and (v if many else [v])==found[k],rid)


def validate(samples,tasks):
    counts=Counter()
    seen=set()
    messages=set()
    owners={}
    chains=defaultdict(list)
    reports={d:checker(d) for d in DOMAINS.values()}
    for r,m,a in samples:
        rid=r["id"]
        check(isinstance(rid,str) and rid and rid==m["id"]==a["id"] and rid not in seen,rid)
        seen.add(rid)
        h=tasks[m["task_key"]]
        check(all(r[k]==h[k] for k in ("agent","task","intent_hint")) and r["file"]==h["id"],rid)
        text,lang,part=r["message"],r["language"],m["partition"]
        check(type(text) is str and text.strip()==text and not re.search(r"[\[\]~@^]|\s\s",text),rid)
        norm=normalize(text)
        check(norm and norm not in messages,(rid,"duplicate"))
        messages.add(norm)
        check(reports["site"]._script(text)==lang,(rid,lang))
        if lang=="mixed":
            check(all(len(re.findall(p,text))>=2 for p in (r"[A-Za-z]+",r"[ء-ي]+")),rid)
        counts[part,lang]+=1
        check(isinstance(r["previously_extracted"],dict) and isinstance(r["expected"],dict),rid)
        check(isinstance(r["absent"],list) and len(set(r["absent"]))==len(r["absent"]),rid)
        prev=r["previously_extracted"]
        check(set(prev)<=set(h["inputs"]) and all(x["source"]=="turn" for x in prev.values()),rid)
        check(not prev or r.get("step",0)>1,rid)
        types={k:v["type"] for k,v in h["inputs"].items() if k not in prev or k in r["expected"]}
        check(types==r["input_types"] and list(types)==r["to_extract"],rid)
        check(r["absent"]==[k for k in types if k not in r["expected"]],rid)
        check(set(r["overrides"])==prev.keys() & r["expected"].keys(),rid)
        for k,ov in r["overrides"].items():
            check(ov["new"]!=ov["old"] and ov["new"]==(ov["old"]+r["expected"][k]
                  if ov["op"]=="add" else r["expected"][k]),rid)
        aligned(r,a["spans"])
        flags=qualities(r,a["spans"])
        flags["hard_negative"]=bool(r["absent"] and m["contrast"])
        check(m["flags"]==flags and type(m["contrast"]) is bool,rid)
        for field in ("source_scenario","scenario_family","translation_family","batch","chain"):
            value=r.get("chain",rid) if field=="chain" else m[field]
            check(isinstance(value,str) and value and owners.setdefault((field,value),part)==part,rid)
        if "chain" in r:
            identity=(m["task_key"],lang,m["scenario_family"])
            check(owners.setdefault(("identity",r["chain"]),identity)==identity,rid)
        c=reports[h["domain"]]
        report=c.Report()
        c.check_example(report,r["file"],h,r)
        check(not report.errors+report.warnings,report.errors+report.warnings)
        chains[m["task_key"]].append(r)
    for key,examples in chains.items():
        c=reports[tasks[key]["domain"]]
        report=c.Report()
        c.check_chains(report,key,examples)
        check(not report.errors+report.warnings,report.errors+report.warnings)
    check(counts==Counter({(part,lang):n for part,size in zip(SPLITS,(300,60))
                           for lang,n in [("en",2*size),("ar",2*size),("mixed",size)]}),counts)


def load(path):
    tasks=read(path/"schema_registry.json")
    check(tasks==registry(),"schema drift")
    meta=rows(path/"generation_metadata.jsonl")
    spans=rows(path/"span_alignments.jsonl")
    ids={r["id"]:(r,a) for r,a in zip(meta,spans,strict=True)}
    samples=[]
    for part in SPLITS:
        for rec in rows(path/f"{part}.jsonl"):
            m,a=ids[rec["id"]]
            check(m["partition"]==part,rec["id"])
            samples.append((rec,m,a))
    check(len(samples)==len(meta)==len(ids),"misaligned sidecars")
    validate(samples,tasks)
    return tasks,samples


def table(path, records):
    with path.open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def bucket(n):
    return next(label for limit,label in [(5,"1-5"),(10,"6-10"),(15,"11-15"),(25,"16-25"),(9999,"26+")] if n<=limit)


def stats(out,tasks,samples):
    tables=defaultdict(list)
    for split in SPLITS:
        subset=[(r,m,a) for r,m,a in samples if m["partition"]==split]
        flags=Counter(k for _,m,_ in subset for k,v in m["flags"].items() if v)
        masks=Counter(masked(r["message"],[(s["start"],s["end"]) for s in a["spans"]]) for r,m,a in subset)
        informative=Counter({k:v for k,v in masks.items() if len(set(k.split())-{"slot","NUM"})>=3})
        counts=Counter(word for r,_,_ in subset for word in normalize(r["message"]).split())
        stats=dict(split=split,requests=len(subset),requested=sum(len(r["to_extract"]) for r,m,a in subset),
            populated=sum(len(r["expected"]) for r,m,a in subset),absent=sum(len(r["absent"]) for r,m,a in subset),
            spans=sum(len(a["spans"]) for r,m,a in subset),chains=len({r["chain"] for r,m,a in subset if "chain" in r}),
            families=len({m["scenario_family"] for r,m,a in subset}),tokens=counts.total(),types=len(counts),
            unique_masks=len(masks),most_common_mask=masks.most_common(1)[0][1],
            informative_masks=len(informative),largest_informative=informative.most_common(1)[0][1])
        tables["dataset_statistics"].append(stats)
        for lang in ("en","ar","mixed"):
            group=[r for r,m,a in subset if r["language"]==lang]
            tables["language_distribution"].append(dict(split=split,language=lang,requests=len(group),
                token_types=len({w for r in group for w in normalize(r["message"]).split()})))
        for key,h in tasks.items():
            group=[r for r,m,a in subset if m["task_key"]==key]
            check(group,(key,split))
            tables["task_coverage"].append(dict(split=split,domain=h["domain"],task=h["id"],requests=len(group),
                    positive=sum(bool(r["expected"]) for r in group),definitions=len(h["inputs"])))
            for k,v in h["inputs"].items():
                tables["definition_coverage"].append(dict(split=split,task=h["id"],slot=k,type=v["type"],
                    positive=sum(k in r["expected"] for r in group),negative=sum(k in r["absent"] for r in group)))
        for field,name in [("slot","slot"),("type","semantic_type")]:
            groups=defaultdict(Counter)
            for row in tables["definition_coverage"]:
                if row["split"]==split:
                    for k in ("positive","negative"):
                        groups[row[field]][k]+=row[k]
            for k,c in sorted(groups.items()):
                tables[name+"_coverage"].append(dict(split=split,name=k,**c))
        targets=dict(free_text=400,long=250,shared=200,hard_negative=250,multiple=200,overlap=100,follow_up=150,empty=100)
        for k,v in targets.items():
            tables["difficulty_coverage"].append(dict(split=split,feature=k,requests=flags[k],target=v if split=="train" else ""))
        hist=Counter(bucket(width(s["value"])) for r,m,a in subset for s in a["spans"])
        for b in ("1-5","6-10","11-15","16-25","26+"):
            tables["span_length_distribution"].append(dict(split=split,tokens=b,spans=hist[b]))
    for name,data in tables.items():
        table(out/(name+".csv"),data)
    return tables



def reviews(samples):
    """Stratify by language, task breadth, difficulty and partition. Include private context for review."""
    reasons=("overlap","follow_up","hard_negative","empty","multiple","long","shared","free_text","easy","contrast")
    selected=[]
    for lang in ("en","ar","mixed"):
        used=set()
        task_counts=Counter()
        for i in range(50):
            part=SPLITS[int(i%5==4)]
            reason=reasons[(i//5+3*(i%5))%len(reasons)]
            def eligible(r,m):
                q=m["flags"]
                if reason=="easy":
                    return not r["hard"] and bool(r["expected"])
                return m["contrast"] if reason=="contrast" else q[reason]
            options=[(r,m,a) for r,m,a in samples if r["language"]==lang and m["partition"]==part and r["id"] not in used]
            pool=[x for x in options if eligible(*x[:2])]
            if not pool:
                reason="task breadth"
                pool=options
            r,m,a=min(pool,key=lambda x:(task_counts[x[1]["task_key"]],x[0]["id"]))
            task_counts[m["task_key"]]+=1
            used.add(r["id"])
            selected.append(dict(record=r,metadata=m,alignment=a,reason=reason,
                                 human_review=i<30,human_verdict=None,review_comment=None))
    return selected



def publish(data,out,tasks,samples,tallies):
    out.mkdir(exist_ok=True,parents=True)
    tables=stats(out,tasks,samples)
    audit=reviews(samples)
    packet=[x for x in audit if x["human_review"]]
    check(Counter(x["record"]["language"] for x in packet)==dict(en=30,ar=30,mixed=30),"review quotas")
    write(data/"human_review.jsonl",packet)
    write(out/"semantic_review.jsonl",audit)
    fields=("pairs","exact","normalized","tokens","grams","same_mask","same_lexical_frame","template")
    table(out/"pair_checks.csv",[dict(comparison=k,**{f:c[f] for f in fields}) for k,c in tallies.items()])
    manifest=dict(version="v1",purpose="standalone extraction pilot",authoring="private local composed batches with direct edits",
                  seed="edix-v1/{chain_or_request_id}/{attempt}",offsets="Unicode code points [start,end), original message",
                  grouping="Authored scenario plus entire related multilingual batch, including all turns",
                  original_rows_imported=0,development_comparison=273,protected_overlap_check="not available",
                  reviewed_by_human=False,files={p.name:sha(p) for p in sorted(data.iterdir()) if p.name!="generation_manifest.json"},
                  authorship_inputs={p.name:sha(p) for p in sorted(SRC.glob("*")) if p.suffix in (".json",".txt")},
                  totals=tables["dataset_statistics"],generation_script=sha(Path(__file__).with_name("synthetic.py")))
    write(data/"generation_manifest.json",manifest,True)


def verify(data):
    tasks,samples=load(data)
    tallies,hits=compare(samples)
    check(not hits,("review similarities",hits[:20]))
    if (data/"generation_manifest.json").is_file():
        manifest=read(data/"generation_manifest.json")
        for base,group in [(data,"files"),(SRC,"authorship_inputs")]:
            for f,digest in manifest[group].items():
                check(Path(f).name==f and sha(base/f)==digest,f)
    return tasks,samples,tallies


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--publish",action="store_true",help="create sidecars and CSVs once, fail on existing files")
    args=p.parse_args()
    tasks,samples,tallies=verify(args.data)
    if args.publish:
        publish(args.data,args.report,tasks,samples,tallies)
    print("Validated",len(samples),"requests and",sum(c["pairs"] for c in tallies.values()),"pairs")

