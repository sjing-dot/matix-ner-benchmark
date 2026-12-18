"""Supplementary Stage 4.2.2 evidence tables, run after the V2 offline export."""
import csv
import re
from collections import Counter
from pathlib import Path

from experiments.synthetic import DATA, REPORT, SPLITS, inventory, width
from experiments.synthetic_validate import load, table, bucket, normalize
from experiments.synthetic_audit import outside
from experiments.synthetic_splitter import arabic_v2

REVIEW = {
    "v1-13-8-0-1":"Ordinal reference versus an event title",
    "v1-35-2-4-1":"Bare count versus count plus unit",
    "v2-27-4-2-2":"Time in a separate clause before a recurring instruction",
    "v2-38-7-0-1":"Include politeness in the whole profile change and possessive in the field?",
    "v2-23-2-2-1":"Dialect and the boundary before an attached edit command",
    "v1-41-2-0-1":"Two coordinated landmarks and exclusion of the competitor",
    "v1-19-3-1-1":"Does the process-change modifier belong to the query?",
    "v2-35-4-1-1":"File name versus English instruction and local idiom",
    "v2-17-4-2-1":"Day and raw interval in a bilingual focus block",
    "v1-24-4-0-2":"Separate CC from recipient addition",
}


def records(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def supplement(dest,out):
    def coverage(root):
        return {(x["task"],x["slot"]):int(x["positive"]) for x in records(root/"definition_coverage.csv")
                if x["split"]=="train"}
    before,after=coverage(REPORT),coverage(out)
    table(out/"rare.csv",[dict(task=k,slot=s,v1=n,v2=after[k,s],delta=after[k,s]-n)
         for (k,s),n in before.items() if min(n,after[k,s])<20])
    lex={normalize(w) for (k,lang,p),values in inventory().items()
         if k in ("name","place","brand","city","topic","room") for w in values}
    review=[]
    events=[]
    summaries=[]
    for ver,path in (("v1",DATA),("v2",dest)):
        _,data=load(path)
        counts=Counter()
        for r,m,a in data:
            rid=r["id"]
            if ver=="v2" and rid in REVIEW:
                review.append(dict(id=rid,partition=m["partition"],language=r["language"],question=REVIEW[rid],
                                   message=r["message"],human_verdict=""))
            e=r["expected"]
            for key in ("duration","recurrence"):
                if key in e:
                    events.append(dict(version=ver,id=rid,lang=r["language"],slot=key,span=e[key],
                        time=e.get("time",""),nested="time" in e and e["time"] in e[key]))
            text=r["message"]
            unmarked=outside(text,a["spans"])
            tokens=list(arabic_v2(text,False))
            starts={i for _,i,_ in tokens}
            ends={j for _,_,j in tokens}
            for s in a["spans"]:
                if r["input_types"][s["slot"]] not in ("text","title"):
                    continue
                prefix=" "+normalize(unmarked[:s["start"]])+" "
                hit=m["contrast"] and any(" "+v+" " in prefix for v in lex)
                aligned=s["start"] in starts and s["end"] in ends
                counts[m["partition"],r["language"],r["file"],bucket(width(s["value"])),hit,aligned]+=1
        for (p,lang,task,b,hit,aligned),n in sorted(counts.items()):
            summaries.append(dict(version=ver,split=p,lang=lang,task=task,length=b,prior_unlabelled_entity=hit,
                                  projectable=aligned,targets=n))
    table(out/"temporal.csv",events)
    table(out/"arabic_review.csv",review)
    table(out/"free_text_projection.csv",summaries)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA.with_name("v2"))
    parser.add_argument("--report",type=Path,default=REPORT.with_name("synthetic_data_v2"))
    args=parser.parse_args()
    supplement(args.data,args.report)
