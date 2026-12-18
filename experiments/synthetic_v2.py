"""Apply reviewed, partition-preserving edits to the frozen pilot, offline."""
from collections import Counter
from pathlib import Path
import argparse

from experiments import synthetic_validate as val
from experiments.synthetic import (DATA, REPORT, SRC, SPLITS, check, compose, lines,
                                   sha, write, qualities)

SOURCE = SRC.with_name("source_v2")
DEST = DATA.with_name("v2")
OUT = REPORT.with_name("synthetic_data_v2")


def edits():
    for name in ("mixed", "other"):
        for line in lines(SOURCE / (name + ".txt")):
            k, marked = line.split(" ", 1)
            if name == "mixed":
                k = k[:2] + ("-9-0" if k[2]=="f" else f"-4-{ord(k[2])-97}")
            yield "v1-"+k, marked


def corrections(original):
    # README personal, raw spans and overlapping time (` Matching rules).
    for r,m,a in original:
        rid = r["id"]
        if rid == "v1-30-5-0-1":
            spans = a["spans"]
            pos = r["message"].index("evening")
            yield rid, [spans[0], dict(slot="time",value="evening",start=pos,end=pos+7),
                        spans[1]], "recover nested daypart in weekly recurrence"
        elif rid[3:7] in ("06-1","29-0"):
            for s in a["spans"]:
                if (s["slot"]=="time_window" and s["value"]=="in the evening"
                        or s["slot"]=="recurrence" and s["value"].startswith("On every")):
                    new = dict(s,start=s["start"]+3,value=s["value"][3:])
                    yield rid, [new if t==s else t for t in a["spans"]], "exclude leading preposition"


def assemble(tasks,original):
    by_id = {r["id"]:(r,m,a) for r,m,a in original}
    changes = {}
    for chain, marked in edits():
        first, meta, _ = by_id[chain+"-1"]
        key = meta["task_key"]
        items = list(compose(marked,tasks[key],key,first["language"],meta["partition"],
                             meta["batch"],meta["scenario_family"],chain))
        check(len(items)==(2 if "chain" in first else 1), chain)
        for r,m,a in items:
            rid = r["id"]
            check(rid not in changes, rid)
            kind = "mixed_direction_and_register" if r["language"]=="mixed" else "naturalness_and_diversity"
            reason = "vary bilingual instruction, value language and switch position" if r["language"]=="mixed" else "replace repetitive phrasing or awkward scenario"
            if not r["expected"] and r["to_extract"]:
                kind,reason = "empty", "require abstention despite a nonempty schema"
            elif m["contrast"]:
                reason += ", distinguish distractors from current values"
            if "chain" in r:
                reason += ", preserve turn-specific extraction and rebuild prior state"
            changes[rid] = (r,m,a,kind,reason)
    for rid, spans, reason in corrections(original):
        check(rid not in changes,rid)
        r,m,a = by_id[rid]
        expected = {s["slot"]:s["value"] for s in spans}
        if rid == "v1-06-1-1-1":
            r = dict(r,message="N"+r["message"][4:])
            spans = [dict(z,start=z["start"]-3,end=z["end"]-3) for z in spans]
            spans = [dict(z,value=r["message"][z["start"]:z["end"]]) for z in spans]
            expected = {s["slot"]:s["value"] for s in spans}
            reason += " and remove unidiomatic sentence-initial On"
        r = dict(r,expected=expected,absent=[k for k in r["to_extract"] if k not in expected])
        flags = dict(qualities(r,spans),hard_negative=m["flags"]["hard_negative"])
        r = dict(r,notes=", ".join(k for k,v in flags.items() if v and k not in ("free_text","shared","empty")),
                 hard=any(v for k,v in flags.items() if k not in ("free_text","shared","empty")))
        changes[rid] = r,dict(m,flags=flags),dict(a,spans=spans),"annotation",reason
    samples, log = [], []
    for old,meta,alignment in original:
        rid = old["id"]
        if rid not in changes:
            samples.append((old,meta,alignment))
            continue
        r,m,a,kind,reason = changes.pop(rid)
        new_id = "v2-"+rid[3:]
        for obj in r,m,a:
            obj["id"] = new_id
        check(old["message"]!=r["message"] or old["expected"]!=r["expected"], rid)
        samples.append((r,m,a))
        log.append(dict(original_id=rid,new_id=new_id,category=kind,reason=reason,
                        original_message=old["message"],updated_message=r["message"],
                        original_annotations=annotations(old,alignment),
                        updated_annotations=annotations(r,a),partition=m["partition"],
                        language=r["language"],validation_status="pending"))
    check(not changes, "unused edits")
    val.validate(samples,tasks)
    return samples,log


def annotations(r,a):
    return {**{k:v for k,v in r.items() if k not in ("id","message")},"spans":a["spans"]}


def packet(samples,tables):
    from experiments.synthetic_audit import mixed,boundaries
    rare={(z["task"],z["slot"]) for z in tables["definition_coverage"]
          if z["split"]=="train" and z["positive"]<20}
    pool=[]
    for r,m,a in samples:
        spans=a["spans"]
        labels={k for k,v in m["flags"].items() if v}
        if any((r["file"],k) in rare for k in r["expected"]):
            labels.add("rare")
        if r["overrides"]:
            labels.add("correction")
        if r["language"]=="mixed":
            lang=mixed(r,spans)
            if lang["first"]=="ar":
                labels.add("arabic_first")
            if lang["lexical_switches"]>1:
                labels.add("switching")
        if any(val.width(z["value"])>5 and r["input_types"][z["slot"]] in ("text","title")
               and boundaries(r,m,spans,z)["implicit"] for z in spans):
            labels.add("implicit_long")
        if r["id"] in ("v1-13-8-0-1","v1-24-4-0-2","v1-17-0-0-1","v2-30-5-0-1","v1-35-2-4-1"):
            labels.add("review_rule")
        if r["to_extract"]:
            pool.append((r,m,a,labels))
    result=[]
    for lang in ("en","ar","mixed"):
        counts=Counter()
        candidates=[x for x in pool if x[0]["language"]==lang]
        labels=["implicit_long","rare","hard_negative","overlap","shared","correction","multiple","empty"]
        if lang=="mixed":
            labels+=["arabic_first","switching"]
        for i in range(40):
            split=SPLITS[i%4==0]
            sub=[x for x in candidates if x[1]["partition"]==split]
            focus=labels[i%len(labels)]
            chosen=min(sub,key=lambda x:("review_rule" not in x[3],focus not in x[3],
                counts[x[0]["file"]],x[0]["id"].startswith("v1"),x[0]["id"]))
            candidates.remove(chosen)
            r,m,a,tags=chosen
            counts[r["file"]]+=1
            result.append(dict(record=r,metadata=m,alignment=a,review_focus=sorted(tags),
                               human_verdict=None,review_comment=None))
    check(len({x["record"]["id"] for x in result})==120,"review selection")
    return result


def build(dest,out,hub):
    from experiments.synthetic_audit import metrics
    from experiments.synthetic_convert import convert
    from experiments.synthetic_splitter import arabic_v2
    tasks,original,v1pairs=val.verify(DATA)
    samples,log=assemble(tasks,original)
    pairs,hits=val.compare(samples)
    check(not hits,hits[:10])
    check(not dest.exists() and not out.exists(),"use fresh directories")
    dest.mkdir(parents=True,mode=0o700)
    out.mkdir(parents=True,mode=0o700)
    for part in SPLITS:
        write(dest/f"{part}.jsonl",(r for r,m,a in samples if m["partition"]==part))
    write(dest/"span_alignments.jsonl",(a for r,m,a in samples))
    write(dest/"generation_metadata.jsonl",(m for r,m,a in samples))
    write(dest/"schema_registry.json",tasks,True)
    check(val.load(dest)==(tasks,samples),"round trip")
    tables=val.stats(out,tasks,samples)
    check(all(min(z["positive"],z["negative"])>0 for z in tables["definition_coverage"]),"positive/absence")
    check(min(z["positive"] for z in tables["slot_coverage"] if z["split"]=="train")>=20,"pooled floor")
    # val.stats includes fieldless controls under empty. Break those out here.
    for part in SPLITS:
        controls=sum(not r["to_extract"] and m["partition"]==part for r,m,a in samples)
        row=next(z for z in tables["difficulty_coverage"] if z["feature"]=="empty" and z["split"]==part)
        row["requests"]-=controls
        tables["difficulty_coverage"].append(dict(split=part,feature="control",requests=controls,target=""))
    check(all(z["requests"]>=z["target"] for z in tables["difficulty_coverage"] if z["target"]),"difficulty")
    # Replace only the temporary summary just created in this fresh directory.
    val.table(out/"difficulty.tmp",tables["difficulty_coverage"])
    (out/"difficulty.tmp").replace(out/"difficulty_coverage.csv")
    write(dest/"human_review.jsonl",packet(samples,tables))
    metrics(out,original,samples,dict(v1=v1pairs,v2=pairs))
    convert(dest,out/"native",hub,splitter=arabic_v2,verify_parity=True)
    with (out/"native/compatibility.csv").open(encoding="utf-8") as f:
        statuses=list(val.csv.DictReader(f))
    check(len(statuses)==3600 and all(z["arabic_edges"] in ("ok","no_requested_fields") for z in statuses),"native")
    for change in log:
        change["validation_status"]="automated_pass_human_pending"
    write(dest/"changes_from_v1.jsonl",log)
    manifest=dict(version="v2",base="v1",base_manifest_sha256=sha(DATA/"generation_manifest.json"),
        files={p.name:sha(p) for p in sorted(dest.iterdir())},reviewed_by_human=False,
        sources={p.name:sha(p) for p in sorted(SOURCE.glob("*.txt"))},
        scripts={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("synthetic*.py"))},
        modified=len(log),unchanged=len(samples)-len(log),totals=tables["dataset_statistics"],
        grouping="preserve V1 partition and family IDs, including chains",
        edits="authored substitutions and documented raw-span repairs",
        offsets="half-open Unicode code points on original message",development_comparisons=273,
        held_out_access=False,tokenizer="experiments.synthetic_splitter.arabic_v2",
        native={p.name:sha(p) for p in sorted((out/"native").iterdir())})
    write(dest/"generation_manifest.json",manifest,True)
    print(manifest["modified"],"changes",len(samples),"validated")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEST)
    parser.add_argument("--report",type=Path,default=OUT)
    parser.add_argument("--hub",type=Path,default=Path.home()/".cache/huggingface/hub")
    args=parser.parse_args()
    build(args.data,args.report,args.hub)
