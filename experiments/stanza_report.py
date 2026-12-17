"""Supplementary paired report. Reads saved traces only."""
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from math import ceil
from statistics import mean, median

import numpy as np

from evaluation.evaluator import build_input, build_report, load_dataset
from evaluation.metrics import aggregate_metrics
from experiments.diagnostics import assignments, matches, values
from experiments.gliner2_report import write_csv
from experiments.gliner_x_report import slices
from experiments.paired import bootstrap, metrics, observations, replay
from experiments.partition import conversation_groups, data
from experiments.runner import mapping
from experiments.stanza_study import OLD, OUT, frozen
from experiments.tables import pct, read, table
from models.gliner import GLiNERModel

KINDS=("builtin","stanza")
GROUPS=["all","en","ar","mixed","personal","site","free text","shared type"]
CAPS=GROUPS+["hard","normal","standalone","chained","multiple","long","distractor","names",
             "locations","type list<money_figure>","digits","URL","email address"]


def doc(name,blocks):
    (OUT/name).write_text("\n\n".join(blocks)+"\n")


def words(entry):
    return " ".join(f"{w}[{a},{b})" for w,a,b in entry["words"])


def changed(r):
    return r["builtin"]["words"]!=r["stanza"]["words"]


def tokens():
    audit=read(OUT/"audit.json")
    lines=[]
    for group in ("all","personal","site"):
        for lang in ("all","en","ar","mixed"):
            rows=[r for r in audit if group in ("all",r["key"][0]) and lang in ("all",r["lang"])]
            if not rows:
                continue
            pairs=[(a,b) for r in rows for a,b in zip(r["builtin"]["widths"],r["stanza"]["widths"],strict=True)]
            for k in KINDS:
                lengths=[len(r[k]["words"]) for r in rows]
                spans=[v for r in rows for v in r[k]["widths"]]
                entry=dict(dataset=group,lang=lang,kind=k,n=len(rows),changed=sum(map(changed,rows)),
                    avg_words=round(mean(lengths),2),max_words=max(lengths),gold=len(spans),
                    changed_width=sum(a!=b and isinstance(a,int) and isinstance(b,int) for a,b in pairs),
                    changed_alignment=sum(isinstance(a,int)!=isinstance(b,int) for a,b in pairs),
                    too_wide=sum(isinstance(v,int) and v>12 for v in spans),unaligned=spans.count("unaligned"),
                    nonliteral=spans.count("nonliteral"),invalid=sum(r[k]["invalid"] for r in rows),
                    mismatch=sum(r[k]["mismatch"] for r in rows))
                entry["unsupported"]=entry["too_wide"]+entry["unaligned"]+entry["nonliteral"]
                for pick in frozen():
                    sizes=[r[k]["lengths"][pick] for r in rows]
                    entry[pick+"_mean"]=round(mean(sizes),2)
                    entry[pick+"_max"]=max(sizes)
                lines.append(entry)
    write_csv("tokenisation.csv",lines,OUT)
    res=read(OUT/"resources.json")
    blocks=["# Word and subword audit",
        "Full datasets before inference. Changed counts compare ordered words and source offsets. Width changes count values aligned on both sides. Changed alignment counts transitions into or out of representable endpoints. Unsupported combines unaligned literal endpoints, nonliteral gold and aligned spans wider than 12. For repeated values we use the shortest aligned occurrence. Encoded lengths include each frozen label prompt and mT5 subwords, with zero for skipped empty schemas. No truncation detected.",
        table(list(lines[0]),[r.values() for r in lines]),
        "## Native language selection",
        table(["Annotation","Detected","Actual pipeline","Turns"],[[*key,n] for key,n in sorted(Counter(
            (r["lang"],r["detected"],r["pipeline"]) for r in audit).items())]),
        "## Representative examples","Indices are original Python character offsets, end exclusive. Widths follow the listed targets."]
    for r in read(OUT/"examples.json"):
        blocks.extend([r["text"],str(r["spans"]),table(["Method","Words","Token offsets","Target widths"],
            [[k,len(r[k]["words"]),words(r[k]),r[k]["widths"]] for k in KINDS])])
    blocks+=["## Expanded words without usable offsets",table(["Dataset","ID","Words"],
        [[*r["key"],[w for w,a,b in r["stanza"]["words"] if a is None or b is None]] for r in audit if r["stanza"]["invalid"]]),
        "## Installed resources",f'Stanza resources {res["version"]} in {res["directory"]}. Total processor bytes {sum(res["files"].values()):,}.',
        table(["File","Bytes"],sorted(res["files"].items()))]
    doc("tokenisation_analysis.md",blocks)


def categories(r):
    yield from slices(r)
    for tag,label in (("maps_link","URL"),("email_address","email address")):
        if tag in r.record["tags"]:
            yield label,None


def rate_ci(a,b,owners,metric):
    counts=defaultdict(lambda:np.zeros((2,2),dtype=int))
    for key in a:
        for i,run in enumerate((a,b)):
            s=run[key].normalised
            if metric=="exact_nonempty":
                if not s.expected_empty:
                    counts[owners[key]][i]+=(int(s.exact_match),1)
            else:
                for v in s.slots.values():
                    if v.status in ("correct_absence","unexpected"):
                        counts[owners[key]][i]+=(int(v.status=="unexpected"),1)
    n=len(counts)
    weights=np.random.default_rng(42).multinomial(n,[1/n]*n,size=5000)
    pooled=(weights@np.array(list(counts.values())).reshape(n,4)).reshape(-1,2,2)
    pooled=pooled[(pooled[:,:,1]>0).all(axis=1)]
    ratios=pooled[:,:,0]/pooled[:,:,1]
    return n,*np.percentile(ratios[:,1]-ratios[:,0],[2.5,97.5])


def intervals(pair,owners):
    a,b=pair
    for g in GROUPS+["strict","exact_nonempty","absent_slot_fpr"]:
        group=g if g in GROUPS else "all"
        left,right=a[group],b[group]
        key="micro_f1"
        if g=="strict":
            left,right=({k:replace(r,normalised=r.strict) for k,r in run.items()} for run in (left,right))
        if g in ("exact_nonempty","absent_slot_fpr"):
            key=g
            n,lo,hi=rate_ci(left,right,owners,key)
        else:
            n,lo,hi=bootstrap(left,right,owners)
        x,y=[metrics(items,False) for items in (left,right)]
        yield dict(metric=g,turns=x["turns"],gold=x["gold"],clusters=n,builtin=x[key],stanza=y[key],
                   delta=y[key]-x[key],low=lo,high=hi)


def differences(a,b,audit):
    counts=Counter()
    examples={}
    for key,r in a.items():
        s=b[key]
        changed_output=r.inference.prediction!=s.inference.prediction
        counts["different" if changed_output else "identical"]+=1
        if changed_output:
            counts["different_words" if changed(audit[key]) else "same_words"]+=1
        status={(True,True):"both",(True,False):"builtin_only",(False,True):"stanza_only",(False,False):"neither"}[
            r.normalised.exact_match,s.normalised.exact_match]
        counts[status]+=1
        if not changed_output:
            continue

        def errors(result):
            boundary=set()
            for k,t in result.normalised.slots.items():
                if t.fp and t.fn and any(u!=v and (u in v or v in u)
                        for u in values(result.record["expected"][k])
                        for v in values(result.inference.prediction[k])):
                    boundary.add(k)
            return boundary,set(assignments(result))

        old,new=errors(r),errors(s)
        reasons=[]
        for k,t in r.normalised.slots.items():
            u=s.normalised.slots[k]
            for field in ("tp","fp"):
                d=getattr(u,field)-getattr(t,field)
                if d:
                    counts[field+("_added" if d>0 else "_lost")]+=abs(d)
                    reasons.append(f"{k} {field.upper()} {d:+d}")
            counts["boundary_fixed"]+=int(k in old[0]-new[0] and u.tp>t.tp)
            counts["boundary_new"]+=int(k in new[0]-old[0] and t.tp>u.tp)
        for old_run,new_run,removed,label in ((r,s,old[1]-new[1],"role_fixed"),(s,r,new[1]-old[1],"role_new")):
            for src,dst,text in removed:
                if any(matches(new_run,dst,text,v) for v in values((new_run.inference.prediction or {}).get(dst,[]))) and new_run.normalised.slots[dst].tp>old_run.normalised.slots[dst].tp:
                    counts[label]+=1
        row=r.record
        examples.setdefault((status,row["language"]),[key,row["message"],row["to_extract"],row["expected"],
             words(audit[key]["builtin"]),words(audit[key]["stanza"]),r.inference.prediction,s.inference.prediction,
             ", ".join(reasons) or "Different raw output with unchanged counts"])
    return counts,examples


def verify(folder,rows,audit,kind,pick,c):
    results=replay(folder,rows)
    assert build_report(list(results.values()))==read(folder/"report.json")
    assert len(results)==len(load_dataset(folder/"predictions.jsonl"))
    native=load_dataset(folder/"native.jsonl")
    checks=Counter()
    for (key,r),trace in zip(results.items(),native,strict=True):
        x=build_input(r.record)
        assert tuple(trace["key"])==key and trace["offset"]==0
        assert list(trace["labels"].items())==list(mapping(x,c).items())
        assert trace["encoded"]==audit[key][kind]["lengths"][pick],(key,trace["encoded"])
        for e in trace["native"]:
            a,b=e["start"],e["end"]
            checks["native"]+=1
            if a is None or b is None or not 0<=a<b<=len(x.message):
                checks["invalid"]+=1
                assert r.inference.prediction is None
            elif x.message[a:b]!=e["text"]:
                checks["mismatch"]+=1
        if r.inference.prediction is not None:
            assert trace["kept"]==trace["native"]
            assert GLiNERModel.format_spans(x,trace["labels"],trace["kept"])==r.inference.prediction
    return results,checks


def timing(times):
    v=sorted(times)
    return dict(n=len(v),mean=mean(v),median=median(v),p95=v[ceil(.95*len(v))-1],
                p99=v[ceil(.99*len(v))-1],per_second=1000/mean(v))


def matrix(lines,keys):
    return table(keys,[[round(r[k],4) if isinstance(r[k],float) else r[k] for k in keys] for r in lines])


def plot(name,summary,key,title):
    rows=[r for r in summary if r["part"]=="test"]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="385" font-family="system-ui" font-size="15">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="25" y="35" font-size="21">{title}</text>']
    for i,r in enumerate(rows):
        y=60+48*i
        v=r[key]*(100 if key=="micro_f1" else 1)
        w=485*v/(100 if key=="micro_f1" else max(m[key] for m in rows))
        color=("#31578d","#04796e")[i%2]
        svg.append(f'<text x="25" y="{y+20}">{r["pick"]} · {r["kind"]}</text>'
                   f'<rect x="185" y="{y}" width="{w}" height="28" rx="3" fill="{color}"/>'
                   f'<text x="{195+w}" y="{y+20}">{v:.2f}</text>')
    (OUT/name).write_text("\n".join(svg+["</svg>"]))


def main():
    tokens()
    rows=data()
    owners={k:g for g,keys in conversation_groups(rows).items() for k in keys}
    audit={tuple(r["key"]):r for r in read(OUT/"audit.json")}
    summary,ci,caps,paired,examples,profiles=[],[],[],[],[],[]
    for kind in KINDS:
        for repeat in ("","-repeat"):
            p=read(OUT/(kind+repeat)/"profile.json")
            profiles.append(dict(kind=kind+repeat,init_s=p["init_seconds"],ready_s=p["ready_seconds"],
                load_s=p["loading_seconds"],total_s=p["ready_seconds"]+p["loading_seconds"],
                peak_MiB=p["peak_bytes"]/2**20,splitter_MiB=p["splitter_rss_delta"]/2**20,
                **timing(p["token_ms"])))
    for part in ("dev","test"):
        for pick,c in frozen().items():
            pair=[]
            groups=[]
            for kind in KINDS:
                folder=OUT/kind/part/c.name()
                result,checks=verify(folder,rows,audit,kind,pick,c)
                calls=list(result.values())
                if part=="test":
                    second,_=verify(OUT/(kind+"-repeat")/part/c.name(),rows,audit,kind,pick,c)
                    assert all(second[k].inference.prediction==r.inference.prediction for k,r in result.items())
                    calls.extend(second.values())
                if kind=="builtin":
                    saved,_=verify(OLD/part/c.name(),rows,audit,kind,pick,c)
                    assert all(saved[k].inference.prediction==r.inference.prediction for k,r in result.items())
                    result=saved
                pair.append(result)
                obs,slots=observations(result,categories)
                groups.append(obs)
                for g in CAPS:
                    m=metrics(obs[g],g in slots) if g in obs else dict(turns=0,gold=0,slots=0)
                    caps.append(dict(part=part,pick=pick,kind=kind,group=g,**m))
                m=aggregate_metrics(r.normalised for r in result.values())
                strict=aggregate_metrics(r.strict for r in result.values())
                exact=m["exact_sample_count"]-m["correct_empty_sample_count"]
                nonempty=len(result)-m["expected_empty_sample_count"]
                summary.append(dict(part=part,pick=pick,kind=kind,**m,nonempty=nonempty,exact_count=exact,
                     exact_nonempty=exact/nonempty,false_empty_den=sum(not r.normalised.failed and not r.normalised.expected_empty for r in result.values()),
                     **{"strict_"+k:strict[k] for k in ("tp","fp","fn","micro_precision","micro_recall","micro_f1")},
                     **timing([r.inference.latency_ms for r in calls if not r.normalised.failed]),
                     native=checks["native"],invalid=checks["invalid"],mismatch=checks["mismatch"]))
            ci.extend(dict(part=part,pick=pick,**item) for item in intervals(groups,owners))
            counts,eg=differences(*pair,audit)
            paired.append(dict(part=part,pick=pick,**{k:counts[k] for k in (
                "identical","different","different_words","same_words","both","builtin_only","stanza_only","neither",
                "tp_added","tp_lost","fp_added","fp_lost","boundary_fixed","boundary_new","role_fixed","role_new")}))
            examples.extend([[part,pick,*v] for v in eg.values()])
    for name,items in [("summary",summary),("bootstrap",ci),("capabilities",caps),("paired",paired),("profiles",profiles)]:
        write_csv(name+".csv",items,OUT)
    plot("accuracy.svg",summary,"micro_f1","Held-out normalised Micro F1 (%)")
    plot("latency.svg",summary,"mean","Held-out mean CPU latency (ms)")
    keys=["part","pick","kind"]
    blocks=["# Controlled comparison","Rates in the first two tables are fractions. Summary CSV includes every numerator and denominator. Strict and normalised precision divide TP by TP + FP, recall by TP + FN and F1 divides twice TP by twice TP + FP + FN.",
            matrix(summary,keys+["strict_tp","strict_fp","strict_fn","strict_micro_precision","strict_micro_recall","strict_micro_f1","tp","fp","fn","micro_precision","micro_recall","micro_f1"]),
            matrix(summary,keys+["exact_slot_accuracy","sample_exact_match_accuracy","exact_nonempty","missing_slot_rate","incorrect_value_rate","absent_slot_fpr","correct_empty_prediction_rate","false_empty_prediction_rate","inference_failure_rate"]),
            table(keys+["Slot","Turn","Nonempty","Missing","Wrong","FP absent","Correct empty","False empty","Failed"],
                [[r[k] for k in keys]+[str(r[a])+"/"+str(r[b]) for a,b in [
                    ("exact_slot_count","expected_slot_count"),("exact_sample_count","sample_count"),("exact_count","nonempty"),
                    ("missing_slot_count","expected_slot_count"),("incorrect_slot_count","expected_slot_count"),
                    ("unexpected_slot_count","observed_absent_slot_count"),("correct_empty_sample_count","expected_empty_sample_count"),
                    ("false_empty_sample_count","false_empty_den"),("inference_failure_count","sample_count")]] for r in summary]),
            "## Paired predictions",matrix(paired,list(paired[0])),
            "Correctness is normalised turn exactness. Gains and losses count within-slot changes in TP and FP with multiplicity. Boundary candidates require an incorrect replacement with literal containment and a corresponding TP change. Role candidates require an unmatched value in another slot and a matching recovery in the intended slot. These are diagnostic proxies. No prediction is edited.",
            "## Capability F1 (%)","URL and email use maps_link and email_address tagged turns. Money uses list of money figures. Arabic names and locations are populated slots containing Arabic letters. Dashes indicate unavailable metrics.",
            table(["Part","Pick","Group","Turns","Slots","Gold","Built-in","Stanza","Change pp"],
                  [[a["part"],a["pick"],a["group"],a["turns"],a["slots"],a["gold"],pct(a.get("micro_f1")),pct(b.get("micro_f1")),
                    pct(b["micro_f1"]-a["micro_f1"]) if None not in (a.get("micro_f1"),b.get("micro_f1")) else "—"]
                   for i in range(0,len(caps),2*len(CAPS)) for a,b in zip(caps[i:i+len(CAPS)],caps[i+len(CAPS):i+2*len(CAPS)])]),
            "## Exploratory intervals","Stanza minus built-in. Fraction units. Each paired bootstrap uses 5,000 seed-42 draws of whole contributing clusters, pooled counts and percentile intervals. For exact nonempty and FPR the denominators are eligible turns and observed absent slots. The turns and gold columns describe the input population. No multiple-comparison adjustment.",
            matrix(ci,list(ci[0])),"## Local examples","Observed per-slot count changes accompany the raw outputs. An association with a word split does not establish why a model score changed.",
            table(["Part","Pick","ID","Message","Requested","Expected","Built-in words","Stanza words","Built-in","Stanza","Change"],examples)]
    doc("comparison.md",blocks)
    doc("efficiency.md",["# CPU measurements","Independent processes ran built-in, Stanza, Stanza, built-in. All ran ten common warm-up calls. The first pair ran both partitions and the reverse pair repeated test only. Test statistics pool both passes. Successful calls include tokenisation, model inference, decoding and output formatting. Empty schemas return directly. Predicted throughput is 1,000 divided by mean latency in milliseconds.",
        "## Startup and standalone splitting","Init covers construction including English for Stanza. Ready includes preloading all detector-selected resources. Total covers ready plus model loading, excluding warm-up. Splitter RSS growth includes Python imports and pipeline objects. Peak is whole-process high-water memory. Each standalone pass times 390 native calls after inference. Latencies in ms, nearest-rank percentiles.",
        matrix(profiles,list(profiles[0])),"## End-to-end latency",matrix(summary,keys+["n","mean","median","p95","p99","per_second"]),
        table(["Part","Pick","Extra ms","Change %"],[[a["part"],a["pick"],round(b["mean"]-a["mean"],2),pct(b["mean"]/a["mean"]-1)] for a,b in zip(summary[::2],summary[1::2])])])



def alternating():
    with (OUT/"alternating.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2*2*117*3
    stats=[]
    for pick in frozen():
        items=[r for r in rows if r["pick"]==pick]
        for kind in KINDS:
            matched=[float(r["latency_ms"]) for a,b in zip(items[::2],items[1::2],strict=True)
                     if a["failed"]==b["failed"]=="False" for r in (a,b) if r["kind"]==kind]
            stats.append(dict(part="test",pick=pick,kind=kind,**timing(matched)))
    write_csv("matched_latency.csv",stats,OUT)
    plot("matched_latency.svg",stats,"mean","Mean CPU latency, alternating paired calls (ms)")
    with (OUT/"efficiency.md").open("a") as f:
        print("\n## Within-process timing check\n",file=f)
        print("One loaded checkpoint, two warmed splitters. Two passes over all test turns per configuration, reversing call order each turn and again on the second pass. Both predictions had to reproduce the first run. Only pairs where both succeeded enter this table. All attempts are retained in alternating.csv. Use these numbers for the latency difference because whole-process runs had variable tails.\n",file=f)
        print(matrix(stats,list(stats[0])),file=f)
        print("\n"+table(["Pick","Extra ms","Change %"],[[a["pick"],round(b["mean"]-a["mean"],2),pct(b["mean"]/a["mean"]-1)] for a,b in zip(stats[::2],stats[1::2])]),file=f)


if __name__=="__main__":
    main()
    if (OUT/"alternating.csv").exists():
        alternating()
