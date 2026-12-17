"""Regenerate study tables, plots and paired estimates without model inference."""
from collections import Counter
from math import ceil
from statistics import mean, median

from experiments.diagnostics import values, assignments
from experiments.gliner2_report import write_csv, OLD
from experiments.gliner_x_profile import OUT
from experiments.gliner_x_verify import verify_selection, verify_runs
from experiments.paired import compare, replay, observations, metrics
from experiments.partition import data
from experiments.runner import Config
from experiments.saudi_report import GROUPS, KINDS, AR, categories, group_table
from experiments.saudi_study import OUT as SAUDI, PARENT, Settings
from experiments.tables import read, flat, table, pct, chart, CORE, core

ROOTS = {"v2.1":OLD,"Multi":PARENT,"Saudi":SAUDI,"X":OUT}
TARGETS = GROUPS+["free text","shared type"]
CAPS = TARGETS+["multiple","multi people","multi locations","multi money","multiple floor areas",
               "repeated gold string","repeated mention","short","medium","long","distractor",
               "overlap","empty","history","chained","standalone"]


def slices(r):
    yield from categories(r)
    for k,v in r.record["expected"].items():
        vals = values(v)
        if len(vals)>1:
            label = {"people":"multi people","places":"multi locations","figures":"multi money"}.get(k)
            if label:
                yield label,[k]
        if any(r.record["message"].count(w)>1 for w in vals):
            yield "repeated mention",[k]


def breakdown(run):
    obs,slots = observations(run,slices)
    return {k:metrics(v,k in slots) for k,v in obs.items()}


def document(name,blocks):
    (OUT/name).write_text("\n\n".join(blocks)+"\n",encoding="utf8")


def fraction(m):
    return f'{m["unexpected_slot_count"]}/{m["observed_absent_slot_count"]} ({pct(m["absent_slot_fpr"])})'


def development(rows):
    verify_selection()
    stages = read(OUT/"stages.json")
    summaries,types,diagnostics,pairs,points,all_groups = [],[],[],[],[],[]
    dev,reports = {},{}
    for stats,roles,run in verify_runs(rows):
        part,name = stats["part"],stats["run"]
        folder = OUT/part/name
        report = read(folder/"report.json")
        info = read(folder/"config.json")
        groups = breakdown(run)
        key = dict(part=part,run=name)
        all_groups.extend(dict(**key,group=g,**m) for g,m in groups.items())
        summaries.append(dict(**key,**flat(report["overall"]),exact_nonempty=groups["all"]["exact_nonempty"],
                              runtime=info["runtime_seconds"]))
        for level in ("input_type","slot_name"):
            for field,m in report["breakdowns"][level].items():
                scores = flat(m)
                types.append(dict(**key,level=level,field=field,slots=m["slot_count"],
                                  gold=scores["tp"]+scores["fn"],**scores))
        diagnostics.append(stats)
        for p,counts in roles.items():
            pairs.append(dict(**key,pair="/".join(p),**{k:counts[k] for k in ("requested","wrong","unexpected","same")}))
        if part=="dev":
            dev[name]=groups
            reports[name]=report["overall"]
            if name in stages["threshold"]:
                for g in GROUPS:
                    points.append(dict(run=name,threshold=info["threshold"],group=g,**groups[g]))
    for name,items in [("summary",summaries),("types",types),("native",diagnostics),("roles",pairs),
                       ("thresholds",points),("slices",all_groups)]:
        write_csv(name+".csv",items,OUT)
    for filename,head,x,y in [("threshold","F1 by threshold","threshold","micro_f1"),
                               ("pr","Precision by recall","micro_recall","micro_precision"),
                               ("fpr","Absent-slot FPR by threshold","threshold","absent_slot_fpr")]:
        for i,subset in enumerate((GROUPS[:1]+GROUPS[4:],GROUPS[1:4])):
            series = {g:[m for m in points if m["group"]==g and m[x] is not None and m[y] is not None] for g in subset}
            chart(filename+str(i),head+" (%)",series,x,y,directory=OUT)
    matched={}
    for name in stages["matched"]:
        matched["v2.1 "+name]=breakdown(replay(OLD/"dev"/name,rows))
        matched["X "+name]=dev[name]
    blocks=["# Development evidence","All percentages use normalised scoring unless marked strict. Times are milliseconds.",
            "## Controlled comparison",group_table(matched,GROUPS)]
    for g in GROUPS:
        subset=[m for m in points if m["group"]==g]
        blocks.extend(["## Thresholds for "+g,
            table(["Threshold","Gold","TP","FP","FN","P","R","F1","Exact nonempty","FPR","Mean","P95"],
                [[m["threshold"],m["gold"],m["tp"],m["fp"],m["fn"],
                  *[pct(m[k]) for k in ("micro_precision","micro_recall","micro_f1","exact_nonempty")],
                  fraction(m),round(m["mean_ms"],2),round(m["p95_ms"],2)] for m in subset])])
    for stage,names in stages.items():
        if stage=="matched":
            continue
        blocks.extend(["## "+stage.capitalize(),table(["Run"]+CORE,[[n,*core(reports[n])] for n in names])])
        if stage in ("context","language","labels"):
            keys = KINDS if stage=="context" else list(dict.fromkeys(GROUPS+AR)) if stage=="language" else CAPS[:10]
            blocks.append(group_table({n:dev[n] for n in names},keys))
        if stage=="labels":
            weak=["title","text","recurrence","count","list<person>","list<location>","time_range",
                  "person_role","job_action","profile_field"]
            blocks.append(group_table({n:dev[n] for n in names},
                                      ["type "+k for k in weak]+["field "+k for k in ("content","query","notes","change")]))
        if stage=="decoder":
            keys=["same","nested","crossing","duplicates","repeat","wrong"]
            blocks.append(table(["Decoder"]+keys,[[s["run"]]+[s.get(k,0) for k in keys]
                              for s in diagnostics if s["part"]=="dev" and s["run"] in names]))
            blocks.append(table(["Run","Pair","Turns","Wrong","Unexpected","Same span"],
                         [[p[k] for k in ("run","pair","requested","wrong","unexpected","same")]
                          for p in pairs if p["part"]=="dev" and p["run"] in names]))
    blocks+=["## Coverage checks",table(["Run","Max encoded","Max words","Labels","Unknown","Outside","Crossing","Filter differences"],
            [[s.get(k,0) for k in ("run","max_encoded","max_words","max_labels","unknown","outside","cross_boundary","threshold_mismatch")]
             for s in diagnostics]),
             "Outside counts native predictions wholly outside the message, including context headers. Crossing counts candidates intersecting its boundary. Neither is retained. Wrong counts possible assignments matching another slot only. Same and nested count pairs. Repeat counts excess same-slot strings at different offsets.",
             "See [types](types.csv) for each schema field and type, [thresholds](thresholds.csv) for all six populations, [slices](slices.csv) for every measured capability and [roles](roles.csv) for pair counts."]
    document("evidence.md",blocks)


def errors(run):
    counts=Counter()
    examples={}
    for key,r in run.items():
        row=r.record
        pred=r.inference.prediction or {}
        shared=Counter(row["input_types"].values())
        counts["role"]+=sum(shared[row["input_types"][k]]>1 for k,j,v in assignments(r))
        for k,s in r.normalised.slots.items():
            if row["input_types"].get(k) not in {"text","title"}:
                continue
            gold=values(row["expected"].get(k,[]))
            actual=values(pred.get(k,[]))
            boundary=s.fp and s.fn and any(a!=b and (a in b or b in a) for a in actual for b in gold)
            if boundary:
                counts["boundary"]+=1
            if not actual:
                counts["missing"]+=len(gold)
            if gold:
                examples.setdefault("boundary" if boundary else s.status,["/".join(key),k,gold,actual])
    return counts,examples


def comparison(rows):
    runs,stats,summary,details,bootstrap,examples,errors_by_run={},{},[],[],[],[],[]
    for model,root in ROOTS.items():
        frozen=read(root/"frozen.json")
        for pick in ("best","low"):
            if pick not in frozen:
                continue
            c=(Config if root in (OLD,OUT) else Settings)(**frozen[pick])
            folder=root/"test"/c.name()
            name=model+" "+pick
            run=runs[name]=replay(folder,rows)
            groups=stats[name]=breakdown(run)
            m=groups["all"]
            assert (groups["free text"]["gold"],groups["shared type"]["turns"],
                    groups["shared type"]["slots"],groups["shared type"]["gold"])==(51,30,93,28)
            times=sorted(r.inference.latency_ms for r in run.values() if not r.normalised.failed)
            info=read(folder/"config.json")
            prof=read(OUT/(info["model"].split("/")[-1]+".json"))
            assert info["revision"]==prof["revision"]
            summary.append(dict(name=name,config=c.name(),**m,p99_ms=times[ceil(.99*len(times))-1],
                        samples_per_second=1000/mean(times),loading_seconds=prof["loading_seconds"],
                        peak_GiB=prof["peak_bytes"]/2**30,**{g:groups[g]["micro_f1"] for g in TARGETS[1:]}))
            details.extend(dict(name=name,group=g,**v) for g,v in groups.items())
            counts,eg=errors(run)
            f=groups["free text"]
            errors_by_run.append([name,*[f[k] for k in ("tp","fp","fn")],
                            *[pct(f[k]) for k in ("micro_precision","micro_recall","micro_f1","exact_slot_accuracy")],
                            counts["missing"],counts["boundary"],counts["role"]])
            examples.extend([[name,label,*line] for label,line in eg.items()])
    for pick in ("best","low"):
        if "X "+pick not in runs:
            continue
        for model in ("v2.1","Multi","Saudi"):
            estimates=compare(runs[model+" "+pick],runs["X "+pick],rows)
            for g in TARGETS:
                a,b,n,lo,hi=estimates[g]
                bootstrap.append(dict(selection=pick,reference=model,group=g,turns=a["turns"],gold=a["gold"],
                                      clusters=n,reference_f1=a["micro_f1"],x_f1=b["micro_f1"],
                                      delta=b["micro_f1"]-a["micro_f1"],low=lo,high=hi))
    write_csv("bootstrap.csv",bootstrap,OUT)
    write_csv("comparison.csv",summary,OUT)
    write_csv("capabilities.csv",details,OUT)
    blocks=["# Held-out comparison","Percentages use normalised scoring except strict P/R/F1. Latencies use independent calls in milliseconds. See [numeric data](comparison.csv) and [all supported slices](capabilities.csv)."]
    for keys in [("strict_precision","strict_recall","strict_f1","micro_precision","micro_recall","micro_f1"),
                 ("sample_exact_match_accuracy","exact_nonempty","exact_slot_accuracy","absent_slot_fpr","false_empty_prediction_rate","correct_empty_prediction_rate"),
                 ("missing_slot_rate","incorrect_value_rate","inference_failure_rate"),TARGETS[1:]]:
        blocks.append(table(["Run",*keys],[[m["name"],*[pct(m[k]) for k in keys]] for m in summary]))
    keys = ["mean_ms","median_ms","p95_ms","p99_ms","samples_per_second","loading_seconds","peak_GiB"]
    blocks.append(table(["Run"]+keys,[[m["name"],*[round(m[k],2) for k in keys]] for m in summary]))
    blocks+=["## Absent-slot false positives","Each cell gives unexpected / observed absent slots and percent. Pass means at most 5% on that population.",
             table(["Run",*GROUPS],[[name,*[fraction(groups[g])+(" pass" if groups[g]["absent_slot_fpr"]<=.05 else " fail") for g in GROUPS]] for name,groups in stats.items()]),
             "## Free text and role errors","Missing counts gold values in wholly omitted free-text slots. Boundary counts free-text slots with FP and FN and a literal containment difference. Role counts possible wrong assignments in shared-type destinations. These diagnostics never change matching.",
             table(["Run","TP","FP","FN","P","R","F1","Exact slot","Missing","Boundary","Role"],errors_by_run),
             table(["Run","Status","Turn","Slot","Gold","Predicted"],examples),
             "## Capabilities",group_table(stats,list(dict.fromkeys(CAPS+AR))),
             "## Paired differences","X minus reference in percentage points. Each row uses 5,000 seed-42 paired draws of complete conversation and duplicate groups, pooling counts before recomputing F1. Subgroups and low-FPR comparisons are exploratory. Intervals are unadjusted.",
             table(["Selection","Reference","Slice","Turns","Gold","Groups","Delta","Lower","Upper"],
                   [[b[k] for k in ("selection","reference","group","turns","gold","clusters")]+
                    [pct(b[k]) for k in ("delta","low","high")] for b in bootstrap])]
    document("comparison.md",blocks)
    return summary


def efficiency(summary):
    profiles=[]
    for model,root in ROOTS.items():
        settings=read(root/"frozen.json")["best"]
        c=(Config if root in (OLD,OUT) else Settings)(**settings)
        info=read(root/"test"/c.name()/"config.json")
        p=read(OUT/(info["model"].split("/")[-1]+".json"))
        times=sorted(p["dev_ms"])
        profiles.append(dict(name=model,model=p["model"],revision=p["revision"],parameters=p["parameters"],
                    bytes=p["weight_bytes"],load_s=round(p["loading_seconds"],3),
                    before_GiB=round(p["rss_before"]/2**30,3),loaded_GiB=round(p["rss_loaded"]/2**30,3),
                    peak_GiB=round(p["peak_bytes"]/2**30,3),warm_mean=round(mean(p["warmup_ms"]),2),
                    mean=round(mean(times),2),median=round(median(times),2),p95=round(times[37],2),
                    p99=round(times[-1],2),samples_s=round(1000/mean(times),2)))
    write_csv("efficiency.csv",profiles,OUT)
    def grid(fields):
        return table(fields,[[r[k] for k in fields] for r in profiles])
    document("efficiency.md",["# CPU efficiency",
        "Apple M5, 16 GiB unified memory. "+p["platform"]+", Python "+p["python"]+
        ". Four intra-op threads, "+str(p["interop"])+" inter-op, seed 42, batch one, FP32, CPU only.",
        grid(["model","revision","parameters","bytes"]),
        grid(["name","load_s","before_GiB","loaded_GiB","peak_GiB","warm_mean"]),
        "Each checkpoint ran alone in its own process. Load time covers local adapter construction after imports. RSS snapshots include runtime overhead. Peak is the process high-water mark including loading, and for X also the full study. Mapped pages and the OS page cache affect these readings. Loaded RSS is not a model-size estimate.",
        "Warm mean covers ten calls on the common synthetic turn. The following separate probe uses the first 40 development turns in dataset order at each best configuration. X was already warm after the study. Other probes followed warm-up directly. Use [held-out timings](comparison.md) for steady-state comparisons on all 117 turns.",
        grid(["name","mean","median","p95","p99","samples_s"]),
        "Times in ms except load_s. The timed call includes label generation, context, tokenisation, forward, decoding and output formatting. Scoring and disk writes are excluded. Nearest-rank percentiles and serial reciprocal-mean throughput. Empty schemas can return immediately. No latency comes from replay. Background system load and run order can affect measurements.",
        "Packages used were "+", ".join(k+" "+v for k,v in p["packages"].items())+".",
        "The FP32 file contains 864,609,792 scalars. The shared and encoder token tables have identical SHA-256 hashes and each holds 250,102 × 1,024 elements. Counting tied parameters once yields 608,505,344, or 2,434,021,376 bytes of FP32 parameters."])
    for key,label in [("mean_ms","Mean CPU latency (ms)"),("peak_GiB","Process peak (GiB)"),("absent_slot_fpr","Absent-slot FPR (%)")]:
        factor=100 if key=="absent_slot_fpr" else 1
        xmax=max(m[key]*factor for m in summary)*1.12
        svg=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="460" font-family="system-ui" font-size="14">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="55" y="30" font-size="19">Held-out normalised F1 (%) vs {label}</text>',
             '<text x="55" y="56">Filled = best F1 · Open = low FPR</text>']
        for i in range(6):
            x=60+140*i
            y=375-58*i
            svg.append(f'<path d="M{x} 85V375 M60 {y}H760" stroke="#d8dfe6"/>'
                       f'<text x="{x}" y="399">{xmax*i/5:.1f}</text><text x="25" y="{y+5}">{35+i*7}</text>')
        for i,(model,color) in enumerate(zip(ROOTS,["#334b92","#038477","#b84f13","#9a328c"])):
            svg.append(f'<text x="{90+170*i}" y="438" fill="{color}">{model}</text>')
            for m in summary:
                if m["name"].split()[0]!=model:
                    continue
                x=60+700*m[key]*factor/xmax
                y=375-290*(m["micro_f1"]-.35)/.35
                fill=color if m["name"].endswith("best") else "white"
                svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{fill}" stroke="{color}" stroke-width="3"><title>{m["name"]} {pct(m["micro_f1"])}%</title></circle>')
        (OUT/(key+".svg")).write_text("\n".join(svg+["</svg>"]))


if __name__=="__main__":
    rows=data()
    development(rows)
    efficiency(comparison(rows))
