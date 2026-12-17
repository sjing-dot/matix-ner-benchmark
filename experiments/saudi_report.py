"""Offline evidence for the Saudi study. Only reporting code reads annotations."""
from collections import Counter
from dataclasses import replace
import json
import unicodedata

from evaluation.evaluator import load_dataset
from experiments.diagnostics import assignments, values
from experiments.gliner2_report import (MAIN, OLD, TARGETS, delta, export_measurements,
                                        overview, write_csv)
from experiments.labels import arabic
from experiments.paired import compare, groups, metrics, observations, replay
from experiments.partition import data
from experiments.runner import Config, rank
from experiments.saudi_study import GRID, OUT, PARENT, Settings
from experiments.tables import CORE, chart, core, flat, pct, read, table

GROUPS = ["all","en","ar","mixed","personal","site"]
AR = ["names","locations","Site cities","districts","business","dates","times","durations",
      "digits","SAR","measurements","clitic","mixed","Latin in Arabic","Arabic in Latin"]
KINDS = ["history","fresh","chained","standalone","correction","addition","removal","follow_up","reference"]


def latin(s):
    return any(c.isalpha() and "LATIN" in unicodedata.name(c,"") for c in s)


def categories(r):
    yield from groups(r)
    row = r.record
    tags = row["tags"]
    if "clitic" in tags:
        yield "clitic",None
    for k,v in row["expected"].items():
        text = " ".join(values(v))
        if r.sample_id[0]=="site":
            if k=="city":
                yield "Site cities",[k]
            if k in ("place","places") and any("district" in t for t in tags):
                yield "districts",[k]
            if k=="figures" and any(isinstance(f,dict) and f.get("currency")=="SAR"
                                    for f in row.get("expected_resolved",{}).get(k,[]) or []):
                yield "SAR",[k]
        t = row["input_types"][k]
        if arabic(text):
            for name,types in [("business",{"category"}),("dates",{"date","due","datetime"}),
                               ("times",{"time","time_range"}),("durations",{"duration"}),
                               ("measurements",{"distance","area_m2"})]:
                if t in types:
                    yield name,[k]
        if row["language"]=="mixed":
            msg = row["message"]
            if sum(arabic(c) for c in msg) > sum(latin(c) for c in msg):
                if latin(text):
                    yield "Latin in Arabic",[k]
            elif arabic(text):
                yield "Arabic in Latin",[k]


def breakdown(run):
    obs,slots = observations(run,categories)
    return {k:metrics(v,k in slots) for k,v in obs.items()}


def group_table(datasets,keys):
    lines=[]
    for label,stats in datasets.items():
        for k in keys:
            m=stats.get(k)
            if m is None:
                lines.append([label,k,0,0,0]+["—"]*6)
                continue
            lines.append([label,k,m["turns"],m["slots"],m["gold"],
                          *[pct(m.get(s)) for s in ("micro_precision","micro_recall","micro_f1",
                            "exact_slot_accuracy","sample_exact_match_accuracy","absent_slot_fpr")]])
    return table(["Run","Group","Turns","Slots","Gold","P","R","F1","Slot","Sample","FPR"],lines)


def document(filename,blocks):
    (OUT/filename).write_text("\n\n".join(blocks)+"\n",encoding="utf8")


def sweep():
    stages=read(OUT/"stages.json")
    base=Settings(**stages["seed"])
    output=[]
    lines=[]
    for group in GROUPS:
        scores={}
        for t in GRID:
            c=replace(base,threshold=t)
            r=read(OUT/"dev"/c.name()/"report.json")
            section="dataset" if group in ("personal","site") else "language"
            s=r["overall"] if group=="all" else r["breakdowns"][section][group]
            scores[t]=s
            output.append(dict(group=group,threshold=t,**flat(s)))
        for cap in (1,.05):
            allowed=[t for t in scores if scores[t]["normalised"]["absent_slot_fpr"]<=cap]
            if allowed:
                t=max(allowed,key=lambda t:rank(scores[t]))
                lines.append([group,cap,t,*core(scores[t])])
            else:
                lines.append([group,cap,"none"]+["—"]*len(CORE))
    write_csv("thresholds.csv",output,OUT)
    for name,keys in [("overall",["all"]),("languages",["en","ar","mixed"]),("datasets",["personal","site"])]:
        series={k:[r for r in output if r["group"]==k] for k in keys}
        for short,title,x,y in [("pr","Precision (%) by recall (%)","micro_recall","micro_precision"),
                                ("f1","Normalised F1 (%) by threshold (%)","threshold","micro_f1"),
                                ("fpr","Absent-slot FPR (%) by threshold (%)","threshold","absent_slot_fpr")]:
            chart(short+"_"+name,title,series,x,y,directory=OUT)
    return table(["Group","FPR cap","Threshold"]+CORE,lines)


def development(rows,runs):
    datasets={}
    reference=read(PARENT/"frozen.json")
    for k,v in reference.items():
        c=Settings(**v)
        for root in (PARENT,OUT):
            datasets[root.name+" "+k]=breakdown(replay(root/"dev"/c.name(),rows))
    all_dev={}
    for entry in runs:
        if entry["part"]=="dev":
            folder=OUT/"dev"/entry["run"]
            all_dev[entry["run"]]=breakdown(replay(folder,rows))
    write_csv("slices.csv",[dict(run=name,group=g,**m) for name,by in all_dev.items()
                            for g,m in by.items()],OUT)
    context={k:v for k,v in all_dev.items() if any("_"+h+"_" in k for h in ("aware","append","prepend"))}
    for k in list(context):
        for h in ("aware","append","prepend"):
            off=k.replace("_"+h+"_","_off_")
            if off in all_dev:
                context[off]=all_dev[off]
    languages={k:v for k,v in all_dev.items() if k.endswith("flat_0.50") and "_off_" in k}
    prep={k:v for k,v in all_dev.items() if k.endswith(("_digits","_card"))}
    peak=Settings(**read(OUT/"stages.json")["peak"]).name()
    prep[peak]=all_dev[peak]
    document("evidence.md",["# Development evidence","## Direct checkpoint comparison",
             group_table(datasets,GROUPS),"## Label language and mode",group_table(languages,GROUPS),
             "## Threshold optima",sweep(),"## Preprocessing",group_table(prep,GROUPS),
             "## History",group_table(context,KINDS),"## All configurations",
             table(["Config"]+CORE,[[k,*core(overview(OUT/"dev"/k))] for k in all_dev])])


def leaderboard(entries):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="550">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="system-ui" fill="#152642" font-size="15">',
         '<text x="18" y="30" font-size="20">Held-out normalised Micro F1 (%) · development winners</text>']
    for i,(label,stats) in enumerate(entries.items()):
        colour=["#26578c","#147667","#b85c18"][i]
        svg.append(f'<text x="{175+205*i}" y="64" fill="{colour}">{label}</text>')
        for j,g in enumerate(GROUPS):
            y=82+76*j+i*21
            v=stats[g]["micro_f1"]*100
            if not i:
                svg.append(f'<text x="18" y="{y+30}">{g}</text>')
            svg.append(f'<rect x="120" y="{y}" width="{v*7}" height="17" fill="{colour}"/>'
                       f'<text x="{126+v*7}" y="{y+14}">{v:.2f}</text>')
    (OUT/"models.svg").write_text("".join(svg)+"</g></svg>")


def error_counts(run):
    counts=Counter()
    examples={}
    for key,r in run.items():
        row=r.record
        if row["language"] not in ("ar","mixed"):
            continue
        output=r.inference.prediction or {}
        counts["role candidates"]+=len(list(assignments(r)))
        for k,s in r.normalised.slots.items():
            counts[s.status]+=1
            if s.status in ("missing","unexpected","incorrect","unrequested"):
                examples.setdefault(s.status,r)
            pred=values(output.get(k,[]))
            gold=values(row["expected"].get(k,[]))
            counts["repeated strings"]+=len(pred)-len(set(pred))
            if s.fp and s.fn:
                if any(a!=b and (a in b or b in a) for a in pred for b in gold):
                    counts["boundary candidates"]+=1
                    examples.setdefault("boundary",r)
                if (arabic(" ".join(gold)) and not arabic(" ".join(pred)) and latin(" ".join(pred))
                        or latin(" ".join(gold)) and not latin(" ".join(pred)) and arabic(" ".join(pred))):
                    counts["script mismatch"]+=1
                    examples.setdefault("script mismatch",r)
        if r.normalised.exact_match and row["expected"]:
            examples.setdefault("exact "+row["language"],r)
        if list(assignments(r)):
            examples.setdefault("role",r)
    return counts,examples


def arabic_report(runs,stats):
    lines=[]
    examples=[]
    keys=["missing","boundary candidates","role candidates","script mismatch","repeated strings",
          "unexpected","unrequested","incorrect"]
    for label,run in runs.items():
        counts,cases=error_counts(run)
        lines.append([label,*[counts[k] for k in keys]])
        for case,r in cases.items():
            examples.append([label,case,"/".join(r.sample_id),r.record["message"],
                json.dumps(r.record["expected"],ensure_ascii=False),
                json.dumps(r.inference.prediction,ensure_ascii=False)])
    document("arabic_analysis.md",["# Arabic and mixed-language evidence",
        "The data identify language, without a verified dialect stratum. No dialect-level estimates are possible. "
        "Names and locations are populated person or location slots with Arabic letters. Person slots may contain relationships. "
        "Site cities use the Saudi Site domain. Districts use district-tagged Site location slots as a neighbourhood proxy. "
        "Business, temporal, measurement and distance groups require Arabic letters in a gold value. SAR uses the annotated currency. "
        "Digit and clitic groups score whole turns with Arabic-script digits or the clitic tag. "
        "Embedded groups use the minority script in gold spans on mixed turns, with Latin winning message-letter ties. "
        "This measures script, which can include loanwords and brands. Categories overlap.",
        group_table(stats,AR),
        "## Errors on Arabic and mixed turns",
        "Missing, unexpected (filled absent), unrequested and incorrect count slots. Boundary means a literal containment "
        "among replacements. Role candidates are unmatched values that fit another slot. Script mismatches flag replacements "
        "with a different script. None proves the cause. Repeated strings count additional occurrences in one slot, "
        "including legitimate repeats. Exact duplicate offsets are counted separately in native_counts.csv.",
        table(["Run",*keys],lines),table(["Run","Category","Turn","Message","Expected","Predicted"],examples)])


def comparisons(rows):
    runs={}
    stats={}
    configs={}
    for model,root,cls in [("2.1",OLD,Config),("Multi",PARENT,Settings),("Saudi",OUT,Settings)]:
        for role,v in read(root/"frozen.json").items():
            c=cls(**v)
            path=root/"test"/c.name()
            label=model+" "+role
            runs[label]=replay(path,rows)
            stats[label]=breakdown(runs[label])
            configs[label]=read(path/"config.json")
    write_csv("leaderboard.csv",[dict(model=k,group=g,**m) for k,d in stats.items() for g,m in d.items()],OUT)
    leaderboard({k:d for k,d in stats.items() if k.endswith(" best")})
    old=read(PARENT/"reference_load.json")
    timing=[]
    for label,v in configs.items():
        m=stats[label]["all"]
        timing.append([label,*[round(m[k],2) for k in ("mean_ms","median_ms","p95_ms")],
                       round(v.get("loading_seconds",old["seconds"]),2),
                       round(v.get("process_peak_rss",old["peak"])/2**20,1)])
    ci=[]
    for role in ["best","low","arabic","arabic_low","baseline"]:
        right="Saudi "+role
        if right not in runs:
            continue
        prior={"arabic":"best","arabic_low":"low"}.get(role,role)
        for model in ("2.1","Multi"):
            left=model+" "+prior
            for g,(x,y,n,lo,hi) in compare(runs[left],runs[right],rows).items():
                ci.append(dict(first=left,second=right,group=g,turns=x["turns"],gold=x["gold"],
                               groups=n,first_f1=x["micro_f1"],second_f1=y["micro_f1"],
                               delta=delta(x["micro_f1"],y["micro_f1"]),lower=lo,upper=hi))
    write_csv("bootstrap.csv",ci,OUT)
    keys=["strict_precision","strict_recall","strict_f1","micro_precision","micro_recall","micro_f1",
          "sample_exact_match_accuracy","exact_nonempty","exact_slot_accuracy","absent_slot_fpr",
          "false_empty_prediction_rate","correct_empty_prediction_rate","missing_slot_rate",
          "incorrect_value_rate","inference_failure_rate"]
    document("comparison.md",["# Frozen test comparison",
        "Each row is a development selection. Repeated settings share one evaluation. Baselines differ by family. "
        "Use the matched development comparison to isolate the checkpoint effect.",
        table(["Run",*keys],[[k,*[pct(v["all"][t]) for t in keys]] for k,v in stats.items()]),
        table(["Run","Mean ms","Median ms","P95 ms","Load s","Peak MiB"],timing),
        "RSS is a cumulative process high-water mark on macOS. The original 2.1 test omitted loading and memory, "
        "so those two figures use the previous reference smoke measurement.",
        "## Paired differences in points",
        table(["From","To","Slice","N","Gold","Groups","Δ","Lower","Upper"],
              [[r["first"],r["second"],r["group"],r["turns"],r["gold"],r["groups"],
                pct(r["delta"]),pct(r["lower"]),pct(r["upper"])] for r in ci if r["group"] in GROUPS]),
        "## Breakdowns",group_table(stats,MAIN+["free text","shared type"]+KINDS),
        "## Slot comparisons",group_table(stats,list(dict.fromkeys(TARGETS+sorted(
            {g for d in stats.values() for g in d if g.startswith("type ")}))))])
    chosen=[k for k in stats if k.endswith(" best") or k.startswith("Saudi ")]
    arabic_report({k:runs[k] for k in chosen},{k:stats[k] for k in chosen})


def routing():
    dev=read(OUT/"dev_routes.json")
    decision=read(OUT/"route_selection.json")["policy"]
    if decision:
        dev["test "+decision]=read(OUT/"test_route.json")
    lines=[]
    for k,r in dev.items():
        m=r["overall"]["normalised"]
        lines.append([k,*[pct(x["normalised"]["micro_f1"]) for x in [r["overall"],
                     *[r["breakdowns"]["language"][t] for t in ("en","ar","mixed")]]],
                     pct(m["sample_exact_match_accuracy"]),pct(m["absent_slot_fpr"]),
                     round(r["overall"]["latency"]["mean_ms"],2)])
    timings = []
    if (OUT/"timings.json").exists():
        observed = read(OUT/"timings.json")
        timings = ["## Timing-only development replay",
                   table(["Route","Saudi calls","Mean ms","Median ms","P95 ms","Changed outputs"],
                         [[k,v["saudi"],round(v["mean_ms"],2),round(v["median_ms"],2),
                           round(v["p95_ms"],2),v["changed"]] for k,v in observed.items() if isinstance(v,dict)]),
                   f"Both models were loaded in the same offline process. Peak RSS was {observed['peak_bytes']/2**20:.1f} MiB. "
                   "The two timed passes included script selection. Runtime variation and model execution order "
                   "can affect timing. These calls were excluded from model selection and leaderboard scoring."]
    document("routing.md",["# Offline routing experiment",
        "Each constituent uses its own development F1 winner. A fixed Unicode script test reads only the current message. "
        "arabic selects Saudi for Arabic letters without Latin letters. arabic_mixed selects Saudi for any Arabic letter. "
        "Others, including digit-only inputs, go to Multi. Language metadata is used only for the reported slices.",
        table(["Policy","All F1","English","Arabic","Mixed","Sample exact","FPR","Estimated ms"],lines),
        "Before scoring, a route had to exceed both individual development F1 scores and stay within the larger "
        "individual FPR to advance. Passing policies follow the usual tie-breaks.",
        ("Frozen policy on test: "+decision if decision else "No route qualified. No test routing was evaluated."),
        "Timings reuse observed per-turn calls. Router overhead, concurrent models, loading and cache effects are excluded. "
        "Keeping two FP32 models resident needs roughly 2.14 GiB of parameters alone plus activations, tokenizers and runtime. "
        "A production server was not measured.",*timings])


if __name__=="__main__":
    rows=data()
    runs=export_measurements(OUT)
    development(rows,runs)
    comparisons(rows)
    routing()
