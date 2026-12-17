"""Offline comparison tables and charts for the frozen GLiNER2 study."""
import csv
from collections import Counter
from dataclasses import replace

from evaluation.evaluator import load_dataset
from experiments.gliner2_study import OUT, GRID, MODES, Settings
from experiments.paired import compare, error_table, observations, metrics, replay
from experiments.partition import ROOT, data
from experiments.tables import read, pct, table, chart, core, CORE, flat
from experiments.runner import Config

OLD = ROOT/"results/study"
FIXED = OLD/"dev"/Config("simple",.5,"A").name()
MAIN = ["all","personal","site","en","ar","mixed","hard","normal","standalone","chained"]
TARGETS = ["free text","shared type","field title","field subject","field content","field notes",
           "field query","field change","field other","event_date/date","event_time/time","people/cc",
           "place/places","place/city","type list<person>","type list<location>","type list<money_figure>",
           "multiple floor areas","repeated gold string","multiple","history","correction","addition",
           "removal","follow_up","reference","digits","names","locations","empty","short","medium","long"]


def write_csv(name,rows, directory=OUT):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (directory/name).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def delta(x,y):
    return None if x is None or y is None else y-x


def export_measurements(directory):
    summary,types,diagnostics = [],[],[]
    for path in sorted(directory.glob("*/*/report.json")):
        folder = path.parent
        if folder.parent.name not in ("dev","test"):
            continue
        info = read(folder/"config.json")
        report = read(path)
        key = dict(part=info["partition"],run=folder.name,**info["settings"])
        summary.append(dict(**key,**flat(report["overall"]),runtime=info["runtime_seconds"]))
        for t,group in report["breakdowns"]["input_type"].items():
            types.append(dict(**key,input_type=t,**flat(group)))
        stats = Counter()
        for n in load_dataset(folder/"native.jsonl"):
            for field in ("kept","ungrounded","rejected"):
                stats[field]+=len(n[field])
            stats["duplicates"]+=n["duplicates"]
            bounds = [(e["start"],e["end"]) for e in n["kept"]]
            stats["extra_labels"]+=len(bounds)-len(set(bounds))
        diagnostics.append(dict(**key,**stats))
    write_csv("summary.csv",summary,directory)
    write_csv("types.csv",types,directory)
    write_csv("native_counts.csv",diagnostics,directory)
    return summary


def export_runs():
    summary = export_measurements(OUT)
    stages = read(OUT/"stages.json")
    series = {}
    for mode in MODES:
        c = Settings(**stages[mode])
        series[mode] = [next(r for r in summary if r["part"]=="dev"
                             and r["run"]==replace(c,threshold=t).name()) for t in GRID]
    write_csv("thresholds.csv",sum(series.values(),[]))
    chart("pr","Development precision (%) by recall (%)",series,"micro_recall","micro_precision",directory=OUT)
    chart("f1","Development F1 (%) by threshold (%)",series,"threshold","micro_f1",directory=OUT)
    chart("fpr","Development absent-slot FPR (%) by threshold (%)",series,"threshold","absent_slot_fpr",directory=OUT)
    return summary


def overview(folder):
    return read(folder/"report.json")["overall"]


def pair_block(title,first,second,rows,names,details):
    a,b = replay(first,rows),replay(second,rows)
    stats = compare(a,b,rows)
    counts,examples = error_table(a,b,names)
    blocks = ["## "+title,table(["Run"]+CORE,[[name,*core(overview(f))] for name,f in zip(names,(first,second))])]
    lines = []
    for group in dict.fromkeys(MAIN+TARGETS+sorted(stats)):
        if group not in stats:
            lines.append([group,0,0,0]+["—"]*11)
            continue
        x,y,n,lo,hi = stats[group]
        d = delta(x["micro_f1"],y["micro_f1"])
        interval = "—" if lo is None else f"{pct(lo)} to {pct(hi)}"
        lines.append([group,x["turns"],x["slots"],x["gold"],
                      *[pct(m[k]) for m in (x,y) for k in
                        ("micro_precision","micro_recall","micro_f1","exact_slot_accuracy")],
                      pct(d),n,interval])
        details.append(dict(pair=title,group=group,clusters=n,lo=lo,hi=hi,
                            **{"first_"+k:v for k,v in x.items()},
                            **{"second_"+k:v for k,v in y.items()},
                            **{"delta_"+k:delta(x[k],y[k]) for k in x}))
    blocks.append(table(["Group","Turns","Slots","Gold","P1","R1","F1 first","Slot1",
                         "P2","R2","F1 second","Slot2","Δ pp","Groups","95% Δ pp"],lines))
    keys = ["both exact","only first","only second","neither exact","recovered","added FP","role gain","strict loss"]
    blocks.extend([table(keys,[[counts[k] for k in keys]]),examples])
    return blocks,stats


def bar_chart(comparisons):
    bars = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420">',
            '<rect width="800" height="420" fill="white"/>',
            '<g font-family="system-ui" fill="#182945" font-size="15">',
            '<text x="24" y="32" font-size="20">Held-out normalised F1 (%)</text>']
    y = 68
    for title,stats in comparisons.items():
        for i,label in enumerate(("2.1","2.5")):
            v = stats["all"][i]["micro_f1"]*100
            color = ["#345798","#087561"][i]
            bars.append(f'<text x="24" y="{y+20}">{title} · {label}</text>'
                        f'<rect x="204" y="{y}" width="{v*5}" height="28" fill="{color}"/>'
                        f'<text x="{215+v*5}" y="{y+20}">{v:.2f}</text>')
            y+=41
        y+=30
    (OUT/"comparison.svg").write_text("".join(bars)+"</g></svg>")


def main():
    rows = data()
    selected = {k:Settings(**v) for k,v in read(OUT/"frozen.json").items()}
    original = {k:Config(**v) for k,v in read(OLD/"frozen.json").items()}
    runs = export_runs()
    details = []
    blocks = ["# Paired comparisons",
              "The first model is v2.1 and the second is v2.5 except in the mode comparison. "
              "P, R, F1 and slot accuracy are percentages. Groups counts resampled clusters. "
              "Zero-support rows are unavailable. The CSV contains all deltas in fractional units, counts and ms."]
    comparisons = {}
    for k,c in selected.items():
        old = OLD/"test"/original[k].name()
        new = OUT/"test"/c.name()
        block,stats = pair_block("Test "+k,old,new,rows,["v2.1","v2.5"],details)
        blocks.extend(block)
        comparisons[k]=stats
    bar_chart(comparisons)
    entity,structured = [OUT/"dev"/Settings(mode).name() for mode in MODES]
    for title,a,b,names in [("Fixed development",FIXED,entity,["v2.1","v2.5"]),
                            ("Development modes",entity,structured,["Entity","Structured"])]:
        blocks.extend(pair_block(title,a,b,rows,names,details)[0])
    write_csv("paired.csv",details)
    (OUT/"comparison.md").write_text("\n\n".join(blocks)+"\n")
    evidence = ["# Development evidence","## All configurations",
                table(["Run"]+CORE,[[r["run"],*core(overview(OUT/"dev"/r["run"]))]
                                    for r in runs if r["part"]=="dev"])]
    slices = []
    for r in runs:
        if r["part"]!="dev":
            continue
        run = replay(OUT/"dev"/r["run"],rows)
        grouped,slots = observations(run)
        for g in MAIN+TARGETS+["fresh"]:
            if g in grouped:
                slices.append(dict(run=r["run"],group=g,**metrics(grouped[g],g in slots)))
    write_csv("slices.csv",slices)
    for g in ["en","ar","mixed","history","fresh","correction","addition","removal","follow_up",
              "reference","free text","shared type","long"]:
        stage = read(OUT/"stages.json")
        base = Settings(**stage["overlap"])
        language = Settings(**stage["context"])
        chosen = {replace(base,context=h).name() for h in ("off","prepend","append","aware")}
        chosen.update(replace(language,language=l).name() for l in ("english","arabic","both"))
        chosen.update(f.name for f in (entity,structured))
        evidence.extend(["## "+g,table(["Run","Turns","Gold","P","R","F1","FPR"],
                         [[d["run"],d["turns"],d["gold"],*[pct(d[k]) for k in
                           ("micro_precision","micro_recall","micro_f1","absent_slot_fpr")]]
                          for d in slices if d["group"]==g and d["run"] in chosen])])
    (OUT/"evidence.md").write_text("\n\n".join(evidence)+"\n")


if __name__=="__main__":
    main()
