"""Export pooled benchmark tables and vector charts from completed runs."""
import csv
import json
from dataclasses import replace
from functools import lru_cache

from experiments.runner import Config, GRID, OUT, rank

GROUPS = ("all","personal","site","en","ar","mixed")


def read(path):
    if not path.exists() and path.parent.parent.name == "dev":
        from research_archive import read_archived
        return json.loads(read_archived(path))
    return json.loads(path.read_text())


@lru_cache(None)
def report(c, part="dev"):
    return read(OUT/part/c.name()/"report.json")


def summary(c, group="all", part="dev"):
    r = report(c,part)
    if group=="all":
        return r["overall"]
    return r["breakdowns"]["dataset" if group in ("personal","site") else "language"][group]


def flat(s):
    m = s["normalised"]
    return dict(**m, strict_f1=s["strict"]["micro_f1"], predictions=m["tp"]+m["fp"],
                **s.get("latency",{}))


def export(name, rows):
    rows = list(rows)
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(x):
    return "—" if x is None else f"{100*x:.2f}"


def table(headers, lines):
    def line(row):
        return "| "+" | ".join(str(x).replace("|","\\|").replace("<","&lt;") for x in row)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*map(line,lines)])


CORE = ["N","Gold","P","R","Strict F1","F1","Slot","Exact","FPR","Miss","Wrong","False empty",
        "Pred","TP","FP","FN","Mean","P95","Fail"]


def core(s):
    m = flat(s)
    return [m["sample_count"],m["tp"]+m["fn"],
            *(pct(m[k]) for k in ("micro_precision","micro_recall","strict_f1","micro_f1",
                                  "exact_slot_accuracy","sample_exact_match_accuracy","absent_slot_fpr",
                                  "missing_slot_rate","incorrect_value_rate","false_empty_prediction_rate")),
            m["predictions"],m["tp"],m["fp"],m["fn"],round(m["mean_ms"],2),round(m["p95_ms"],2),
            pct(m["inference_failure_rate"])]


def chart(name, title, series, x, y, *, directory=OUT):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="455" viewBox="0 0 820 455">',
           '<rect width="100%" height="100%" fill="#fafbfd"/>',
           '<g font-family="system-ui,sans-serif" font-size="13" fill="#172944">',
           f'<text x="44" y="34" font-size="20" font-weight="bold">{title}</text>']
    for tick in range(11):
        X,Y = 60+tick*70, 370-tick*30
        svg.extend([f'<path d="M{X} 70V370 M60 {Y}H760" stroke="#d9e1ec"/>',
                    f'<text x="{X}" y="392" text-anchor="middle">{tick*10}</text>',
                    f'<text x="49" y="{Y+4}" text-anchor="end">{tick*10}</text>'])
    for i,(label,points) in enumerate(series.items()):
        color = ["#2457ae","#b63b1f","#078272"][i]
        coords = [(60+700*m[x],370-300*m[y],m["threshold"]) for m in points]
        path = " ".join(f"{a:.1f},{b:.1f}" for a,b,_ in coords)
        svg.append(f'<polyline points="{path}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for a,b,t in coords:
            svg.append(f'<circle cx="{a}" cy="{b}" r="3.7" fill="{color}"><title>{label} · {t:.2f}</title></circle>')
        svg.append(f'<text x="{70+245*i}" y="429" font-weight="bold" fill="{color}">{label}</text>')
    svg.append("</g></svg>")
    (directory/(name+".svg")).write_text("\n".join(svg))


def sweeps(configs):
    records = []
    series = {}
    md = []
    for name,c in configs.items():
        series[name] = []
        md.append("## "+name+"\n")
        for g in GROUPS:
            grid = [(t,summary(replace(c,threshold=t),g)) for t in GRID]
            for t,s in grid:
                row = dict(sweep=name, group=g,threshold=t,**flat(s))
                records.append(row)
                if g=="all":
                    series[name].append(row)
            md.append("### "+g+"\n")
            choices = []
            for label,cap in [("F1",1),("Exact",1),("FPR ≤5%",.05),("FPR ≤10%",.10)]:
                valid = [(t,s) for t,s in grid if s["normalised"]["absent_slot_fpr"]<=cap]
                if not valid:
                    choices.append(label+" unavailable")
                    continue
                def key(pair):
                    m = pair[1]["normalised"]
                    return (m["sample_exact_match_accuracy"] if label=="Exact" else 0,rank(pair[1]))
                t,s = max(valid,key=key)
                m = s["normalised"]
                choices.append(f"{label} at {t:.2f} (F1 {pct(m['micro_f1'])}, exact {pct(m['sample_exact_match_accuracy'])}, FPR {pct(m['absent_slot_fpr'])})")
            md.append(" · ".join(choices)+"\n")
            md.append(table(["Threshold"]+CORE,[[t,*core(s)] for t,s in grid])+"\n")
    export("thresholds", records)
    (OUT/"thresholds.md").write_text("# Development sweeps\n\nRates in percent, latency in ms. Only combined development results drive selection.\n\n"+"\n".join(md))
    for key,title in [("micro_precision","Precision"),("micro_recall","Recall"),("micro_f1","F1"),
                      ("absent_slot_fpr","Absent-slot FPR")]:
        chart(key,title+" (%) by threshold (%)",series,"threshold",key)
    chart("pr","Precision (%) by recall (%)",series,"micro_recall","micro_precision")


def exports():
    rows,types = [],[]
    configs = set(OUT.glob("*/*/config.json"))
    sweeps = OUT.parent / "development_sweeps.csv"
    if sweeps.is_file():
        with sweeps.open() as stream:
            configs.update(OUT / "dev" / row["configuration"] / "config.json"
                           for row in csv.DictReader(stream) if row["study"] == OUT.name)
    for path in sorted(configs):
        info = read(path)
        c = Config(**{k:info[k] for k in Config.__dataclass_fields__})
        part = info["partition"]
        for g in GROUPS:
            rows.append(dict(experiment=info["experiment_id"],group=g,runtime=info["runtime_seconds"],
                             **flat(summary(c,g,part))))
        for k,v in report(c,part)["breakdowns"]["input_type"].items():
            types.append(dict(experiment=info["experiment_id"],input_type=k,**flat(v)))
    export("summary",rows)
    export("types",types)
