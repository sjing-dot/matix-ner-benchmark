"""Generate local evidence for the Markdown research report."""
import json
from dataclasses import replace
from itertools import combinations

from experiments.diagnostics import (PAIRS, capabilities, decoder_counts, misses, read_run,
                                     spans, token_count, values, splitter)
from experiments.partition import OUT, data
from experiments.runner import Config, FLAGS, prepare
from experiments.tables import (CORE, GROUPS, core, export, exports, pct, read, report,
                                summary, sweeps, table)
from evaluation.evaluator import build_input


def text(value):
    return "`"+json.dumps(value,ensure_ascii=False)+"`"


def sample(r):
    return "/".join(r.sample_id)


def comparison(configs):
    return table(["Run"]+CORE,[[name,*core(summary(c))] for name,c in configs.items()])


def decoders(rows,sweep):
    configs = {f"{d} {t}":Config(threshold=t,decoder=d) for t in (.5,sweep.threshold) for d in FLAGS}
    stats,details,examples,changes = [],[],[],[]
    for t in (.5,sweep.threshold):
        runs = {d:read_run(rows,Config(threshold=t,decoder=d)) for d in FLAGS}
        for d,run in runs.items():
            counts,pairs = decoder_counts(run)
            stats.append([d,t,*[counts[k] for k in ("same","nested","crossing","duplicates","repeat","wrong")]])
            for p in PAIRS:
                details.append([d,t," / ".join(p),*[pairs[p][k] for k in ("requested","same","wrong","unexpected")]])
        for a,b in combinations(FLAGS,2):
            diff = [(r,s) for (r,_),(s,_) in zip(runs[a],runs[b])
                    if r.inference.prediction!=s.inference.prediction]
            wins = [[(r,s) for r,s in diff if r.normalised.exact_match==w
                     and s.normalised.exact_match!=w] for w in (True,False)]
            changes.append([t,a,b,len(diff),len(wins[0]),len(wins[1])])
            if t==sweep.threshold and (a,b) in (("A","B"),("A","C"),("B","D"),("C","D")):
                for win,group in zip((a,b),wins):
                    if group:
                        r,s = group[0]
                        examples.append([sample(r),win,text(r.record["expected"]),a,text(r.inference.prediction),
                                         b,text(s.inference.prediction)])
    return [comparison(configs),
            table(["Decoder","Threshold","Same","Nested","Crossing","Duplicate","Repeated","Other slot"],stats),
            table(["Threshold","X","Y","Changed turns","Only X exact","Only Y exact"],changes),
            table(["Turn","Exact","Gold","X","Output X","Y","Output Y"],examples),
            table(["Decoder","Threshold","Pair","Co-requested","Same","Other slot","Unexpected"],details)]


def type_table(configs,part="dev"):
    bytype = {k:report(c,part)["breakdowns"]["input_type"] for k,c in configs.items()}
    out = []
    for t,v in sorted(next(iter(bytype.values())).items()):
        m = v["normalised"]
        cells = []
        for group in bytype.values():
            sub = group[t]["normalised"]
            cells.append(pct(sub["micro_f1"])+f" ({sub['tp']}/{sub['fp']})")
        out.append([t,v["slot_count"],m["tp"]+m["fn"],*cells])
    return table(["Type","Requested","Gold",*configs],out)


def slices(rows,configs,keys,filename,part="dev"):
    lines,records,checks = [],[],[]
    for name,c in configs.items():
        run = read_run(rows,c,part)
        groups,errors = capabilities(run)
        for key in keys:
            if key not in groups:
                continue
            m = groups[key]
            slot = key in ("names","locations","dates/times","multiple","shared type","conventional",
                           "free text","short","medium","long")
            exact = "exact_slot_accuracy" if slot else "sample_exact_match_accuracy"
            n = m["sample_count"]
            if slot:
                n = m["expected_slot_count"]+m["observed_absent_slot_count"]+m["failed_absent_slot_count"]
            lines.append([name,key,n,m["tp"]+m["fn"],m["tp"],m["fp"],m["fn"],
                          *(pct(m[k]) for k in ("micro_precision","micro_recall","micro_f1",exact,"absent_slot_fpr"))])
            records.append(dict(run=name,group=key,unit="slot" if slot else "turn",support=n,
                                gold=m["tp"]+m["fn"],tp=m["tp"],fp=m["fp"],fn=m["fn"],
                                precision=m["micro_precision"],recall=m["micro_recall"],f1=m["micro_f1"],
                                exact=m[exact],fpr=m["absent_slot_fpr"]))
        rejected = crossing = leaked = duplicates = 0
        lengths = []
        for r,n in run:
            x = build_input(r.record)
            full,offset = prepare(x,c.context,splitter,384)
            lengths.append(token_count(full))
            assert n["offset"]==offset
            rejected += len(n["native"])-len(n["kept"])
            for e in n["native"]:
                a,b = e["start"],e["end"]
                assert full[a:b]==e["text"]
                crossing += a<offset<b or a<offset+len(x.message)<b
            for e in n["kept"]:
                a,b=e["start"],e["end"]
                leaked += not (0<=a<b<=len(x.message) and x.message[a:b]==e["text"])
            duplicates += len(n["kept"])-len(spans(n))
        checks.append([name,max(lengths),max(n["encoded"] for r,n in run),duplicates,rejected,crossing,leaked])
    export(filename,records)
    return [table(["Run","Group","N","Gold","TP","FP","FN","P","R","F1","Exact","FPR"],lines),
            table(["Run","Max words","Max encoded","Aliases merged","Rejected","Crossing","Leaked"],checks)]


def errors(rows,c):
    run = read_run(rows,c)
    counts,examples = misses(run,read_run(rows,replace(c,threshold=.05)))
    _,bad = capabilities(run)
    output = []
    for key in CAP:
        if key in bad:
            r,slots = bad[key]
            output.append([key,sample(r),", ".join(slots),text(r.record["expected"]),text(r.inference.prediction)])
    cases = []
    for tag,(r,k,gold,lower) in examples.items():
        cases.append([tag,counts[tag],sample(r),k,text(gold),text(r.inference.prediction),
                      ", ".join(f"{e['score']:.4f}" for e in lower)])
    return [table(["Phenomenon","Count","Turn","Slot","Gold value","Output","Score at floor"],cases),
            table(["Group","Turn","Affected","Gold","Output"],output)]


CAP = ("conventional","free text","short","medium","long","multiple","shared type","overlap",
       "distractor","empty","ar","mixed","history")


def main():
    rows = data()
    sweep,dec,lab,lang,last = [Config(**v) for v in read(OUT/"stages.json")]
    winners = {k:Config(**v) for k,v in read(OUT/"frozen.json").items()}
    exports()
    sweeps({"Readable D":Config(),"Selected":last})
    labels = {l:replace(dec,labels=l) for l in ("raw","readable","simple","role","descriptive","hybrid")}
    languages = {l:replace(lab,language=l) for l in ("english","arabic","both","separate")}
    context = {l:replace(lang,context=l) for l in ("off","prepend","append","aware")}
    blocks = ["# Detailed comparisons","## Development baselines",comparison({"raw":Config("raw"),"readable":Config()}),
              "## Decoders",*decoders(rows,sweep),"## Labels",comparison(labels),
              "Each type cell gives F1 and (TP/FP). Gold counts individual values.",type_table(labels),
              slices(rows,labels,["all"],"labels")[1],"## Language",comparison(languages),
              *slices(rows,languages,["en","ar","mixed","digits","names","locations","dates/times"],"language"),
              "## Context",comparison(context),
              *slices(rows,context,["history","fresh","chained","standalone","correction","addition","removal",
                                    "follow_up","reference"],"context"),
              "## Capability groups on development",*slices(rows,winners,CAP,"capabilities"),
              "## Baseline errors",*errors(rows,Config()),"## Selected sweep errors",*errors(rows,winners["best"])]
    for part in ("dev","test"):
        blocks.extend(["## Final comparison on "+part,
                       table(["Run","Group"]+CORE,[[name,g,*core(summary(c,g,part))]
                             for g in GROUPS for name,c in winners.items()]),
                       type_table(winners,part)])
        if part=="test":
            blocks.extend(["## Held-out capabilities",*slices(rows,winners,CAP,"test_capabilities",part)])
    (OUT/"evidence.md").write_text("\n\n".join(blocks)+"\n")


if __name__=="__main__":
    main()
