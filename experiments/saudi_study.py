"""Development-only search on the frozen benchmark. All model calls use GLiNER2Model."""
import unicodedata
from dataclasses import asdict, replace

from evaluation.evaluator import build_report
from experiments.gliner2_study import LABELS, MODES, OUT as PARENT, load, measure, records
from experiments.labels import arabic
from experiments.paired import replay
from experiments.runner import rank, save
from experiments.tables import read
from models.gliner2 import MODEL_ID, REVISION, Settings

OUT = PARENT.parent/"saudi_study"
SAUDI = "Elafnawaf/gliner2-arabic-saudi"
SHA = "2e655296c38a12e7bc7c26d4762d273c4a043ede"
GRID = tuple(i/100 for i in range(5,96,5))
LANGUAGES = ("english","arabic","ar_first","separate","script")
POLICIES = ("parent","saudi","arabic","arabic_mixed")


def use_saudi(message, policy):
    if policy in ("parent","saudi"):
        return policy == "saudi"
    latin = any(c.isalpha() and "LATIN" in unicodedata.name(c,"") for c in message)
    return arabic(message) and (policy=="arabic_mixed" or not latin)


def routes(parent, saudi):
    assert parent.keys()==saudi.keys()
    return {p:build_report([saudi[k] if use_saudi(r.record["message"],p) else r
                            for k,r in parent.items()]) for p in POLICIES}


def parent_run(c, part, rows):
    folder = PARENT/part/c.name()
    info = read(folder/"config.json")
    assert (info["model"],info["revision"],Settings(**info["settings"])) == (MODEL_ID,REVISION,c)
    assert (info["device"],info["precision"],info["batch_size"],info["warmup"])==("cpu","fp32",1,10)
    return replay(folder,rows)


def search(run, reference):
    reports = {}

    def score(c,group="overall"):
        if c not in reports:
            reports[c] = run(c)
        if group=="overall":
            return reports[c]["overall"]
        return reports[c]["breakdowns"]["language"][group]

    def best(options,group="overall"):
        return max(options,key=lambda c:rank(score(c,group)))

    for c in reference.values():
        score(c)
    base = Settings()
    for language in LANGUAGES:
        score(replace(base,language=language))
    for mode in MODES:
        for label in LABELS:
            score(Settings(mode,label))
        for language in ("arabic","ar_first"):
            score(Settings(mode,"native",language=language))
    # A single threshold sweep on the strongest 0.50 configuration.
    seed = best([c for c in reports if c.threshold==.5])
    peak = best([replace(seed,threshold=t) for t in GRID])
    cleaned = best([replace(peak,preprocessing=p) for p in ("raw","card","digits","card_digits")])
    for context in ("prepend","append","aware"):
        score(replace(cleaned,context=context))
    for mode in MODES:
        score(Settings(mode,"native",context="aware"))
    winners = {"baseline":base}
    for group,key,low in [("overall","best","low"),("ar","arabic","arabic_low")]:
        winners[key] = best(reports,group)
        safe = [c for c in reports if score(c,group)["normalised"]["absent_slot_fpr"] is not None
                and score(c,group)["normalised"]["absent_slot_fpr"]<=.05]
        if safe:
            winners[low] = best(safe,group)
    return winners,dict(seed=asdict(seed),peak=asdict(peak),cleaned=asdict(cleaned),count=len(reports))


def main():
    if (OUT/"frozen.json").exists():
        raise FileExistsError("Study already frozen")
    reference = {k:Settings(**v) for k,v in read(PARENT/"frozen.json").items()}
    dev = records("dev")
    parents = {k:parent_run(c,"dev",dev) for k,c in reference.items()}
    model,meta = load(model_id=SAUDI,revision=SHA)
    def run(c):
        folder = OUT/"dev"/c.name()
        measure(model,meta,c,dev,"dev",folder)
        report = read(folder/"report.json")
        for name,previous in reference.items():
            if previous==c:
                print("matched",name,build_report(list(parents[name].values()))["overall"]["normalised"]["micro_f1"],
                      report["overall"]["normalised"]["micro_f1"],flush=True)
        return report
    winners,stages = search(run,reference)
    save(OUT/"stages.json",stages)
    saudi = replay(OUT/"dev"/winners["best"].name(),dev)
    routed = routes(parents["best"],saudi)
    save(OUT/"dev_routes.json",routed)
    # Advance only if a script policy beats both single models in F1 without
    # exceeding the higher single-model FPR. Never choose by individual gold.
    m = {k:v["overall"]["normalised"] for k,v in routed.items()}
    eligible = [p for p in POLICIES[2:] if
                m[p]["micro_f1"]>max(m[k]["micro_f1"] for k in POLICIES[:2])
                and m[p]["absent_slot_fpr"]<=max(m[k]["absent_slot_fpr"] for k in POLICIES[:2])]
    policy = max(eligible,key=lambda p:rank(routed[p]["overall"]),default=None)
    save(OUT/"route_selection.json",dict(policy=policy))
    save(OUT/"frozen.json",{k:asdict(c) for k,c in winners.items()})
    test = records("test")
    for c in dict.fromkeys(winners.values()):
        measure(model,meta,c,test,"test",OUT/"test"/c.name())
    if policy:
        new = replay(OUT/"test"/winners["best"].name(),test)
        old = parent_run(reference["best"],"test",test)
        save(OUT/"test_route.json",build_report([new[k] if use_saudi(r.record["message"],policy)
                                                else r for k,r in old.items()]))


if __name__=="__main__":
    main()
