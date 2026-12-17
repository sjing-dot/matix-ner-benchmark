"""Offline analysis of persisted outputs. No model inference."""
from collections import Counter
from dataclasses import replace
from itertools import combinations

from gliner.data_processing.tokenizer import WordsSplitter

from evaluation.evaluator import EvaluationResult, InferenceResult, load_dataset
from evaluation.metrics import aggregate_metrics, score_sample, values_match
from experiments.labels import arabic
from experiments.partition import OUT

splitter = WordsSplitter()
NAMES = {"person","list<person>"}
PLACES = {"location","list<location>","city"}
DATES = {"date","time","datetime","due","time_range"}
PAIRS = [("city","place"),("place","places"),("date","time"),("date","time_window"),
         ("date","due"),("event_date","date"),("event_time","time")]


def values(v):
    return v if isinstance(v,list) else [v]


def read_run(rows, c, part="dev"):
    folder = OUT/part/c.name()
    results = []
    for p,n in zip(load_dataset(folder/"predictions.jsonl"),load_dataset(folder/"native.jsonl"),strict=True):
        key = tuple(p.pop("key"))
        assert list(key) == n["key"]
        row = rows[key]
        call = InferenceResult(**p)
        scores = [score_sample(row["expected"],call.prediction,row["absent"],dataset=key[0],mode=m)
                  for m in ("strict","normalised")]
        results.append((EvaluationResult(key,row,call,*scores),n))
    return results


def spans(n):
    return sorted({(n["labels"][e["label"]],e["start"],e["end"]) for e in n["kept"]})


def matches(r,slot,gold,value):
    return values_match(gold,value,slot_name=slot,dataset=r.sample_id[0],mode="normalised")


def assignments(r):
    """Possible misassignments. Restrict to predictions with no match in their own slot."""
    gold = r.record["expected"]
    for k,v in (r.inference.prediction or {}).items():
        for p in values(v):
            if not any(matches(r,k,g,p) for g in values(gold.get(k,[]))):
                for other,w in gold.items():
                    if k != other and any(matches(r,other,g,p) for g in values(w)):
                        yield k,other,p


def decoder_counts(run, role_pairs=PAIRS):
    stats = Counter()
    pairs = {p:Counter() for p in role_pairs}
    for r,n in run:
        entities = spans(n)
        stats["duplicates"] += len(n["kept"])-len(entities)
        stats["repeat"] += len(entities)-len({(k,r.record["message"][a:b]) for k,a,b in entities})
        wrong = list(assignments(r))
        stats["wrong"] += len(wrong)
        for p,counts in pairs.items():
            if set(p) <= set(r.record["to_extract"]):
                counts["requested"] += 1
                counts["wrong"] += sum({k,j}==set(p) for k,j,_ in wrong)
                counts["unexpected"] += sum(r.normalised.slots[k].status=="unexpected" for k in p)
        for (k,a,b),(j,u,v) in combinations(entities,2):
            if max(a,u) >= min(b,v):
                continue
            if (a,b)==(u,v):
                stats["same"] += 1
                for p in pairs:
                    if {k,j}==set(p):
                        pairs[p]["same"] += 1
            elif (a<=u and v<=b) or (u<=a and b<=v):
                stats["nested"] += 1
            else:
                stats["crossing"] += 1
    return stats,pairs


def token_count(text):
    return len(list(splitter(text)))


def overlapping(row):
    message = row["message"]
    offsets = [(k,message.index(v),message.index(v)+len(v)) for k,w in row["expected"].items()
               for v in values(w) if message.count(v)==1]
    return any(k!=j and max(a,u)<min(b,v) for (k,a,b),(j,u,v) in combinations(offsets,2))


def slices(r):
    row = r.record
    types = row["input_types"]
    gold = row["expected"]
    yield "all",None
    yield row["language"],None
    yield "history" if row["previously_extracted"] else "fresh",None
    yield "chained" if "chain" in row else "standalone",None
    yield row["kind"],None
    if not gold:
        yield "empty",None
    if any("distractor" in tag for tag in row["tags"]):
        yield "distractor",None
    if overlapping(row):
        yield "overlap",None
    if any(c in "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹" for c in row["message"]):
        yield "digits",None
    for name,group in [("conventional",NAMES|PLACES|{"brand","list<brand>"}),
                       ("free text",{"title","text"}),("names",NAMES),("locations",PLACES),
                       ("dates/times",DATES)]:
        keys = [k for k,t in types.items() if t in group]
        if name in ("names","locations","dates/times"):
            keys = [k for k in keys if any(arabic(v) for v in values(gold.get(k,[])))]
        if keys:
            yield name,keys
    repeated = Counter(types.values())
    shared = [k for k,t in types.items() if repeated[t]>1]
    if shared:
        yield "shared type",shared
    for k,w in gold.items():
        length = max(map(token_count, values(w)))
        yield ("short" if length<=2 else "medium" if length<=5 else "long"),[k]
        if len(values(w))>1:
            yield "multiple",[k]


def capabilities(run):
    groups = {}
    errors = {}
    for r,n in run:
        for key,slots in slices(r):
            s = r.normalised
            if slots is not None:
                s = replace(s,slots={k:s.slots[k] for k in slots})
            groups.setdefault(key,[]).append(s)
            bad = [k for k,v in s.slots.items() if v.fp or v.fn]
            if bad and key not in errors:
                errors[key] = (r,bad)
    return {k:aggregate_metrics(v) for k,v in groups.items()},errors


def misses(run, floor):
    counts = Counter()
    examples = {}
    for (r,n),(other,low) in zip(run,floor,strict=True):
        assert r.sample_id == other.sample_id and n["labels"]==low["labels"]
        row = r.record
        for k,v in row["expected"].items():
            actual = values((r.inference.prediction or {}).get(k,[]))
            for gold in values(v):
                if any(matches(r,k,gold,p) for p in actual):
                    continue
                tags = ["no same-slot match"]
                lower = [e for e in low["kept"] if low["labels"][e["label"]]==k
                         and matches(r,k,gold,e["text"])]
                tags.append("visible at .05" if lower else "unseen at .05")
                if token_count(gold)>12:
                    tags.append("above width")
                if any(p in gold for p in actual):
                    tags.append("partial")
                if any(j==k and matches(r,k,gold,p) for _,j,p in assignments(r)):
                    tags.append("wrong slot")
                for tag in tags:
                    counts[tag] += 1
                    examples.setdefault(tag,(r,k,gold,lower))
    return counts,examples
