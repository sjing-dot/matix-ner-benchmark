"""Stage 3.3. Run python -B -m experiments.comprehensive_error_analysis.

Read archived development predictions only. No model or tokenizer initialization.
"""
import ast
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from html import escape
from itertools import combinations, islice
from pathlib import Path
from statistics import mean

import numpy as np

from evaluation.evaluator import validate_prediction
from evaluation.metrics import aggregate_metrics, score_sample, values_match
from experiments.partition import conversation_groups
from models.uie_m import decode

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "comprehensive_error_analysis"
NER = dict(zip(("v2.1", "Multi", "Saudi", "X"),
               ("study", "gliner2_study", "saudi_study", "gliner_x_study")))
QA = {"mDeBERTa": "extractive_qa_question_study", "XLM-R": "xlm_roberta_qa_study"}
UI = "UIEM"
U = ROOT / "uie_m_study"
MODELS = [*NER, *QA, UI]
FAMILIES = {"NER": list(NER), "QA": list(QA), "UIE": [UI]}
REFERENCES = dict(zip(MODELS, [(52.21, 26.74), (55.29, 28.21), (60.75, 33.33),
                                (57.24, 32.23), (36.13, 12.82), (23.48, 9.89), (43.91, 21.25)]))
CONFIGS = dict(zip(MODELS, ["simple_english_off_A_0.25", "structured_descriptive_english_aware_flat_0.60",
                            "structured_readable_english_off_flat_0.65_digits", "hybrid_english_off_A_0.55",
                            "D", "D", "F/schema/0.1"]))
SEED, REPS = 42, 5000
GOOD = {"exact", "correct_absence"}
BAD = ("missing", "unexpected", "incorrect", "partial_list")
LANGS = ("en", "ar", "mixed")
FREE = {"title", "text"}


def js(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def lines(path):
    if not path.exists() and path.name.endswith("_pred.jsonl") and path.parent.name == "schema_reranking_study":
        from research_archive import read_archived
        yield from map(json.loads, read_archived(path).splitlines())
        return
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path, limit=None):
    with path.open(encoding="utf8") as f:
        return list(islice(csv.DictReader(f), limit))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        for row in rows:
            w.writerow({k: js(v) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})


def index(items):
    out = {}
    for item in items:
        key = tuple(item["key"])
        assert key not in out, key
        out[key] = item
    return out


def vals(v):
    return v if isinstance(v, list) else ([] if v is None else [v])


def ratio(n, d):
    return n / d if d else None


def measure(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, expected_values=tp+fn, predicted_values=tp+fp,
                precision=ratio(tp, tp+fp) if tp+fp or not fn else 0.,
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))


def development():
    ids = list(map(tuple, read(ROOT / "study/split.json")["dev"]))
    assert len(set(ids)) == len(ids) == 273
    # Same development-only leading block used by qa_calibration.load_development.
    meta = records(ROOT / "replacement_analysis/request_classification.csv", len(ids))
    assert all((x["split"], x["model"], x["family"]) == ("dev", "v2.1", "best") for x in meta)
    path = ROOT / QA["mDeBERTa"]
    calls = index(a for a in lines(path / "predictions.jsonl") if a["name"] == "D")
    assert calls.keys() == set(ids)
    rows = {}
    for x in meta:
        k = x["dataset"], x["sample_id"]
        a = calls[k]
        assert x["language"] == a["language"] and x["agent"] == a["agent"]
        assert (x["conversation"] == "chained") == bool(a["chain"])
        rows[k] = dict(id="/".join(k), dataset=k[0], agent=a["agent"], task=a["task"],
                       file=x["file"], language=a["language"], message=a["context"],
                       expected=a["expected"], types={}, absent=[], history=x["history"] == "True",
                       difficulty=x["difficulty"], conversation=x["conversation"])
        if a["chain"]:
            rows[k]["chain"] = a["chain"]
    assert rows.keys() == calls.keys()
    baseline = {(tuple(a["key"]), a["slot"]): a for a in
                lines(ROOT / "extractive_qa_baseline/diagnostics.jsonl")}
    for a in lines(path / "diagnostics.jsonl"):
        if a["name"] != "D":
            continue
        k, z = tuple(a["key"]), a["slot"]
        r = rows[k]
        assert z not in r["types"] and r["message"] == a["context"]
        assert r["expected"].get(z) == a["expected"] == baseline[k, z]["expected"]
        r["types"][z] = a["type"]
        if a["expected"] is None:
            r["absent"].append(z)
    assert len(baseline) == 1262
    for x in meta:
        r = rows[x["dataset"], x["sample_id"]]
        assert len(r["types"]) == int(x["requested"]) and len(r["expected"]) == int(x["populated"])
        assert r["types"].keys() == r["expected"].keys() | set(r["absent"])
    assert tuple(sum(f(r) for r in rows.values()) for f in (
        lambda r: bool(r["expected"]), lambda r: len(r["types"]), lambda r: len(r["expected"]),
        lambda r: len(r["absent"]), lambda r: sum(len(vals(v)) for v in r["expected"].values())
    )) == (254, 1262, 493, 769, 516)
    assert len({z for r in rows.values() for z in r["types"]}) == 62
    assert len({t for r in rows.values() for t in r["types"].values()}) == 29
    for file, field in (("slot_support","slot"),("type_support","type")):
        for a in records(ROOT/"slot_filling_research"/(file+".csv")):
            items = [vals(r["expected"].get(z)) for r in rows.values() for z,t in r["types"].items()
                     if (z if field=="slot" else t)==a["field"]]
            assert (len(items),sum(map(bool,items)),sum(map(len,items))) == tuple(
                int(a[k]) for k in ("requested","positive","values"))
    return {k: rows[k] for k in ids}


def evaluate(rows, predictions, mode="normalised"):
    assert predictions.keys() == rows.keys()
    return {k: score_sample(r["expected"], predictions[k], r["absent"], dataset=k[0], mode=mode)
            for k, r in rows.items()}


def summary(scores):
    a = aggregate_metrics(scores.values())
    n = a["sample_count"] - a["expected_empty_sample_count"]
    correct = a["exact_sample_count"] - a["correct_empty_sample_count"]
    return dict(**a, nonempty=n, nonempty_exact_count=correct, nonempty_em=ratio(correct, n),
                returned=a["tp"] + a["fp"])


def check(metrics, saved):
    for key in metrics.keys() & saved.keys():
        if metrics[key] is None:
            assert saved[key] in ("", None), key
        else:
            assert abs(metrics[key]-float(saved[key])) < 1e-10, (key, metrics[key], saved[key])


def load_runs(rows):
    refs = {(a["model"], a["stage"]): a for a in records(U / "comparison.csv")}
    runs, results, configs, native = {}, [], [], {}

    def register(m, group, label, path, calls, reference=None, **details):
        assert calls.keys() == rows.keys()
        pred = {}
        for k, a in calls.items():
            assert not a.get("error_type")
            if "context" in a:
                assert a["context"] == rows[k]["message"] and a["expected"] == rows[k]["expected"]
            pred[k] = validate_prediction(a["prediction"])
            assert pred[k].keys() <= rows[k]["types"].keys()
        scores = evaluate(rows, pred)
        metrics = summary(scores)
        strict = summary(evaluate(rows, pred, "strict"))
        metrics.update({"strict_"+key: v for key, v in strict.items()})
        if reference:
            check(metrics, reference)
        if group == "selected":
            assert label == CONFIGS[m]
            assert tuple(round(metrics[key]*100, 2) for key in
                         ("micro_f1", "sample_exact_match_accuracy")) == REFERENCES[m]
        for outcome in BAD:
            selected = [s for a in scores.values() for z, s in a.slots.items()
                        if result_type(s) == outcome]
            metrics[outcome+"_slots"] = len(selected)
            for col in ("fp", "fn"):
                metrics[outcome+"_"+col] = sum(getattr(s, col) for s in selected)
        tag = dict(model=m, group=group, config=label)
        results.append(dict(**tag, **metrics))
        configs.append(dict(**tag, source=str(path.relative_to(ROOT)), **details))
        assert (m, group) not in runs
        runs[m, group] = pred

    for m, folder in NER.items():
        frozen = read(ROOT / folder / "frozen.json")
        for group, setting in zip(("selected", "fixed", "conservative"), ("best", "baseline", "low")):
            ref = refs[m, group]
            label = ref["config"]
            path = ROOT / folder / "dev" / label
            cfg = read(path / "config.json")
            assert cfg["partition"] == "dev" and cfg["experiment_id"].split("/")[-1] == label
            assert all(cfg.get("settings", cfg)[z] == v for z, v in frozen[setting].items())
            register(m, group, label, path / "predictions.jsonl", index(lines(path / "predictions.jsonl")),
                     ref, checkpoint=cfg["model"], revision=cfg["revision"], settings=frozen[setting])
            report = read(path / "report.json")["overall"]
            for mode in ("normalised", "strict"):
                check(summary(evaluate(rows, runs[m, group], mode)), report[mode])
            if group == "selected":
                native[m] = index(lines(path / "native.jsonl"))
                assert native[m].keys() == rows.keys()
    for m, folder in QA.items():
        path = ROOT / folder
        info = read(path / "configurations.json")
        identity = dict(checkpoint=info["model"], revision=info["revision"])
        raw = defaultdict(list)
        for a in lines(path / "predictions.jsonl"):
            raw[a["name"]].append(a)
        refqa = {a["name"]: a for a in records(path / "summary.csv")}
        for label, items in raw.items():
            group = {"B":"fixed", "D":"selected", "C":"diagnostic"}.get(label)
            if not group and not label.startswith("H"):
                continue
            group = group or "diagnostic_"+label
            ref = refs.get((m, group))
            if ref:
                assert label == ref["config"]
            register(m, group, label, path / "predictions.jsonl", index(items), ref, **identity)
            results_row = results[-1]
            check({k:v for k,v in results_row.items() if k not in ("model","group","config")}, refqa[label])
        native[m] = index(lines(path / "D.jsonl"))
        assert {k:a["prediction"] for k,a in native[m].items()} == runs[m,"selected"]
        calibrated = defaultdict(list)
        for a in lines(path / "oof.jsonl"):
            calibrated[a["name"], a["method"]].append(a)
        cv = {(a["name"], a["method"]): a for a in records(path / "calibration.csv")}
        for (label, method), items in calibrated.items():
            group = ("diagnostic_oof_" if label.startswith(("C","H")) else "oof_")+label+"_"+method
            register(m, group, label+"/"+method, path / "oof.jsonl", index(items), cv[label, method], **identity)
            if (label, method) == ("D", "category_5"):
                register(m, "conservative", "D/category_5 OOF", path / "oof.jsonl",
                         index(items), refs[m,"conservative"], **identity)
    baseline = index(lines(ROOT / "extractive_qa_baseline/predictions.jsonl"))
    assert {k:a["prediction"] for k,a in baseline.items()} == runs["mDeBERTa","fixed"]
    path = ROOT / "extractive_qa_calibration/out_of_fold_predictions.jsonl"
    previous = index(lines(path))
    for method in next(iter(previous.values()))["predictions"]:
        register("mDeBERTa", "legacy_oof_"+method, "B/"+method, path,
                 {k:dict(prediction=a["predictions"][method]) for k,a in previous.items()})
    raw = defaultdict(list)
    for a in lines(U / "predictions.jsonl"):
        raw[a["stage"]].append(a)
    for group in ("selected", "fixed", "diagnostic", "conservative"):
        ref = refs[UI, group]
        assert all(x["config"] == ref["config"] for x in raw[group])
        register(UI, group, ref["config"], U / "predictions.jsonl", index(raw[group]), ref,
                 checkpoint="PaddleNLP uie-m-base v1.1")
    oof = defaultdict(list)
    for a in lines(U / "oof.jsonl"):
        oof[a["objective"]].append(a)
    cv = {a["objective"]:a for a in records(U / "selection.csv") if a["scope"] == "OOF"}
    for name, items in oof.items():
        register(UI, "oof_"+name, "fold-specific/"+name, U / "oof.jsonl", index(items), cv[name])
    native[UI] = index(a for a in lines(U / "diagnostics.jsonl") if a["name"] == "F")
    assert native[UI].keys() == rows.keys()
    return runs, results, configs, native


def result_type(s):
    if s.status == "incorrect" and s.tp and max(s.tp+s.fn, s.tp+s.fp) > 1:
        return "partial_list"
    return s.status


# Development review decisions use message coordinates only. No source text in Git.
DISTRACTORS = {
    ("personal/01-01", "due"): (87, 102, "secondary event"),
    ("personal/01-09", "due"): (68, 82, "reminder vs deadline"),
    ("personal/01-17", "due"): (43, 51, "explicit correction"),
    ("site/01-14", "radius"): (6, 10, "data year"),
    ("site/03-10", "top_n"): (68, 72, "data year"),
    ("site/03-05", "brand"): (55, 65, "excluded competitor"),
}
REVIEW = {
    ("personal/01-13","due"): "Confirm the contract for an explicit no-date phrase.",
    ("personal/06-09","people"): "Confirm whether removing a participant should emit their name.",
    ("site/01-26","business_type"): "Review the absent category in a follow-up with an explicit business noun.",
    ("personal/06-02","title"): "Compare action inclusion with 06-03 for activity titles.",
    ("personal/06-03","title"): "Compare omission of the activity verb with 06-02.",
    ("site/05-01","figures"): "Check currency and unit boundaries across coordinated amounts.",
    ("personal/06-12","duration"): "Clarify when a time interval should also represent duration.",
    ("personal/17-03","recurrence"): "Review attached boundaries against archived QA endpoint evidence.",
    ("site/03-14","city"): "Confirm district versus city policy with no place field requested.",
}
ACTION = re.compile(r"^(send|submit|call|prepare|review|draft|book|email|update|check|buy|pay|finish|أرسل|تسليم|تجديد|أشتغل|أتصل)\b", re.I)
CUES = re.compile(r"\b(no wait|without|actually|instead|not|ignore|cancel|if|rather|لا|بدون|غير|لو|بدل|بس)\b", re.I)


def token_count(text):
    return len(re.findall(r"\w+(?:[-_]\w+)*|\S", text))


def features(r, overlap):
    gold = r["expected"]
    types = r["types"]
    lengths = [token_count(v) for g in gold.values() for v in vals(g)]
    width = max(lengths, default=0)
    people, dates = set(), set()
    for z, g in gold.items():
        if types[z] in {"person","list<person>"}:
            people.update(vals(g))
        if types[z] in {"date","due","datetime"}:
            dates.update(vals(g))
    def count(n):
        return str(n) if n < 3 else "3+"
    def length(n):
        return "0" if n == 0 else "1-2" if n <= 2 else "3-5" if n <= 5 else "6+"
    free = sum(types[z] in FREE for z in gold)
    shared = len(set(types.values())) < len(types)
    multi = any(len(vals(v)) > 1 for v in gold.values())
    composition = ("empty" if not gold else "mixed fields" if 0 < free < len(gold) else
                   "free only" if free else "structured shared" if shared else "structured distinct")
    n = token_count(r["message"])
    return dict(requested=len(types), populated=len(gold), absent=len(r["absent"]), values=len(lengths),
                message_length="1-5" if n<=5 else "6-10" if n<=10 else "11-20" if n<=20 else "21+",
                target_length=length(width), people=count(len(people)), dates=count(len(dates)),
                shared=shared, free=bool(free), multi=multi, overlap=overlap, long=width>5,
                history=r["history"], cue=bool(CUES.search(r["message"])),
                reviewed_distractor=any(i == r["id"] for i,z in DISTRACTORS),
                composition=composition, combination=f"{composition}, {'multi' if multi else 'single'}, {'long' if width>5 else 'short'}")


def aligned(gold, pred, dataset, slot):
    """Return witnesses for the same ordered augmenting paths as metrics._match_count."""
    edges = [[j for j,p in enumerate(pred) if values_match(g,p,slot_name=slot,dataset=dataset,
                                                           mode="normalised")] for g in gold]
    owner = {}
    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or visit(owner[j], seen):
                owner[j] = i
                return True
        return False
    for i in range(len(edges)):
        visit(i, set())
    return {i:j for j,i in owner.items()}


def trace(m, a, r, z, pred):
    """Align saved selected output to kept spans. Never search for a new threshold."""
    text = r["message"]
    options = []
    if m in NER:
        for h in a["kept"]:
            slot = h["slot"] if "slot" in h else a["labels"][h["label"]]
            if slot == z:
                options.append(dict(start=h["start"], end=h["end"], score=h.get("score", h.get("confidence"))))
        kept = sorted(options,key=lambda h:(h["start"],h["end"]))
    elif m in QA:
        h = a["trace"][z]
        options = [dict(start=h["start"], end=h["end"], score=h["margin"])]
        assert text[h["start"]:h["end"]] == h["answer"]
        kept = options if h["margin"] > 0 else []
    else:
        raw = a["rows"][a["labels"][z]]
        options = [dict(**h, score=h["probability"]) for h in decode(raw,text,.1)]
        kept = options
        if options and not r["types"][z].startswith("list<"):
            kept = [max(options,key=lambda h:h["score"])]
    for h in options:
        h["text"] = text[h["start"]:h["end"]]
    assert [h["text"] for h in kept] == pred, (m, r["id"], z)
    return kept, options


def offsets(text, value):
    return [(x.start(), x.start()+len(value)) for x in re.finditer("(?="+re.escape(value)+")", text)]


def formatting(g, p):
    if g == p:
        return None
    if g.split() == p.split():
        return "whitespace"
    if unicodedata.normalize("NFC",g) == unicodedata.normalize("NFC",p):
        return "unicode"
    if re.sub(r"\d",lambda m:str(int(m[0])),g)==re.sub(r"\d",lambda m:str(int(m[0])),p):
        return "digits"
    def strip_punct(v):
        return " ".join("".join(c for c in v if not unicodedata.category(c).startswith("P")).split())
    if strip_punct(g) and strip_punct(g) == strip_punct(p):
        return "punctuation"
    if re.search("[ء-ي]",g+p) and any(re.sub("^(?:وال|بال|لل|ال|و|ب|ل)", "", a.strip()) == b.strip()
                                     for a,b in ((g,p),(p,g)) if a.strip()!=b.strip()):
        return "clitic_hint"
    return "other"


def boundary(text, g, h):
    """Only literal, unambiguous source containment qualifies for D."""
    positions = offsets(text,g)
    if len(positions) != 1:
        return set()
    i,j = positions[0]
    l,b = h["start"],h["end"]
    l += len(text[l:b])-len(text[l:b].lstrip())
    b = l + len(text[l:b].strip())
    if max(l,i) >= min(b,j):
        return set()
    if l <= i and b >= j and (l,b)!=(i,j):
        return {"overlong"}
    if i <= l and b <= j and (l,b)!=(i,j):
        flags = {"partial_span"}
        if l>i:
            flags.add("missing_prefix")
            if ACTION.search(text[i:l].strip()):
                flags.add("action_hint")
            if re.search(r"\b(high|low|new|next|last|first|annual|كل|الجديد)\b",text[i:l],re.I):
                flags.add("modifier_hint")
        if b<j:
            flags.add("missing_suffix")
            if re.search(r"\b(to|for|إلى|الى)\s+\S",text[b:j],re.I):
                flags.add("recipient_hint")
            if re.search(r"\b(if|when|unless|إذا|لو)\b",text[b:j],re.I):
                flags.add("condition_hint")
            if ACTION.search(g) and not re.search(r"\s",text[l:b]):
                flags.add("object_hint")
        return flags
    return {"shifted_overlap"}


def diagnose(r, z, g, p, kept, options, pairs, model, outcome):
    typ = r["types"][z]
    text = r["message"]
    flags, cross, spans, distract = set(), {}, [], []
    if outcome in GOOD:
        return flags, cross, spans, distract
    flags.add(outcome)
    missing = [i for i in range(len(g)) if i not in pairs]
    extra = [j for j in range(len(p)) if j not in pairs.values()]
    if g and typ in FREE:
        flags.add("free_text")
    if any(token_count(v)>5 for v in g):
        flags.add("long")
    if list(r["types"].values()).count(typ)>1:
        flags.add("shared_schema")
    if r["history"]:
        flags.add("history_present")
    if CUES.search(text):
        flags.add("cue")
    if (r["id"],z) in REVIEW:
        flags.add("review")
    if len(p)>len(set(p)):
        flags.add("duplicate")
    if len(g)>1 or typ.startswith("list<"):
        if g:
            flags.add("list_field")
            if missing:
                flags.add("missing_member")
            if extra:
                flags.add("additional_member")
        if len(g)>1:
            flags.add("multi_value")
            if model in QA:
                flags.add("one_answer")
            if len(p)==1 and pairs:
                if 0 in pairs:
                    flags.add("first_only")
                if len(g)-1 in pairs:
                    flags.add("last_only")
            if any(sum(v in a for v in g)>1 for a in p):
                flags.add("merged_hint")
    if len(p)>1 and any(sum(q.strip() in v for q in p)>1 for v in g):
        flags.add("split_hint")
    if not missing and not extra:
        flags.add("order")
    if missing and not p:
        if model in QA:
            flags.add("rejected_correct" if aligned(g,[options[0]["text"]],r["dataset"],z)
                      else "rejected_wrong")
        elif model == UI:
            flags.add("no_pair")
        else:
            flags.add("unknown_omission")
    if model == UI and len(options)>len(p) and missing:
        if aligned([g[i] for i in missing],[v["text"] for v in options],r["dataset"],z):
            flags.add("better_alternative")
    for j in extra:
        h = kept[j]
        val = p[j].strip()
        flags.add("source_extra")
        others = [name for name, gold in r["expected"].items() if name!=z and
                  aligned(vals(gold),[p[j]],r["dataset"],name)]
        if others:
            cross[j] = others
            flags.add("cross_field")
            if any(r["types"][a]==typ for a in others):
                flags.add("same_type_match")
        reviewed = DISTRACTORS.get((r["id"],z))
        if reviewed and reviewed[0] <= h["start"]+len(p[j])-len(p[j].lstrip()) and h["end"]-len(p[j])+len(p[j].rstrip()) <= reviewed[1]:
            distract.append(j)
            flags.add("distractor")
        if any(v.strip() in val and val!=v.strip() for name, gold in r["expected"].items()
               if name!=z for v in vals(gold)):
            flags.add("includes_other_hint")
        for i in missing:
            f = formatting(g[i],p[j])
            if f and f!="other":
                flags.add(f)
            terms = boundary(text,g[i],h)
            if terms:
                spans.append([i,j,sorted(terms)])
                flags.update(terms)
    if flags.intersection({"partial_span","overlong"}):
        flags.add("boundary")
    if extra and g and not spans and not cross:
        flags.add("unlinked")
    if not flags.intersection({"boundary","cross_field","distractor","one_answer","rejected_correct",
                               "better_alternative","order","duplicate","punctuation"}):
        flags.add("unclassified")
    return flags, cross, spans, distract


def classify(rows, runs, native):
    slots, values, requests, scores = {}, [], {}, {}
    for m in MODELS:
        predictions = runs[m,"selected"]
        scores[m] = evaluate(rows,predictions)
        for k,r in rows.items():
            a = scores[m][k]
            errors, correct, tp, fp, fn = [], 0, 0, 0, 0
            meta = dict(model=m,id=r["id"],language=r["language"],dataset=k[0],agent=r["agent"],task=r["task"])
            for z,t in r["types"].items():
                s = a.slots[z]
                g,p = vals(r["expected"].get(z)), vals(predictions[k].get(z))
                kept, options = trace(m,native[m][k],r,z,p)
                pairs = aligned(g,p,k[0],z)
                assert (len(pairs),len(p)-len(pairs),len(g)-len(pairs)) == (s.tp,s.fp,s.fn)
                outcome = result_type(s)
                flags,cross,spans,distract = diagnose(r,z,g,p,kept,options,pairs,m,outcome)
                if outcome not in GOOD:
                    errors.append(z)
                elif g:
                    correct += 1
                tp += s.tp
                fp += s.fp
                fn += s.fn
                base = dict(**meta,slot=z,type=t,outcome=outcome)
                slots[m,k,z] = dict(**base,gold=g,pred=p,tp=s.tp,fp=s.fp,fn=s.fn,flags=sorted(flags),
                                    cross=cross,spans=spans,distract=distract,matched=pairs,kept=kept,options=options)
                for i,j in ([(i,pairs.get(i)) for i in range(len(g))]+
                            [(None,j) for j in range(len(p)) if j not in pairs.values()]):
                    status = "FP" if i is None else "FN" if j is None else "TP"
                    values.append(dict(**base,result=status,gold_index=i,pred_index=j,
                                       expected=g[i] if i is not None else None,
                                       predicted=p[j] if j is not None else None,
                                       match_difference=formatting(g[i],p[j]) if status=="TP" else None,
                                       source=kept[j] if j is not None else None,
                                       gold_positions=offsets(r["message"],g[i]) if i is not None else [],
                                       slot_flags=sorted(flags)))
            assert a.exact_match == (not errors)
            requests[m,k] = dict(**meta,expected=r["expected"],prediction=predictions[k],
                                 outcome="complete" if not errors else "partial" if tp else "incorrect",
                                 errors=errors,corrections=len(errors),exact_populated=correct,
                                 nonempty=bool(r["expected"]),tp=tp,fp=fp,fn=fn,**r["features"])
    return slots, values, requests, scores


def slot_summary(items):
    c = Counter(s["outcome"] for s in items)
    present = c["exact"] + c["missing"] + c["incorrect"] + c["partial_list"]
    absent = c["correct_absence"] + c["unexpected"]
    assert present + absent == len(items)
    multi = [s for s in items if len(s["gold"])>1]
    bounds = sum("boundary" in s["flags"] for s in items)
    return dict(requested=len(items), populated=present, absent=absent,
                **{z:c[z] for z in (*BAD,"exact","correct_absence")},
                **measure(*(sum(s[v] for s in items) for v in ("tp","fp","fn"))),
                overall_slot=ratio(c["exact"]+c["correct_absence"],len(items)),
                populated_exact=ratio(c["exact"],present), absent_accuracy=ratio(c["correct_absence"],absent),
                absent_fpr=ratio(c["unexpected"],absent), missing_rate=ratio(c["missing"],present),
                incorrect_value_rate=ratio(c["incorrect"]+c["partial_list"],present),
                partial_rate=ratio(c["partial_list"],present), wrong_filled_rate=ratio(c["incorrect"],present),
                zero_recovery_rate=ratio(sum(bool(s["gold"]) and not s["tp"] for s in items),present),
                boundary_rate=ratio(bounds,present),multi_support=len(multi),
                multi_exact=ratio(sum(s["outcome"]=="exact" for s in multi),len(multi)),
                presence_tp=present-c["missing"], presence_tn=c["correct_absence"],
                presence_fp=c["unexpected"],presence_fn=c["missing"])


def request_summary(req):
    n = len(req)
    c = Counter(r["outcome"] for r in req)
    empty = [r for r in req if not r["nonempty"]]
    e = sum(not r["errors"] for r in empty)
    counts = Counter(r["corrections"] for r in req)
    return dict(requests=n, complete=c["complete"], partial=c["partial"], completely_incorrect=c["incorrect"],
                empty_correct=e, empty_incorrect=len(empty)-e, nonempty_complete=c["complete"]-e,
                nonempty_zero=sum(r["nonempty"] and not r["tp"] for r in req),
                zero_tp=sum(not r["tp"] for r in req),one=counts[1], two=counts[2],
                three_plus=sum(v for k,v in counts.items() if k>=3),
                em=ratio(c["complete"],n), nonempty_em=ratio(c["complete"]-e,n-len(empty)),
                **{"mean_"+z:mean(r[z] for r in req) for z in
                   ("corrections","fn","fp","requested","populated")})


def count_errors(items):
    return Counter(f for t in items for f in t["flags"])


def distributions(model, lang, items, req, attributes):
    bad = [s for s in items if s["outcome"] not in GOOD]
    missed = sum(bool(r["errors"]) for r in req)
    totals = slot_summary(items)
    for f in attributes:
        group = [s for s in bad if f in s["flags"]]
        n = len({s["id"] for s in group})
        fp,fn = [sum(s[z] for s in group) for z in ("fp","fn")]
        yield dict(model=model,language=lang,attribute=f,layer="outcome" if f in BAD else "overlap",
                   slots=len(group), affected_requests=n,requests=len(req),incorrect_requests=missed,
                   share_failed=ratio(n,missed),share_all=ratio(n,len(req)),share_wrong_slots=ratio(len(group),len(bad)),
                   expected_in_slots=sum(len(s["gold"]) for s in group),
                   expected_share=ratio(sum(len(s["gold"]) for s in group),totals["expected_values"]),
                   lost_over_expected=ratio(fn,totals["expected_values"]),fp=fp,fn=fn,
                   fp_share=ratio(fp,totals["fp"]),fn_share=ratio(fn,totals["fn"]),
                   errors_per_request=ratio(len(group),len(req)))


def breakdowns(rows, slots, requests, results, out):
    fields = defaultdict(list)
    groups = defaultdict(list)
    attributes = sorted(set(count_errors(slots.values())) | set(RULES))
    for k,r in rows.items():
        for z,t in r["types"].items():
            fields["slot",z].append((k,z))
            fields["semantic_type",t].append((k,z))
        for name in ("language","dataset","agent","difficulty","conversation"):
            groups[name,r[name]].append(k)
        groups["task","/".join((k[0],r["agent"],r["task"]))].append(k)
        groups["schema",js(sorted(r["types"].items()))].append(k)
        groups["target","nonempty" if r["expected"] else "empty"].append(k)
        for name,v in r["features"].items():
            groups["complexity/"+name,str(v)].append(k)
    for (kind,v), keys in fields.items():
        for m in MODELS:
            data = [slots[m,k,z] for k,z in keys]
            out[kind+"_reliability"].append(dict(model=m,field=v,**slot_summary(data),
                unique_exact=sum(s["outcome"]=="exact" and all(slots[b,k,z]["outcome"]!="exact"
                             for b in MODELS if b!=m) for (k,z),s in zip(keys,data))))
    for (name,label), keys in [(("all","all"),list(rows)),*groups.items()]:
        table = []
        for m in MODELS:
            items = [slots[m,k,z] for k in keys for z in rows[k]["types"]]
            req = [requests[m,k] for k in keys]
            stats = slot_summary(items) | request_summary(req)
            counts = count_errors(items)
            stats["dominant"] = [t for t in BAD if counts[t] and counts[t]==max(counts[z] for z in BAD)]
            for flag in ("free_text","boundary","cross_field","multi_value","distractor","long","rejected_correct","shared_schema"):
                stats[flag+"_errors"] = counts[flag]
            if name in {"all","language"}:
                out["error_distribution"].extend(distributions(m,label,items,req,attributes))
                if name=="language":
                    for target,types in (("dates/times",{"date","due","time","time_range","datetime","recurrence"}),
                                         ("people",{"person","person_role","list<person>"}),
                                         ("places",{"city","location","list<location>"}),
                                         ("numbers",{"list<money_figure>","count","distance","area_m2"}),
                                         ("free",FREE)):
                        subset = [s for s in items if s["type"] in types]
                        out["language_types"].append(dict(model=m,language=label,category=target,**slot_summary(subset)))
            if name=="all":
                row = next(x for x in results if x["model"]==m and x["group"]=="selected")
                for u,v in (("tp","tp"),("fp","fp"),("fn","fn"),("exact","exact_slot_count"),
                            ("complete","exact_sample_count"),("missing","missing_slot_count"),
                            ("unexpected","unexpected_slot_count"),("nonempty_em","nonempty_em")):
                    assert stats[u]==row[v]
                assert stats["incorrect"]+stats["partial_list"]==row["incorrect_slot_count"]
                assert sum(stats[t] for t in ("complete","partial","completely_incorrect"))==273
                assert sum(stats[t] for t in ("complete","one","two","three_plus"))==273
                row.update(stats)
                out["model_metrics"].append(row)
                for flag in BAD:
                    affected = [k for k in keys if any(slots[m,k,z]["outcome"]==flag for z in rows[k]["types"])]
                    sets = [{slots[m,k,z]["outcome"] for z in requests[m,k]["errors"]} for k in affected]
                    out["contribution"].append(dict(model=m,outcome=flag,affected=len(sets),
                        independent=sets.count({flag}),shared=len(sets)-sets.count({flag}),
                        shapley_requests=sum(1/len(s) for s in sets),
                        co_occurrence={t:sum(t in s for s in sets) for t in BAD if t!=flag}))
            else:
                table.append(dict(model=m,dimension=name,group=label,**stats))
        if table:
            winners = [a["model"] for a in table if a["complete"]==max(b["complete"] for b in table)]
            for a in table:
                a["em_winners"] = winners
                a["small"] = a["requests"]<10
            file = "language_errors" if name=="language" else "complexity_errors" if name.startswith("complexity") else "task_reliability"
            out[file].extend(table)


def pool(runs, mode):
    def group(m):
        if m in QA and mode=="historical":
            return "fixed"
        if m not in NER and mode=="diagnostic":
            return "diagnostic"
        return "selected"
    return {m:runs[m,group(m)] for m in MODELS}


def coverage(rows, predictions):
    scores = {m:evaluate(rows,p) for m,p in predictions.items()}
    solved, blocked = {}, {}
    for k,r in rows.items():
        solved[k] = [m for m in scores if scores[m][k].exact_match]
        blocked[k] = [z for z in r["types"] if all(s[k].slots[z].status not in GOOD for s in scores.values())]
    return solved,blocked


def combine(rows, runs, slots, out):
    b_trace = {m:index(lines(ROOT / folder / "B.jsonl")) for m,folder in QA.items()}
    for mode in ("primary","historical","diagnostic"):
        pred = pool(runs,mode)
        total = []
        for n in (6,7):
            win, blocked = coverage(rows,{m:pred[m] for m in MODELS[:n]})
            total.extend([sum(map(bool,win.values())),sum(not b for b in blocked.values())])
        if mode!="primary":
            assert total == ([137,165,141,178] if mode=="historical" else [145,182,148,186])
        out["oracle"].append(dict(pool=mode,request6=total[0],whole6=total[1],request7=total[2],
                                  whole7=total[3],unresolved=273-total[3]))
        for k,r in rows.items():
            miss, explanations, witnesses = {}, {}, {}
            def vote(level,z,i,models,detail=None):
                out["cross_model_agreement"].append(dict(pool=mode,id=r["id"],level=level,slot=z,index=i,
                    correct=len(models),models=models,answer_pattern=detail))
            vote("request","",None,win[k])
            for z in r["types"]:
                g = vals(r["expected"].get(z))
                matches = {}
                exact, statuses = [], {}
                answers = {m:pred[m][k].get(z) for m in MODELS}
                for m,v in answers.items():
                    p = vals(v)
                    pairs = aligned(g,p,k[0],z)
                    matches[m] = pairs
                    s = score_sample({z:r["expected"][z]} if g else {},{z:v} if p else {},
                                     [] if g else [z],dataset=k[0],mode="normalised").slots[z]
                    assert s.tp == len(pairs)
                    if s.status in GOOD:
                        exact.append(m)
                    if z in blocked[k] and mode=="historical":
                        if m in QA:
                            # Historical B has its own trace. Do not import D attributes.
                            a = b_trace[m][k]
                            kept,options = trace(m,a,r,z,p)
                            statuses[m] = sorted(diagnose(r,z,g,p,kept,options,pairs,m,result_type(s))[0])
                        else:
                            statuses[m] = slots[m,k,z]["flags"]
                witnesses[z] = exact
                if statuses:
                    explanations[z] = statuses
                pattern = "same" if len(set(map(js,answers.values())))==1 else "different"
                vote("populated" if g else "absent",z,None,exact,pattern)
                for i,v in enumerate(g):
                    found = [m for m,match in matches.items() if i in match]
                    vote("value",z,i,found)
                    if not found:
                        miss.setdefault(z,[]).append(v)
            out["oracle_requests"].append(dict(pool=mode,id=r["id"],solvers=win[k],blocked=blocked[k],
                minimum=len(blocked[k]),witnesses=witnesses,missed_values=miss))
            if mode=="historical" and blocked[k]:
                attrs = set(f for d in explanations.values() for fs in d.values() for f in fs)
                out["universally_unsolved_requests"].append(dict(id=r["id"],language=r["language"],
                    agent=r["agent"],task=r["task"],message=r["message"],requested=r["types"],
                    expected=r["expected"],predictions={m:p[k] for m,p in pred.items()},blocked=blocked[k],
                    minimum=len(blocked[k]),missed_values=miss,errors=explanations,flags=sorted(attrs),
                    structured_miss=any(r["types"][z] not in FREE and z in miss for z in blocked[k]),
                    features=r["features"]))
    for mode in ("primary","historical","diagnostic"):
        subset = [x for x in out["cross_model_agreement"] if x["pool"]==mode]
        for level in ("value","populated","absent","slot","request"):
            obs = [a for a in subset if a["level"] in (("populated","absent") if level=="slot" else (level,))]
            counts = Counter(a["correct"] for a in obs)
            out["agreement_summary"].append(dict(pool=mode,level=level,n=len(obs),
                **{f"by_{i}":counts[i] for i in range(8)}))
            for a,b in combinations(FAMILIES,2):
                coverage_counts = Counter((bool(set(x["models"]) & set(FAMILIES[a])),
                                           bool(set(x["models"]) & set(FAMILIES[b]))) for x in obs)
                out["family_overlap"].append(dict(pool=mode,level=level,a=a,b=b,both=coverage_counts[True,True],
                    a_only=coverage_counts[True,False],b_only=coverage_counts[False,True],neither=coverage_counts[False,False]))


SCENARIOS = {
    "A":"Reject absent fills", "B":"Restore omitted fields", "C":"Replace zero-hit filled fields",
    "D":"Repair contained spans", "E":"Reassign cross-field hits", "F":"Complete declared lists",
    "G":"Restore free text", "H":"Restore long targets", "I":"Restore structured targets",
    "J":"Presence with saved candidates", "K":"Remove reviewed distractors",
    "AB":"Absence and omission", "GI":"All populated fields", "DE":"Boundaries and roles",
    "FE":"Lists and roles", "GA":"Free text and absence",
}


def intervene(r, pred, items, scenario):
    """Apply independently to the frozen output. Edits use original occurrence indices."""
    output = dict(pred)
    transfers = []
    for z,s in items.items():
        gold = r["expected"].get(z)
        a = s["outcome"]
        if gold is None and ("A" in scenario or scenario=="J"):
            output.pop(z,None)
            continue
        if scenario=="J":
            if s["model"] in QA and s["options"]:
                best = s["options"][0]["text"]
                output[z] = [best] if s["type"].startswith("list<") else best
            continue
        if a in GOOD:
            continue
        if gold is not None and (
            ("B" in scenario and a=="missing") or ("C" in scenario and s["pred"] and not s["tp"]) or
            ("F" in scenario and (s["type"].startswith("list<") or len(s["gold"])>1)) or
            ("G" in scenario and s["type"] in FREE) or ("I" in scenario and s["type"] not in FREE)):
            output[z] = gold
            continue
        values = dict(enumerate(s["pred"]))
        assigned = set(s["matched"])
        if "D" in scenario:
            for i,j,flags in s["spans"]:
                if i not in assigned and j in values and values[j]==s["pred"][j] and {"partial_span","overlong"}.intersection(flags):
                    values[j] = s["gold"][i]
                    assigned.add(i)
        if "E" in scenario:
            for j,names in s["cross"].items():
                if len(names)==1 and values.get(j)==s["pred"][j]:
                    transfers.append((names[0],values.pop(j)))
        if scenario=="K":
            for j in s["distract"]:
                values.pop(j)
        if scenario=="H" and "long" in s["flags"]:
            # All observed long targets are singletons in this frozen archive.
            assert len(s["gold"]) == 1
            output[z] = gold
            continue
        if list(values.values())!=s["pred"]:
            if not values:
                output.pop(z,None)
            else:
                v = list(values.values())
                output[z] = v if len(v)>1 or s["type"].startswith("list<") else v[0]
    for z,v in transfers:
        gold = vals(r["expected"][z])
        current = vals(output.get(z))
        match = lambda p: aligned(gold,p,r["dataset"],z)
        if len(match(current+[v]))>len(match(current)):
            used = set(match(current).values())
            current = [a for j,a in enumerate(current) if j in used]+[v]
            mapping = match(current)
            ordered = [current[mapping[i]] for i in sorted(mapping)]
            output[z] = ordered if len(ordered)>1 or r["types"][z].startswith("list<") else ordered[0]
    return output


def metrics(scores):
    a = summary(scores)
    return dict(precision=a["micro_precision"],recall=a["micro_recall"],f1=a["micro_f1"],
                em=a["sample_exact_match_accuracy"],nonempty_em=a["nonempty_em"])


def interventions(rows, runs, slots, scores, out):
    changed = {}
    for m in MODELS:
        base = metrics(scores[m])
        for code,title in SCENARIOS.items():
            pred,affected = {}, {}
            for k,r in rows.items():
                original = runs[m,"selected"][k]
                pred[k] = intervene(r,original,{z:slots[m,k,z] for z in r["types"]},code)
                affected[k] = sum(original.get(z)!=pred[k].get(z) for z in r["types"])
            new = evaluate(rows,pred)
            changed[m,code] = new
            gained = sum(s.exact_match and not scores[m][k].exact_match for k,s in new.items())
            lost = sum(not s.exact_match and scores[m][k].exact_match for k,s in new.items())
            d = dict(model=m,scenario=code,label=title,affected_requests=sum(map(bool,affected.values())),
                     affected_slots=sum(affected.values()),gained=gained,lost=lost,net=gained-lost)
            for key,value in metrics(new).items():
                d["baseline_"+key] = base[key]
                d[key] = value
                d["delta_"+key] = (value-base[key])*100
            out["counterfactual_metrics"].append(d)
    return changed


# Evidence, detection and interpretation. Each row links to observed witnesses below.
RULES = {
    "missing":("E1","gold","Populated key not emitted. Cause unknown without a trace."),
    "unexpected":("E2","gold","Absent key emitted. Presence FP irrespective of value count."),
    "incorrect":("E3","gold","Populated, emitted and inexact without a partial multi-answer hit."),
    "partial_list":("E6","gold","Inexact, at least one TP, multiple gold or predicted values. Includes scalar overgeneration."),
    "source_extra":("E2/3","trace","Unmatched output verified at source offsets. Grounding does not validate the role."),
    "unknown_omission":("E1","unavailable","NER field absent after decoding. Rejected proposals were not saved."),
    "rejected_correct":("E1","trace","Omitted QA best answer matches at least one target but margin is nonpositive."),
    "rejected_wrong":("E1","trace","Omitted QA best answer is wrong. Lower-ranked answers are unavailable."),
    "no_pair":("E1","trace","No source pair from saved F endpoints under the fixed 0.1 decoder. Other thresholds may differ."),
    "better_alternative":("E3","trace","UIE suppressed a matching F pair when retaining a higher product on a scalar."),
    "unlinked":("E3","gold","Wrong output with no identified containment, overlap or cross-field hit. Meaning unresolved."),
    "boundary":("E4","gold","Unmatched source slice contains or is contained by a unique literal missed target. Geometry alone cannot establish intent."),
    "partial_span":("E4","gold","Strict subinterval of unique missed target after exterior whitespace removal."),
    "overlong":("E4","gold","Strict container of unique missed target. Extra words may themselves be valid."),
    "shifted_overlap":("E4","gold","Only one end overlaps, excluded from correction D."),
    "missing_prefix":("E4","gold","Contained span starts late."),
    "missing_suffix":("E4","gold","Contained span ends early."),
    "includes_other_hint":("E4","hint","Unmatched span contains another key's literal target, possibly nested legitimately."),
    "punctuation":("E4","hint","Equal after deleting Unicode punctuation. Numeric and URL punctuation can carry meaning."),
    "whitespace":("E4","gold","Identical whitespace-split words. Normally accepted, see TP differences."),
    "unicode":("E9","gold","NFC-equivalent string pair, usually accepted."),
    "digits":("E9","gold","Equal after decimal digit folding only, usually accepted."),
    "clitic_hint":("E9","hint","One leading Arabic article or conjunction removed yields the other string. May change a name."),
    "cross_field":("E5","gold","Unmatched output matches another field's gold under that field's rules. Direction of mental confusion unknown."),
    "same_type_match":("E5","gold","Cross-field hit with identical declared type. Includes free text."),
    "multi_value":("E6","gold","Inexact slot with at least two target occurrences."),
    "list_field":("E6","gold","Inexact populated list by declaration or target count."),
    "missing_member":("E6","gold","At least one unmatched expected list member, including whole omissions."),
    "additional_member":("E6","gold","Unmatched prediction on a populated list field."),
    "duplicate":("E6","gold","Repeated output string in an erroneous slot. Repetition can be legitimate."),
    "order":("E6","gold","All occurrences matched but ordered exactness fails."),
    "first_only":("E6","gold","Only the first expected member emitted and matched."),
    "last_only":("E6","gold","Only the final expected member emitted and matched."),
    "merged_hint":("E6","hint","One answer contains multiple gold strings. Substrings may be coincidental."),
    "split_hint":("E6","hint","Multiple output strings inside one target. May reflect duplication."),
    "one_answer":("E10","trace","QA has one start/end choice on a multi-target field. Does not explain which value was returned."),
    "distractor":("E7","review","Unmatched answer contained within a reviewed non-target region for the specified field. Limited manual lower bound."),
    "cue":("E7","hint","Correction, negation or conditional cue in message. Co-occurrence only."),
    "history_present":("E7","gold","Archived history indicator. Previous values unavailable. No leakage inference."),
    "free_text":("E8","gold","Inexact populated field of type text or title. Recurrence is reported separately."),
    "long":("E8","gold","Inexact field with a target longer than five benchmark tokens."),
    "action_hint":("E8","hint","Removed prefix begins with a listed English or Arabic action."),
    "modifier_hint":("E8","hint","Removed prefix includes a listed priority or time modifier."),
    "object_hint":("E8","hint","Verb-led gold reduced to its first word."),
    "recipient_hint":("E8","hint","Truncated suffix includes a recipient-like preposition and token."),
    "condition_hint":("E8","hint","Truncated suffix includes conditional vocabulary."),
    "shared_schema":("E10","gold","Another requested key has the same input type, including absent keys."),
    "review":("E11","review","Manually flagged contract question. Never a gold correction."),
    "unclassified":("E12","unavailable","No direct boundary, role, reviewed distractor, one-answer, rejected-hit, alternative, ordering, duplicate or punctuation signal."),
}


def confidence(rows, slots, requests, out):
    for m in MODELS:
        high,low = (3.,1.) if m in QA else (.9,.5)
        data = []
        for k,r in rows.items():
            group = [slots[m,k,z] for z in r["types"]]
            h = [x["score"] for s in group for x in s["kept"]]
            all_high = bool(h) and min(h)>=high
            omitted = any(s["outcome"]=="missing" for s in group)
            for s in group:
                z = s["slot"]
                candidate = s["options"][0] if m in QA else None
                data.append(dict(model=m,id=r["id"],slot=z,outcome=s["outcome"],
                    signal="margin" if m in QA else "endpoint product" if m==UI else "span",
                    emitted=s["kept"],alternatives=s["options"] if m==UI else None,
                    best_margin=candidate["score"] if candidate else None,
                    candidate_status=next((x for x in s["flags"] if x in
                        {"rejected_correct","rejected_wrong","better_alternative","no_pair"}),None),
                    low_tp=sum(v["score"]<low and j in s["matched"].values() for j,v in enumerate(s["kept"])),
                    high_fp=sum(v["score"]>=high and j not in s["matched"].values() for j,v in enumerate(s["kept"])),
                    high_incomplete_list=("missing_member" in s["flags"] and bool(s["kept"]) and
                                          min(v["score"] for v in s["kept"])>=high),
                    all_high=all_high,omission=omitted,complete=not requests[m,k]["errors"]))
        out["confidence_diagnostics"].extend(data)
        group = {x["id"]:x for x in data if x["all_high"]}
        out["confidence_summary"].append(dict(model=m,high=high,low=low,
            high_requests=len(group),high_omitted=sum(x["omission"] for x in group.values()),
            high_complete=sum(x["complete"] for x in group.values()),
            **{v:sum(x[v] for x in data) for v in ("low_tp","high_fp","high_incomplete_list")},
            **{v:sum(x["candidate_status"]==v for x in data) if m in family else None
               for v,family in (("rejected_correct",QA),("rejected_wrong",QA),("no_pair",[UI]),("better_alternative",[UI]))}))


def priority(rows, slots, out):
    rules = {
        "A":{"duplicate","punctuation","digits","unicode","whitespace","order"},
        "B":{"cross_field","shared_schema","additional_member"},
        "C":{"missing_member","better_alternative","rejected_correct","no_pair"},
        "D":{"free_text","missing","unexpected","cross_field","distractor"},
        "E":{"multi_value","one_answer"},
        "F":{"review","cue"},
    }
    for (i,z),why in REVIEW.items():
        r = rows[tuple(i.split("/"))]
        assert z in r["types"]
        out["annotation_review"].append(dict(id=i,slot=z,language=r["language"],message=r["message"],
            expected=r["expected"],question=why,answers={m:slots[m,tuple(i.split("/")),z]["pred"] for m in MODELS}))
    for m in MODELS:
        for group,attr in rules.items():
            selected = [s for (model,k,z),s in slots.items() if model==m and s["outcome"] not in GOOD and
                        (attr.intersection(s["flags"]) or (group=="E" and rows[k]["features"]["overlap"]))]
            out["remediation"].append(dict(model=m,group=group,requests=len(set(s["id"] for s in selected)),
                slots=len(selected),expected=sum(len(s["gold"]) for s in selected),
                fp=sum(s["fp"] for s in selected),fn=sum(s["fn"] for s in selected),
                rule=sorted(attr)+(["overlap request"] if group=="E" else [])))
        for (model,k,z),s in slots.items():
            if model!=m:
                continue
            for j,others in s["cross"].items():
                for target in others:
                    out["roles"].append(dict(model=m,id=s["id"],language=s["language"],wrong=z,
                        matches=target,value=s["pred"][j],source_type=s["type"],target_type=rows[k]["types"][target],
                        absent=not s["gold"],unique=len(others)==1))
    for row in out["slot_reliability"]:
        if row["model"]!=MODELS[0]:
            continue
        name = row["field"]
        group = [a for a in out["slot_reliability"] if a["field"]==name]
        hits = [a["exact"] for a in group]
        f = [a["populated_exact"] or 0 for a in group]
        out["field_comparison"].append(dict(field=name,n=row["populated"],absent=row["absent"],
            any_exact=sum(a["correct"]>0 for a in out["cross_model_agreement"] if a["pool"]=="primary"
                          and a["level"]=="populated" and a["slot"]==name),
            min_hits=min(hits),max_hits=max(hits),ner_mean=mean(f[:4]),qa_mean=mean(f[4:6]),
            ner_minus_qa=mean(f[:4])-mean(f[4:6]) if row["populated"] else None,
            unique_uie=group[-1]["unique_exact"],small=row["populated"]<10))


def groups_for(rows):
    return list(conversation_groups(rows).values())


def sample_weights(keys,groups,rng):
    member = {k:i for i,g in enumerate(groups) for k in g}
    assert len(member)==len(keys)==sum(map(len,groups))
    return rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=REPS)[:,[member[k] for k in keys]].astype(float)


def resample(scores, keys, weights):
    def one(s):
        v = list(s.slots.values())
        return [sum(getattr(x,k) for x in v) for k in ("tp","fp","fn")]+[
            int(s.exact_match),1, int(s.exact_match and not s.expected_empty),int(not s.expected_empty),
            sum(x.status=="missing" for x in v),sum(x.status!="correct_absence" and x.status!="unexpected" for x in v),
            sum(x.status=="unexpected" for x in v),sum(x.status in ("unexpected","correct_absence") for x in v),
            sum(x.status=="incorrect" for x in v)]
    x = np.array([one(scores[k]) for k in keys],float)
    tp,fp,fn,correct,n,hit,pos,miss,pop,extra,absent,wrong = np.vstack((x.sum(0),weights@x)).T
    with np.errstate(invalid="ignore",divide="ignore"):
        return dict(f1=2*tp/(2*tp+fp+fn),em=correct/n,nonempty_em=hit/pos,missing=miss/pop,
                    fpr=extra/absent,incorrect=wrong/pop,recall=tp/(tp+fn),precision=np.where((tp+fp==0)&(fn>0),0.,tp/(tp+fp)))


def uncertainty(rows, scores, changed, slots, out):
    rng = np.random.default_rng(SEED)
    groups = groups_for(rows)
    keys = list(rows)
    w = sample_weights(keys,groups,rng)
    def emit(kind,a,b,vector,n,clusters):
        for metric,x in vector.items():
            lo,hi = np.nanpercentile(x[1:]*100,[2.5,97.5])
            out["intervals"].append(dict(kind=kind,a=a,b=b,metric=metric,n=n,clusters=clusters,
                                         estimate=x[0]*100,lower=lo,upper=hi,valid=int(np.isfinite(x[1:]).sum())))
    def diff(a,b):
        return {k:a[k]-b[k] for k in a}
    boot = {m:resample(s,keys,w) for m,s in scores.items()}
    # Additional overlapping diagnostics use the same paired draws as EM.
    for m in MODELS:
        def diagnostic_row(k):
            items = [slots[m,k,z] for z in rows[k]["types"]]
            return [sum(f in s["flags"] for s in items)
                    for f in ("boundary","cross_field","free_text","multi_value")]+[
                        len(items),sum(bool(s["gold"]) for s in items),
                        sum(bool(s["gold"]) and s["type"] in FREE for s in items),
                        sum(len(s["gold"])>1 for s in items)]
        obs = np.array([diagnostic_row(k) for k in keys],float)
        boundary_n,role_n,free_n,multi_n,all_n,pop_n,text_n,list_n = np.vstack((obs.sum(0),w@obs)).T
        with np.errstate(divide="ignore",invalid="ignore"):
            boot[m].update(boundary_per_populated=boundary_n/pop_n,cross_per_requested=role_n/all_n,
                           free_error=free_n/text_n,multi_error=multi_n/list_n)
        emit("model",m,"",boot[m],len(rows),len(groups))
    for a,b in combinations(MODELS,2):
        emit("paired",a,b,diff(boot[a],boot[b]),len(rows),len(groups))
    family = {f:{k:np.mean([boot[m][k] for m in models],axis=0) for k in boot[UI]} for f,models in FAMILIES.items()}
    for a,b in combinations(family,2):
        emit("family",a,b,diff(family[a],family[b]),len(rows),len(groups))
    for (m,code),s in changed.items():
        emit("counterfactual",m,code,diff(resample(s,keys,w),boot[m]),len(rows),len(groups))
    # A conversation spanning languages cannot be independently resampled on each side.
    mono = [g for g in groups if len({rows[k]["language"] for k in g})==1]
    lang = {}
    for l in LANGS:
        gs = [g for g in mono if rows[g[0]]["language"]==l]
        ks = [k for g in gs for k in g]
        w = sample_weights(ks,gs,rng)
        lang[l] = ({m:resample(s,ks,w) for m,s in scores.items()},len(ks),len(gs))
    for a,b in combinations(LANGS,2):
        for m in MODELS:
            emit("language",m,a+"-"+b,diff(lang[a][0][m],lang[b][0][m]),
                 f"{lang[a][1]}/{lang[b][1]}",f"{lang[a][2]}/{lang[b][2]}")
    return groups


def stratify(rows, scores, out):
    for method in ("task","task+load","full"):
        groups = defaultdict(lambda:defaultdict(list))
        for k,r in rows.items():
            f = r["features"]
            key = [r["dataset"],r["agent"],r["task"]]
            if method!="task":
                key.extend(f[x] for x in ("requested","populated","free","multi"))
            if method=="full":
                key.extend(f[x] for x in ("message_length","target_length"))
            groups[tuple(key)][r["language"]].append(k)
        for a,b in combinations(LANGS,2):
            for minimum in (1,3):
                common = [v for v in groups.values() if min(len(v[a]),len(v[b]))>=minimum]
                weights = [min(len(v[a]),len(v[b])) for v in common]
                for m in MODELS:
                    info = dict(model=m,method=method,pair=a+"-"+b,minimum=minimum,
                                matched_strata=len(common),weight=sum(weights))
                    for l in (a,b):
                        info["used_"+l] = sum(len(v[l]) for v in common)
                        info["excluded_"+l] = sum(r["language"]==l for r in rows.values())-info["used_"+l]
                        info["em_"+l] = ratio(sum(w*mean(scores[m][k].exact_match for k in v[l])
                                                  for w,v in zip(weights,common)),sum(weights))
                    info["em_difference_pp"] = 100*(info["em_"+a]-info["em_"+b]) if common else None
                    out["strata"].append(info)


def run():
    OUT.mkdir(exist_ok=True)
    if not __debug__:
        raise RuntimeError("Archive validation requires Python assertions. Remove -O.")
    rows = development()
    runs, results, configs, native = load_runs(rows)
    overlap = {x["dataset"]+"/"+x["id"] for x in records(ROOT / "slot_filling_research/overlap_cases.csv")}
    assert len(overlap)==16 and overlap<={r["id"] for r in rows.values()}
    for r in rows.values():
        r["features"] = features(r,r["id"] in overlap)
    slots,values,requests,scores = classify(rows,runs,native)
    out = defaultdict(list)
    out.update(value_errors=values,slot_errors=list(slots.values()),request_errors=list(requests.values()),
               configuration_metrics=results)
    breakdowns(rows,slots,requests,results,out)
    for a in out["model_metrics"]:
        events = Counter(v["result"] for v in values if v["model"]==a["model"])
        assert all(events[z.upper()]==a[z] for z in ("tp","fp","fn"))
        assert abs(sum(x["shapley_requests"] for x in out["contribution"] if x["model"]==a["model"])-273+a["complete"])<1e-8
    combine(rows,runs,slots,out)
    changed = interventions(rows,runs,slots,scores,out)
    confidence(rows,slots,requests,out)
    priority(rows,slots,out)
    evidence(rows,runs,native,slots,values,out)
    groups = uncertainty(rows,scores,changed,slots,out)
    stratify(rows,scores,out)
    for n,g in enumerate(groups):
        out["groups"].extend(dict(id=rows[k]["id"],cluster=n,language=rows[k]["language"],
                                  chain=rows[k].get("chain")) for k in g)
    for name,items in out.items():
        write(name,items)
    unresolved_digest = hashlib.sha256(js(sorted(x["id"] for x in out["universally_unsolved_requests"])).encode()).hexdigest()
    manifest = dict(historical_unresolved_ids_sha256=unresolved_digest,seed=SEED,replicates=REPS,dev_ids=list(rows),clusters=len(groups),configs=configs,
        pools={"primary":"selected D/D + F/schema/0.1","historical":"selected NER + B/B + F/schema/0.1",
               "diagnostic":"selected NER + C/C + D/native/0.5"},
        files={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted({a["source"] for a in configs})},
        scoring_sha256=hashlib.sha256((ROOT.parent/"evaluation/metrics.py").read_bytes()).hexdigest())
    (OUT/"configuration_manifest.json").write_text(json.dumps(manifest,indent=2))
    return rows,slots,requests,out


def evidence(rows,runs,native,slots,values,out):
    # B endpoint audit is tied to those question templates. Keep separate from selected D.
    for a in records(ROOT/"xlm_roberta_qa_study/unaligned.csv"):
        if a["normalised"]=="False":
            k = ast.literal_eval(a["key"])
            assert a["value"] in vals(rows[k]["expected"][a["slot"]])
            out["alignment_review"].append(dict(**a,config="B",message=rows[k]["message"],
               emitted=runs[a["model"],"fixed"][k].get(a["slot"])))
    for a in records(U/"candidates.csv"):
        if a["name"]=="F":
            k = ast.literal_eval(a["key"])
            s = slots[UI,k,a["slot"]]
            out["endpoint_support"].append(dict(**a,omitted=not s["pred"]))
    assert len(out["endpoint_support"])==516
    for m in MODELS:
        for l in LANGS:
            events = [v for v in values if v["model"]==m and v["language"]==l]
            accepted = Counter(v["match_difference"] for v in events if v["result"]=="TP")
            for label,regex in (("arabic_digits",r"[٠-٩۰-۹]"),("arabic_punctuation",r"[،؛؟]"),
                                ("both_scripts",r"(?=.*[ء-ي])(?=.*[a-zA-Z])"),("all",r".")):
                ks = [k for k,r in rows.items() if r["language"]==l and re.search(regex,r["message"],re.S)]
                group = [slots[m,k,z] for k in ks for z in rows[k]["types"]]
                out["surface"].append(dict(model=m,language=l,subset=label,requests=len(ks),
                    **slot_summary(group),**{"accepted_"+z:accepted[z] if label=="all" else None
                    for z in ("whitespace","unicode","digits","clitic_hint","other")}))
        original = runs[m,"selected"]
        for method in ("trim","nfc","punctuation","deduplicate"):
            pred = {}
            for k,answer in original.items():
                pred[k] = {}
                for z,v in answer.items():
                    items = vals(v)
                    if method=="deduplicate":
                        items = list(dict.fromkeys(items))
                    else:
                        edits = {"trim":str.strip,"nfc":lambda s:unicodedata.normalize("NFC",s),
                                 "punctuation":lambda s:s.strip().rstrip(".,!?،؟")}
                        items = [edits[method](a) or a for a in items]
                    pred[k][z] = items if isinstance(v,list) else items[0]
            for mode in ("strict","normalised"):
                old = evaluate(rows,original,mode)
                new = evaluate(rows,pred,mode)
                out["postprocessing"].append(dict(model=m,mode=mode,rule=method,
                    gained=sum(x.exact_match and not old[k].exact_match for k,x in new.items()),
                    lost=sum(not x.exact_match and old[k].exact_match for k,x in new.items()),
                    delta_f1=100*(metrics(new)["f1"]-metrics(old)["f1"]),
                    changed_slots=sum(v!=pred[k][z] for k,p in original.items() for z,v in p.items())))
    # Supplemental Stanza runs are outside the primary and oracle pools.
    for splitter in ("builtin","stanza"):
        path = ROOT/"gliner_x_stanza_study"/splitter/"dev"/CONFIGS["X"]/"predictions.jsonl"
        predictions = {k:a["prediction"] for k,a in index(lines(path)).items()}
        assert predictions.keys()==rows.keys()
        for language in ("all",*LANGS):
            sub = {k:r for k,r in rows.items() if language in ("all",r["language"])}
            ans = {k:predictions[k] for k in sub}
            for mode in ("normalised","strict"):
                out["splitter"].append(dict(splitter=splitter,language=language,mode=mode,
                                            **summary(evaluate(sub,ans,mode))))
    for k,r in rows.items():
        for z,g in r["expected"].items():
            for v in vals(g):
                if v not in r["message"]:
                    out["annotation_review"].append(dict(id=r["id"],slot=z,language=r["language"],
                         message=r["message"],expected=r["expected"],question="Nonliteral target. Check attached forms and normalised equivalents.",
                         answers={m:slots[m,k,z]["pred"] for m in MODELS}))
    # Same message/schema, conflicting gold only flags a review, history can differ.
    repeated = defaultdict(list)
    for r in rows.values():
        repeated[r["message"],tuple(sorted(r["types"].items()))].append(r)
    for batch in repeated.values():
        if len({json.dumps(r["expected"],sort_keys=True) for r in batch})>1:
            for r in batch:
                out["annotation_review"].append(dict(id=r["id"],message=r["message"],expected=r["expected"],
                    question="Same message and schema with differing gold. Check history and task."))


def textcell(x):
    if x is None:
        return "—"
    if isinstance(x,float):
        return f"{x:.2f}"
    if isinstance(x,list):
        return ", ".join(map(str,x)) or "—"
    return str(x).replace("|","\\|").replace("\n"," ")


def table(data,columns):
    names = columns.split()
    def line(seq):
        return "| "+" | ".join(textcell(v) for v in seq)+" |"
    return "\n".join([line(names),line(["---"]*len(names))]+[line(r.get(k) for k in names) for r in data])


def pct(x):
    return f"{x:.2%}" if x is not None else "—"


def rates(data):
    return [{k:pct(v) if isinstance(v,float) and not k.startswith(("mean_","delta_")) else v
             for k,v in x.items()} for x in data]


def doc(name,title,*blocks):
    (OUT/(name+".md")).write_text("\n\n".join(["# "+title,*blocks])+"\n",encoding="utf8")


def chart(name,title,labels,columns,matrix,unit="%",scale=None):
    """Self-contained SVG with numeric labels and a shared scale within each panel."""
    width = max(92,min(185,900//len(columns)))
    left = 200
    w,h = left+width*len(columns)+22,124+len(labels)*32
    cells = []
    def label(x,y,s,color="#17324a",size=13,anchor="start"):
        cells.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
    maxval = scale or max(abs(x or 0) for line in matrix for x in line) or 1
    label(16,30,title,size=19)
    label(16,53,f"{unit}   ·   darker cells show larger magnitudes   ·   — unavailable",size=12)
    for j,col in enumerate(columns):
        label(left+width*(j+.5),83,col,anchor="middle")
    for i,(row,line) in enumerate(zip(labels,matrix,strict=True)):
        y = 94+i*32
        label(16,y+20,row)
        for j,v in enumerate(line):
            x = left+j*width
            intensity = min(abs(v or 0)/maxval,1)
            rgb = (18,97,121) if (v or 0)>=0 else (175,60,32)
            fill = "#"+"".join(f"{int(248*(1-intensity)+c*intensity):02x}" for c in rgb)
            cells.append(f'<rect x="{x}" y="{y}" width="{width-3}" height="29" rx="3" fill="{fill}"/>')
            t = "—" if v is None else str(v) if isinstance(v,int) else f"{v:.1f}"
            label(x+width*.5,y+20,t,"#fff" if intensity>.68 else "#122d41",anchor="middle")
    content = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Arial,sans-serif"><rect width="100%" height="100%" fill="white"/>'
    (OUT/(name+".svg")).write_text(content+"".join(cells)+"</svg>")


def charts(out):
    data = out["model_metrics"]
    for name,title,cols,unit in [
        ("outcomes","Incorrect requested fields by outcome",list(BAD),"Slots"),
        ("accuracy","Correct extraction at each level",["recall","overall_slot","populated_exact","em","nonempty_em"],"%"),
        ("omissions","Missed fields and false fills",["missing_rate","absent_fpr"],"%")]:
        chart(name,title,MODELS,cols,[[a[c]*(100 if unit=="%" else 1) for c in cols] for a in data],unit)
    cols = ["missing_rate","absent_fpr","incorrect_value_rate"]
    chart("families","Mean error rates within family",list(FAMILIES),cols,
          [[100*mean(a[c] for a in data if a["model"] in ms) for c in cols] for ms in FAMILIES.values()])
    chart("languages","Field errors by message language",
          [f'{a["model"]} / {a["group"]}' for a in out["language_errors"]],cols,
          [[100*a[c] for c in cols] for a in out["language_errors"]])
    fields = sorted(out["field_comparison"],key=lambda x:-x["n"])
    acc = {(x["field"],x["model"]):x["populated_exact"] for x in out["slot_reliability"]}
    chart("fields","Populated field error rate", [f'{x["field"]} ({x["n"]})' for x in fields],MODELS,
          [[100*(1-acc[x["field"],m]) if x["n"] else None for m in MODELS] for x in fields])
    comp = {(v["group"],v["model"]):v for v in out["complexity_errors"] if v["dimension"]=="complexity/populated"}
    levels = sorted(set(k[0] for k in comp))
    chart("complexity","Request EM by populated field count",
          [f'{l} fields (n={comp[l,UI]["requests"]})' for l in levels],MODELS,
          [[100*comp[l,m]["em"] for m in MODELS] for l in levels])
    a = out["agreement_summary"][:5]
    chart("shared","How many models solve the same item?",[x["level"] for x in a],list(range(8)),
          [[x[f"by_{i}"] for i in range(8)] for x in a],"Items")
    for metric,title in (("f1","Value F1"),("em","Request EM")):
        d = {(a["scenario"],a["model"]):a["delta_"+metric] for a in out["counterfactual_metrics"]}
        chart("delta_"+metric,title+" gains under gold interventions",list(SCENARIOS),MODELS,
              [[d[c,m] for m in MODELS] for c in SCENARIOS],"Percentage points")
    top = Counter(z for x in out["universally_unsolved_requests"] for z in x["blocked"]).most_common(15)
    chart("blockers","Historical whole-slot blockers",[z for z,n in top],["Requests"],[[n] for z,n in top],"Count")
    solved = {m:{a["id"] for a in out["request_errors"] if a["model"]==m and not a["errors"]} for m in MODELS}
    chart("agreement","Complete requests shared and disputed",MODELS,MODELS,
          [[len(solved[a]&solved[b]) if i>=j else len(solved[a]^solved[b]) for j,b in enumerate(MODELS)]
           for i,a in enumerate(MODELS)],"Counts · lower incl. diagonal = both correct · upper = exactly one correct")


def examples(rows,slots,requests,out):
    cases = defaultdict(list)
    topics = [
        ("E1 omission","missing","Check candidate availability before evaluating thresholds."),
        ("E2 false fill","unexpected","The output is grounded but absent for this role. Evaluate explicit negative examples."),
        ("E3 substitution","incorrect","A filled field has no matching value. Inspect alternatives and role descriptions."),
        ("E4 boundary","boundary","Containment supports a boundary mismatch. Check start and end supervision."),
        ("E5 role","cross_field","An unmatched prediction equals another target. Contrast sibling roles while permitting nesting."),
        ("E6 list","multi_value","The complete list failed. Inspect member coverage and multi-span decoding."),
        ("E7 distractor","distractor","An unmatched output lies in a reviewed non-target region. Test hard negatives."),
        ("E8 free text","free_text","Check action scope, modifiers and annotation guidance."),
        ("E9 alignment","","Five unsupported QA B target occurrences across only two messages, plus an accepted Arabic control. Verify offsets before attributing to learning."),
        ("E10 overlap","","Gold requires overlap. Compare independent roles with flat spans."),
        ("E11 review","","Request annotation guidance before changing any label."),
        ("E12 uncertain","unclassified","Evidence is inconclusive. Inspect rejected candidates or clarify intent."),
        ("Shared failure","","No model completed the request. Compare failed keys before considering model selection."),
        ("Only one winner","","Compare the only complete output to the other roles and spans."),
        ("QA advantage","","Only QA among QA and NER completes the turn. Inspect question-specific scope."),
        ("NER advantage","","NER succeeds while both QA runs fail. Check rejected answers and list coverage."),
        ("UIE unique","","Only UIE succeeds. Compare its role prompts and multi-value support."),
    ]
    for k,r in rows.items():
        for m in MODELS:
            for z in r["types"]:
                for i,(_,f,_) in enumerate(topics):
                    if f in slots[m,k,z]["flags"]:
                        cases[i].append((k,m,z))
        w = {m for m in MODELS if not requests[m,k]["errors"]}
        flags = {9:r["features"]["overlap"] and len(w)<7,
                 10:any(x["id"]==r["id"] for x in out["annotation_review"]),
                 12:not w,13:len(w)==1,14:w & QA.keys() and not w & NER.keys(),
                 15:w & NER.keys() and not w & QA.keys(),16:w=={UI}}
        for i,ok in flags.items():
            if ok:
                cases[i].append((k,None,None))
    for a in out["alignment_review"]:
        cases[8].append((ast.literal_eval(a["key"]),a["model"],a["slot"]))
    accepted = next(a for a in out["value_errors"] if a["language"]=="ar" and a["match_difference"]=="clitic_hint")
    cases[8].append((tuple(accepted["id"].split("/")),accepted["model"],accepted["slot"]))
    blocks = ["Development only. All seven primary answers plus separate B evidence for endpoint checks. Coordinates and indices start at zero."]
    for i,(label,_,why) in enumerate(topics):
        selected = {}
        for l in (*LANGS,None,None):
            for k,m,z in cases[i]:
                if (not l or rows[k]["language"]==l) and k not in selected:
                    selected[k] = m,z
                    break
            if len(selected)>=3:
                break
        blocks += ["## "+label,why]
        for k,(m,z) in selected.items():
            r = rows[k]
            blocks.extend([f'### {r["id"]} · {r["language"]} · {r["agent"]} / {r["task"]}',
                     js(r["message"]), "Requested fields · "+js(r["types"]),"Expected · "+js(r["expected"])])
            if i==8:
                evidence_b = [a for a in out["alignment_review"] if ast.literal_eval(a["key"])==k]
                if evidence_b:
                    blocks.append("B only · "+js(evidence_b))
                else:
                    blocks.append("Arabic control · Accepted clitic difference. This already receives credit and needs no repair. "+js(accepted))
            elif m:
                s = slots[m,k,z]
                blocks.append("Evidence · "+js({key:s[key] for key in ("model","slot","flags","gold","kept","cross","spans","distract","options")}))
                if i==6:
                    blocks.append("Reviewed region · "+js(DISTRACTORS[r["id"],z]))
            elif i==10:
                blocks.extend(x["question"] for x in out["annotation_review"] if x["id"]==r["id"])
            blocks.append(table([dict(model=b,output=js(requests[b,k]["prediction"]),
                              incorrect=js({f:slots[b,k,f]["flags"] for f in requests[b,k]["errors"]}))
                              for b in MODELS],"model output incorrect"))
    doc("representative_examples","Annotated development examples",*blocks)


def reports(rows,slots,requests,out):
    data = out["model_metrics"]
    def subset(name, **where):
        return [a for a in out[name] if all(a[k]==v for k,v in where.items())]
    def grid(name,cols,**where):
        return table(subset(name,**where),cols)
    def rategrid(name,cols,**where):
        return table(rates(subset(name,**where)),cols)
    perf = table(rates(data),"model tp recall precision f1 overall_slot populated_exact em nonempty_em absent_fpr")
    counts = table(data,"model missing unexpected incorrect partial_list exact correct_absence complete")
    intervals = "a b metric n clusters estimate lower upper"
    deltas = grid("counterfactual_metrics","scenario label delta_f1 delta_em net",model="Saudi")
    u = out["universally_unsolved_requests"]
    blockers = Counter(z for x in u for z in x["blocked"])
    flags = Counter(f for x in u for f in x["flags"])
    hist = Counter(x["minimum"] for x in u)
    assert len(u)==95 and hist=={1:80,2:11,3:4}
    errors = [s for s in slots.values() if s["outcome"] not in GOOD]
    ranked = Counter("contained/overlong wrong" if s["outcome"]=="incorrect" and "boundary" in s["flags"]
                     else "other wrong" if s["outcome"]=="incorrect" else s["outcome"] for s in errors)
    leaders = table([dict(error=z,slots=n,share=pct(n/len(errors))) for z,n in ranked.most_common()],"error slots share")
    recommendations = """1. **Audit and label business examples independently** · Highest information value, moderate effort. Double-label scope, absence and role contrasts, including Arabic and corrections. Start with title, query and place. Freeze separate training and validation conversations. Keep this benchmark out of training.
2. **Compare supervised adaptation of Saudi and Multi** · High value, moderate implementation effort once labels exist. Include explicit negative fields and full-span boundaries. Compare non-empty request EM at a common 5% absent-field budget against frozen references. Track both languages, latency and the cost of stricter thresholds.
3. **Test an independent schema-conditioned span head** · Higher effort, broader structural coverage. Share the encoder, condition each role on business descriptions, predict presence and multiple spans, permit overlapping roles. Compare with adapted NER, ablating presence and descriptions separately. Require gains outside overlap cases too."""
    doc("recommendations","Next experiments in priority order",recommendations,
        "The order reflects implementation dependencies and observed failure volume. No outcome here estimates training gain. Independent labels and evaluation rights remain prerequisites. No training, routing, new inference or follow-on experiment was started.")
    summary = """**Prioritise missed fields and business span boundaries.** Saudi recovers 277/516 values and completes 91/273 requests. X completes one more non-empty request than Saudi (75 versus 74 of 254). Their paired EM difference is 1.10 points with a 95% interval from −4.69 to +6.76. Development selection and related requests limit generalisation."""
    doc("executive_summary","Stage 3.3 · Where extraction fails",summary,
        "## 1 · Accuracy",perf,
        "Recovery is recall. Overall slot accuracy credits 769 opportunities to leave a field empty. Populated accuracy and non-empty EM expose the harder work.",
        "## 2–5 · Five disjoint error patterns",leaders,
        """These are model × slot observations across seven fixed systems. Omitted keys account for 1,527/2,068 lost values. Absent fills supply 761/1,337 excess values. Omissions affect more failed requests than any other single outcome for each model. For Saudi they occur in 148/182 failures and alone explain 81. Partial lists take precedence over boundary subtypes in this table.""",
        "## 6–8 · Language and reliable fields",
        """English and Arabic both show extensive free-text omission. All seven conversation-bootstrap EM contrasts include zero. Fully matched strata are too sparse for a causal conclusion. No populated field with at least ten cases reaches 80% exact for every model. Six models get at least 18/22 person fields and 23/28 cities. The best title result is 9/34. No model solves text (0/6) or person_role (0/5), both small samples.""",
        "## 9 · The 95 residual requests",
        """The historical QA B pool lacks a correct prediction for 114 populated fields. Eighty requests need one new correct field, eleven need two and four need three. Title blocks 18, query and place 11 each. In 54 requests at least one blocker is free text. Using QA D leaves 93 incomplete. These oracles require gold selection.""",
        "## 10–13 · What might help",
        """Deduplication adds one Saudi completion. Trimming mainly affects strict QA comparisons. Presence alone cannot generate a missing span. Removing every absent fill gains 13 Saudi requests, restoring all omissions with gold gains 81. For QA, previously rejected candidates make presence a valuable research signal. Business-specific labels are most relevant to omission, role, long-answer and scope errors. The table shows independent Saudi simulations in percentage points. See [all models](counterfactual_analysis.md).""",
        deltas,"## 14–16 · Investment decision",recommendations)
    doc("methodology","Reproduction and limits",
        """From the repository root run python -B -m experiments.comprehensive_error_analysis in the existing benchmark environment. Requires NumPy and local archives. Only this results folder is written. The manifest lists sources, hashes, frozen identities and 273 development IDs. The runner never opens mixed all.jsonl files. It reads dev membership from split.json, the first 273 dev rows of replacement_analysis/request_classification.csv for history and difficulty, QA D request and field archives for gold, schema, chains and messages, and checks original QA diagnostics. Empty schemas survive via request records. Reference metrics come from uie_m_study/comparison.csv, NER frozen settings and dev reports, QA summaries and OOF tables. Stanza comparisons use dev only.""",
        f"""Verified 273 turns, 254 populated, 19 empty, 1,262 requested fields, 493 populated, 769 absent and 516 values. All seven primary strict and normalised totals match the archives including 0 failures and 0 unrequested keys. No unresolved discrepancy. Across all primary runs there are {len(slots):,} slot decisions, {len(requests):,} requests and {sum(x['predicted_values'] for x in data):,} emitted values. Each TP appears once with both indices, each FN and FP once alone. Every emitted source slice was checked. {len(out["configuration_metrics"])} configuration records include aliases for historical baselines and conservative OOF runs.""",
        "## Unit definitions",
        """Original score_sample and aggregate_metrics decide all totals and simulations. Strict requires exact strings, shape and ordered values for slot exactness. Normalised includes Unicode NFC, whitespace, case, decimal and field-specific affix rules, allowing scalar/singleton equivalence. Value counts use maximum one-to-one matching within fields. The same augmenting path order identifies witnesses and is checked against every official count. Tied assignments may not be unique. Excess values are FP, missed values FN. Precision is TP/(TP+FP), recovery TP/516. F1 uses pooled counts. Undefined metrics remain blank.""",
        """Presence ignores value correctness. Exact slot rate counts exact populated and correct absent divided by 1,262. Missing, wrong-filled, partial and boundary rates divide by populated support. Incorrect-value rate combines wrong-filled and partial. Zero recovery includes complete omissions. Multi success requires at least two gold members. Request EM requires original exactness. Partial requests have a TP and at least one field error. Completely incorrect means inexact with zero TP, including false fills on empty targets. An empty schema can earn exactness with no model call. False-empty rate divides by successful non-empty turns. Request correction counts use entire fields. Mean FN and FP are per request.""",
        "## Reliability",
        """Seed 42, 5,000 percentile resamples of 225 intact development groups from the original chain and near-duplicate algorithm restricted to dev. Every paired contrast uses the same resampled groups and recomputes ratios from counts. Family estimates average model metrics equally inside each draw. Language populations resample single-language groups independently and exclude any mixed-population cluster from contrasts. Unadjusted levels use all turns. Intervals are pointwise, in percent or percentage points, with valid replicates and support in intervals.csv. No adjustment for selection or multiple comparisons. Treat support below ten as small. Development-selected differences do not estimate production gain.""",
        "## Tests and scope",
        """The restricted suite passed 134 tests including 15 archive regressions. Thirteen excluded tests comprise three FullDatasetTests, test_all_schemas, GLiNER2 test_persistence and test_frozen_ids, Saudi test_save_and_partition, five Stanza NativeTests and UIE test_live_worker. They require mixed data or live runtime/model processing. Mocked adapters and local offline tokenizer checks were permitted. No model inference, access to held-out examples or predictions, new model selection, training or benchmark edits. Reuse requires matching local archives. Reports contain private messages and stay under the ignored results directory.""")
    rules = []
    for f,(e,level,rule) in sorted(RULES.items(),key=lambda item:int(item[1][0][1:].split("/")[0])):
        hits = [s for s in errors if f in s["flags"]]
        rules.append(dict(code=e,attribute=f,evidence=level,rule=rule,n=len(hits),
                     examples=[s["id"]+"/"+s["slot"]+"/"+s["model"] for s in hits[:3]]))
    doc("error_taxonomy","Outcome and evidence dictionary",
        """The six exclusive statuses are exact (populated and correct), correct_absence, missing, unexpected, incorrect and partial_list. The final four account for every failed slot. A matched scalar with excess returns counts as a partial multi-answer output. In the five-pattern executive view only incorrect is subdivided by containment.""",
        """Other flags overlap. Gold indicates an observable comparison, trace indicates saved candidate evidence, review indicates a manual scope decision, hint indicates a heuristic and unavailable indicates incomplete attribution. No flag establishes internal reasoning. In error_distribution.csv counts and FP/FN shares are for affected slots including their other values. Denominators are all requests, failed requests, erroneous slots, all gold values or benchmark FP/FN as named. Only outcome rows can be added.""",
        table(rules,"code attribute evidence rule n examples"),
        """E9 residual endpoint failures are documented separately for QA B in alignment_review.csv. Whitespace and affix matches already accepted appear in value_errors.csv and surface.csv. E10 conflicts use the saved role overlap audit. E11 uses the manual queue and literal checks. E12 preserves uncertainty. A sibling match is lexical evidence only. Examples under E9 include both unsupported B targets and an already accepted Arabic control. Negation, cancellation, names and conditionals outside reviewed intervals are not assigned causal labels.""")


    doc("model_comparison","Seven frozen configurations",perf,
        "![Levels](accuracy.svg)",counts,"![Mutually exclusive errors](outcomes.svg)",
        "## Value counts and strict comparison",
        rategrid("model_metrics","model expected_values predicted_values tp fp fn strict_tp strict_fp strict_fn strict_micro_precision strict_micro_recall strict_micro_f1 inference_failure_count"),
        "## Presence and slot correctness",
        rategrid("model_metrics","model presence_tp presence_fp presence_tn presence_fn absent_accuracy partial_rate wrong_filled_rate zero_recovery_rate false_empty_prediction_rate"),
        "![Omissions](omissions.svg)","## Requests",
        grid("model_metrics","model complete partial completely_incorrect empty_correct empty_incorrect nonempty_complete nonempty_zero zero_tp one two three_plus mean_corrections mean_fn mean_fp"),
        "## Overlapping evidence and disjoint outcomes",
        table([{"attribute":f,**{m:sum(f in s["flags"] and s["model"]==m for s in errors) for m in MODELS}}
               for f in RULES],"attribute "+" ".join(MODELS)),
        """All seven lose most recall from omitted fields and their largest single FP component is absent fills. mDeBERTa and UIE have more unexpected than missing fields, while omissions affect more requests. XLM-R omits 361 populated keys. A field can generate several excess values. Full per-outcome contributions are in error_distribution.csv.""",
        "![Family comparison](families.svg)",grid("intervals",intervals,kind="family"),
        "## Historical controls",
        *[("### "+name+"\n\n"+rategrid("configuration_metrics","model config micro_f1 sample_exact_match_accuracy absent_slot_fpr missing_slots unexpected_slots",group=name)) for name in ("selected","fixed","conservative","diagnostic")],
        """Separate calibration, legacy OOF and task-aware H rows are in configuration_metrics.csv. Diagnostic C adds task metadata and differs in wording. Its improvements over D do not isolate task identity. Conservative QA uses D category_5 OOF, while conservative UIE is the archived apparent F/native/0.85. See configuration_manifest.json for identities.""")
    doc("language_analysis","Language, composition and surface form",
        rategrid("language_errors","model group requests expected_values populated absent precision recall f1 overall_slot populated_exact em nonempty_em absent_fpr"),
        "![Language](languages.svg)",
        grid("language_errors","model group missing unexpected incorrect partial_list free_text_errors boundary_errors cross_field_errors rejected_correct_errors"),
        """Saudi completes 52/177 English and 31/76 Arabic requests. It misses 64/76 English free-text fields and 31/37 Arabic ones. Exact person-related fields are 30/45 and 10/16, places 25/47 and 9/13, dates and times 53/72 and 26/33, numbers 13/21 and 4/6. Composition and small supports preclude causal interpretation. All English minus Arabic request EM intervals include zero. Mixed has just 20 turns. See language_types.csv, surface.csv and the language rows of error_distribution.csv.""",
        grid("intervals",intervals,kind="language",metric="em"),"## Common support",
        """Compare EM inside shared strata, weighting each by the smaller side's support. Task includes dataset and agent. Load adds exact requested and populated counts, free text and multiple targets. Full adds message and longest-target bins. Minimum 1 is exploratory. Minimum 3 per language leaves no fully matched stratum. No adjusted population effect is identified. See strata.csv for every model and pair.""",
        grid("strata","method minimum matched_strata used_en used_ar excluded_en excluded_ar em_difference_pp",model="Saudi",pair="en-ar"),
        "## Token and boundary checks",
        rategrid("splitter","splitter language mode sample_count micro_f1 sample_exact_match_accuracy"),
        """Switching X to Stanza changes overall normalised F1 from 57.24% to 56.56% and Arabic from 52.13% to 50.00%, even as strict Arabic F1 rises. This comparison cannot attribute individual errors to segmentation. Original QA B endpoint enumeration left 3 mDeBERTa and 2 XLM-R values unsupported after normalisation. These bounds are specific to B. F endpoints can represent all 516 UIE values. GLiNER-X has a 12-word width cap. Dev-only per-value NER tokenizer decisions and rejected spans are unavailable, so no primary miss is automatically blamed on tokenisation or truncation.""",
        """Of all primary matched occurrences, 125 differ only by whitespace and 29 have a possible Arabic clitic difference. These already score as hits. Arabic punctuation, Arabic digits and dual-script indicators are descriptive subsets. No verified transliteration or history-leakage label is available. Among 125 populated Arabic fields Saudi has 6 containment mismatches versus 23/325 English. Multi shows the reverse direction with 19/125 versus 24/325. QA rejected matching candidates on 17/125 and 48/125 Arabic keys (mDeBERTa and XLM-R) versus 68/325 and 109/325 English. There is no uniform language penalty. No out-of-message output survived. Saved predictions cannot distinguish repeated identical source references by intent.""")
    doc("slot_analysis","Field reliability and business roles",
        """No field with ten populated observations reaches 80% exact across all seven. Person and city are comparatively strong in six models. City is exact 28/28 for v2.1, yet wrong city assignments can harm absent-field accuracy. Dates vary from 5 to 49 exact out of 54. Figures show a 56-point NER family advantage over QA across 13 populated slots. QA leads on content by 20 points, entirely from mDeBERTa's 4/10. UIE uniquely solves five query fields and three focus fields. Sparse results need replication.""",
        """Text and person_role have no exact winner on six and five populated examples. Recurrence has only two cases solved by any model out of seven. Notes has no positives. Deterministic checks are plausible for conventional formatting, counts and explicit time strings, subject to role ambiguity. Title, query and action scope warrant supervision. See slot_reliability.csv and semantic_type_reliability.csv for every requested denominator. The table uses exact populated counts and equal-weight model-family means. Rows with zero positive support are undefined.""",
        "![Fields](fields.svg)",
        table([dict(x,ner_mean=pct(x["ner_mean"]) if x["n"] else None,
                    qa_mean=pct(x["qa_mean"]) if x["n"] else None) for x in sorted(out["field_comparison"],key=lambda a:-a["n"])],
              "field n absent min_hits max_hits any_exact ner_mean qa_mean unique_uie"),
        "## Sibling target hits",
        """Across systems, 404 erroneous slots contain an answer matching another key, 68 with the same declared type. The strongest recurring patterns involve geography, time and original versus replacement dates. The table counts links, so one answer can contribute several. Source or destination and sender or recipient pairs without separate annotated keys cannot be verified. Multiple amounts can share a list instead of separate business roles. Person_role is distinct from a person name.""",
        table([dict(emitted=a,target=b,hits=n) for (a,b),n in Counter((x["wrong"],x["matches"]) for x in out["roles"]).most_common()],
              "emitted target hits"))
    taskcols = "group requests mean_requested mean_populated precision recall f1 overall_slot em dominant free_text_errors cross_field_errors unexpected em_winners"
    doc("task_analysis","Task and agent reliability",
        """Saudi completes 57/189 Personal and 34/84 Site requests. Schedule meeting (10/17) and calendar ask (8/14) are candidates for further controlled evaluation. Email draft (1/15, 12 free-text errors) is scope-sensitive. Ask to move (0/8, six cross-field hits) merits role review. Site assessment has 10/25 exact and unexpected keys lead its error count. These are selected-model observations. Hindsight winners include ties and have no routing validation. Small groups below ten are exploratory.""",
        "## Saudi task detail",rategrid("task_reliability",taskcols,dimension="task",model="Saudi"),
        "## Agent detail",rategrid("task_reliability","model group requests precision recall f1 overall_slot em dominant",dimension="agent"),
        "All models, dataset, agent, task, schema (sorted field/type pairs), turn, difficulty and target-state breakdowns appear in task_reliability.csv.")
    doc("complexity_analysis","Request complexity",
        """Saudi completes 53/102 turns with one populated field, 13/82 with two and 8/57 with three. Mixed structured and free text reaches 5/80 compared with 52/117 structured distinct-type turns. None of seven solves a full turn among 24 long or 16 overlap requests. Six turns belong to both cohorts. A failure may involve any key.""",
        "![Complexity](complexity.svg)",
        """Visible inputs include requested count, repeated types, message token length, history indicator and cue words. The other bins require labels or review. Length counts word runs with internal hyphens/underscores or individual punctuation. Long means over five tokens. Target length is the maximum. People and dates are distinct annotated person and date/due/datetime strings, lower-information proxies for mentions. The message has no exhaustive mention labels. Cue detection is lexical and reviewed distractors cover just six field-region pairs.""",
        rategrid("complexity_errors","model group requests missing_rate f1 em nonempty_em",dimension="complexity/composition"),
        "## Saudi detail",rategrid("complexity_errors","dimension group requests precision recall f1 em",model="Saudi"),
        """The prior development representability audit gives ideal character-level normalised ceilings. One answer per role can hit 493/516 values, 472/493 populated slots and 255/273 turns. One globally flat tag sequence can hit 500, 477 and 257. Independent role channels can represent all targets. These are capacity checks with gold boundaries. Actual structured decoders may enforce flatness per field. No head can recover business intent from these bounds alone. Model inputs provide types but no independent required flags. F labels avoid the 215 collisions of UIE A. Adding descriptions or metadata also changes prompts.""")
    doc("common_failures","Shared errors and complementarity",
        """Primary D/D has 110 unrecovered values, 112 populated fields incorrect in every run and no universally false-filled absent key. Among those 112 fields, all seven give identical raw answers including omissions in 35 and differing answers in 77. A slot can be unrecoverable even when every value occurs separately. The historical B/B pool differs. Diagnostic C/C uses task metadata and native D UIE. NER is fixed to the selected four in all pools.""",
        grid("oracle","pool request6 whole6 request7 whole7 unresolved"),
        grid("agreement_summary","pool level n by_7 by_6 by_5 by_4 by_3 by_2 by_1 by_0"),
        "![Shared](shared.svg)","![Pairwise](agreement.svg)",
        "Each family succeeds if any member is correct. The seven-model pool is larger than each family. These are upper bounds with hindsight.",
        grid("family_overlap","level a b both a_only b_only neither",pool="primary"),
        "See cross_model_agreement.csv for occurrence indices and identities and oracle_requests.csv for complete field witnesses.")
    doc("universally_unsolved_requests","Historical interface pool · 95 unresolved requests",
        """The pool uses four selected NER outputs, two original QA B runs and UIE F/schema/0.1. A blocker has no exact answer in any of those seven outputs. Each requires one additional correct whole-field answer, since every other field has an exact witness. There are 80 single blockers, 11 double and four triple, totalling 114 populated fields. All 769 absent keys have a correct witness. No one business field explains most failures.""",
        """Among the 95, 64 contain free text and 54 have a free-text blocker. Fifty lack a structured target value in every system. Twenty-two contain a long target, 21 have a long blocker. Fifteen need overlapping spans, four require multiple answers and two have a multi-answer blocker. There are 62 English, 27 Arabic and six mixed turns. Arabic language alone cannot establish segmentation failure. Twenty-three have a blocker with a sibling hit. Only four have a same-type hit. No reviewed distractor is a blocker. The two historical requests with QA B endpoint limitations are English. The stored oracle summary gives totals and gains. Blocker identities were recomputed from the exact frozen pool and their digest is recorded for future replay. We cannot confirm an Arabic tokenizer cause for any blocker. Two overlap the manual field review queue. Unclassified evidence remains extensive. Counts overlap.""",
        "![Blocking fields](blockers.svg)",table([dict(field=z,n=n) for z,n in blockers.most_common()],"field n"),
        table([dict(attribute=f,requests=n) for f,n in flags.most_common()],"attribute requests"),
        "## Case register",
        "The CSV carries the complete prompts, schemas, seven original outputs and per-model evidence. Empty missed lists mean that whole-field correctness failed despite individual value coverage.",
        *[f'### {x["id"]} · {x["language"]} · {x["agent"]} / {x["task"]}\n\nMinimum {x["minimum"]} · {", ".join(x["blocked"])}\n\n'+
          js({k:x[k] for k in ("message","requested","expected","missed_values","features")})+"\n\n"+
          table([dict(model=m,output=js(p),blocking_errors=js({z:t[m] for z,t in x["errors"].items()}))
                 for m,p in x["predictions"].items()],"model output blocking_errors") for x in u])


    doc("counterfactual_analysis","Perfect-information diagnostics",
        """Re-score each edited dictionary from the original primary outputs. Every row uses truth and is theoretical. Report absolute rates and changes in percentage points. No independent gains can be added. AB restores 133 more Saudi turns, GI restores 120. Presence without candidate recovery gains 13 for Saudi. D and E together gain 29. See counterfactual_metrics.csv for every before and after value and intervals.csv for all grouped uncertainty.""",
        """A removes absent answers. B inserts gold for whole omissions only. C replaces emitted populated zero-hit fields. D repairs unmatched literal subintervals and containers against unique gold offsets, greedily one-to-one. This is confirmed geometry, not a guarantee of preserved semantics. E removes unmatched values with a unique sibling key and reallocates them only if that key gains a hit, retaining its matched occurrences in gold order. It cannot prove the model's intended role. F restores inexact populated list fields including whole omissions. G restores text and title. H restores fields with targets above five tokens, all singletons here. I restores all other populated types. GI therefore leaves absent mistakes. In combinations full-key restoration precedes transfers and D takes precedence over E.""",
        """J removes every absent prediction and uses the archived best non-null QA candidate even below threshold. For UIE the original schema decoder already retains best scalar pairs and list members. No rejected best span exists for fields without a decoded pair. NER has only kept candidates. J is therefore A for those systems, a limited replay rather than a full presence ceiling. K removes only unmatched returns within reviewed field-specific distractor intervals. Empty slots stay empty. No proposed fix was deployed. With J, mDeBERTa gains 80 complete requests and XLM-R gains 88. Those gains require perfect presence labels.""",
        "![F1 gains](delta_f1.svg)","![EM gains](delta_em.svg)",
        *[("## "+m+"\n\n"+rategrid("counterfactual_metrics","scenario label affected_requests affected_slots precision recall f1 em nonempty_em delta_f1 delta_em net",model=m)) for m in MODELS],
        "## Shared obstacles",
        """For four exclusive outcomes, a turn can require several repairs. Independent counts mean that outcome alone blocks completion. The Shapley allocation gives 1/k to each of k distinct blocking outcomes in a failed turn. This sums exactly to failed requests per model. It is an allocation of retrospective losses. Saudi has 44 turns with omission plus false fill and 24 with omission plus incorrect values.""",
        grid("contribution","model outcome affected independent shared shapley_requests"),
        "## Saudi grouped intervals in points",table([a for a in out["intervals"] if a["kind"]=="counterfactual" and a["a"]=="Saudi" and a["metric"] in ("em","f1")],intervals))
    doc("confidence_analysis","What the saved signals support",
        """For NER, use selected entity or structured span confidence. QA uses the best answer minus null logit sum. UIE selects on separate start and end probabilities above 0.1 and ranks scalar pairs by product. Products, margins and NER scores have different meanings. Descriptive high/low bins are fixed within signal, never a routing policy. High means at least the displayed cutoff, low means strictly below. High requests require at least one output and all outputs high. High incomplete lists count emitted fields missing a gold member.""",
        grid("confidence_summary","model low high low_tp high_fp high_incomplete_list high_requests high_omitted high_complete rejected_correct rejected_wrong no_pair better_alternative"),
        """Saudi omits a populated key in 66 of 138 high-score requests. No saved model supplies a calibrated completeness probability. NER rejected alternatives are unavailable. QA rejected 91 and 169 matching best candidates but also rejected 106 and 192 wrong ones. Lowering cutoffs indiscriminately can add errors. UIE has 158 omitted populated fields covering 162 values. Among these, 77 values appeared somewhere in the archived threshold grid and 85 never appeared despite representable endpoints. Changing thresholds changes pairing, so these hits do not imply simultaneous recovery. Nine emitted UIE fields had a matching suppressed alternative. See endpoint_support.csv and confidence_diagnostics.csv. These signals warrant evaluation alongside omissions and schema load on independent data. No confidence model was fitted.""")
    doc("remediation_priorities","Remediation scope and cost",
        """These groups overlap. Counts are exposure, not forecast gain. A covers duplicate, order and formatting checks. B covers schema sharing, sibling matches and list excess. C covers missed members, rejected correct answers, no decoded pair and ranking loss. D covers observed omissions, false fills, free text, role and reviewed distractors. E covers multi-value failure and errors on overlap requests. F is for review of ambiguous intent and lexical correction cues. No item is inferred to require an LLM.""",
        grid("remediation","group model requests slots expected fp fn"),
        "## Fixed deterministic replays",
        """Independent replays apply outer trim, NFC, trim plus terminal punctuation removal or stable literal deduplication. Only nonzero changes are below. Trim changes mDeBERTa strict F1 by 24.41 points but has no normalised gain. Repeated names and punctuation may be meaningful. No verified bad source offsets justify a correction. Existing normalisation already tolerates singleton shape. Test any proposed rule on independent cases before use.""",
        table([a for a in out["postprocessing"] if a["delta_f1"] or a["gained"] or a["lost"]],
              "model mode rule changed_slots gained lost delta_f1"), recommendations)
    doc("annotation_review","Human review queue",
        """These prompts concern business semantics, list scope, equivalent alternatives and literal alignment. A model vote cannot adjudicate them. Exact message plus schema collisions were checked for differing gold. No gold, contract or normalisation rule was changed. Review the original task and prior context separately before adjudication.""",
        table([dict(a,expected=js(a["expected"])) for a in out["annotation_review"]],"id language slot message expected question"))
    examples(rows,slots,requests,out)
    links = ["executive_summary","methodology","error_taxonomy","model_comparison","language_analysis",
             "slot_analysis","task_analysis","complexity_analysis","common_failures","universally_unsolved_requests",
             "counterfactual_analysis","confidence_analysis","remediation_priorities","annotation_review",
             "representative_examples","recommendations"]
    doc("report","Stage 3.3 · Comprehensive development error analysis",summary,perf,
        "## Failure volume",leaders,"## Hindsight coverage",grid("oracle","pool request6 whole6 request7 whole7 unresolved"),
        "## Saudi diagnostic gains in points",deltas,
        "## Study sections","\n".join(f"- [{name.replace('_',' ').title()}]({name}.md)" for name in links),
        "## Machine-readable evidence","\n".join(f"- [{n}.csv]({n}.csv) · {len(out[n]):,} rows" for n in sorted(out))+
        "\n- [Configuration manifest](configuration_manifest.json)",
        "Local private research. Every result is descriptive of the same development population.")


def main():
    rows,slots,requests,out = run()
    charts(out)
    reports(rows,slots,requests,out)
    print((OUT/"executive_summary.md").read_text())
    print(OUT)


if __name__=="__main__":
    main()

