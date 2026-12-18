"""Stage 3.4. Run gliner_missing_capture first. This module only decodes recorded tensors."""
import csv
import json
import re
from collections import Counter, defaultdict
from itertools import product
from statistics import median

import numpy as np

from experiments import comprehensive_error_analysis as old
from experiments import gliner_missing_capture as cap
from experiments.gliner_missing_capture import MODELS, OUT, POLICIES, ROOT, THRESHOLDS, _resolve_spans
from evaluation.metrics import score_sample, values_match

K = (1,2,3,5,10,20,50)
SEED = 42
read, records, lines, js = old.read, old.records, old.lines, old.js
vals, ratio, pct, table = old.vals, old.ratio, old.pct, old.table
CAUSES = {
    "M1":"No normalised source interval", "M2":"No aligned word pair",
    "M3":"Structural bound", "M4":"Schema mapping loss", "M5":"Absent from bounded pool",
    "M6":"Below cutoff including compound competition", "M7":"Ranking cutoff", "M8":"Overlap suppression",
    "M9":"Null or count gate", "M10":"Structure loss", "M11":"Adapter loss",
    "M12":"Other role", "M13":"Different boundary", "M14":"No uniquely verified loss",
}
OBJECTIVES = ("f1","f1_5","recall_5","em_5")


def dump(name,items):
    if name.endswith(".jsonl"):
        with (OUT/name).open("w") as f:
            for x in items:
                print(js(x),file=f)
        return
    columns = list(dict.fromkeys(key for a in items for key in a))
    with (OUT/(name+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for a in items:
            writer.writerow({k:js(v) if isinstance(v,(dict,list,tuple)) else v for k,v in a.items()})


def hit(r,z,g,p):
    return values_match(g,p,dataset=r["dataset"],slot_name=z,mode="normalised")


def score(r,p):
    return score_sample(r["expected"],p,r["absent"],dataset=r["dataset"],mode="normalised")


def matched(r,z,p):
    return old.aligned(vals(r["expected"].get(z)),vals(p.get(z)),r["dataset"],z)


def data():
    rows = old.development()
    assignments = read(ROOT/"extractive_qa_calibration/fold_assignments.json")["assignments"]
    folds = {tuple(a["key"]):a for a in assignments}
    assert rows.keys()==folds.keys() and len({tuple(a["group"]) for a in assignments})==218
    overlap = {(a["dataset"],a["id"]) for a in records(ROOT/"slot_filling_research/overlap_cases.csv")}
    for k,r in rows.items():
        r.update(fold=folds[k]["fold"],cluster=tuple(folds[k]["group"]),overlap=k in overlap)
    assert len(overlap)==16 and overlap<=rows.keys()
    return rows


def ordered(r,z,strings):
    return strings if len(strings)>1 or r["types"][z].startswith("list<") else strings[0]


def normal_positions(r,z,g):
    text = r["message"]
    literal = old.offsets(text,g)
    if literal:
        return literal
    # Only three non-literal gold strings. Exhaustive source check for these.
    return [(i,j) for i in range(len(text)) for j in range(i+1,len(text)+1)
            if not text[i].isspace() and not text[j-1].isspace() and hit(r,z,g,text[i:j])]


def word_options(r,a,z,g):
    return [(i,j+1) for i,l in enumerate(a["start"]) for j,b in enumerate(a["end"])
            if i<=j and l<b and hit(r,z,g,r["message"][l:b])]


def feasible(options):
    """Find a disjoint ordered choice within a single field. Different fields are independent."""
    end = -1
    for choices in options:
        ends = [b for l,b in choices if l>=end]
        if not ends:
            return False
        end = min(ends)
    return True


def ranked(a,r,z):
    raw = cap.candidates(a,z)
    lookup = {tuple(x):j for j,x in enumerate(a["spans"])}
    result = []
    for rank,(p,i,j) in enumerate(raw,1):
        l,b = a["start"][i],a["end"][j-1]
        idx = lookup[i,j]
        surface = r["message"][l:b]
        result.append(dict(rank=rank,prob=p,logit=a["queries"][z]["logits"][idx],
                           words=(i,j),chars=(l,b),text=surface,valid=bool(surface.strip())))
    return result


def replay_hits(hits,t,policy="flat",scalar=False,abstain=False):
    if abstain:
        return []
    cutoff = float(np.float32(t))
    eligible = []
    for h in hits:
        if h["prob"]<cutoff:
            break
        eligible.append((h["prob"],*h["words"]))
    kept = _resolve_spans(eligible,policy)
    ids = {(i,j) for p,i,j in kept}
    result = [h for h in hits[:len(eligible)] if h["words"] in ids and h["valid"]]
    return result[:1] if scalar else result


def output(r,ranking,t,policy="flat",scalar=False,abstain=()):
    answer = {}
    for z,hits in ranking.items():
        chosen = replay_hits(hits,t,policy,scalar,z in abstain)
        strings = [r["message"][l:b] for l,b in sorted({h["chars"] for h in chosen})]
        if strings:
            answer[z] = ordered(r,z,strings)
    return answer


def native_output(a,r):
    """Normalise label names, offsets and order for comparison, before adapter deduplication."""
    labels = {v["label"]:z for z,v in a["queries"].items()}
    native = defaultdict(list)
    for entry in a["native"].values():
        for record in vals(entry):
            for label,items in record.items():
                for item in vals(items):
                    l,b = item["start"],item["end"]
                    assert a["text"][l:b]==item["text"]
                    native[labels[label]].append((l,b))
    return {z:ordered(r,z,[r["message"][l:b] for l,b in sorted(v)]) for z,v in native.items()}


def classify(r,z,a,g,options,correct,hits,t,found,native):
    if found:
        return "hit",None
    if native:
        return "M11","native hit no longer present"
    if not options:
        return "M2" if normal_positions(r,z,g) else "M1","unaligned target"
    if not correct:
        paired = any(i in a["starts"] and j in a["ends"] for i,j in options)
        return "M5","pool budget" if paired else "endpoint shortlist"
    if a["queries"][z]["task"]=="entities" and a["queries"][z]["null"]>.5 and correct[0]["prob"]>=t:
        return "M9","entity abstention"
    if any(h["prob"]>=float(np.float32(t)) for h in correct):
        chosen = replay_hits(hits,t)
        if any(i["words"][0]<j["words"][1] and j["words"][0]<i["words"][1]
               for i in chosen for j in correct if j["prob"]>=float(np.float32(t))):
            return "M8","eligible but excluded by interval scheduling"
        return "M14","eligible without verified overlap"
    # Test at each actual crossing, including scores too low for practical sweeps.
    for h in correct:
        if any(hit(r,z,g,v["text"]) for v in replay_hits(hits,h["prob"])):
            return "M6","competitive" if h["rank"]<=5 and h["prob"]>=.01 else "weak"
    return "M6_compound","below threshold plus competition at own score"


def populations(r,s,z,g):
    t = r["types"][z]
    groups = ["all",r["language"],"free" if t in old.FREE else "structured",s.status]
    if list(r["types"].values()).count(t)>1:
        groups.append("shared")
    if len(vals(r["expected"][z]))>1:
        groups.append("multi")
        if s.tp and s.fn:
            groups.append("partial_members")
    if t.startswith("list<"):
        groups.append("list")
    if r["overlap"]:
        groups.append("overlap")
    if old.token_count(g)>5:
        groups.append("long")
    if t in {"time","date","due","datetime","time_range"}:
        groups.append("date_time")
    for label,regex in (("diacritics","[ً-ٟ]"),("arabic_digits","[٠-٩۰-۹]"),("western_digits","[0-9]"),
                        ("arabic_punctuation","[،؟؛]"),("mixed_scripts",r"(?=.*[ء-ي])(?=.*[a-zA-Z])")):
        if re.search(regex,r["message"],re.S):
            groups.append(label)
    return groups


def audit(m,rows,tag,captured,out):
    config = read(OUT/f"{m}_capture.json")["configs"][tag]
    t = config["threshold"]
    traces, ranks, rejected = {},{},{}
    for k,r in rows.items():
        a = captured[k]
        pred = a["prediction"]
        raw = native_output(a,r)
        s = score(r,pred)
        original = r["message"]
        ranks[k] = {z:ranked(a,r,z) for z in a["queries"]}
        rejected[k] = {z for z,q in a["queries"].items() if q["task"]=="entities" and q["null"]>.5}
        assert output(r,ranks[k],t,abstain=rejected[k])==pred
        assert len(a["text"])==len(original)
        fields = {}
        for z,hits in ranks[k].items():
            q = a["queries"][z]
            gold = vals(r["expected"].get(z))
            pairs = matched(r,z,pred)
            before = matched(r,z,raw)
            chosen = replay_hits(hits,t,abstain=z in rejected[k])
            chosen_ranks = [h["rank"] for h in chosen]
            for h in hits:
                h["correct"] = any(hit(r,z,g,h["text"]) for g in gold)
                h["eligible"] = h["prob"]>=float(np.float32(t))
                h["decision"] = ("below" if not h["eligible"] else "abstained" if z in rejected[k]
                                 else "selected" if h["rank"] in chosen_ranks else "empty" if not h["valid"] else "suppressed")
            meta = dict(model=m,mode=tag,id=r["id"],slot=z,type=r["types"][z],language=r["language"])
            if tag=="best":
                out["adapter_losses"].append(dict(**meta,original=raw.get(z),adapter=pred.get(z),
                    lost=len(before.keys()-pairs.keys()),rejected=len(a["rejected"]),
                    duplicates=len(vals(raw.get(z)))-len(vals(pred.get(z))),changed=raw.get(z)!=pred.get(z)))
            bad = [h["prob"] for h in hits if not h["correct"] and h["valid"]]
            out["candidate_scores"].append(dict(**meta,volume=len(hits),usable=sum(h["valid"] for h in hits),
                kept=len(chosen),below=sum(not h["eligible"] for h in hits),
                suppressed=sum(h["decision"]=="suppressed" for h in hits),null=q["null"],count=q["count"],
                highest_wrong=max(bad,default=None),gold=len(gold),
                **percentiles(bad,"wrong"),**percentiles([h["prob"] for h in hits if h["correct"]],"correct")))
            if not gold:
                continue
            field = []
            for index,g in enumerate(gold):
                literal = old.offsets(original,g)
                options = word_options(r,a,z,g)
                correct = [h for h in hits if h["correct"] and hit(r,z,g,h["text"])]
                correct_words = [h["words"] for h in correct]
                assert set(correct_words)==set(options).intersection(map(tuple,a["spans"]))
                best = correct[0] if correct else None
                rank = best["rank"] if best else None
                prob = best["prob"] if best else None
                status = s.slots[z]
                stage,detail = classify(r,z,a,g,options,correct,hits,t,index in pairs,index in before)
                secondary = []
                if stage=="M6_compound":
                    stage = "M6"
                    secondary.append("overlap at candidate cutoff")
                others = [f for f,result in pred.items() if f!=z and any(hit(r,z,g,v) for v in vals(result))]
                if others:
                    secondary.append("M12 sibling match")
                if status.fn and any(g in v or v in g for v in vals(pred.get(z))):
                    secondary.append("M13 surface overlap")
                if prob is not None and rank>1 and bad and max(bad)>prob:
                    secondary.append("higher wrong span")
                if len(literal)>1:
                    secondary.append("repeated literal")
                if not options and re.search("[ء-ي]",g):
                    secondary.append("Arabic boundary review")
                if list(r["types"].values()).count(r["types"][z])>1:
                    secondary.append("shared type")
                item = dict(**meta,index=index,expected=g,status=status.status,
                    partial=bool(status.tp and status.fn and len(gold)>1),recovered=index in pairs,
                    literal=bool(literal),positions=literal or normal_positions(r,z,g),
                    normal_source=bool(literal or normal_positions(r,z,g)),word=bool(options),options=options,
                    representable=bool(options),candidate=bool(correct),candidate_words=correct_words,
                    rank=rank,prob=prob,logit=best["logit"] if best else None,threshold=t,
                    gap_threshold=prob-t if best else None,gap_wrong=prob-max(bad) if best and bad else None,
                    higher_wrong=bool(best and bad and max(bad)>prob),selected=chosen_ranks,
                    stage=stage,detail=detail,secondary=secondary,sibling=others,groups=populations(r,status,z,g),
                    candidate_above=any(h["eligible"] for h in correct),null=q["null"],count=q["count"],
                    evidence="controlled replay" if stage in ("M6","M8") else "unavailable" if stage=="M14" else "observed",
                    **{f"top{n}":bool(rank and rank<=n) for n in K})
                item["attribution"] = stage_detail(item)
                prefixes = [original[left:i] for i,j in literal for left in a["start"] if 0<i-left<=3
                            and re.fullmatch("[وفبكل]+",original[left:i])]
                if prefixes:
                    item["groups"].append("possible_clitic")
                    item["secondary"].append("possible attached prefix")
                if stage=="M9":
                    item["ungated_hit"] = any(hit(r,z,g,h["text"]) for h in replay_hits(hits,t))
                item["at_crossing"] = detail in ("competitive","weak")
                item["subword_ranges"] = [[a["word_indices"][i],a["word_indices"][j] if j<len(a["word_indices"])
                                           else len(a["tokens"])] for i,j in options]
                field.append(item)
                out["representability"].append(item)
                if tag=="best" and index not in pairs:
                    out["missing_values"].append(item)
            fields[z] = field
            if status.status=="missing" and tag=="best":
                stages = [x["stage"] for x in field]
                first = min(stages,key=lambda x:int(x[1:]))
                out["missing_slots"].append(dict(**meta,expected=gold,stage=first,stages=stages,
                    ranks=[x["rank"] for x in field],probs=[x["prob"] for x in field],
                    available=all(x["candidate"] for x in field),evidence=[x["detail"] for x in field],
                    secondary=[x["secondary"] for x in field]))
        traces[k] = fields
        if tag=="best":
            out["request_traces.jsonl"].append(dict(model=m,id=r["id"],message=original,
                agent=r["agent"],task=r["task"],language=r["language"],requested=r["types"],gold=r["expected"],
                fields=fields,native=a["native"],prediction=pred,kept=a["kept"],rejected=a["rejected"]))
    return ranks,traces,rejected


def percentiles(values,prefix):
    v = np.percentile(values,[0,10,50,90,100]).tolist() if values else [None]*5
    return dict(zip([prefix+"_"+str(n) for n in (0,10,50,90,100)],v))


def summary(items):
    # One value is the ranking unit. Missing ranks contribute zero reciprocal rank.
    n = len(items)
    valid = [x for x in items if x["candidate"]]
    return dict(n=n,available=len(valid),coverage=ratio(len(valid),n),
                **{f"R{limit}":ratio(sum(x[f"top{limit}"] for x in items),n) for limit in K},
                mrr=ratio(sum(1/x["rank"] for x in valid),n),median_rank=median(x["rank"] for x in valid) if valid else None,
                top1_below=sum(x["rank"]==1 and not x["candidate_above"] for x in valid),
                beyond50=sum(x["rank"]>50 for x in valid),structural=sum(not x["representable"] for x in items),
                wrong_higher=sum(x["higher_wrong"] for x in items),role_hits=sum(bool(x["sibling"]) and not x["recovered"] for x in items),
                **percentiles([x["prob"] for x in valid],"p"),
                **percentiles([x["gap_threshold"] for x in valid],"gap_threshold"),
                **percentiles([x["gap_wrong"] for x in valid if x["gap_wrong"] is not None],"gap_wrong"),
                **{stage:sum(x["stage"]==stage for x in items) for stage in CAUSES})


# Per-request sufficient statistics for grouped selection, exact sweeps and resampling.
COLS = ("tp","fp","fn","em","nonempty_em","nonempty","exact","populated","extra","absent",
        "missing","wrong","recovered_fields","recovered_values","new_fp","lost_tp","gained","lost",
        "base_missing","base_missing_values","lost_fields","all_fn_recovered","extra_new","padded")
IND = {z:i for i,z in enumerate(COLS)}


def vector(r,p,base):
    b,res = score(r,base),score(r,p)
    c = Counter(s.status for s in res.slots.values())
    n = bool(r["expected"])
    omitted = {z for z,s in b.slots.items() if s.status=="missing"}
    restored = sum(res.slots[z].status=="exact" for z in omitted)
    matched_old,matched_new = set(),set()
    false = []
    for pred,group in ((base,matched_old),(p,matched_new)):
        extra = Counter()
        for z in pred:
            pairs = matched(r,z,pred)
            group.update((z,i) for i in pairs)
            extra.update((z,v) for j,v in enumerate(vals(pred[z])) if j not in pairs.values())
        false.append(extra)
    totals = [sum(getattr(x,v) for x in res.slots.values()) for v in ("tp","fp","fn")]
    assert len(matched_new)==totals[0]
    return np.array([*totals,res.exact_match,res.exact_match and n,n,c["exact"],len(r["expected"]),
                     c["unexpected"],len(r["absent"]),c["missing"],c["incorrect"],restored,
                     sum(res.slots[z].tp for z in omitted),sum((false[1]-false[0]).values()),
                     len(matched_old-matched_new),res.exact_match and not b.exact_match,
                     b.exact_match and not res.exact_match,len(omitted),sum(b.slots[z].fn for z in omitted),
                     sum(v.status=="exact" and res.slots[z].status!="exact" for z,v in b.slots.items()),
                     len(matched_new-matched_old),sum(b.slots[z].status=="correct_absence" and v.status=="unexpected"
                                                    for z,v in res.slots.items()),1],dtype=int)


def metrics(x):
    v = dict(zip(COLS,map(int,x),strict=True))
    a,b,c = v["tp"],v["fp"],v["fn"]
    n = v.pop("padded")
    v["complete"] = v.pop("em")
    v["nonempty_complete"] = v.pop("nonempty_em")
    return dict(**v,n=n,precision=ratio(a,a+b) if a+b or not c else 0.,recall=ratio(a,a+c),
                f1=ratio(2*a,2*a+b+c),em=v["complete"]/n,nonempty_em=ratio(v["nonempty_complete"],v["nonempty"]),
                slot_accuracy=ratio(v["exact"]+v["absent"]-v["extra"],v["populated"]+v["absent"]),
                populated_accuracy=ratio(v["exact"],v["populated"]),fpr=ratio(v["extra"],v["absent"]),
                missing_rate=ratio(v["missing"],v["populated"]),net=v["gained"]-v["lost"],
                value_recovery=ratio(v["recovered_values"],v["base_missing_values"]),
                field_recovery=ratio(v["recovered_fields"],v["base_missing"]),
                per_added_fp=ratio(v["recovered_values"],v["new_fp"]))


def evaluate(rows,pred,base):
    return np.stack([vector(r,pred[k],base[k]) for k,r in rows.items()])


def grid(m,rows,base,ranks,threshold,out):
    predictions,arrays = {},{}
    for policy in POLICIES:
        for t in THRESHOLDS:
            pred = {k:output(r,ranks[k],t,policy) for k,r in rows.items()}
            stats = evaluate(rows,pred,base)
            predictions[policy,t],arrays[policy,t] = pred,stats
            row = dict(model=m,policy=policy,t=t,**metrics(stats.sum(0)))
            out["decoding_recovery"].append(row)
            if policy=="flat":
                out["threshold_recovery"].append(row)
            if t==threshold:
                for label in ("overlap","multi","long","people","locations","dates","identical"):
                    keys = [i for i,r in enumerate(rows.values()) if label in r["slices"]]
                    out["overlap_subsets"].append(dict(model=m,policy=policy,subset=label,
                                                      **metrics(stats[keys].sum(0))))
    assert predictions["flat",threshold]==base
    # Scalar native fields affect output selection after resolution only.
    single = {k:output(r,ranks[k],threshold,scalar=True) for k,r in rows.items()}
    out["decoding_recovery"].append(dict(model=m,policy="scalar",t=threshold,
                                          **metrics(evaluate(rows,single,base).sum(0))))
    # At each exact float32 boundary only the requests containing this probability can change.
    events = defaultdict(set)
    for k,ranking in ranks.items():
        for hs in ranking.values():
            for h in hs:
                if h["prob"]>=float(np.float32(.01)):
                    events[h["prob"]].add(k)
    last = {k:vector(r,{},base[k]) for k,r in rows.items()}
    total = sum(last.values())
    points = []
    solved = set()
    solved_cap = set()
    for t in sorted(set(events)|{1.},reverse=True):
        for k in events[t]:
            new = vector(rows[k],output(rows[k],ranks[k],t),base[k])
            total += new-last[k]
            last[k] = new
        points.append(dict(model=m,t=t,**metrics(total)))
        complete = {rows[k]["id"] for k,v in last.items() if v[IND["em"]]}
        solved.update(complete)
        if points[-1]["fpr"]<.05:
            solved_cap.update(complete)
    assert (total==arrays["flat",.01].sum(0)).all()
    out["decision_boundaries"].extend(points)
    out["flat_solutions"].extend(dict(model=m,id=r["id"],any_flat=r["id"] in solved,cap_flat=r["id"] in solved_cap) for r in rows.values())
    for obj in ("recall","f1","em"):
        best = max((x for x in points if x["fpr"]<.05),key=lambda x:x[obj])
        out["apparent_frontier"].append(dict(objective=obj,**best))
    return predictions,arrays


def choose(options,objective):
    name = objective.split("_")[0]
    valid = [(key,d) for key,d in options if objective=="f1" or d["fpr"]<.05]
    # A predeclared abstain-all fallback when the entire training grid violates the cap.
    if not valid:
        return None
    return max(valid,key=lambda a:(a[1][name],-a[1]["extra"],a[1]["tp"]))[0]


def split_grid(rows,predictions,arrays,base):
    # Only inference-visible input types decide which threshold applies.
    for left,right in product(THRESHOLDS,repeat=2):
        result = {}
        for k,r in rows.items():
            p = {}
            for z,t in r["types"].items():
                chosen = predictions["flat",left if t in old.FREE else right][k]
                if z in chosen:
                    p[z] = chosen[z]
            result[k] = p
        predictions["split",(left,right)] = result
        arrays["split",(left,right)] = evaluate(rows,result,base)


def nested(m,rows,base,predictions,arrays,out,expanded=False):
    """Outer folds estimate the policy search. Inner folds tune a cutoff per policy."""
    keys = list(rows)
    fold = np.array([r["fold"] for r in rows.values()])
    groups = defaultdict(set)
    for r in rows.values():
        groups[r["cluster"]].add(r["fold"])
    assert set(fold)==set(range(1,6)) and all(len(s)==1 for s in groups.values())
    empty = evaluate(rows,dict.fromkeys(keys,{}),base)
    options_for = {p:[t for key,t in arrays if key==p] for p in dict.fromkeys(k[0] for k in arrays)}
    def tune(policy,mask,obj):
        return choose([(t,metrics(arrays[policy,t][mask].sum(0))) for t in options_for[policy]],obj)
    def select(policy,t):
        return arrays[policy,t] if t is not None else empty
    pooled = {}
    for obj in OBJECTIVES:
        label = ("expanded_" if expanded else "") + obj
        oof = {}
        for outer in range(1,6):
            train = fold!=outer
            options = []
            for policy in options_for:
                inner_parts = []
                for inner in range(1,6):
                    if inner==outer:
                        continue
                    fit = train & (fold!=inner)
                    cutoff = tune(policy,fit,obj)
                    val = fold==inner
                    inner_parts.append(select(policy,cutoff)[val])
                    out["selection"].append(dict(model=m,objective=label,outer=outer,inner=inner,
                        fit=sorted(map(int,set(fold[fit]))),policy=policy,t=cutoff,train_n=int(fit.sum()),validation_n=int(val.sum())))
                options.append((policy,metrics(np.vstack(inner_parts).sum(0))))
            policy = choose(options,obj)
            cutoff = tune(policy,train,obj) if policy else None
            out["selection"].append(dict(model=m,objective=label,outer=outer,inner=0,fit=sorted(map(int,set(fold[train]))),
                policy=policy,t=cutoff,train_n=int(train.sum()),validation_n=int((~train).sum())))
            for i in np.where(~train)[0]:
                k = keys[i]
                assert k not in oof
                p = predictions[policy,cutoff][k] if cutoff is not None else {}
                oof[k] = p
                out["out_of_fold_predictions.jsonl"].append(dict(model=m,objective=label,fold=outer,key=k,
                    policy=policy,t=cutoff,prediction=p))
        assert oof.keys()==rows.keys()
        pooled[label] = oof
    return pooled


def solution(r,z,options):
    """Return one unmatched-compatible witness per target. Keep only actual original slices."""
    gold = vals(r["expected"][z])
    candidates = sorted(set(options))
    texts = [r["message"][i:j] for i,j in candidates]
    pairs = old.aligned(gold,texts,r["dataset"],z)
    return [texts[j] for j in sorted(pairs.values())]


def oracle_predictions(r,p,ranking,traces,code):
    result = dict(p)
    if code=="presence":
        selected = {z:v for z,v in p.items() if z in r["expected"]}
        for z in r["expected"].keys()-p.keys():
            top = next((h for h in ranking[z] if h["valid"]),None)
            if top:
                selected[z] = ordered(r,z,[top["text"]])
        return selected
    if code=="absence":
        return {z:v for z,v in p.items() if z in r["expected"]}
    if code=="O8":
        return result | {z:g for z,g in r["expected"].items() if z not in result}
    if code in ("O4","O5"):
        return result
    if code=="O6":
        transfers = defaultdict(list)
        for z,items in p.items():
            used = set(matched(r,z,p).values())
            retained = []
            for j,v in enumerate(vals(items)):
                targets = [f for f,g in r["expected"].items() if f!=z and any(hit(r,f,x,v) for x in vals(g))]
                if j not in used and len(targets)==1:
                    transfers[targets[0]].append(v)
                else:
                    retained.append(v)
            if retained:
                result[z] = ordered(r,z,retained)
            else:
                result.pop(z,None)
        for z,h in transfers.items():
            current = vals(result.get(z))
            new = current+h
            aligned = old.aligned(vals(r["expected"][z]),new,r["dataset"],z)
            if len(aligned)>len(matched(r,z,result)):
                result[z] = ordered(r,z,[new[aligned[i]] for i in sorted(aligned)])
        return result
    for z,field in traces.items():
        before = matched(r,z,p)
        if len(before)==len(field):
            continue
        include = []
        for x in field:
            if x["recovered"]:
                continue
            candidates = [h for h in ranking[z] if h["words"] in x["candidate_words"]]
            if code=="O1":
                survivors = {v["words"] for h in candidates for v in replay_hits(ranking[z],h["prob"])}
                candidates = [h for h in candidates if x["stage"]=="M6" and h["words"] in survivors]
            elif code.startswith("O2"):
                candidates = [h for h in candidates if h["rank"]<=int(code.split("_")[1])]
            elif code=="O3":
                candidates = [h for h in candidates if x["stage"]=="M8" and h["eligible"]]
            elif code!="O7":
                raise ValueError(code)
            include.extend(h["chars"] for h in candidates)
        if not include:
            continue
        include.extend(h["chars"] for h in ranking[z] if h["decision"]=="selected" and h["correct"])
        selected = solution(r,z,include)
        if len(selected)>len(before):
            result[z] = ordered(r,z,selected)
    return result


def simulate(m,rows,base,ranks,traces,out):
    out_arrays = {}
    for code in ("O1","O2_1","O2_3","O2_5","O2_10","O3","O4","O5","O6","O7","O8","absence","presence"):
        pred = {k:oracle_predictions(r,base[k],ranks[k],traces[k],code) for k,r in rows.items()}
        x = evaluate(rows,pred,base)
        v = metrics(x.sum(0))
        assert v["tp"]==old.summary(old.evaluate(rows,pred))["tp"]
        out["oracle_metrics"].append(dict(model=m,oracle=code,**v))
        out_arrays[code] = x
    return out_arrays


def slices(rows):
    for r in rows.values():
        targets = r["expected"]
        types = r["types"]
        slices = []
        if r["overlap"]:
            slices.append("overlap")
        if any(len(vals(g))>1 for g in targets.values()):
            slices.append("multi")
        if any(old.token_count(v)>5 for g in targets.values() for v in vals(g)):
            slices.append("long")
        for name,group in (("people",{"person","list<person>"}),("locations",{"location","list<location>","city"}),
                           ("dates",{"due","date","datetime","time","time_range"})):
            if sum(len(vals(g)) for z,g in targets.items() if types[z] in group)>1:
                slices.append(name)
        if any(set(vals(v))&set(vals(w)) for z,v in targets.items() for f,w in targets.items() if f!=z):
            slices.append("identical")
        r["slices"] = slices


def stage_detail(item):
    if item["stage"]!="M6":
        return item["stage"]
    return {"competitive":"M6 competitive","weak":"M6 weak"}.get(item["detail"],"M6 compound")


def ceilings(m,tag,rows,traces,out):
    for level in ("literal","normal_source","word","representable","candidate","recovered"):
        count,complete,turns = 0,0,0
        for k,fields in traces.items():
            ok = True
            for z,items in fields.items():
                count += sum(x[level] for x in items)
                good = all(x[level] for x in items)
                if good and level in ("word","representable","candidate"):
                    label = "candidate_words" if level=="candidate" else "options"
                    good = feasible([x[label] for x in items])
                if good and level in ("literal","normal_source"):
                    good = feasible([x["positions"] for x in items])
                if level=="recovered":
                    good = items[0]["status"]=="exact"
                complete += good
                ok &= good
            turns += ok
        if level=="recovered":
            turns = next(x["complete"] for x in out["modes"] if x["model"]==m and x["mode"]==tag)
        out["ceilings"].append(dict(model=m,mode=tag,stage=level,values=count,slots=complete,requests=turns,
                                    value_rate=count/516,slot_rate=complete/493,request_rate=turns/273))


def summaries(m,tag,rows,traces,out):
    groups = defaultdict(list)
    fields = defaultdict(list)
    whole = defaultdict(list)
    for k,targets in traces.items():
        for z,items in targets.items():
            fields[z].append(items)
            for x in items:
                for name in x["groups"]:
                    groups[name].append(x)
                    if x["status"]=="missing":
                        groups["missing/"+name].append(x)
                if not x["recovered"]:
                    groups["all_fn"].append(x)
                    if x["partial"]:
                        groups["partial_fn"].append(x)
            if items[0]["type"].startswith("list<"):
                for name in ["declared"]+(["multi"] if len(items)>1 else []):
                    whole[name].append(items)
    for group,items in groups.items():
        out["candidate_ranks"].append(dict(model=m,mode=tag,group=group,**summary(items)))
    for name,bucket in whole.items():
        out["list_coverage"].append(dict(model=m,mode=tag,group=name,n=len(bucket),
            **{f"R{limit}":sum(all(x[f"top{limit}"] for x in f) for f in bucket) for limit in K},
            available=sum(all(x["candidate"] for x in f) for f in bucket),
            exact=sum(f[0]["status"]=="exact" for f in bucket)))
    if tag!="best":
        return
    for name in sorted({z for r in rows.values() for z in r["types"]}):
        data = fields[name]
        omitted = [items for items in data if items[0]["status"]=="missing"]
        causes = Counter(min([x["stage"] for x in f],key=lambda z:int(z[1:])) for f in omitted)
        misses = [x for f in omitted for x in f]
        out["slot_analysis"].append(dict(model=m,slot=name,populated=len(data),missing=len(omitted),
            missing_rate=ratio(len(omitted),len(data)),missed_values=len(misses),
            missed_available=sum(x["candidate"] for x in misses),
            missed_top1=ratio(sum(x["top1"] for x in misses),len(misses)),
            missed_top5=ratio(sum(x["top5"] for x in misses),len(misses)),
            threshold_rate=ratio(causes["M6"],len(omitted)),
            decoding_rate=ratio(sum(causes["M"+str(i)] for i in range(7,11)),len(omitted)),
            adapter_rate=ratio(causes["M11"],len(omitted)),unresolved=causes["M14"],
            cutoff_only=sum(all(x["stage"]=="M6" and x["detail"] in ("competitive","weak") for x in f)
                            for f in omitted),**summary([x for f in data for x in f])))
    for lang in old.LANGS:
        items = groups[lang]
        misses = groups["missing/"+lang]
        out["language_analysis"].append(dict(model=m,language=lang,requests=sum(r["language"]==lang for r in rows.values()),
            populated=len({(x["id"],x["slot"]) for x in items}),missing=len({(x["id"],x["slot"]) for x in misses}),
            values=len(items),aligned=sum(x["word"] for x in items),candidate=sum(x["candidate"] for x in items),
            missed_long=sum("long" in x["groups"] for x in misses),missed_free=sum("free" in x["groups"] for x in misses),
            **{"omitted_"+k:v for k,v in summary(misses).items()}))
    units = {"fields":[x for x in out["missing_slots"] if x["model"]==m],
             "omitted_values":groups["missing"],"partial_fn":groups["partial_fn"],"all_fn":groups["all_fn"]}
    for unit,items in units.items():
        counts = Counter(x["stage"] for x in items)
        assert sum(counts[z] for z in CAUSES)==len(items)
        for c,desc in CAUSES.items():
            out["failure_attribution"].append(dict(model=m,unit=unit,stage=c,definition=desc,
                total=len(items),count=counts[c],share=ratio(counts[c],len(items))))
    assert len(groups["missing"])==sum(len(f) for bucket in fields.values() for f in bucket if f[0]["status"]=="missing")


def funnel(m,rows,base,traces,predictions,arrays,oof,out):
    ref = {x["id"] for x in records(old.OUT/"request_errors.csv") if x["model"]==m and int(x["corrections"]) and
           all(z in json.loads(x["expected"]) and z not in json.loads(x["prediction"]) for z in json.loads(x["errors"]))}
    cap_ok = {key for key,x in arrays.items() if metrics(x.sum(0))["fpr"]<.05}
    cohort = []
    for k,r in rows.items():
        b = base[k]
        if score(r,b).exact_match or not score(r,oracle_predictions(r,b,{},{},"O8")).exact_match:
            continue
        missing = {z:field for z,field in traces[k].items() if z not in b}
        items = [v for field in missing.values() for v in field]
        solved = [cfg for cfg,p in predictions.items() if cfg[0] in POLICIES and score(r,p[k]).exact_match]
        recovered = [cfg for cfg,p in predictions.items() if cfg[0] in POLICIES and all(score(r,p[k]).slots[z].status=="exact" for z in missing)]
        record = dict(model=m,id=r["id"],language=r["language"],agent=r["agent"],task=r["task"],needed=len(missing),
            fields=list(missing),details=items,representable=all(x["word"] for x in items),
            candidate=all(x["candidate"] for x in items),top10=all(x["top10"] for x in items),
            top5=all(x["top5"] for x in items),any_recovery=bool(recovered),clean_recovery=bool(solved),
            clean_flat=any(c[0]=="flat" for c in solved),clean_under_cap=any(c in cap_ok for c in solved),
            solutions=solved,alternatives=[cfg for cfg,p in predictions.items() if cfg[0] not in POLICIES and score(r,p[k]).exact_match],training_signal="review alignment" if any(not x["word"] for x in items) else
            "review proposals" if any(not x["candidate"] for x in items) else
            "weak or competing score" if any(not x["top5"] or x["prob"]<.01 for x in items) else "calibration or ranking",
            **{"oof_"+name:score(r,p[k]).exact_match for name,p in oof.items()})
        cohort.append(record)
    assert len(cohort)==(81 if m=="Saudi" else 88)
    assert {x["id"] for x in cohort}==ref
    for x in cohort:
        x.update(next(a for a in out["flat_solutions"] if a["id"]==x["id"] and a["model"]==m))
        x["expanded_clean"] = bool(x["clean_recovery"] or x["alternatives"])
        x["expanded_under_cap"] = x["clean_under_cap"] or any(c in cap_ok for c in x["alternatives"])
        x["expanded_remaining"] = not x["oof_expanded_f1"]
    out["recoverable_requests"].extend(cohort)
    for group in ("all","representable","candidate","top10","top5","any_recovery","clean_flat","clean_recovery",
                  "clean_under_cap","any_flat","cap_flat","expanded_clean","expanded_under_cap","oof_f1","oof_f1_5","oof_recall_5","oof_em_5","oof_expanded_f1","oof_expanded_f1_5","oof_expanded_recall_5","oof_expanded_em_5","expanded_remaining","remaining"):
        n = sum(1 if group=="all" else not x["oof_f1"] if group=="remaining" else x[group] for x in cohort)
        out["recovery_funnel"].append(dict(model=m,stage=group,n=n,total=len(cohort),fraction=n/len(cohort)))


def statistics(rows,all_runs,out):
    rng = np.random.default_rng(SEED)
    clusters = defaultdict(list)
    for k,r in rows.items():
        clusters[r["cluster"]].append(k)
    w = old.sample_weights(list(rows),list(clusters.values()),rng)
    def draws(array):
        matrix = np.vstack((array.sum(0),w@array))
        def col(z):
            return matrix[:,IND[z]]
        def rate(a,b):
            return col(a)/col(b)
        return dict(f1=2*col("tp")/(2*col("tp")+col("fp")+col("fn")),em=rate("em","padded"),
            recall=col("tp")/(col("tp")+col("fn")),fpr=rate("extra","absent"),missing=rate("missing","populated"),
            recovered=rate("recovered_values","base_missing_values"),restored=rate("recovered_fields","base_missing"))
    def interval(model,scenario,metric,x):
        lo,hi = np.percentile(x[1:],[2.5,97.5])
        out["intervals"].append(dict(model=model,scenario=scenario,metric=metric,estimate=x[0]*100,
                                     low=lo*100,high=hi*100,requests=273,groups=len(clusters),replicates=len(w)))
    vectors = {}
    for m,runs in all_runs.items():
        base = draws(runs["base"])
        for label,arr in runs.items():
            values = draws(arr)
            for metric,x in values.items():
                interval(m,label,metric,x)
                if label!="base":
                    interval(m,label,"delta_"+metric,x-base[metric])
            vectors[m,label] = values
        for unit in ("all","missing"):
            items = [x for x in out["representability"] if x["model"]==m and x["mode"]=="best"
                     and (unit=="all" or x["status"]==unit)]
            by_id = defaultdict(list)
            for x in items:
                by_id[x["id"]].append(x)
            keys = ["word","candidate","top1","top5","top10"]
            a = np.array([[len(g)]+[sum(x[z] for x in g) for z in keys] for r in rows.values()
                          for g in [by_id[r["id"]]]],float)
            matrix = np.vstack((a.sum(0),w@a))
            vectors[m,unit] = {}
            for i,z in enumerate(keys,1):
                x = matrix[:,i]/matrix[:,0]
                interval(m,unit,z,x)
                vectors[m,unit][z] = x
    for (m,label),v in vectors.items():
        if m=="Saudi":
            for metric,x in v.items():
                interval("Saudi minus Multi",label,metric,x-vectors["Multi",label][metric])


def diagnostic_lines(m,ranks,rows):
    for k,row in ranks.items():
        for z,hits in row.items():
            yield dict(model=m,id=rows[k]["id"],slot=z,type=rows[k]["types"][z],candidates=hits)


def mode_summary(m,tag,rows,base,captured,traces,ranks,out):
    pred = {k:v["prediction"] for k,v in captured.items()}
    native = {k:native_output(a,rows[k]) for k,a in captured.items()}
    comparison = evaluate(rows,pred,base)
    items = [x for f in traces.values() for v in f.values() for x in v]
    out["modes"].append(dict(model=m,mode=tag,**metrics(comparison.sum(0)),
        available=sum(x["candidate"] for x in items),rank1=sum(x["top1"] for x in items),
        role_hits=sum(bool(x["sibling"]) and not x["recovered"] for x in items),
        volume=sum(len(h) for d in ranks.values() for h in d.values()),
        null_gated=sum(q["task"]=="entities" and q["null"]>.5 for a in captured.values() for q in a["queries"].values()),
        null_above=sum(q["null"]>.5 for a in captured.values() for q in a["queries"].values()),
        zeros=sum(q["count"]==0 for a in captured.values() for q in a["queries"].values())))
    for kind,arr in (("native",evaluate(rows,native,base)),("adapter",comparison)):
        out["output_stages"].append(dict(model=m,mode=tag,stage=kind,**metrics(arr.sum(0))))
    for group in ("free","structured","multi","shared","overlap","long","date_time"):
        v = [x for x in items if group in x["groups"]]
        out["mode_groups"].append(dict(model=m,mode=tag,group=group,n=len(v),
            candidates=sum(x["candidate"] for x in v),hits=sum(x["recovered"] for x in v),
            top5=sum(x["top5"] for x in v),roles=sum(bool(x["sibling"]) and not x["recovered"] for x in v)))
    return comparison


def analyse():
    if not __debug__:
        raise RuntimeError("Use Python without -O for mandatory archive checks.")
    assert read(OUT/"protected.json")==cap.snapshot()
    rows = data()
    slices(rows)
    out = defaultdict(list)
    manifest = dict(dev=list(rows),folds="extractive_qa_calibration/fold_assignments.json",
                    thresholds=THRESHOLDS,policies=POLICIES,seed=SEED,bootstrap=5000,
                    packages={p:cap.version(p) for p in ("gliner2","torch","numpy","transformers")})
    all_runs = {}
    for m in MODELS:
        manifest[m] = read(OUT/f"{m}_capture.json")
        t = cap.settings(m)["best"].threshold
        _,base = cap.expected(m,cap.settings(m)["best"])
        fixed = {}
        for tag in cap.MODES:
            captures = old.index(lines(OUT/f"{m}_{tag}.jsonl"))
            assert captures.keys()==rows.keys()
            if tag=="best":
                assert {k:a["prediction"] for k,a in captures.items()}==base
            ranking,fields,gates = audit(m,rows,tag,captures,out)
            arr = mode_summary(m,tag,rows,base,captures,fields,ranking,out)
            ceilings(m,tag,rows,fields,out)
            summaries(m,tag,rows,fields,out)
            if tag=="best":
                best,ranks,traces = captures,ranking,fields
                all_runs[m] = {"base":arr}
                assert not any(gates.values())
            else:
                all_runs[m][tag] = arr
                fixed[tag,t] = {k:a["prediction"] for k,a in captures.items()}
                for k,r in rows.items():
                    for z in r["types"]:
                        original = base[k].get(z)
                        alternative = captures[k]["prediction"].get(z)
                        out["mode_changes"].append(dict(model=m,mode=tag,id=r["id"],slot=z,type=r["types"][z],
                            changed=original!=alternative,original=original,alternative=alternative,
                            labels_equal=best[k]["queries"][z]["label"]==captures[k]["queries"][z]["label"],
                            gain=sum(not x["recovered"] and y["recovered"] for x,y in
                                     zip(traces[k].get(z,[]),fields[k].get(z,[]),strict=True))))
        # Use one shared diagnostics stream for the primary pair only.
        with (OUT/"candidate_diagnostics.jsonl").open("w" if m==MODELS[0] else "a") as stream:
            for item in diagnostic_lines(m,ranks,rows):
                print(js(item),file=stream)
        old_slots = [s for s in records(old.OUT/"slot_errors.csv") if s["model"]==m]
        assert {(x["id"],x["slot"]) for x in old_slots if x["outcome"]=="missing"}=={
            (x["id"],x["slot"]) for x in out["missing_slots"] if x["model"]==m}
        prev_fn = {(a["id"],a["slot"],int(a["gold_index"])) for a in records(old.OUT/"value_errors.csv")
                   if a["model"]==m and a["result"]=="FN"}
        assert prev_fn=={(x["id"],x["slot"],x["index"]) for x in out["missing_values"] if x["model"]==m}
        predictions,arrays = grid(m,rows,base,ranks,t,out)
        oof = nested(m,rows,base,predictions,arrays,out)
        split_grid(rows,predictions,arrays,base)
        count = old.index(lines(OUT/f"{m}_count.jsonl"))
        assert count.keys()==rows.keys()
        all_runs[m]["count"] = evaluate(rows,{k:v["prediction"] for k,v in count.items()},base)
        fixed["count",t] = {k:a["prediction"] for k,a in count.items()}
        for key,p in fixed.items():
            predictions[key] = p
            arrays[key] = all_runs[m][key[0]]
        oof.update(nested(m,rows,base,predictions,arrays,out,expanded=True))
        extra_evidence(m,rows,best,ranks,traces,predictions,arrays,oof,out)
        for obj,p in oof.items():
            all_runs[m]["oof_"+obj] = evaluate(rows,p,base)
        for key in ("low","baseline"):
            _,pred = cap.expected(m,cap.settings(m)[key])
            all_runs[m][key] = evaluate(rows,pred,base)
        for policy in POLICIES:
            all_runs[m][policy] = arrays[policy,t]
        for threshold in THRESHOLDS:
            all_runs[m]["threshold_"+str(threshold)] = arrays["flat",threshold]
        for name,stat in all_runs[m].items():
            if not name.startswith("threshold_"):
                out["practical_recovery"].append(dict(model=m,scenario=name,**metrics(stat.sum(0))))
        all_runs[m].update(simulate(m,rows,base,ranks,traces,out))
        funnel(m,rows,base,traces,predictions,arrays,oof,out)
        generate_examples(m,rows,best,traces,ranks,base,predictions,out)
        print(m,"matched Stage 3.3, native and adapter verified",flush=True)
    statistics(rows,all_runs,out)
    assert all(x["labels_equal"] for x in out["mode_changes"] if x["mode"]=="entity")
    manifest["additional"] = {m:read(OUT/f"{m}_additional.json") for m in MODELS}
    manifest.update(device="CPU",threads=4,batch_size=1,dtype="float32",replay_atol=1e-5,
                    partitions=["dev"],groups=218,scheme="five outer folds with four inner fold rotations",
                    count_trial="best with adaptive_threshold enabled",score="normalised",
                    schema="request, list fields, no record mode",source_hashes="protected.json")
    for name,items in out.items():
        dump(name,items)
    assert read(OUT/"protected.json")==cap.snapshot()
    (OUT/"configuration_manifest.json").write_text(json.dumps(manifest,indent=2))
    return out


def generate_examples(m,rows,best,traces,ranks,base,predictions,out):
    cases = defaultdict(list)
    for k,fields in traces.items():
        r = rows[k]
        for z,xs in fields.items():
            for x in xs:
                if x["recovered"]:
                    continue
                cases[x["stage"]].append((k,z,x))
                if x["stage"]=="M6":
                    cases[stage_detail(x)].append((k,z,x))
                if x["higher_wrong"]:
                    cases["ranking"].append((k,z,x))
                if x["rank"]==1 and x["status"]=="missing":
                    cases["near cutoff"].append((k,z,x))
        low = predictions["flat",.10][k]
        for z in r["absent"]:
            if z in low and z not in base[k]:
                cases["new FP"].append((k,z,None))
    for label,choices in cases.items():
        if label=="near cutoff":
            choices.sort(key=lambda item:-item[-1]["prob"])
        for lang in old.LANGS:
            case = next((c for c in choices if rows[c[0]]["language"]==lang),None)
            if not case:
                continue
            k,z,x = case
            r,a = rows[k],best[k]
            candidates = [h for h in ranks[k][z] if h["correct"] or h["rank"]<=3 or h["decision"]=="selected"]
            out["examples"].append(dict(model=m,case=label,language=lang,id=r["id"],agent=r["agent"],task=r["task"],
                message=r["message"],slot=z,type=r["types"][z],expected=r["expected"].get(z),trace=x,
                threshold=cap.settings(m)["best"].threshold,words=list(zip(a["words"],a["start"],a["end"])),
                subword_starts=a["word_indices"],label=a["queries"][z]["label"],candidates=candidates,
                original=base[k],low=predictions["flat",.10][k],adapter_rejections=a["rejected"]))


def extra_evidence(m,rows,best,ranks,traces,predictions,arrays,oof,out):
    groups = defaultdict(list)
    for k,r in rows.items():
        a = best[k]
        if a["queries"]:
            assert not a["text"][a["end"][-1]:].strip()
            assert len(a["markers"])==len(r["types"])
            assert len(a["tokens"])<=4096
            assert all(0<=i<len(a["tokens"]) for i in a["markers"]+a["word_indices"])
        for z,field in traces[k].items():
            for group in field[0]["groups"]:
                groups[group].append((k,z))
                if field[0]["status"]=="missing":
                    groups["missing/"+group].append((k,z))
            for name,p in oof.items():
                restored = matched(r,z,p[k])
                for x in field:
                    if not x["recovered"]:
                        x["oof_"+name] = x["index"] in restored
            if field[0]["status"]!="missing":
                continue
            flat = [p[k] for (policy,t),p in predictions.items() if policy=="flat"]
            exact = [p for p in flat if z in p and score(r,p).slots[z].status=="exact"]
            for x in field:
                x["grid_flat_hit"] = any(x["index"] in matched(r,z,p) for p in flat)
                x["grid_flat_exact"] = bool(exact)
                x["below_floor"] = x["candidate"] and x["prob"]<float(np.float32(.01))
                x["recovery_evidence"] = ("field exact on grid" if exact else "member hit on grid" if x["grid_flat_hit"]
                    else "candidate oracle" if x["candidate"] else "outside pool")
    for objective in oof:
        for subset in ("missing","partial_fn","all_fn"):
            items = [x for x in out["missing_values"] if x["model"]==m and
                     (subset=="all_fn" or (x["partial"] if subset=="partial_fn" else x["status"]=="missing"))]
            recovered = sum(x["oof_"+objective] for x in items)
            unavailable = sum(not x["candidate"] and not x["oof_"+objective] for x in items)
            remaining = sum(x["candidate"] and not x["oof_"+objective] for x in items)
            assert recovered+unavailable+remaining==len(items)
            out["recovery_partition"].append(dict(model=m,objective=objective,subset=subset,total=len(items),
                oof_hits=recovered,remaining_in_pool=remaining,outside_pool=unavailable))
    for group,keys in groups.items():
        hits = [h for k,z in keys for h in ranks[k][z] if h["valid"]]
        items = [x for k,z in keys for x in traces[k][z]]
        out["score_distributions"].append(dict(model=m,group=group,fields=len(keys),values=len(items),
            **{f"{name}_n":sum(h["correct"]==b for h in hits) for name,b in [("correct",True),("wrong",False)]},
            **percentiles([h["prob"] for h in hits if h["correct"]],"correct"),
            **percentiles([h["prob"] for h in hits if not h["correct"]],"wrong"),
            **{label:sum(x["attribution"]=="M6 "+label for x in items) for label in ("competitive","weak","compound")},
            low=sum(x.get("below_floor",False) for x in items),crossing=sum(x["at_crossing"] for x in items),
            flat_hits=sum(x.get("grid_flat_hit",False) for x in items),
            null_high=sum(x["null"]>.5 for x in items),zero_count=sum(x["count"]==0 for x in items)))
    for key,arr in arrays.items():
        out["expanded_grid"].append(dict(model=m,policy=key[0],t=key[1],**metrics(arr.sum(0))))
    for s in out["missing_slots"]:
        if s["model"]==m:
            items = traces[tuple(s["id"].split("/",1))][s["slot"]]
            s.update(evidence_class=[x["evidence"] for x in items],
                 attributions=[x["attribution"] for x in items],grid_flat_exact=items[0]["grid_flat_exact"],
                     recovery_evidence=[x["recovery_evidence"] for x in items])


if __name__=="__main__":
    from experiments.gliner_missing_reports import render
    render(analyse())
    print((OUT/"executive_summary.md").read_text())

