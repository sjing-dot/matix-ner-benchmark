"""Run freeze, smoke, infer, analyse in order from the benchmark environment."""
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from evaluation.evaluator import load_dataset, validate_prediction
from evaluation.metrics import aggregate_metrics, latency_metrics, values_match
from experiments import qa_calibration as c, qa_question_study as q
from experiments import xlm_roberta_qa_study as x
from models import uie_m as u

OUT = c.RESULTS / "uie_m_study"
NAMES = "ABCDEF"
POLICIES = ("native", "single", "schema")
GRID = [.0001,.001,.005,.01,.025,.05,.075,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99,1.]
LABELS = """
action|complete action to run on schedule|الإجراء المجدول
assistant_name|name given to the assistant|اسم المساعد
branch_count|number of business branches|عدد الفروع
brand|name of the user's business|علامة المستخدم التجارية
brands|brand names for comparison|العلامات التجارية للمقارنة
business_type|type of business operation|نوع النشاط التجاري
cc|person copied on the email|مستلم نسخة البريد الإلكتروني
change|complete change requested to the draft|التعديل المطلوب
city|city of the requested business activity|المدينة
content|complete body of the outgoing email|محتوى البريد الإلكتروني
count|number of items requested|العدد المطلوب
criteria|changes to selection criteria|تعديل معايير الاختيار
date|date requested for the activity|التاريخ
date_to|last date of the search interval|تاريخ النهاية
department|department of the user|القسم
due|deadline for completing the task|الموعد النهائي للمهمة
duration|length of the activity|المدة
each_meeting|meetings covered by the reminder|نطاق الاجتماعات
event|name of the existing meeting|اسم الاجتماع أو الحدث
event_date|original date of the event|تاريخ الحدث الأصلي
event_time|original time of the event|وقت الحدث الأصلي
field|profile attribute being changed|حقل الملف الشخصي
figures|amount of money for the business|المبلغ المالي
file_ref|name of the referenced file|مرجع الملف
floor_area|area of the premises|مساحة العقار
focus|availability on the calendar|التفرغ في التقويم
job_action|operation on the scheduled job|إجراء المهمة المجدولة
job_title|position held by the user|المسمى الوظيفي
kind|type of reminder requested|نوع التذكير
location|location of the meeting|مكان الاجتماع
manager|name of the manager|المدير
minutes_before|notice period before meeting|مدة التنبيه المسبق
note|complete accompanying message|الملاحظة المرفقة
notes|additional details about the task|ملاحظات المهمة
people|people invited or receiving the message|المشاركون أو المستلمون
person|person mentioned in the request|الشخص
person_role|relationship of person to user|صلة الشخص بالمستخدم
place|location of the proposed site|موقع واحد
places|locations of the sites to compare|المواقع للمقارنة
priority|importance level of the task|الأولوية
property_type|type of property requested|نوع العقار
query|description of the item sought|عبارة البحث
radius|distance around the search location|نطاق البحث
recurrence|frequency of repeated activity|التكرار
scope|scope of messages requested|نطاق الرسائل
sections|sections requested in the summary|الأقسام
send_at|date and time for sending email|موعد الإرسال
shift|amount of time to move meeting|تعديل الوقت
state|current state of reminder|حالة التذكير
status|status of the task|الحالة
subject|subject line of outgoing email|موضوع البريد الإلكتروني
team|people on the team|أعضاء الفريق
text|complete statement updating the profile|بيان تحديث الملف الشخصي
thread|description of email conversation|سلسلة الرسائل
time|time requested for the activity|الوقت
time_window|interval of available time|الفترة الزمنية
title|complete action or topic of the activity|العنوان
top_n|number of best results requested|عدد النتائج المطلوبة
topic|subject of the request|الموضوع
until|date when repetition ends|تاريخ الانتهاء
value|new value for the profile field|قيمة الملف الشخصي
within_days|number of days to search|مدة البحث بالأيام
"""
ROLES = {s:(en,ar) for s,en,ar in (line.split("|") for line in LABELS.strip().splitlines())}
TASK = q.lines("""
create.title complete action of the task
schedule_meeting.title meeting topic
schedule_meeting.people meeting attendees
propose_times.people people whose availability is needed
email_draft.people person receiving the email
email_send.people person receiving the email
email_ask.person email correspondent
calendar_ask.person owner of the calendar
update.title new title for the task
update.query original task to update
ask_to_move.date new date requested for the event
ask_to_move.time new time requested for the event
analyse.figures monetary amount for the cost analysis
recommend.city city for the site recommendation
""")


def labels(name, inp, task=None):
    types = inp.input_types
    if name == "A":
        basic = dict(money_figure="amount", area_m2="area", category="category", due="date")
        def semantic(t):
            t = t.removeprefix("list<").removesuffix(">")
            return basic.get(t, t.replace("_"," "))
        return {z:semantic(types[z]) for z in inp.to_extract}
    if name == "B":
        return u.build_labels(inp.to_extract,types,"readable")
    if name == "D" and not task:
        raise ValueError("D requires diagnostic task metadata")
    table = {}
    for z in inp.to_extract:
        en, ar = ROLES[z]
        if "event_"+z in types:
            en = f"new {z} requested for the event"
            ar = "تاريخ الحدث الجديد" if z=="date" else "وقت الحدث الجديد"
        if z=="query" and types[z]=="title":
            ar = "عنوان المهمة المطلوبة"
        if name=="D":
            en = TASK.get(task+"."+z, en+" for "+task.replace("_"," "))
        table[z] = ar if name=="E" else en
    return table


def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def freeze(rows):
    maps = {}
    for name in NAMES:
        if name=="F":
            maps[name] = {"en":"B","ar":"E"}
            continue
        maps[name] = {}
        for r in rows.values():
            task = r["task"] if name=="D" else None
            maps[name][q.schema(r["input_types"],task)] = labels(name,x.inputs(r),task)
    save("schema_mappings.json",maps)
    save("configurations.json",dict(names=NAMES,diagnostic="D",policies=POLICIES,grid=GRID,
        native=.5,baseline="A/native",history=False,threads=4,seed=42,folds=q.digest(c.OUT/"fold_assignments.json"),
        mappings=q.digest(OUT/"schema_mappings.json"),route="qa_question_study.route",split="dev"))


def schema(maps,name,inp,task=None):
    if name=="F":
        name=maps[name][q.route(inp.message)]
    table=maps[name][q.schema(inp.input_types,task if name=="D" else None)]
    return {z:table[z] for z in inp.to_extract}


SMOKE = [
    ("Schedule a meeting with John and Sarah tomorrow at 3pm in London.","person date time city"),
    ("حدد اجتماعاً مع أحمد وسارة غداً الساعة الثالثة في الرياض.","person date time city"),
    ("Schedule a meeting with أحمد tomorrow in الرياض.","person date city"),
    ("Schedule a meeting with John.","person date time city"),
    ("Create a task to prepare the quarterly financial report by Friday.","title due"),
    ("Invite John, Sarah and Mohammed to the meeting.","attendees"),
    ("Move Thursday's meeting to Sunday.","event_date date"),
    ("Schedule a meeting with John.","date time city"),
]


def smoke(rows,model,maps):
    examples = [(u.NERInput(t,s.split(),{z:z for z in s.split()},{}),None) for t,s in SMOKE]
    for dataset,ids in [("personal","01-01 06-12 06-19 09-01 09-03 10-01 13-14"),("site","05-01 05-05")]:
        for i in ids.split():
            if (dataset,i) in rows:
                examples.append((x.inputs(rows[dataset,i]),(dataset,i)))
    for lang in ["mixed","ar"]:
        examples.append(next((x.inputs(r),k) for k,r in rows.items() if r["language"]==lang and
            (lang=="mixed" or "،" in r["message"])))
    log=[]
    for inp,key in examples:
        model.schema = (lambda i:schema(maps,"B",i)) if key else (lambda i:{z:z for z in i.to_extract})
        t=perf_counter()
        pred=model.predict(inp)
        ms=(perf_counter()-t)*1000
        last=model.last
        assert pred==model.predict(inp) and last["rows"]==model.last["rows"]
        log.append(dict(key=key,message=inp.message,labels=model.labels,prediction=pred,hits=model.hits,ms=ms,**last))
        save("smoke.json",log)
    assert any(not r["prediction"] for r in log)


def infer(rows,model,maps):
    for _ in range(5):
        model.predict(u.NERInput("Meet Alex tomorrow.",["person","date"],dict(person="person",date="date"),{}))
    with (OUT/"diagnostics.jsonl").open("x") as f:
        for n in NAMES:
            for k,r in rows.items():
                inp=x.inputs(r)
                model.schema=lambda i:schema(maps,n,i,r["task"] if n=="D" else None)
                t=perf_counter()
                prediction=validate_prediction(model.predict(inp))
                elapsed=(perf_counter()-t)*1000
                print(json.dumps(dict(key=k,name=n,labels=model.labels,prediction=prediction,
                                      ms=elapsed,**model.last)),file=f,flush=True)
            print(n,flush=True)


def prepare():
    registry=(OUT/"official.txt").read_text().split('"uie-m-base": {',1)[1].split("},",1)[0]
    resources={}
    for url,md5 in re.findall(r'"(https://[^"]+)",\s+"([0-9a-f]{32})"',registry):
        path=u.WEIGHTS/url.split("/")[-1]
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"md5").hexdigest()==md5
        resources[path.name]=dict(url=url,md5=md5,sha256=q.digest(path),bytes=path.stat().st_size)
    assert len(resources)==6
    save("resources.json",resources)


def main(command):
    rows=q.development()
    assert set(rows)==set(map(tuple,c.read(c.RESULTS/"study/split.json")["dev"])) and len(rows)==273
    if command=="freeze":
        return freeze(rows)
    cfg=c.read(OUT/"configurations.json")
    assert q.digest(OUT/"schema_mappings.json")==cfg["mappings"]
    if command=="analyse":
        return analyse(rows)
    maps=c.read(OUT/"schema_mappings.json")
    prepare()
    t=perf_counter()
    model=u.UIEMModel(fold_padding=command=="infer")
    try:
        print(model.info,flush=True)
        save(command+"_runtime.json",dict(**model.info,startup_s=perf_counter()-t))
        if command=="smoke":
            model.verify=True
            smoke(rows,model,maps)
        elif command=="infer":
            parity=c.read(OUT/"parity.json")
            assert len(c.read(OUT/"smoke.json"))==len(parity)==19
            assert all(row["max_abs"]<.001 and row["matches"]>0 for row in parity)
            infer(rows,model,maps)
    finally:
        model.close()

def metrics(scores):
    m=c.summary(scores)
    strict=aggregate_metrics(a for a,b in scores.values())
    m.update({"strict_"+k:v for k,v in strict.items() if k in ("tp","fp","fn","micro_precision","micro_recall","micro_f1")})
    return m


def timing(calls):
    ms=sorted(a["ms"] for a in calls)
    slots=sum(len(a["labels"]) for a in calls)
    return dict(**latency_metrics(ms),p99_ms=ms[math.ceil(.99*len(ms))-1],requests=len(ms),
        total_s=sum(ms)/1000,forward_s=sum(a["forward_ms"] for a in calls)/1000,
        forward_ms=np.mean([a["forward_ms"] for a in calls]),bridge_ms=np.mean([a["bridge_ms"] for a in calls]),
        per_slot_ms=sum(ms)/slots if slots else None,requested=slots,prompts=sum(len(a["rows"]) for a in calls),
        passes=sum(bool(a["rows"]) for a in calls),peak_GiB=max(a["rss_bytes"] for a in calls)/2**30)


def replay(rows,calls,t):
    predictions={p:{} for p in POLICIES}
    for k,r in rows.items():
        a=calls[k]
        hits={label:u.decode(row,r["message"],t) for label,row in a["rows"].items()}
        for policy in POLICIES:
            predictions[policy][k]=u.convert(x.inputs(r),a["labels"],hits,policy)
        if t==.5:
            assert predictions["native"][k]==a["prediction"]
    return predictions


def project(scores,keys):
    return {k:scores[k] for k in keys}


OBJECTIVES={"F1":"micro_f1","request":"sample_exact_match_accuracy","nonempty":"nonempty_em",
            "recall5":"micro_recall","F15":"micro_f1"}


def choose(points,objective):
    valid=[key for key,m in points.items() if key[0]!="D" and
           (not objective.endswith("5") or m["absent_slot_fpr"]<=.05)]
    return max(valid,key=lambda key:(points[key][OBJECTIVES[objective]] or 0,
               -points[key]["unexpected_slot_count"],points[key]["tp"]))


def config(key):
    return "/".join(map(str,key))


def sweep(rows,calls,out,fold):
    splits=[c.split(rows,fold,i) for i in range(5)]
    points=[{} for _ in range(6)]
    for n in NAMES:
        for t in GRID:
            for policy,pred in replay(rows,calls[n],t).items():
                key=n,policy,t
                scores=c.scored(rows,pred)
                m=metrics(scores)
                out["thresholds"].append(dict(config=config(key),name=n,policy=policy,threshold=t,**m))
                points[5][key]=m
                if t==.5:
                    out["summary"].append(dict(config=config(key),**m))
                if n!="D":
                    for i,(train,_) in enumerate(splits):
                        points[i][key]=c.summary(project(scores,train))
    def predict(key):
        n,p,t=key
        return replay(rows,calls[n],t)[p]
    selected={}
    for objective in OBJECTIVES:
        key=choose(points[5],objective)
        out["selection"].append(dict(objective=objective,scope="apparent",config=config(key),**points[5][key]))
        selected[objective]=key
        pooled={}
        for i,(train,valid) in enumerate(splits):
            key=choose(points[i],objective)
            pred=project(predict(key),valid)
            assert not pooled.keys() & pred.keys()
            pooled.update(pred)
            out["folds"].append(dict(objective=objective,fold=i+1,config=config(key),
                train_n=len(train),train_fpr=points[i][key]["absent_slot_fpr"],**metrics(c.scored(valid,pred))))
            out["oof"].extend(dict(objective=objective,fold=i+1,key=k,config=config(key),prediction=v) for k,v in pred.items())
        assert pooled.keys()==rows.keys()
        out["selection"].append(dict(objective=objective,scope="OOF",config="fold-specific",**metrics(c.scored(rows,pooled))))
    return selected,predict


def write(out):
    for name,data in out.items():
        if not data:
            continue
        if name in ("predictions","oof"):
            with (OUT/(name+".jsonl")).open("w") as f:
                for r in data:
                    print(json.dumps(r,ensure_ascii=False),file=f)
        else:
            with (OUT/(name+".csv")).open("w") as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in data for k in a)))
                w.writeheader()
                w.writerows(data)


def historical(rows):
    saved=list(csv.DictReader((x.OUT/"comparison.csv").open()))
    for a in saved:
        model,stage,n=a["name"],a["stage"],a["config"]
        if stage=="oracle":
            continue
        if model in c.NER:
            path=c.RESULTS/c.NER[model][0]/"dev"/n/"predictions.jsonl"
            pred={c.key(b):b["prediction"] for b in load_dataset(path)}
        else:
            if (stage,n) not in {("fixed","B"),("selected","D"),("conservative","D"),("selected","C")}:
                continue
            path=(x.OLD if model==x.M else x.OUT)
            if stage=="conservative":
                pred={c.key(b):b["prediction"] for b in load_dataset(path/"oof.jsonl")
                      if b["name"]==n and b["method"]=="category_5"}
            else:
                pred={c.key(b):b["prediction"] for b in load_dataset(path/"predictions.jsonl") if b["name"]==n}
            if n=="C":
                stage="diagnostic"
        assert pred.keys()==rows.keys()
        scores=c.scored(rows,pred)
        assert abs(c.summary(scores)["micro_f1"]-float(a["micro_f1"]))<1e-10
        yield model,stage,n,pred,float(a["mean_ms"]),float(a["peak_GiB"])

def bootstrap(rows,runs,groups,out):
    ids=list(dict.fromkeys(c.cluster(k,r) for k,r in rows.items()))
    weights=np.random.default_rng(42).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)
    indexes=[ids.index(c.cluster(k,r)) for k,r in rows.items()]
    names=["F1","request","nonempty","FPR","free","multiple","ar"]
    subsets=[set(groups[g]) for g in names[4:]]
    def ratios(scores):
        totals=np.zeros((len(ids),len(names),2))
        for group,k in zip(indexes,rows):
            s=scores[k][1]
            a=totals[group]
            a[1]+=(s.exact_match,1)
            if not s.expected_empty:
                a[2]+=(s.exact_match,1)
            for z,v in s.slots.items():
                pair=(2*v.tp,2*v.tp+v.fp+v.fn)
                a[0]+=pair
                a[3]+=(v.status=="unexpected",v.status in ("unexpected","correct_absence"))
                for j,subset in enumerate(subsets,4):
                    if (k,z) in subset:
                        a[j]+=pair
        b=np.vstack([np.ones(len(ids)),weights])@totals.reshape(len(ids),-1)
        return b[:,::2]/b[:,1::2]
    ref=ratios(runs["UIEM","selected"])
    for (m,stage),s in runs.items():
        if stage!="selected" or m=="UIEM":
            continue
        diff=100*(ref-ratios(s))
        for j,name in enumerate(names):
            low,high=np.nanpercentile(diff[1:,j],[2.5,97.5])
            out["bootstrap"].append(dict(reference=m,metric=name,delta_pp=diff[0,j],low=low,high=high,
                groups=len(ids),replicates=5000,seed=42))


def coverage(rows,runs,out):
    def union(pool):
        req=set()
        fields=set()
        for s in pool:
            req.update(c.solved(s))
            fields.update((k,z) for k,(_,a) in s.items() for z,v in a.slots.items()
                          if v.status in ("exact","correct_absence"))
        whole={k for k,r in rows.items() if all((k,z) in fields for z in r["to_extract"])}
        return req,fields,whole
    for stage,base in [("selected",(137,165)),("diagnostic",(145,182))]:
        pool=[runs[m,"selected"] for m in c.NER]
        pool.extend(runs[m,"fixed" if stage=="selected" else stage] for m in (x.M,x.X))
        req,fields,whole=union(pool)
        assert (len(req),len(whole))==base
        r,f,w=union(pool+[runs["UIEM",stage]])
        new=sum(z in rows[k]["expected"] for k,z in f-fields)
        out["oracle"].append(dict(stage=stage,request6=len(req),whole6=len(whole),request7=len(r),whole7=len(w),
            exclusive=len(r-req),extra_populated=new,extra_absent=len(f-fields)-new,extra_whole=len(w-whole),
            request_gain_pp=100*len(r-req)/273,whole_gain_pp=100*len(w-whole)/273,
            unsolved=273-len(r),unsolved_whole=273-len(w),exclusive_ids=sorted(r-req),whole_gain_ids=sorted(w-whole)))



def values(v):
    return v if isinstance(v,list) else [] if v is None else [v]


def details(rows,pred,scores,groups,out,meta):
    for g,pairs in groups.items():
        if not pairs:
            continue
        category="slots" if g.startswith("slot/") else "types" if g.startswith("type/") else "capabilities"
        out[category].append(dict(**meta,group=g,**c.subset_metrics(scores,pairs)))
    for k,z in groups["multiple"]:
        r=rows[k]
        gold=r["expected"][z]
        answer=values(pred[k].get(z))
        v=scores[k][1].slots[z]
        def matches(a,b):
            return values_match(a,b,slot_name=z,dataset=k[0],mode="normalised")
        wrong=sum(not any(matches(a,b) for a in gold) and
                  any(matches(a,b) for s,w in r["expected"].items() if s!=z for a in values(w))
                  for b in answer)
        out["lists"].append(dict(**meta,key=k,slot=z,tp=v.tp,fp=v.fp,fn=v.fn,
            exact=int(v.status=="exact"),full=int(v.tp==len(gold)),partial=int(0<v.tp<len(gold)),
            duplicates=len(answer)-len(set(answer)),other_role=wrong,gold=gold,prediction=answer))


def candidates(rows,calls,out):
    for n,run in calls.items():
        for k,r in rows.items():
            a=run[k]
            text=r["message"]
            if not a["rows"]:
                continue
            one=next(iter(a["rows"].values()))
            off=one["offsets"][one["first"]:-1]
            assert all(row["offsets"][row["first"]:-1]==off for row in a["rows"].values())
            out["tokens"].append(dict(name=n,key=k,lang=r["language"],tokens=len(off),unk=one["unk"],
                prompts=len(a["rows"]),collisions=len(a["labels"])-len(a["rows"]),
                max_pair=max(len(v["ids"]) for v in a["rows"].values()),
                arabic_digit=bool(re.search("[٠-٩۰-۹]",text))))
            for z,gold in r["expected"].items():
                row=a["rows"][a["labels"][z]]
                first=row["first"]
                loc=range(first,len(row["ids"])-1)
                hits={t:{(h["start"],h["end"]) for h in u.decode(row,text,t)} for t in GRID}
                for value in values(gold):
                    def match(v):
                        return values_match(value,v,slot_name=z,dataset=k[0],mode="normalised")
                    choices=[(i,j) for i in loc for j in loc if i<=j and
                             match(text[off[i-first][0]:off[j-first][1]])]
                    positions={(off[i-first][0],off[j-first][1]) for i,j in choices}
                    both=max((min(row["start"][i],row["end"][j]) for i,j in choices),default=0.)
                    default=bool(positions & hits[.5])
                    out["candidates"].append(dict(name=n,key=k,slot=z,language=r["language"],
                        multiple=len(values(gold))>1,representable=int(bool(choices)),
                        literal=int(any(text[l:h]==value for l,h in positions)),
                        start=int(any(row["start"][i]>.5 for i,j in choices)),
                        end=int(any(row["end"][j]>.5 for i,j in choices)),
                        joint=int(both>.5),pair_loss=int(both>.5 and not default),max_min=both,
                        default=int(default),lower=int(not default and any(positions & hits[t] for t in GRID if t<.5)),
                        any_grid=int(any(positions & h for h in hits.values()))))


def analyse(rows):
    fold=q.assignment(rows)
    c.enrich(rows)
    groups=q.slices(rows)
    overlaps={(a["dataset"],a["id"]) for a in csv.DictReader((c.RESULTS/"slot_filling_research/overlap_cases.csv").open())}
    assert len(overlaps)==16 and overlaps<=rows.keys()
    request_groups=defaultdict(list)
    for k,r in rows.items():
        for g in [k[0],r["language"],"hard" if r["hard"] else "normal",
                  "chained" if "chain" in r else "standalone","count/"+str(len(r["to_extract"]))]:
            request_groups[g].append(k)
        if k in overlaps:
            request_groups["overlap"].append(k)
        if any("distract" in v for v in r["tags"]):
            request_groups["distractor"].append(k)
        if any(len(values(y))>1 for y in r["expected"].values()):
            request_groups["multiple"].append(k)
        if re.search("[٠-٩۰-۹]",r["message"]):
            request_groups["arabic_digits"].append(k)
        for z,t in r["input_types"].items():
            groups[r["language"]+"/type/"+t].append((k,z))
            if z in ("date","event_date","date_to") and ("event_date" in r["to_extract"] or "date_to" in r["to_extract"]):
                groups["date_roles"].append((k,z))
    calls={n:{} for n in NAMES}
    for a in load_dataset(OUT/"diagnostics.jsonl"):
        assert c.key(a) not in calls[a["name"]]
        calls[a["name"]][c.key(a)]=a
    assert all(v.keys()==rows.keys() for v in calls.values())
    out=defaultdict(list)
    selected,predict=sweep(rows,calls,out,fold)
    write(out)
    runs={}
    def record(m,stage,name,pred,ms,peak,run=None):
        meta=dict(model=m,stage=stage,config=name)
        scores=c.scored(rows,pred)
        runs[m,stage]=scores
        out["comparison"].append(dict(**meta,**metrics(scores),mean_ms=ms,peak_GiB=peak,
            **{g:c.subset_metrics(scores,groups[g])["micro_f1"] for g in ("en","ar","mixed","multiple","shared","free","long")}))
        details(rows,pred,scores,groups,out,meta)
        for group,keys in request_groups.items():
            target="languages" if group in ("en","ar","mixed") else "requests"
            out[target].append(dict(**meta,group=group,**metrics(project(scores,keys)),
                mean_ms=np.mean([run[k]["ms"] for k in keys]) if run else None))
        if m=="UIEM":
            for k,p in pred.items():
                out["predictions"].append(dict(**meta,key=k,prediction=p,fold=fold[k]+1))
    for entry in historical(rows):
        record(*entry)
    for n in NAMES:
        run=calls[n]
        for g,keys in {"all":rows,**request_groups}.items():
            out["efficiency"].append(dict(name=n,group=g,**timing([run[k] for k in keys])))
        for p,pred in replay(rows,run,.5).items():
            tm=timing(list(run.values()))
            record("UIEM",n+"-"+p,config((n,p,.5)),pred,tm["mean_ms"],tm["peak_GiB"],run)
    for stage,key in dict(fixed=("A","native",.5),selected=selected["F1"],
                          conservative=selected["F15"],diagnostic=("D","native",.5)).items():
        run=calls[key[0]]
        tm=timing(list(run.values()))
        record("UIEM",stage,config(key),predict(key),tm["mean_ms"],tm["peak_GiB"],run)
    coverage(rows,runs,out)
    bootstrap(rows,runs,groups,out)
    write(out)
    candidates(rows,calls,out)
    write(out)


if __name__=="__main__": main(sys.argv[1])
