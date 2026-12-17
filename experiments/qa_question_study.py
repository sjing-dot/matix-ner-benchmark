"""Experiment 3. Run as a module with freeze, infer, then analyse."""
import csv
import hashlib
import json
import mmap
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from html import escape
from importlib.metadata import version
from unittest.mock import patch

import numpy as np

from evaluation.evaluator import load_dataset, run_inference
from evaluation.metrics import aggregate_metrics, latency_metrics
from experiments import qa_calibration as c
from models import extractive_qa as qa
from models.base import NERInput

OUT = c.RESULTS / "extractive_qa_question_study"
CONFIGS = list("BACDEFGH") + [s+"-"+lang for s in "BH" for lang in ("ar","bi","route")]
FILES = ("questions.json","configurations.json")


def development():
    rows = c.load_development()
    for dataset in ("personal","site"):
        path = c.ROOT/"data/slot_eval"/dataset/"all.jsonl"
        # Only look up record starts for the archived development allowlist.
        with path.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as index:
            for k,r in rows.items():
                if k[0]!=dataset:
                    continue
                pos = index.find(('{"id": "'+k[1]+'"').encode())
                assert pos>=0 and (pos==0 or index[pos-1]==10)
                index.seek(pos)
                x = json.loads(index.readline())
                assert x["id"]==k[1] and all(x[z]==r[z] for z in ("expected","input_types","language","agent","file"))
                assert x["to_extract"]==[a["slot"] for a in r["items"]]
                assert ("chain" in x)==("chain" in r)
                r.update(x)
    return rows


def lines(block):
    return dict(line.split(" ",1) for line in block.strip().splitlines())


GENERIC = lines("""
text What information is provided?
title What title is mentioned?
count What number is mentioned?
date What date is mentioned?
time What time is mentioned?
duration What duration is mentioned?
person Who is mentioned?
list<person> Which people are mentioned?
profile_field Which profile field is mentioned?
category Which category is mentioned?
list<brand> Which brands are mentioned?
area_m2 What floor area is mentioned?
location Which location is mentioned?
list<location> Which locations are mentioned?
list<money_figure> What monetary amounts are mentioned?
distance What distance is mentioned?
datetime What date and time are mentioned?
time_range What time range is mentioned?
brand Which brand is mentioned?
city Which city is mentioned?
criteria Which criteria are mentioned?
due What deadline is mentioned?
each_meeting What phrase refers to every meeting?
file_ref Which file is mentioned?
job_action What job action is mentioned?
person_role What role is mentioned for the person?
priority What priority is mentioned?
property_type Which property type is mentioned?
recurrence How often does it repeat?
""")

AR = lines("""
action ما الإجراء المطلوب تنفيذه وفق الجدول؟
assistant_name ما الاسم المحدد للمساعد؟
branch_count كم عدد الفروع المذكورة؟
brand ما العلامة التجارية الخاصة بالمستخدم؟
brands ما العلامات التجارية التي تجري مقارنتها؟
business_type ما نوع النشاط التجاري المطلوب؟
cc من يجب أن يتلقى نسخة من البريد الإلكتروني؟
change ما التعديل المطلوب على المسودة بالكامل؟
city ما المدينة المذكورة؟
content ما محتوى الرسالة بالكامل؟
count ما عدد العناصر المطلوبة؟
criteria ما التغيير المطلوب في معايير الاختيار؟
date ما التاريخ المحدد؟
date_to ما تاريخ نهاية الفترة المطلوبة؟
department في أي قسم يعمل المستخدم؟
due ما الموعد النهائي للمهمة؟
duration ما المدة المقررة للنشاط؟
each_meeting ما العبارة التي تحدد الاجتماعات التي يشملها التذكير؟
event ما الاجتماع أو الحدث القائم المذكور؟
event_date ما التاريخ الأصلي للحدث؟
event_time ما الوقت الأصلي للحدث؟
field ما الحقل المطلوب تحديثه في الملف الشخصي؟
figures ما المبلغ المالي المذكور مع مرتبته العددية وعملته؟
file_ref ما الملف المشار إليه؟
floor_area ما مساحة الطابق مع وحدة القياس؟
focus عن أي جانب من أوقات الفراغ في التقويم يسأل المستخدم؟
job_action ما الإجراء المطلوب بشأن المهمة المجدولة الحالية؟
job_title ما المسمى الوظيفي للمستخدم؟
kind ما نوع التذكير أو المهمة المجدولة المطلوبة؟
location أين سيعقد الاجتماع؟
manager من مدير المستخدم؟
minutes_before قبل الحدث بكم من الوقت يجب إرسال التذكير؟
note ما الرسالة التي ينبغي إرفاقها بالرد على دعوة التقويم؟
notes ما الملاحظات الإضافية المطلوب إرفاقها بالمهمة؟
people من المشاركون؟
person من الشخص المذكور؟
person_role ما الكلمات التي توضح دور الشخص في المراسلة الإلكترونية؟
place ما الموقع الواحد المحدد الذي يجري تقييمه؟
places ما المواقع التي تجري مقارنتها؟
priority ما الأولوية المحددة للمهمة؟
property_type ما نوع العقار المذكور؟
query ما كلمات البحث التي تحدد العنصر المطلوب؟
radius ما نصف قطر البحث المحدد مع وحدة المسافة؟
recurrence ما العبارة الكاملة التي تصف وتيرة تكرار الحدث؟
scope ما مجموعة رسائل البريد الإلكتروني المطلوب تلخيصها؟
sections ما الأقسام المطلوب تضمينها في الملخص؟
send_at متى ينبغي إرسال البريد الإلكتروني؟
shift ما مقدار التغيير المطلوب في موعد الحدث؟
state ما حالة المهام المجدولة المطلوبة؟
status ما الحالة المحددة للعناصر المطلوب البحث عنها؟
subject ما عنوان رسالة البريد الإلكتروني؟
team من أعضاء فريق المستخدم؟
text ما العبارة الكاملة التي تحدّث الملف الشخصي للمستخدم؟
thread ما سلسلة رسائل البريد الإلكتروني المشار إليها؟
time ما الوقت المحدد؟
time_window ما النطاق الزمني المحدد بالكامل؟
title ما العنوان الكامل للمهمة أو الإجراء المطلوب فيها؟
top_n كم نتيجة ينبغي عرضها؟
topic ما الموضوع المذكور؟
until ما تاريخ الانتهاء المحدد؟
value ما القيمة الجديدة المعطاة لحقل الملف الشخصي؟
within_days كم يوما ينبغي أن يشمل البحث؟
""")
AR_VARIANTS = {
    "date":("event_date","ما التاريخ الجديد المطلوب للحدث؟"),
    "time":("event_time","ما الوقت الجديد المطلوب للحدث؟"),
    "people":("cc","من ينبغي أن يتلقى البريد الإلكتروني مباشرة؟"),
    "person":("person_role","من المذكور بصفته مرسلا أو مستلما للبريد الإلكتروني؟"),
}
TASK = lines("""
create.title What task does the user want to create?
update.title What new title does the user want for the task?
update.query Which task does the user want to update?
complete.query Which task should be marked complete?
find.query Which task is the user looking for?
calendar_ask.person Whose calendar is the user asking about?
schedule_meeting.title What is the meeting about?
schedule_meeting.people Who should attend the meeting?
propose_times.people Who needs to be available for the proposed meeting?
decline.event Which meeting does the user want to decline?
ask_to_move.event Which meeting does the user want to reschedule?
block_focus.title What is the focus block for?
email_ask.query What is the user looking for in their email?
email_summarise.person Whose emails should be summarised?
email_draft.content What message does the user want to send?
email_draft.people Who should receive the email?
email_send.change What should be changed before sending the email?
reminder_set.title What does the user want to be reminded to do?
list_jobs.title Which reminder or scheduled job is the user looking for?
schedule_create.action What does the user want done on a schedule?
schedule_manage.title Which scheduled job does the user want to manage?
watch_reply.title What is the awaited reply about?
meeting_prep.person Who is the user preparing to meet?
daily_summary.date What date should the daily summary cover?
ask.count How many files are requested?
interview.assistant_name What does the user want to call their assistant?
profile_update.text What does the user want to update in their profile?
recall.person Who was mentioned in the previous conversation?
assess_site.business_type What kind of business is being assessed at the site?
brand_summary.city Which city should the brand summary cover?
recommend.city In which city is the user looking for a recommendation?
area_insight.place Which area does the user want to learn about?
analyse.city In which city is the property sought?
analyse.figures What amounts are specified for the cost analysis?
answer.business_type What kind of business is the question about?
""")
ROLE = lines("""
event_date When is the original event scheduled to take place?
event_time At what time does the existing event start?
date What date should the event move to?
time What time should the event move to?
people Who is the primary email recipient?
cc Who is the secondary recipient copied on the email?
person_role Which words identify the sender or recipient role?
person Who sent or received the email?
title What is the replacement title of the task?
query Which existing task is being renamed or edited?
event What is the name of the existing event?
location What is the venue of the event?
focus Which part of the calendar is being queried?
subject What is the email heading?
content What is the body of the email?
thread Which existing email conversation is referenced?
change What edit should be made to the existing email?
field Which attribute of the profile is changing?
value What is the replacement value of that attribute?
text Which statement describes the whole profile update?
date_to What is the last day of the email search?
""")
SIBLING = dict(date="event_date",time="event_time",people="cc",person="person_role",
               title="query",query="title")
BOUNDARY = lines("""
title What is the complete action or title, including any action verb?
content What is the full message the user wants to send, from beginning to end?
query What is the complete search phrase?
focus What complete topic should the response focus on?
action What is the entire scheduled instruction, including its verb and object?
notes What is the full text of the additional notes?
subject What is the entire subject line including all details?
text What is the full profile update including the attribute and its new value?
change What is the entire editing instruction including the requested wording?
recurrence What is the full repetition pattern including days and intervals?
figures What is the full amount including any magnitude and currency?
business_type What is the full business category including descriptive words?
due What is the complete deadline phrase including its leading preposition?
""")
EXCLUDE = lines("""
title due What is the task, excluding its deadline?
content people What message should be sent, excluding the recipient?
date time What date is requested, excluding the time of day?
time date What time is requested, excluding the date?
event date Which event is mentioned, excluding its date?
place city Which specific location is given, excluding the city?
people cc Who should receive the email, excluding people copied on it?
cc people Who should receive a copy, excluding direct recipients?
figures floor_area What amounts are monetary, excluding floor areas?
location person Where is the meeting, excluding the person's name?
subject content What is the subject line, excluding the email body?
recurrence time What pattern repeats, excluding the time of day?
""")
PRESENCE = lines("""
person Which person's name is explicitly provided, if any?
city Which city is explicitly mentioned in the request, if any?
date What date is explicitly specified by the user, if any?
content What message content is explicitly provided, if any?
""")

COMBINED = lines("""
title What full task or action is specified, if any?|ما المهمة أو الإجراء المذكور بالكامل إن وجد؟
content What exact message body is provided for the email, if any?|ما النص الحرفي لمتن البريد الإلكتروني إن وجد؟
subject What explicit subject line is given for the email?|ما عنوان البريد الإلكتروني المذكور صراحة؟
date What calendar date is explicitly given, if any?|ما التاريخ المذكور صراحة إن وجد؟
time What time of day is explicitly given, if any?|ما وقت اليوم المذكور صراحة إن وجد؟
event_date What date is given for the original meeting?|ما التاريخ المذكور للاجتماع الأصلي؟
event_time What time is given for the original meeting?|ما الوقت المذكور للاجتماع الأصلي؟
person Which person's full name is given, if any?|ما الاسم الكامل للشخص المذكور إن وجد؟
business_type What specific kind of business is named, if any?|ما نوع النشاط التجاري المحدد المذكور إن وجد؟
city What city is named, if any?|ما اسم المدينة المذكورة إن وجدت؟
figures What full monetary amount is given with its currency, if any?|ما المبلغ المالي الكامل المذكور مع عملته إن وجد؟
recurrence What exact words describe the repetition schedule, if any?|ما الكلمات الدقيقة التي تصف جدول التكرار إن وجد؟
focus What specific aspect of availability is mentioned, if any?|ما الجانب المحدد المذكور من أوقات الفراغ إن وجد؟
person_role Which words indicate who sent or received the email, if any?|ما الكلمات التي تدل على من أرسل البريد أو تلقاه إن وجدت؟
query What exact search phrase is given, if any?|ما عبارة البحث المذكورة حرفيا إن وجدت؟
due What full deadline phrase is given for the task, if any?|ما عبارة الموعد النهائي للمهمة كاملة إن وجدت؟
notes What additional task notes are explicitly provided in full?|ما النص الكامل للملاحظات الإضافية المذكورة صراحة للمهمة؟
change What is the full edit requested for the email, if any?|ما التعديل المطلوب على البريد الإلكتروني بالكامل إن وجد؟
schedule_meeting.title What full meeting title is specified, if any?|ما عنوان الاجتماع الكامل المحدد إن وجد؟
schedule_meeting.people Who is explicitly invited to attend the meeting?|من المدعو صراحة لحضور الاجتماع؟
block_focus.title What specific activity is the focus block for?|ما النشاط المحدد المخصص له وقت التركيز؟
update.title What full new task title is given, if any?|ما العنوان الجديد الكامل للمهمة إن وجد؟
update.query Which existing task is explicitly identified for editing?|ما المهمة القائمة المحددة صراحة للتعديل؟
ask_to_move.date What new date is proposed for the meeting, if any?|ما التاريخ الجديد المقترح للاجتماع إن وجد؟
ask_to_move.time What new time is proposed for the meeting, if any?|ما الوقت الجديد المقترح للاجتماع إن وجد؟
ask_to_move.event Which existing meeting is named for rescheduling?|ما الاجتماع القائم المذكور لتغيير موعده؟
email_ask.person Who is named as the sender or recipient, if anyone?|من المذكور بصفته المرسل أو المستلم إن وجد؟
email_draft.people Who is explicitly named as a direct recipient?|من المذكور صراحة بصفته مستلما مباشرا؟
email_draft.cc Who is explicitly named to receive a copy?|من المذكور صراحة لتلقي نسخة؟
reminder_set.title What full action should the user be reminded to perform?|ما الإجراء الكامل الذي يريد المستخدم تذكيرا بتنفيذه؟
schedule_create.action What full instruction is given for the scheduled job?|ما التعليمات الكاملة المذكورة للمهمة المجدولة؟
profile_update.text What exact statement describes the full profile update?|ما العبارة الحرفية التي تصف تحديث الملف الشخصي بالكامل؟
recommend.city Which city is specified for the recommendation, if any?|ما المدينة المحددة للتوصية إن وجدت؟
analyse.city Which city is specified for the property search, if any?|ما المدينة المحددة للبحث عن العقار إن وجدت؟
""")


def wording(strategy, slot, types, task=None):
    b = qa.question(slot,list(types))
    if strategy=="A":
        return GENERIC[types[slot]]
    if strategy=="C":
        return TASK.get(f"{task}.{slot}",b)
    if strategy=="D" and (slot not in SIBLING or SIBLING[slot] in types):
        if slot=="date" and "date_to" in types:
            return "What is the first day of the email search?"
        return ROLE.get(slot,b)
    if strategy=="E":
        return BOUNDARY.get(slot,b)
    if strategy=="F" and slot in EXCLUDE:
        sibling,q = EXCLUDE[slot].split(" ",1)
        return q if sibling in types else b
    if strategy=="G":
        return PRESENCE.get(slot,b[:-1]+", if explicitly stated?")
    if strategy.startswith("H"):
        pair = COMBINED.get(f"{task}.{slot}",COMBINED.get(slot))
        if pair:
            return pair.split("|")[int(strategy.endswith("-ar"))]
    if strategy.endswith("-ar"):
        sibling,q = AR_VARIANTS.get(slot,(None,None))
        return q if sibling in types else AR[slot]
    return b


def route(message):
    ar = sum(ch.isalpha() and "\u0600"<=ch<="\u06ff" for ch in message)
    return "ar" if ar>len(re.findall("[a-zA-Z]",message)) else "en"


def schema(types,task=None):
    return json.dumps([task,sorted(types.items())],separators=(",",":"))


def mapping(rows):
    maps = {}
    for name in CONFIGS:
        strategy = name[0]
        table = {}
        for r in rows.values():
            types = r["input_types"]
            task = r["task"] if strategy in "CH" else None
            entry = {}
            for z in types:
                en = wording(strategy,z,types,task)
                if "-" in name:
                    ar = wording(strategy+"-ar",z,types,task)
                    entry[z] = {"ar":ar,"bi":en+" "+ar,"route":{"en":en,"ar":ar}}[name.split("-")[1]]
                else:
                    entry[z] = en
            table[schema(types,task)] = entry
        maps[name] = table
    return maps


def questions(maps,name,inputs,task=None):
    lang = name.partition("-")[2] or "en"
    table = maps[name][schema(inputs.input_types,task if name[0] in "CH" else None)]
    if lang=="route":
        lang = route(inputs.message)
        return lang,{z:t[lang] for z,t in table.items()}
    return lang,table


def save(filename,obj):
    (OUT/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def freeze(rows):
    base = c.read(c.BASE/"configuration.json")
    assert digest(qa.MAPPING)==base["questions_sha256"]==digest(c.BASE/"questions.json")
    maps = mapping(rows)
    OUT.mkdir()
    save("questions.json",maps)
    save("configurations.json",dict(version="v3.0",names=CONFIGS,task_diagnostic=["C","H","H-ar","H-bi","H-route"],
         route="Arabic letters U+0600..06FF > ASCII letters, else English",threshold=0,
         model=qa.MODEL_ID,revision=qa.REVISION,seed=42,threads=4,partition="dev",
         baseline_sha256=digest(qa.MAPPING),questions_sha256=digest(OUT/FILES[0]),
         development_sha256=digest(c.BASE/"predictions.jsonl"),folds_sha256=digest(c.OUT/"fold_assignments.json")))
    for name,table in maps.items():
        save("questions_v3_"+name+".json",table)
    print(CONFIGS, digest(OUT/FILES[0]))


def frozen(rows):
    meta = c.read(OUT/FILES[1])
    assert meta["questions_sha256"]==digest(OUT/FILES[0])
    assert meta["baseline_sha256"]==digest(qa.MAPPING)
    assert meta["development_sha256"]==digest(c.BASE/"predictions.jsonl")
    assert meta["folds_sha256"]==digest(c.OUT/"fold_assignments.json")
    maps = c.read(OUT/FILES[0])
    assert maps==mapping(rows)
    return maps


def equivalent(x,y):
    return all(x[z]==y[z] for z in ("answer","start","end","question")) and (x["margin"]>0)==(y["margin"]>0)


def infer(rows):
    maps = frozen(rows)
    base = c.read(c.BASE/"configuration.json")
    torch = qa.torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    assert all(version(p)==v for p,v in base["packages"].items())
    assert digest(qa.CHECKPOINT/"model.safetensors")==base["weight_sha256"]
    assert qa.REVISION==base["revision"] and torch.get_num_interop_threads()==base["interop"]
    model = qa.ExtractiveQA()
    assert model.limit==512 and all(p.dtype==torch.float32 for p in model.model.parameters())
    for _ in range(10):
        model.predict(NERInput("Meet Alex tomorrow.",["person","date"],dict(person="person",date="date"),{}))
    calls = {c.key(x):x for x in load_dataset(c.BASE/"predictions.jsonl")}
    cache = {}
    for name in CONFIGS:
        path = OUT/(name+".jsonl")
        if path.exists():
            records = load_dataset(path)
            assert len(records)==len(rows)
            for a in records:
                for x in a["trace"].values():
                    cache[(rows[c.key(a)]["message"],x["question"])] = x
            continue
        records = []
        before = model.forward_calls
        for k,r in sorted(rows.items()):
            text = r["message"]
            inputs = NERInput(text,r["to_extract"],r["input_types"],{})
            lang,q = questions(maps,name,inputs,r["task"])
            # Time full uncached batches. Reuse archived B and cache equivalent
            # pairs for scoring. Never shorten batches or change their padding.
            if name=="B":
                trace = {x["slot"]:x for x in r["items"]}
                info = calls[k]
            else:
                with patch.object(qa,"question",lambda slot,requested:q[slot]):
                    info = dict(key=k,**asdict(run_inference(model,inputs)))
                if info["error_type"]:
                    raise RuntimeError(name,k,info)
                trace = model.trace
            saved = {}
            hits = differing = 0
            for z,x in trace.items():
                assert text[x["start"]:x["end"]]==x["answer"] and q[z]==x["question"]
                assert 0<x["tokens"]<=512
                pair = text,q[z]
                old = cache.setdefault(pair,x)
                if old is not x:
                    assert equivalent(old,x),(name,k,z,old,x)
                    hits += 1
                    differing += old["margin"]!=x["margin"]
                # Keep batch-specific logits for calibration if padding changes rounding.
                source = old if old["margin"]==x["margin"] and name!="B" else x
                saved[z] = {v:source[v] for v in ("question","tokens","answer","start","end",
                    "start_logit","end_logit","null_start","null_end","answer_score","null_score","margin")}
            assert saved.keys()==q.keys()
            records.append(dict(**info,trace=saved,question_language=lang,hits=hits,differing=differing))
        with path.open("x") as f:
            for a in records:
                print(json.dumps(a,ensure_ascii=False),file=f)
        print(name,len(records),model.forward_calls-before,sum(a["hits"] for a in records),flush=True)


def main():
    rows = development()
    {"freeze":freeze,"infer":infer,"analyse":analyse}[sys.argv[1]](rows)


def export(name,data):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,list(dict.fromkeys(k for row in data for k in row)))
        w.writeheader()
        w.writerows(data)


def replay(rows,name):
    calls = {c.key(x):x for x in load_dataset(OUT/(name+".jsonl"))}
    assert calls.keys()==rows.keys()
    run = {}
    for k,r in rows.items():
        a = calls[k]
        items = []
        for z,t in r["input_types"].items():
            x = a["trace"][z]
            assert x["answer"]==r["message"][x["start"]:x["end"]]
            assert x["margin"]==x["answer_score"]-x["null_score"]
            items.append(dict(**x,key=k,slot=z,type=t,language=r["language"],expected=r["expected"].get(z)))
        run[k] = dict(r,items=items)
    c.enrich(run)
    pred = c.reconstruct(run)
    assert all(pred[k]==a["prediction"] for k,a in calls.items())
    return run,calls,c.scored(run,pred),c.scored(run,c.reconstruct(run,"D"))


def assignment(rows):
    a = {c.key(x):x["fold"]-1 for x in c.read(c.OUT/"fold_assignments.json")["assignments"]}
    assert a==c.folds(rows)
    return a


def calibrate(run,fold,name,outputs):
    for method,dim,budget in [("global","global",100),("global_5","global",5),("category_5","category",5)]:
        pooled = {}
        for i in range(5):
            train,valid = c.split(run,fold,i)
            model = c.fit(train,dim,budget)
            p = c.apply_model(valid,model)
            assert not pooled.keys() & p.keys()
            pooled.update(p)
            outputs["calibration_folds"].append(dict(name=name,method=method,fold=i+1,
                thresholds=json.dumps(model),**c.summary(c.scored(valid,p))))
        assert pooled.keys()==run.keys()
        outputs["calibration"].append(dict(name=name,method=method,**c.summary(c.scored(run,pooled))))
        outputs["oof"].extend(dict(name=name,method=method,key=k,fold=fold[k]+1,prediction=p)
                              for k,p in pooled.items())


RATES = "micro_precision micro_recall micro_f1 sample_exact_match_accuracy nonempty_em exact_slot_accuracy absent_slot_fpr false_empty_prediction_rate strict_micro_precision strict_micro_recall strict_micro_f1".split()


def totals(name,scores,base):
    result = dict(name=name,**c.summary(scores))
    result.update({"strict_"+k:v for k,v in aggregate_metrics(s for s,n in scores.values()).items()})
    for z in RATES:
        result[z+"_delta_pp"] = (result[z]-base.get(z,result[z]))*100
    return result


def bootstrap(rows):
    groups = sorted({c.cluster(k,r) for k,r in rows.items()})
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=10000)
    def estimate(actual,oracle):
        g = np.zeros((len(groups),10))
        for k,r in rows.items():
            n,o = actual[k][1],oracle[k][1]
            m,a = aggregate_metrics([n]),aggregate_metrics([o])
            g[groups.index(c.cluster(k,r))] += [
                2*m["tp"],2*m["tp"]+m["fp"]+m["fn"],n.exact_match,1,
                n.exact_match and not n.expected_empty,not n.expected_empty,
                2*a["tp"],2*a["tp"]+a["fp"]+a["fn"],
                m["unexpected_slot_count"],m["observed_absent_slot_count"]]
        res = weights@g
        return res[:,::2]/res[:,1::2]
    return estimate


def paired(name,scores,ref,draws):
    def fields(s,states):
        return {(k,z) for k,(_,n) in s.items() for z,y in n.slots.items() if y.status in states}
    def exact(s):
        return fields(s,{"exact"})
    base,now = exact(ref),exact(scores)
    fp,old = fields(scores,{"unexpected"}),fields(ref,{"unexpected"})
    a,b = c.solved(scores),c.solved(ref)
    row = dict(name=name,corrected=len(now-base),lost=len(base-now),
               recovered_missing=len(now & fields(ref,{"missing"})),new_absent_fp=len(fp-old),
               removed_absent_fp=len(old-fp),requests_gained=len(a-b),requests_lost=len(b-a))
    for i,z in enumerate(["f1","em","nonempty","oracle_f1","fpr"]):
        d = draws[:,i]*100
        alpha = .025/65
        for key,q in zip(["low","high","family_low","family_high"],[.025,.975,alpha,1-alpha]):
            row[z+"_"+key] = float(np.quantile(d,q))
    return row


def coverage(ner,name,scores):
    hits = set().union(*(c.solved(s) for s in ner))
    qa_hits = c.solved(scores)
    def slots(pool):
        return {(k,z) for s in pool for k,(_,n) in s.items() for z,y in n.slots.items()
                if y.status in ("correct_absence","exact")}
    def complete(good):
        return sum(all((k,z) in good for z in n.slots) for k,(_,n) in scores.items())
    before,after = slots(ner),slots(ner+[scores])
    return dict(name=name,qa_only=len(qa_hits-hits),ner_only=len(hits-qa_hits),
        both=len(hits&qa_hits),neither=len(scores)-len(hits|qa_hits),ner_request=len(hits),
        combined_request=len(hits|qa_hits),ner_slot=complete(before),combined_slot=complete(after),
        extra_fields=len(after-before),extra_populated=sum(scores[k][1].slots[z].status=="exact" for k,z in after-before))


def errors(x,r):
    """Descriptive flags only. Do not feed these to the scorer."""
    def values(v):
        return v if isinstance(v,list) else [v] if v else []
    ans = x["answer"].strip().casefold()
    z = x["slot"]
    gold = [v.casefold() for v in values(x["expected"])]
    flags = set()
    for v in gold:
        if ans!=v and ans in v:
            flags.add("partial")
            if v.endswith(ans) and z in ("title","action","change"):
                flags.add("possible missing action verb")
            elif ans in v:
                flags.add("possible missing modifier")
        if ans!=v and v in ans:
            flags.add("overlong")
    for other,t in r["expected"].items():
        if other==z:
            continue
        for v in values(t):
            if ans==v.casefold():
                flags.add("other role")
                if x["sharing"]=="shared" and x["type"]==r["input_types"][other]:
                    flags.add("repeated type confusion")
            elif v.casefold() in ans:
                flags.add("includes another field")
    if r["message"].casefold().count(ans)>1:
        flags.add("repeated surface")
    return sorted(flags or {"other"})


def slices(rows):
    groups = c.field_groups(rows)
    long = set(groups["long"])
    for k,r in rows.items():
        for z in r["input_types"]:
            pair = k,z
            if z in r["expected"] and pair not in long:
                groups["short"].append(pair)
            if any("distract" in tag for tag in r["tags"]):
                groups["distractor"].append(pair)
            if r["language"] in ("ar","mixed"):
                prefix = r["language"]+"/"
                groups[prefix+z].append(pair)
                if r["input_types"][z] in ("text","title"):
                    groups[prefix+"free"].append(pair)
                if list(r["input_types"].values()).count(r["input_types"][z])>1:
                    groups[prefix+"shared"].append(pair)
                v = r["expected"].get(z)
                if v and any(re.match(r"^[وبلفك][ء-ي]",a) for a in (v if isinstance(v,list) else [v])):
                    groups[prefix+"possible_clitic"].append(pair)
    return groups


def compare(name,scores,groups,latency):
    m = c.summary(scores)
    return dict(name=name,mean_ms=latency,**m,**{z:c.subset_metrics(scores,groups[z])["micro_f1"]
        for z in ("en","ar","mixed","free","long","shared")})


def dump(name,records):
    with (OUT/(name+".jsonl")).open("w") as f:
        for r in records:
            print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)


def analyse(rows):
    maps = frozen(rows)
    out = defaultdict(list)
    fold = assignment(rows)
    c.enrich(rows)
    groups = slices(rows)
    estimate = bootstrap(rows)
    ner = c.ner_scores(rows)
    best = [s for n,s in ner.items() if n.endswith(" best")]
    with (c.BASE/"summary.csv").open() as f:
        times = {a["name"]:float(a["mean_ms"]) for a in csv.DictReader(f)}
    for name,s in ner.items():
        out["comparison"].append(compare(name,s,groups,times[name.replace("fixed","baseline")]))
    old = load_dataset(c.OUT/"out_of_fold_predictions.jsonl")
    for method in ("sharing","category_5"):
        scores = c.scored(rows,{c.key(a):a["predictions"][method] for a in old})
        out["comparison"].append(compare("Exp2 OOF "+method,scores,groups,times["QA"]))
    for name in CONFIGS:
        run,calls,s,o = replay(rows,name)
        items = c.all_items(run)
        if name=="B":
            ref,ref_o,ref_draws = s,o,estimate(s,o)
            assert s==c.scored(rows,c.reconstruct(rows))
            assert o==c.scored(rows,c.reconstruct(rows,"D"))
        m = totals(name,s,totals("B",ref,{}))
        m.update(latency_metrics([a["latency_ms"] for a in calls.values()]))
        m.update(max_tokens=max(x["tokens"] for x in items),cache_hits=sum(a["hits"] for a in calls.values()),
                 margin_differences=sum(a["differing"] for a in calls.values()))
        out["summary"].append(m)
        om = totals(name,o,totals("B",ref_o,{}))
        om.update(rejected_hits=om["tp"]-m["tp"],rejected_exact=om["exact_slot_count"]-m["exact_slot_count"],
                  rejected_hit_rate=1-m["tp"]/om["tp"],
                  rejected_exact_rate=1-m["exact_slot_count"]/om["exact_slot_count"],
                  candidate_gain=om["tp"]-c.summary(ref_o)["tp"],
                  fewer_rejections=c.summary(ref_o)["tp"]-c.summary(ref)["tp"]-om["tp"]+m["tp"],
                  unsolved=273-om["exact_sample_count"])
        out["oracle_metrics"].append(om)
        out["comparison"].extend([compare(name,s,groups,m["mean_ms"]),compare(name+" oracle",o,groups,None)])
        out["complementarity"].append(coverage(best,name,s))
        out["paired_comparisons"].append(paired(name,s,ref,estimate(s,o)-ref_draws))
        trim = c.scored(run,c.reconstruct(run,clean=True))
        out["trim"].append(dict(name=name,**aggregate_metrics(a for a,b in trim.values())))
        assert all(s[k][1]==trim[k][1] for k in run)
        for k,r in run.items():
            a = calls[k]
            meta = dict(name=name,strategy=name[0],key=k,agent=r["agent"],task=r["task"],
                fold=fold[k]+1,group=c.cluster(k,r),chain=r.get("chain"),language=r["language"],
                question_language=a["question_language"],context=r["message"])
            out["predictions"].append(dict(**meta,prediction=a["prediction"],expected=r["expected"],
                latency_ms=a["latency_ms"],error_type=a["error_type"],exact=s[k][1].exact_match))
            for x in r["items"]:
                z = x["slot"]
                actual = s[k][1].slots[z]
                x["status"] = actual.status
                flags = errors(x,r) if not x["forced"].tp else []
                if flags:
                    for flag in flags:
                        out["errors"].append(dict(name=name,flag=flag,accepted=x["margin"]>0,present=x["expected"] is not None))
                out["diagnostics"].append({**meta,**{t:v for t,v in x.items() if t!="forced"},
                    **asdict(actual),"strict":s[k][0].slots[z].status,"prediction":a["prediction"].get(z),
                    "oracle":o[k][1].slots[z].status,"flags":flags,"candidate":asdict(x["forced"])})
        stats,sep,rocs,_ = c.separability(run)
        out["distributions"].extend(dict(name=name,**x) for x in stats)
        for label in ("Presence","Correct if present","Correct across all","Any hit"):
            out["answerability"].append(dict(name=name,target=label,**sep[label]))
        out["roc"].extend(dict(name=name,fpr=x,tpr=y) for x,y in rocs["Presence"])
        calibrate(run,fold,name,out)
        for kind,sc in [("actual",s),("oracle",o)]:
            for g,pairs in groups.items():
                label = "slot" if g.startswith("slot/") else "language" if g in c.LANGS else "capability"
                if g in ("all","site","personal",*c.LANGS):
                    metrics = c.summary({k:v for k,v in sc.items()
                                         if g in ("all",k[0],run[k]["language"])})
                else:
                    metrics = c.subset_metrics(sc,pairs)
                out[label+"_metrics"].append(dict(name=name,kind=kind,group=g,**metrics))
            sub = defaultdict(dict)
            for k,r in run.items():
                sub["chained" if "chain" in r else "standalone"][k] = sc[k]
                sub["requested/"+str(len(r["to_extract"]))][k] = sc[k]
                if any("distract" in tag for tag in r["tags"]):
                    sub["distractor requests"][k] = sc[k]
            for g,subset in sub.items():
                out["capability_metrics"].append(dict(name=name,kind=kind,group=g,**c.summary(subset)))
        print(name,m["micro_f1"],m["exact_sample_count"],flush=True)
    counts = Counter(tuple(x.values()) for x in out.pop("errors"))
    out["error_counts"] = [dict(name=n,flag=f,accepted=a,present=p,count=v) for (n,f,a,p),v in counts.items()]
    assert len(out["diagnostics"])==1262*len(maps)
    for label,records in out.items():
        if label in ("diagnostics","predictions","oof"):
            dump(label,records)
        else:
            export(label,records)
    reports(out)


def table(rows,keys):
    fields = keys.split()
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v,float):
            return f"{v:.4f}"
        return str(v)
    return "\n".join("| "+" | ".join(line)+" |" for line in [
        fields,["---"]*len(fields),*[[fmt(r[k]) for k in fields] for r in rows]])


def chart(file,title,labels,series):
    width,height = 970,100+len(labels)*39
    colors = ["#126679","#d56b30","#794bb5"]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="14" y="25" font-size="18">{escape(title)}</text>']
    for j,(key,values) in enumerate(series.items()):
        svg.append(f'<text x="{14+j*250}" y="52" fill="{colors[j]}">{escape(key)}</text>')
        for i,(label,v) in enumerate(zip(labels,values,strict=True)):
            y = 70+i*39
            if j==0:
                svg.append(f'<text x="14" y="{y+12}">{escape(label)}</text>')
            y += j*16
            svg.append(f'<rect x="185" y="{y}" width="{v*700}" height="13" fill="{colors[j]}"/>'
                       f'<text x="{190+v*700}" y="{y+12}">{v:.1%}</text>')
    (OUT/(file+".svg")).write_text("\n".join(svg+["</svg>"]))


def curves(file,points):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="610" font-family="sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>']
    for i in range(6):
        a = 55+100*i
        svg.append(f'<path d="M{a},40v500 M55,{a-15}h500" stroke="#ddd"/>'
                   f'<text x="{a-10}" y="560">{i/5:.1f}</text><text x="15" y="{550-a+40}">{i/5:.1f}</text>')
    roc = file=="roc"
    svg.append(f'<text x="52" y="23">{"Presence TPR" if roc else "Normalised F1"}</text><text x="255" y="590">Absent FPR</text>')
    for i,name in enumerate(CONFIGS):
        color = f"hsl({i*137%360},70%,38%)"
        xy = [(55+500*x,540-500*y) for x,y in points[name]]
        svg.append(f'<text x="580" y="{60+i*32}" fill="{color}">{name}</text>')
        if roc:
            pts = " ".join(f"{x:.2f},{y:.2f}" for x,y in xy)
            svg.append(f'<polyline stroke="{color}" fill="none" points="{pts}"/>')
        else:
            for x,y in xy:
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    (OUT/(file+".svg")).write_text("\n".join(svg+["</svg>"]))


def reports(out):
    actual,oracle = out["summary"],out["oracle_metrics"]
    def page(file,title,intro,*body):
        (OUT/(file+".md")).write_text("\n\n".join(["# "+title,intro,*body])+"\n")
    def vals(data,key):
        return [r[key] for r in data]
    def slice_values(data,g):
        return vals([r for r in out[data] if r["group"]==g and r["kind"]=="actual"],"micro_f1")
    f1 = vals(actual,"micro_f1")
    chart("f1","Normalised micro F1",CONFIGS,{"Zero threshold":f1})
    chart("request","Complete requests",CONFIGS,{"All":vals(actual,"sample_exact_match_accuracy"),
                                                       "Non-empty":vals(actual,"nonempty_em")})
    chart("oracle","Perfect presence information",CONFIGS,{"Actual F1":f1,"Oracle F1":vals(oracle,"micro_f1")})
    chart("language","Question policies by message language",CONFIGS,{g:slice_values("language_metrics",g) for g in ("en","ar")})
    chart("free","Value scores",CONFIGS,{g:slice_values("capability_metrics",g) for g in ("free","long")})
    chart("models","Development F1",vals(out["comparison"],"name"),{"Normalised":vals(out["comparison"],"micro_f1")})
    chart("coverage","Retrospective complete requests",["NER"]+CONFIGS,
          {z:[out["complementarity"][0]["ner_"+z]/273]+[r["combined_"+z]/273 for r in out["complementarity"]]
           for z in ("request","slot")})
    curves("roc",{n:[(x["fpr"],x["tpr"]) for x in out["roc"] if x["name"]==n] for n in CONFIGS})
    curves("tradeoff",{n:[(x["absent_slot_fpr"],x["micro_f1"]) for x in actual+out["calibration"] if x["name"]==n] for n in CONFIGS})
    page("comparison","Same 273 development requests",
         "v2.1, GLiNER2.5 Multi, Saudi Arabic and GLiNER-X Large use archived fixed and development-optimised settings. OOF uses the original QA latency as a proxy before thresholding. Oracle rows require labels. C and H require external task metadata. Rates are fractions.",
         "![F1](models.svg)",table(out["comparison"],"name micro_f1 sample_exact_match_accuracy nonempty_em absent_slot_fpr en ar mixed free long shared mean_ms"))
    page("efficiency","Uncached CPU request latency",
         "B reuses the Experiment 1 measurements. Every other policy used one full uncached timing pass with the same adapter, ten warmups before the study, four CPU threads, FP32 and dynamic padding within a request. Lookup is timed inside predict. Preparing the frozen table and selecting a route are outside the timer. Three empty schemas bypass inference per run. Serial runs can include thermal and load effects.",
         "Cached pairs were checked against uncached candidates, offsets and zero decisions. Margins with padding-related numerical variation retain the batch-specific scores. Tokenisation disables truncation and rejects lengths above 512. No additional scoring inference.",
         table(actual,"name mean_ms median_ms p95_ms max_tokens cache_hits margin_differences inference_failure_count"))
    page("oracle_analysis","Retrospective perfect answerability",
         "Force one best span on each of 493 populated slots and suppress all absent slots. TP counts individual hits. FP counts wrong candidates. FN includes 23 additional values beyond the single-answer limit. Rejected hits include partial list successes. Rejected exact counts only complete fields. See oracle_metrics.csv for all counts and changes.",
         "![Oracle](oracle.svg)",table(oracle,"name tp fp fn rejected_hits rejected_exact exact_slot_count micro_f1 sample_exact_match_accuracy nonempty_em exact_slot_accuracy unsolved"),
         "The change in returned hits equals the change in available candidate hits plus the reduction in rejected hits. These are net counts across different candidate pools.",
         table(oracle,"name candidate_gain fewer_rejections rejected_hit_rate rejected_exact_rate"))
    page("answerability_analysis","Field presence and candidate quality",
         "Presence uses 493 populated and 769 absent fields. Candidate correctness uses complete slot agreement. AP groups tied margins. Overlap sums the smaller probability mass across unit-width bins. fp_zero and fn_zero use the target in the corresponding row. See distributions.csv for quantiles.",
         "![ROC](roc.svg)",table([x for x in out["answerability"] if x["target"] in ("Presence","Correct if present")],
            "name target positive negative auc ap overlap fp_zero fn_zero"))
    page("calibration","Five-fold grouped calibration",
         "Each configuration is fixed. No strategy selector was fitted. Reused Experiment 2 folds, co-grouping chained requests by dataset and file. Each threshold maximises training F1 under its training budget. Category thresholds require 15 positives and negatives with global fallback and pooled training guard. Validation FPR can exceed 5% (38/769 maximum within target). The highest observed result across configurations is exploratory. See calibration_folds.csv and oof.jsonl.",
         "Each colour shows zero and the three pooled OOF points.", "![Trade-off](tradeoff.svg)",
         table(out["calibration"],"name method micro_f1 micro_recall unexpected_slot_count absent_slot_fpr exact_sample_count nonempty_em"))
    page("language_analysis","Message and question language",
         "Unmarked questions are English. ar uses Arabic, bi uses English then Arabic in one string. route chooses Arabic when Arabic-block letters outnumber ASCII letters, otherwise English. Evaluation labels never route. Mixed has only 20 requests.",
         "![Language](language.svg)",table(out["language_metrics"],"name kind group sample_count tp fp fn micro_f1 nonempty_em absent_slot_fpr"),
         "## Arabic field diagnostics",
         "Small overlapping slices. Possible clitic flags gold words beginning with و ب ل ف ك followed by another Arabic letter. This can include ordinary names. It never strips letters. See capability_metrics.csv for the mixed-language equivalents.",
         table([x for x in out["capability_metrics"] if x["name"] in ("B","B-ar","H","H-ar") and
                x["group"] in {"ar/"+z for z in ("date","time","city","person","free","shared","possible_clitic")}],
               "name kind group expected_slot_count tp fp fn micro_f1"))
    page("complementarity","Retrospective coverage",
         "Four optimised NER outputs. Request selection needs one fully correct prediction. Slot selection allows a different model per requested key, including omission. Each complete value or list must come from one model. Three empty schemas count as solved. No deployable selector is implied.",
         "![Coverage](coverage.svg)",table(out["complementarity"],"name qa_only ner_only both neither ner_request combined_request ner_slot combined_slot extra_fields extra_populated"))
    page("capability_analysis","Field and request slices",
         "Free means text or title. Shared uses repeated exact types among requested keys. Long requires a gold value over five Stage 1 tokens. Short is the remaining populated subset. Multi-value requires two or more gold values. These gold-conditioned slices exclude absent slots. Distractors require a distract tag. Field metrics project onto matching slots. Standalone, chained, distractor requests and requested counts use entire turns. Treat <30 requests or gold values as small. See capability_metrics.csv and slot_metrics.csv for every actual and oracle slice.",
         "![Free text](free.svg)",table([x for x in out["capability_metrics"] if x["group"] in ("free","structured","long","short","shared","multiple","distractor")],"name kind group sample_count expected_slot_count tp fp fn micro_f1 exact_slot_accuracy"))
    design(out,page)
    examples(out,page)


def design(out,page):
    ref = {(tuple(x["key"]),x["slot"]):x for x in out["diagnostics"] if x["name"]=="B"}
    changes = Counter()
    for x in out["diagnostics"]:
        b = ref[tuple(x["key"]),x["slot"]]
        changes[x["name"],x["task"],x["slot"],b["question"],x["question"]] += 1
    export("question_changes",[dict(name=n,task=t,slot=z,baseline=b,question=q,changed=q!=b,count=v)
        for (n,t,z,b,q),v in changes.items()])
    page("question_design","Frozen v3.0 mappings",
        "A uses only 29 types. B is unchanged v1 including sibling variants. C adds task context. D targets roles in otherwise similar fields. E asks for complete boundaries. F explicitly excludes a requested sibling. G asks for explicit mention. H combines selected task, role, boundary and presence cues. Unaffected questions fall back to B. question_changes.csv compares every wording and frequency with B.",
        "The interface supplies message, requested names, types and prior values. History is ignored. Task and agent are unavailable. Only C and H use external task metadata and are diagnostic. No ID, answer, annotation, example value or history drives question generation. Arabic uses hand-authored parallel MSA wording. Language policies are described in language_analysis.md.",
        "The development archive fixes the ID allowlist. Only matching records are decoded from combined files. Experiment 1 failures included a task reduced to its object, confusion between subject and body, and rejected recurrence phrases. These shaped strategy families before inference. No post-result question edits. Freeze manifest and hashes in configurations.json.",
        table([dict(name=n,changed=sum(v for (a,t,z,b,q),v in changes.items() if n==a and q!=b)) for n in CONFIGS],"name changed"))


def examples(out,page):
    lookup = {(x["name"],tuple(x["key"]),x["slot"]):x for x in out["diagnostics"]}
    sections = []
    for name in CONFIGS[1:]:
        for gain in (True,False):
            choices = []
            for (n,k,z),x in lookup.items():
                if n!=name or x["expected"] is None:
                    continue
                b = lookup["B",k,z]
                if (x["status"]=="exact")==gain and (b["status"]=="exact")!=gain:
                    choices.append((b,x))
            if not choices:
                continue
            b,x = max(choices,key=lambda pair:(pair[1]["language"]=="ar" if "-" in name else
                         pair[1]["slot"] in ("title","text","content","query"),len(str(pair[1]["expected"]))))
            reason = ("The best span stayed fixed and the margin crossed zero." if x["answer"]==b["answer"]
                      else "The highest-scoring span changed." + (" The decision also crossed zero." if
                            (x["margin"]>0)!=(b["margin"]>0) else ""))
            sample = dict(message=x["context"],slot=x["slot"],expected=x["expected"])
            for item in (b,x):
                sample[item["name"]] = {z:item[z] for z in ("question","answer","prediction","margin","status")}
            sections.append(f"## {name} · {'gain' if gain else 'loss'}\n\n{reason}\n\n~~~json\n"+
                            json.dumps(sample,ensure_ascii=False,indent=2)+"\n~~~")
    page("error_analysis","Paired changes from B",
        "Corrected and lost count complete populated fields. Recovered missing is a subset. New absent false positives count transitions, before subtracting removed errors. error_counts.csv has overlapping candidate flags. A suffix of an action may drop its verb. Other subspans may drop modifiers. Exact cross-field copies suggest role confusion. Repeated surfaces alone cannot establish which mention is intended. These are diagnostic proxies only.",
        table(out["paired_comparisons"],"name corrected lost recovered_missing new_absent_fp removed_absent_fp requests_gained requests_lost"),*sections)
    page("report","Experiment 3 · Question engineering",
        "Development only. Zero margin, raw boundaries and single answers. B is archived v1. C and all H variants require task metadata. All comparisons are exploratory. Rates are fractions and delta columns are percentage points. Full strict and normalised counts and denominators are in summary.csv.",
        "![F1](f1.svg)\n\n![Requests](request.svg)",
        table(out["summary"],"name micro_precision micro_recall micro_f1 micro_f1_delta_pp exact_sample_count nonempty_exact_count nonempty_em nonempty_em_delta_pp exact_slot_count unexpected_slot_count false_empty_sample_count"),
        "## Paired uncertainty",
        "10,000 paired bootstrap draws over 218 Experiment 2 groups with seed 42. Percentile 95% intervals below in points. paired_comparisons.csv includes Bonferroni family intervals across 13 comparisons × 5 endpoints. Extreme quantiles are approximate. No post-selection generalisation claim.",
        table(out["paired_comparisons"],"name f1_low f1_high em_low em_high nonempty_low nonempty_high oracle_f1_low oracle_f1_high fpr_low fpr_high"),
        "## Separate strict whitespace diagnostic",
        "Experiment 2 trim on accepted answers only. Normalised scores verified unchanged.",
        table(out["trim"],"name tp micro_precision micro_recall micro_f1 exact_sample_count"),
        *[f"[{f.replace('_',' ').title()}]({f}.md)" for f in ("question_design","comparison","oracle_analysis",
            "answerability_analysis","language_analysis","calibration","capability_analysis","complementarity","error_analysis","efficiency")])
    if (OUT/"findings.md").exists():
        with (OUT/"report.md").open("a") as f:
            f.write("\n"+(OUT/"findings.md").read_text())


if __name__=="__main__":
    main()
