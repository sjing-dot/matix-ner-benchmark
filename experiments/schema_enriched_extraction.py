"""Stage 4.1.2. Offline, frozen development-only schema experiment."""
import csv
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from experiments import gliner_missing_capture as cap
from experiments.labels import arabic
from models.gliner2 import schema_fields
from models.text_offsets import preprocess

R = cap.ROOT
OUT = R / "schema_enriched_extraction"
DOC = R / "business_schema_reconstruction"
VERSION = "4.1.2-v1"
TRACKS = {1:list("ABCDEFGHI")+["D_ar","D_en_ar","D_ar_en","D_script","N"],2:["R"],3:["J","K","L"]}
ARMS = [s for group in TRACKS.values() for s in group]
TYPES = ("date","time","due","person","title","duration","location","text","category","count")
# General concepts, no instance information. Empty registry proposals use model-specific fallbacks.
MEANINGS = """title|action or subject of the requested item|الإجراء أو موضوع العنصر المطلوب
due|deadline or due date filter|الموعد النهائي أو تاريخ الاستحقاق المطلوب
priority|importance of the requested task|درجة أهمية المهمة المطلوبة
query|words identifying the item or topic sought|كلمات تحدد العنصر أو الموضوع المطلوب
status|state used to filter the requested records|حالة لتصفية السجلات المطلوبة
date|day or period of the requested activity|يوم النشاط المطلوب أو فترته
time|clock time for the requested activity|وقت النشاط المطلوب
duration|length of time or start to end interval|المدة أو الفترة من البداية إلى النهاية
person|person involved in the requested operation|الشخص المعني بالإجراء المطلوب
people|people participating or receiving the message|المشاركون أو مستلمو الرسالة
focus|specific calendar information being asked about|المعلومة المطلوبة من التقويم
event|name of the existing appointment|اسم الموعد الحالي
time_window|interval restricting a calendar search|الفترة المحددة للبحث في التقويم
recurrence|schedule for repeating the activity|جدول تكرار النشاط
person_role|how the person relates to the correspondence|علاقة الشخص بالمراسلة
scope|subset or purpose of the requested summary|نطاق الملخص المطلوب أو هدفه
thread|subject identifying an existing conversation|موضوع يحدد محادثة قائمة
date_to|last date of the requested interval|تاريخ نهاية الفترة المطلوبة
content|substance of the message to be delivered|مضمون الرسالة المراد إرسالها
change|requested revision to an existing draft|التعديل المطلوب على مسودة قائمة
each_meeting|scope covering each meeting|نطاق يشمل كل اجتماع
minutes_before|notice interval before a meeting|مدة التنبيه قبل الاجتماع
kind|kind of scheduled item requested|نوع العنصر المجدول المطلوب
action|work to perform on a schedule|العمل المطلوب تنفيذه حسب الجدول
job_action|control operation on an existing schedule|إجراء التحكم بجدول قائم
file_ref|mention identifying a document|إشارة تحدد مستندًا
count|number of results or points requested|عدد النتائج أو النقاط المطلوبة
job_title|professional position of the user|المسمى الوظيفي للمستخدم
department|department of the user|قسم المستخدم
manager|person managing the user|مدير المستخدم
team|colleagues in the user's team|الزملاء في فريق المستخدم
assistant_name|chosen name for the assistant|الاسم المختار للمساعد
text|statement changing the profile|عبارة تغيير الملف الشخصي
field|profile attribute being changed|خاصية الملف الشخصي المراد تغييرها
value|new value of a profile attribute|القيمة الجديدة لخاصية الملف الشخصي
topic|subject of the prior conversation|موضوع المحادثة السابقة
place|specific site or geographic reference|الموقع المحدد أو المرجع الجغرافي
places|locations being compared|المواقع التي تتم مقارنتها
city|city named for the location|المدينة المذكورة للموقع
business_type|kind of business under consideration|نوع النشاط التجاري قيد الدراسة
brand|user's own business brand|العلامة التجارية الخاصة بالمستخدم
brands|brands being compared|العلامات التجارية التي تتم مقارنتها
criteria|requested change to site selection criteria|التغيير المطلوب في معايير اختيار الموقع
figures|monetary amounts with scale and currency|المبالغ المالية مع مقدارها وعملتها
radius|distance around the site|المسافة حول الموقع
top_n|requested number of ranked results|عدد النتائج المرتبة المطلوبة
floor_area|floor area of the property|مساحة العقار
property_type|type of property requested|نوع العقار المطلوب"""
ROLE = dict(title="name or action of the target item, not a lookup phrase",due="task deadline distinct from other appointments",
    person="person relevant to the operation, separate from their role",person_role="sender, recipient or mention relationship wording, not the name",
    event="existing event identifier, not the requested change",content="message body excluding the recipient instruction",
    change="requested draft edits, not the previous message",query="lookup topic excluding the requested action",
    time="requested clock time, separate from elapsed duration",date_to="ending date, not the start date",
    city="city only, distinct from district or street",place="specific site separate from the city or comparison list",
    brand="own brand excluding competitors and landmarks",business_type="business category distinct from brand",
    figures="money amounts excluding years, areas and percentages",top_n="result limit, not branch count",
    field="name of the profile attribute, not its value",value="profile replacement value without the attribute name")
BOUNDARY = dict(title="complete title or action including verb and object",
    content="complete intended message body including its modifiers",query="full identifying phrase for the search",
    text="complete profile change clause excluding instructions to save",recurrence="full repeating schedule including the associated time",
    focus="complete wording of the calendar property requested",person_role="complete relationship phrase excluding the person's name",
    place="full specific place including street and qualifying district",action="complete scheduled action including its object",
    change="complete requested edit including replacement wording",figures="each complete monetary amount including scale and currency")
SEED=412
THRESHOLDS=[.01,.05,.10,.15,.20,.25,.30,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99,1.]
def js(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)

def read(p):
    return json.loads(p.read_text())

def csvread(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)

def save(name,obj):
    (OUT/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")

def digest(p):
    if p.name == "gliner_missing_capture.py" and (R / "_recovery/417/index.json").is_file():
        from research_archive import capture_digest
        return capture_digest(p)
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def rows():
    ids=["/".join(v) for v in read(cap.OUT/"configuration_manifest.json")["dev"]]
    found={a['id']:a for a in lines(cap.OUT/"request_traces.jsonl") if a["model"]=="Saudi"}
    assert len(set(ids))==len(found)==273 and set(ids)==set(found)
    return {k:found[k] for k in ids}

def registry():
    old=csvread(DOC/"slot_mapping.csv")
    definitions=read(DOC/"proposed_slot_descriptions.json")
    source=read(DOC/"reconstructed_schema.json")
    assert len(definitions)==len(source["fields"])==92
    meanings={z:(en,ar) for z,en,ar in [r.split("|") for r in MEANINGS.splitlines()]}
    reg={}
    for z in sorted(set(x["slot"] for x in old)):
        group=[x for x in old if x["slot"]==z]
        site=group[0]["dataset"]=="site"
        short,ar=meanings.get(z,(None,None))
        refs=sorted({s for x in group for s in json.loads(x["support"])})
        if short and not site:assert refs
        reg[z]=dict(types=sorted(set(x["semantic_type"] for x in group)),short=short,arabic=ar,
            detailed=BOUNDARY.get(z,ROLE.get(z,short)),role=ROLE.get(z,short),boundary=BOUNDARY.get(z),
            meaning=short,availability="proposed general" if short else "fallback",confidence="medium" if short else "insufficient",
            scenario_ids=refs,evidence=("site/README.md 91-136" if site else "Stage 4.1.1 roles") if short else "no verified business definition used",
            contexts=[{k:x[k] for k in ("agent","task","intent_hint","semantic_type","gliner_readable","saudi_query","multi_query","source","roles","proposed_en")} for x in group])
    assert len(reg)==62 and meanings.keys()<=reg.keys()
    return reg

def generic(x,z,entry,arm):
    t=x.input_types[z]
    d=entry["short"]
    if arm=="B":
        return t.replace("list<","list of ").replace(">","").replace("_"," ")
    if arm=="C":
        return z.replace("_"," ")
    if not d:return None
    role=entry["role"]
    if z in ("date","time") and "event_"+z in x.to_extract:
        role="proposed new appointment "+z
    if z=="date" and "date_to" in x.to_extract:
        role="start of the requested period"
    if z=="people":
        if set(x.to_extract)&{"subject","content","cc","thread"}:role="intended message recipients"
        elif set(x.to_extract)&{"duration","time_window","recurrence"}:role="meeting attendees"
    if z=="query" and t=="title":role="existing task name used for lookup"
    if arm=="E":return role
    if arm=="F":return entry["boundary"]
    if arm=="G":return "explicitly stated "+d
    if arm=="H":return ("list of " if t.startswith("list<") else "single ")+d
    if arm in ("I","J","K","L","R"):
        return ("each "+role if t.startswith("list<") else entry["boundary"] or role)
    ar=entry["arabic"]
    return {"D_ar":ar,"D_ar_en":ar+" / "+d,"D_en_ar":d+" / "+ar,
            "D_script":ar if arabic(x.message) else d}.get(arm,d)

def render(x,cfg,arch,reg,arm,extra=None):
    if arm not in ARMS:raise ValueError(arm)
    if extra is not None and arm not in ("J","K","L","R"):raise ValueError("metadata disabled")
    orig=schema_fields(x,replace(cfg,context="off"))
    assert len(orig)==len(arch)==len(x.to_extract)
    out={}
    for (base,(slot,desc)),(label,(z,old)) in zip(orig.items(),arch.items(),strict=True):
        assert z==slot and label.endswith(base) and desc==old==None
        prefix=label[:-len(base)]
        assert prefix in (("","new ","updated ") if cfg.context=="aware" else ("",))
        wording=generic(x,z,reg[z],arm)
        new=base
        if arm=="N":desc=wording
        elif arm!="A" and wording:
            new=wording
            if arm in ("J","L"):new=extra["task"].replace("_"," ")+": "+new
            if arm in ("K","L"):new=extra["intent_hint"].replace("_"," ")+": "+new
            if arm in ("R","L"):
                new+= " (required)" if extra["required"][z] else " (optional)"
            if arm=="L":new+=" "+x.input_types[z].replace("_"," ")
        key=prefix+new
        if key in out:
            suffix=2
            while f"{key} {suffix}" in out:suffix+=1
            key=f"{key} {suffix}"
        out[key]=[z,desc]
    assert [v[0] for v in out.values()]==list(x.to_extract)
    return out

def inputs(v):
    return cap.NERInput(v["message"],list(v["requested"]),v["requested"],{})

def protections():
    paths=[p for d in ("models","evaluation") for p in (R.parent/d).glob("*.py")]
    paths.extend([R.parent/"experiments"/name for name in ("labels.py","gliner_missing_capture.py","gliner_missing_analysis.py")])
    paths.extend([cap.OUT/"request_traces.jsonl",cap.OUT/"configuration_manifest.json",DOC/"slot_mapping.csv",
                  DOC/"benchmark_mapping.csv",DOC/"proposed_slot_descriptions.json",DOC/"reconstructed_schema.json",
                  R/"business_data_investigation/business_slot_inventory.csv",R/"comprehensive_error_analysis/groups.csv"])
    for m,(name,rev) in cap.IDS.items():
        paths.extend([Path.home()/".cache/huggingface/hub"/("models--"+name.replace("/","--"))/"snapshots"/rev/"model.safetensors",
                      cap.folder(m)/"frozen.json",cap.OUT/(m+"_best.jsonl")])
    return {str(p.relative_to(R.parent) if p.is_relative_to(R.parent) else p.relative_to(Path.home())):digest(p) for p in paths}

def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/"configuration_manifest.json").exists():raise FileExistsError("already frozen")
    data=rows()
    reg=registry()
    save("schema_registry",dict(version=VERSION,slots=reg))
    headers={(a["dataset"]+"/"+Path(a["source"].split(" #")[0]).name[:2],a["slot"]):a
             for a in csvread(R/"business_data_investigation/business_slot_inventory.csv")}
    mappings={}
    for model in cap.MODELS:
        cfg=cap.settings(model)["best"]
        orig,_=cap.expected(model,cfg)
        mappings[model]={}
        for i,v in data.items():
            x=inputs(v)
            meta={"task":v["task"],"required":{},"intent_hint":None}
            for z in x.to_extract:
                h=headers[i.split("-")[0],z]
                assert h["task"]==v["task"] and h["semantic_type"]==x.input_types[z]
                meta["intent_hint"]=h["intent_hint"]
                meta["required"][z]=h["required_eval"]=="True"
            arch=orig[tuple(i.split("/"))].get("fields",{})
            mapping={s:render(x,cfg,arch,reg,s,meta if s in ["J","K","L","R"] else None) for s in ARMS}
            assert mapping["A"]==arch
            mappings[model][i]=mapping
    save("schema_mappings",mappings)
    save("configuration_manifest",dict(version=VERSION,seed=SEED,replicates=5000,tracks=TRACKS,thresholds=THRESHOLDS,
        model_ids=cap.IDS,dev=list(data),threads=4,batch_size=1,device="cpu",precision="fp32",
        settings={m:asdict(cap.settings(m)["best"]) for m in cap.MODELS},protected=protections(),
        hashes={p:digest(OUT/p) for p in ("schema_registry.json","schema_mappings.json")},
        design="A frozen B types C readable keys D short E roles F boundaries G presence H cardinality I combined N native D J task K intent hint R header requiredness L combined diagnostic. D language variants paired.",
        selection="grid within track, grouped five outer folds with training-only inner validation, fixed objectives, no neural fitting"))
    print("Frozen",len(data),len(reg),len(ARMS))


def check_tokens(a,fields,expected_words):
    if not fields:return dict(schema_tokens=0,message_tokens=0,total_tokens=0,encoder_calls=0)
    toks=a["tokens"]
    assert toks.count("[SEP_TEXT]")==1
    cut=toks.index("[SEP_TEXT]")
    assert a["words"]==expected_words,"message truncation"
    assert list(a["queries"])==[f[0] for f in fields.values()]
    assert toks[:cut].count("[C]")==len(fields),"schema truncation"
    assert a["schema"][0][5:-2:2]==list(fields)
    for label,(_,desc) in fields.items():
        if desc:assert desc in a["schema"][0][2],("description not encoded",a["schema"])
    return dict(schema_tokens=cut,message_tokens=len(toks)-cut-1,total_tokens=len(toks),encoder_calls=1)

def run(m):
    assert __debug__
    manifest=read(OUT/"configuration_manifest.json")
    for p,h in manifest["hashes"].items():assert h==digest(OUT/p)
    data=rows()
    assert list(data)==manifest["dev"]
    maps=read(OUT/"schema_mappings.json")[m]
    ref,base=cap.expected(m,cap.settings(m)["best"])
    cfg=cap.settings(m)["best"]
    assert manifest["settings"][m]==asdict(cfg)
    cap.torch.set_num_threads(4)
    cap.torch.manual_seed(42)
    name,rev=cap.IDS[m]
    t0=time.perf_counter()
    adapter=cap.GLiNER2Model(name,revision=rev)
    adapter.settings=cfg
    model=adapter.model
    assert model.architecture=="boundary" and model.boundary_settings.pair_temperature==1
    t1=time.perf_counter()
    for v in list(data.values())[:10]:
        adapter.predict(inputs(v))
    t2=time.perf_counter()
    save("runtime_"+m,dict(load=t1-t0,warmup=t2-t1,torch=cap.torch.__version__,gliner2=cap.version("gliner2"),max_words=model.config.max_len))
    print(m,"loaded",t1-t0,"warm",t2-t1,flush=True)
    for arm in ARMS:
        path=OUT/f"{m}_{arm}.jsonl"
        if path.exists():
            assert [x["id"] for x in lines(path)]==list(data)
            continue
        started=time.perf_counter()
        temp=path.with_suffix(".partial")
        with temp.open("w") as out:
            for i,v in data.items():
                x=inputs(v)
                r=dict(message=x.message,types=x.input_types)
                fields=maps[i][arm]
                with patch("models.gliner2.schema_fields",new=lambda *_:fields):
                    start=time.perf_counter_ns()
                    pred=adapter.predict(x)
                    ms=(time.perf_counter_ns()-start)/1e6
                    clean=adapter.trace
                    if arm=="A":
                        key=tuple(i.split("/"))
                        assert pred==base[key],i
                        cap.verify(cap.observed(clean),cap.observed(ref[key]))
                    with cap.instrument(model) as state:
                        instrumented=adapter.predict(x)
                        a=cap.pack(state,model,r,cfg,fields)
                assert instrumented==pred and set(pred)<=set(fields_item[0] for fields_item in fields.values())
                assert clean.get("native")==adapter.trace.get("native")
                assert not clean["ungrounded"] and not clean["rejected"]
                replay,native=cap.decode(a,r,cfg.threshold)
                assert replay==pred,(i,arm,replay,pred)
                if not clean["duplicates"]:cap.verify(native,cap.observed(clean))
                words=[x[0] for x in model.processor.word_splitter(model.processor._normalize_text(a["text"]),lower=True)]
                stats=check_tokens(a,fields,words)
                result=dict(model=m,arm=arm,id=i,prediction=pred,native=clean.get("native",{}),
                    kept=clean["kept"],rejected=clean["rejected"],duplicates=clean["duplicates"],ms=ms,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024),
                    **stats,**a)
                out.write(js(result)+"\n")
        temp.replace(path)
        print(m,arm,"verified",len(data),"seconds",round(time.perf_counter()-started,2),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze()
    else:
        try:run(sys.argv[1])
        except Exception:
            with (OUT/"failures.log").open("a") as f:traceback.print_exc(file=f)
            raise

