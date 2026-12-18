"""Local-only EDIX scenario audit. No model dependencies or mixed evaluation data."""
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
R = ROOT/"results"
OUT = R/"business_schema_reconstruction"
SOURCE = ROOT/"Fake_Questions.html"
PREV = R/"business_data_investigation"
DEV = R/"gliner_missing_analysis"
ERR = R/"comprehensive_error_analysis"

def clean(s):
    return " ".join(s.split())

class Node:
    def __init__(self, tag, attrs=(), line=0):
        self.tag, self.a, self.line = tag, dict(attrs), line
        self.children = []
        self.cls = self.a.get("class","").split()

    def all(self, tag=None, c=None):
        return [v for v in self.walk() if (not tag or v.tag==tag) and (not c or c in v.cls)]

    def walk(self):
        for child in self.children:
            if isinstance(child, Node):
                yield child
                yield from child.walk()

    def raw(self):
        return "".join(("\n" if v.tag=="br" else v.raw()) if isinstance(v, Node) else v for v in self.children)

    @property
    def t(self):
        return clean(self.raw())

    @property
    def kids(self):
        return [v for v in self.children if isinstance(v,Node)]

class Tree(HTMLParser):
    def __init__(self,s):
        super().__init__()
        self.root = Node("root")
        self.stack = [self.root]
        self.feed(s)
        self.close()

    def handle_starttag(self,tag,attrs):
        n=Node(tag,attrs,self.getpos()[0])
        self.stack[-1].children.append(n)
        if tag not in "area base br col embed hr img input link meta param source track wbr".split():
            self.stack.append(n)

    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,0,-1):
            if self.stack[i].tag==tag:
                del self.stack[i:]
                return

    def handle_data(self,s):
        self.stack[-1].children.append(s)

def load_html():
    outer=Tree(SOURCE.read_text(encoding="utf8")).root
    frames={v.a["id"]:Tree(v.a["srcdoc"]).root for v in outer.all("iframe")}
    assert set(frames)=={"scenarios","data"}
    return outer,frames["scenarios"],frames["data"]

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def records(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def lines(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def emit(name, obj):
    path=OUT/name
    if name.endswith(".jsonl"):
        path.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in obj))
    elif name.endswith(".json"):
        path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    elif name.endswith(".csv"):
        with path.open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in obj for k in row)))
            w.writeheader()
            for x in obj:
                w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in x.items()})
    else:
        path.write_text(obj,encoding="utf8")

def unique(items):
    return list(dict.fromkeys(items))

def classify(raw):
    if raw.startswith("selected option: "):
        pick=raw.split(": ",1)[1]
        return {"approve":"approval","cancel":"cancellation","edit":"edit_choice"}.get(pick,"selection"),pick,""
    label,sep,rest=raw.partition("] ")
    if sep and label.startswith("["):
        mode=label[1:].split()[0]
        return {"event":"backend","chip":"button","voice":"voice","file":"file","edit":"revision"}[mode],label[1:],rest if mode not in ("event","chip") else ""
    return "chat","",raw

def flow(card):
    turns=[]
    pending=None
    for child in card.all(c="fbody")[0].kids:
        if "ft" in child.cls:
            assert child.t.startswith(f"Turn {len(turns)+1}:")
            turns.append(dict(header=child.t,steps=[],notes=[]))
            phase="interactive"
        elif "fp" in child.cls:
            phase=child.t
        elif "fnote" in child.cls:
            turns[-1]["notes"].append(child.t)
        elif "fl" in child.cls:
            assert not pending
            n=child.all(c="sn")[0].t
            pending=dict(number=int(n),label=child.t[len(n):].strip(),phase=phase)
        elif "fa" in child.cls:
            src,dst=child.a["title"].split(" to ")
            turns[-1]["steps"].append(dict(**pending,source=src,target=dst,reply="ret" in child.cls))
            pending=None
        else:
            assert "lanes" in child.cls
    assert pending is None and len(turns)==len(card.all(c="bubble"))
    return turns

def signature(s):
    return "".join(c for c in unicodedata.normalize("NFC",s).casefold() if c.isalnum())

def match(text,messages):
    if not text:
        return []
    a=signature(text)
    result=[]
    for key,other in messages.items():
        b=signature(other)
        if text==other:
            result.append((key,"Exact match",1.0))
        elif a and a==b:
            result.append((key,"normalised",1.0))
        elif min(len(a),len(b))>=12 and min(len(a),len(b))>=.8*max(len(a),len(b)):
            sim=SequenceMatcher(None,a,b,autojunk=False).ratio()
            if sim>=.90:
                result.append((key,"near",round(sim,4)))
    return result

def inspect_data(db):
    secs={x.a['id']:x for x in db.all('section')}
    regs={}
    for idx,ct in enumerate(db.all(c='ct'),1):
        regs[f"contact_{idx}"]=ct.all(c='cn')[0].t
    for row in secs['calendar'].all('tr'):
        regs[re.search(r'evt_\d\d',row.t)[0]]=row.t[:90]
    for x in db.all(c='thr'):
        regs[x.a['id']]=x.all('h3')[0].t
    for x in db.all(c='task'):
        regs[re.search(r'tsk_\d\d',x.t)[0]]=x.t[:60]
    for x in secs["config"].all("tr"):
        if x.t.startswith(("u-","file-")):
            regs[x.kids[0].t]=x.t
    assert len(db.all(c="msg"))==20
    return {**{k:x.all("h2")[0].t for k,x in secs.items()},**regs}

def review():
    # Read literal analyst decisions only, never evaluate embedded code.
    import ast
    raw=ast.parse((OUT/"review.py").read_text())
    return {x.targets[0].id:ast.literal_eval(x.value) for x in raw.body if isinstance(x,ast.Assign)}

def parse_doc(cfg):
    outer,sc,db=load_html()
    regs=inspect_data(db)
    refs={int(i):v.split() if v!="-" else [] for i,v in (r.split(" ",1) for r in cfg['REFS'].splitlines())}
    reviewed={i:v.split("|") for i,v in (r.split(" ",1) for r in cfg["TURNS"].splitlines())}
    scenarios=[]
    events=[]
    domain="Personal"
    for main in sc.all("main"):
        for card in main.kids:
            if "sec" in card.cls:
                domain=card.t
                continue
            if "conv" in card.cls:
                continue
            key=card.all(c='idx')[0].t
            leo=key.startswith('L')
            number=int(key[1:])
            partner=cfg["AR"].get(number) if leo else None
            bubbles=card.all(c="bubble")
            flows=flow(card)
            assert len(bubbles)==len(reviewed[key])
            lanes={v.t[len(v.kids[0].t):]:v.kids[0].t for v in card.all(c='fn')}
            scenario=dict(scenario=key,collection="Leo" if leo else "Fernando",
                title=card.all("h2")[0].t[len(key):],domain=domain,language="ar" if card.all(c="ar") else "en",
                release="unspecified" if leo else "later" if card.all(c="later") else "first",
                reference="scenarios#"+card.a["id"],frame_line=card.line,
                description=card.all(c="desc")[0].t,source=[x.t for x in card.all(c="src")],
                badges=[v.t for v in card.all(c="b")],lanes=lanes,
                translated_from="L"+str(partner) if partner else "",
                fake_refs=refs.get(number,refs.get(partner,[])) if leo else [],
                fake_status="reviewed references, not exhaustive" if leo else "no fixture supplied",
                turn_count=len(bubbles),turns=[])
            assert all(x in regs for x in scenario["fake_refs"])
            for i,(b,f,code) in enumerate(zip(bubbles,flows,reviewed[key],strict=True),1):
                raw=b.raw().strip()
                kind,meta,msg=classify(raw)
                tid=f"{key}.{i}"
                if tid in ("L5.2","F15.3"):kind="confirmation" if tid=="L5.2" else "send_request"
                if tid in ("L37.4","L38.4"):kind="skip"
                if tid in ("L20.3","L21.3"):kind="revision"
                ops={}
                for entry in code.split("+"):
                    op,_,roles=entry.partition(":")
                    if op!="-":
                        ops[op]=roles.split(",") if roles else []
                steps=f["steps"]
                assert all(a["source"] in lanes and a["target"] in lanes for a in steps)
                for a in steps:
                    if a["phase"]=="interactive" and kind=="backend":
                        a["phase"]="backend"
                outgoing=[a["label"] for a in steps if a["target"]=="Chat"]
                event=dict(scenario=key,turn=tid,index=i,raw=raw,kind=kind,metadata=meta,message=msg,
                    language=scenario["language"],operations=ops,extract=bool(msg and any(ops.values())),
                    trigger=steps[0]["source"],responses=outgoing,**f)
                scenario['turns'].append(event)
                events.append(event)
            scenarios.append(scenario)
    assert set(reviewed)=={x["scenario"] for x in scenarios}
    manifest=dict(source=SOURCE.name,bytes=SOURCE.stat().st_size,sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        title=outer.all("title")[0].t,frames=[dict(id=x.a['id'],line=x.line,characters=len(x.a["srcdoc"]),
            sha256=sha256(x.a["srcdoc"].encode()).hexdigest()) for x in outer.all("iframe")],
        scripts_static=[len(x.all('script')) for x in (outer,sc,db)],intro=sc.all("body")[0].kids[0].t,
        conventions=[x.t for x in sc.all(c="conv")],fake_records=regs,
        flow_steps=len(sc.all(c="fl")),scheduled_markers=len(sc.all(c="fp")),notes=len(sc.all(c="fnote")),
        cards=len(sc.all(c="idx")),events=len(events),excluded="No mixed example files, held-out rows, or model calls")
    return scenarios,events,manifest

def benchmark():
    keys={"/".join(k) for k in read(DEV/"configuration_manifest.json")["dev"]}
    rows={x['id']:x for x in lines(DEV/"request_traces.jsonl") if x['model']=="Saudi"}
    assert len(keys)==273 and set(rows)==keys
    fields=records(PREV/"business_slot_inventory.csv")
    assert len(fields)==145
    for x in fields:
        x["code"]=x["dataset"]+"/"+Path(x["source"].split(" #")[0]).name[:2]
    types={(x["code"],x["slot"]):x["semantic_type"] for x in fields}
    for k,v in rows.items():
        assert all(types[k.split("-")[0],z]==t for z,t in v["requested"].items())
        assert set(v['gold'])<=set(v['requested'])
    obs=Counter((z,t) for v in rows.values() for z,t in v["requested"].items())
    counts=dict(requests=len(rows),slots=len({z for z,t in obs}),types=len({t for z,t in obs}),
        pairs=len({(v['agent'],v['task']) for v in rows.values()}),
        schemas=len({tuple(sorted(v['requested'].items())) for v in rows.values()}),
        requested=sum(obs.values()),positive=sum(len(v['gold']) for v in rows.values()))
    counts["negative"]=counts["requested"]-counts["positive"]
    assert list(counts.values())==[273,62,29,32,72,1262,493,769]
    assert all(read(PREV/"audit_counts.json")[k]==counts[k] for k in ['requests','requested','positive','negative'])
    return rows,fields,counts


def parse_ops(cfg):
    return {op:dict(operation=op,owner_hint=agent,task=task,intent=intent,status={
        "semantic":"Semantic match","partial":"Partial match","missing":"Missing from benchmark",
        "ambiguous":"Ambiguous"}[status]) for op,agent,task,intent,status in
        (row.split("|") for row in cfg["OPS"].splitlines())}

def labels(fields,rows):
    import ast
    tree=ast.parse((ROOT/"models/label_mapping.py").read_text())
    glossary=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,(ast.Assign,ast.AnnAssign))
                  and isinstance(n.value,ast.Dict))
    qa=read(ROOT/"models/questions_v1.json")
    tags=defaultdict(set)
    for family in ("Saudi","Multi"):
        for row in lines(DEV/(family+"_best.jsonl")):
            k="/".join(row["key"])
            assert set(row["queries"])==set(rows[k]["requested"])
            for z,q in row["queries"].items():
                tags[k.split("-")[0],z,family].add(q["label"])
    for x in fields:
        code,z=x["code"],x["slot"]
        readable=set()
        questions=set()
        for k,v in rows.items():
            req=v["requested"]
            if k.split("-")[0]!=code or z not in req:continue
            label=glossary.get(z,z.replace("_"," "))
            if z=="query":label="search phrase" if req[z]=="text" else "task search title"
            if z in ("date","time") and "event_"+z in req:label="proposed new event "+z
            readable.add(label)
            q=qa[z]
            questions.add(q if isinstance(q,str) else next((q[i] for i in req if i in q),q["default"]))
        x.update(gliner_readable=sorted(readable),uie_default=sorted(readable),qa_v1=sorted(questions),
                 saudi_query=sorted(tags[code,z,"Saudi"]),multi_query=sorted(tags[code,z,"Multi"]))

def reconstruct(cfg,ss,es,fields,rows):
    ops=parse_ops(cfg)
    by_id={x["turn"]:x for x in es}
    bytask={x["task"]:x for x in fields if x["dataset"]=="personal"}
    schema={(x["task"],x["slot"]):x for x in fields if x["dataset"]=="personal"}
    evidence=defaultdict(list)
    for e in es:
        for op,roles in e["operations"].items():
            for role in roles:
                evidence[op,role].append(e["turn"])
    glossary=dict(x.split("|") for x in cfg["GLOSS"].splitlines())
    anchors={k:(t,s) for k,t,s in [r.split(" ",2) for r in cfg["ANCHORS"].splitlines()]}
    assert set(anchors)=={a+"."+b for a,b in evidence}
    definitions=[]
    for (op,role),turns in evidence.items():
        key=op+"."+role
        tid,excerpt=anchors[key]
        msg=by_id[tid]["message"]
        assert tid in turns and excerpt in msg
        task=ops[op]['task']
        z=cfg['LINK'].get(role,role)
        hdr=schema.get((task,z))
        explicit=key in ("create.due","create.priority","call.date","call.person","call.time")
        gloss=cfg["SPECIAL"].get(key,glossary[role])
        entry=dict(key=key,canonical_role=role,operation=op,agent_hint=ops[op]['owner_hint'],
            intent_proposed=ops[op]["intent"],benchmark_task=task,benchmark_slot=z if hdr else "",
            mapping="Missing from benchmark" if not hdr else "Ambiguous" if op=="reschedule" or op=="profile" and z=="field"
            else "Partial match" if op=="meeting_setting" else "Semantic match",
            type=hdr["semantic_type"] if hdr else {"ordering":"ordering cue","assignee":"person reference","date":"date",
              "time":"time","person":"person","due":"due","item_count":"count","address":"email address"}.get(role,"text"),
            type_source="benchmark" if hdr else "inferred",
            original_term={"call.person":"person","call.date":"date","call.time":"time","create.due":"due date","create.priority":"priority"}.get(key,"no formal field label established"),
            status="explicit concept in L2" if explicit else "inferred from behaviour",
            scenario_ids=unique(x.split(".")[0] for x in turns),turns=turns,example_turn=tid,
            example_source=msg,example_surface=excerpt,example_status="illustrative source phrase, no canonical annotation",
            meaning_proposed_en=gloss,arabic_role_evidence=[k for k in turns if by_id[k]["language"]=="ar"],
            formal_ar_description="unavailable",origin="A",confidence="high" if explicit else "medium" if hdr else "low",
            cardinality_hint=hdr["cardinality"] if hdr else "unknown",
            cardinality_source="benchmark convention" if hdr else "unknown",minimum="unknown",maximum="unknown",
            extraction_required="unknown",execution_required="unknown",benchmark_required=hdr["required_eval"] if hdr else None,
            condition="unknown",absence="omit unstated role in raw projection",default="no raw default",
            allowed_values=hdr["allowed_values"] if hdr else "unknown",allowed_values_source="benchmark only" if hdr else "unknown",
            format="literal text in message order",validation_proposal="verify role, exact occurrence and boundaries")
        if key=="create.due":
            entry.update(execution_required="conflicting",condition="L25/L26 require a decision before write. F2 saves immediately",absence="no text, await policy")
        if op=="interview":
            entry.update(execution_required="skippable interview per F27, verify each step",condition="active question")
        if role in ["attendees","team","recipient","assignee"]:
            entry["validation_proposal"]="retain member order, resolve identities separately"
        definitions.append(entry)
    for op,x in ops.items():
        evidence_turns=[e for e in es if op in e["operations"]]
        h=bytask.get(x["task"],{})
        x.update(scenarios=unique(v["scenario"] for v in evidence_turns),
                 source_turns=[v["turn"] for v in evidence_turns],roles=[d['canonical_role'] for d in definitions if d['operation']==op],
                 actual_lanes=unique(w for s in ss if s["scenario"] in {v["scenario"] for v in evidence_turns} for w,t in s["lanes"].items() if t=="Agent"),
                 benchmark_agent=h.get("agent"),benchmark_hint=h.get("intent_hint"),terminology="proposed, routing order unknown")
    mappings=[]
    for x in fields:
        ds=[d for d in definitions if x["dataset"]=="personal" and (x["task"],x["slot"])==(d["benchmark_task"],d["benchmark_slot"])]
        mappings.append({k:x[k] for k in ("code","dataset","agent","task","intent_hint","slot","semantic_type","gliner_readable","saudi_query","multi_query","qa_v1","uie_default","description_note","requested_dev","positive_dev","source")} |
            dict(status="Missing from document" if not ds else "Ambiguous" if all(d["mapping"]=="Ambiguous" for d in ds)
                 else "Partial match" if all(d["mapping"]=="Partial match" for d in ds) else "Semantic match",
                 roles=[d["key"] for d in ds],support=unique(k for d in ds for k in d["scenario_ids"]),
                 proposed_en=[d["meaning_proposed_en"] for d in ds],formal_ar="unverified",benchmark_ar=x["benchmark_ar_prompt"],
                 confidence=unique(d["confidence"] for d in ds)))
    return ops,definitions,mappings

def compare(cfg,ss,es,rows,ops,defs):
    messages={k:r['message'] for k,r in rows.items()}
    linked=[]
    issues=[]
    lookup={x[0] : x[1:] for x in (v.split("|") for v in cfg["ISSUES"].splitlines())}
    seen=defaultdict(list)
    scenarios={x["scenario"]:x for x in ss}
    for e in es:
        if e["message"]:seen[e["message"]].append(e["turn"])
    for e in es:
        pairs=match(e["message"],messages)
        e["duplicate_group"]=seen.get(e["message"],[])
        e["dev_matches"]=[k for k,_,_ in pairs]
        e["task_candidates"]=unique(ops[o]["task"] for o in e["operations"] if ops[o]["task"]!="-")
        s=scenarios[e["scenario"]]
        potential=[k for k,r in rows.items() if r["task"] in e["task_candidates"] and k.startswith("personal/")]
        if not pairs:
            reason="Semantic match" if potential else "Missing from benchmark" if e['extract'] else "Requires human confirmation"
            if any(ops[o]["status"] in ("Partial match","Ambiguous") for o in e["operations"]) and potential:reason="Partial match"
            pairs=[("",reason,None)]
        for k,label,sim in pairs:
            r=rows.get(k,{})
            projected={d["benchmark_slot"] for d in defs if e["turn"] in d["turns"] and
                       d["benchmark_task"]==r.get("task") and d['benchmark_slot']}
            gold=r.get("gold",{})
            row=dict(scenario=e["scenario"],turn=e["turn"],reference=s["reference"],message=e['message'],
                candidate=e["extract"],mapping=label,similarity=sim,dev_id=k,dev_message=r.get("message"),
                same_task_candidates=potential,operations=e['operations'],benchmark_task=r.get("task"),requested=r.get("requested"),
                expected=gold if k else None,absent=sorted(set(r["requested"])-set(gold)) if k else None,
                only_in_gold=sorted(set(gold)-projected) if k else None,only_in_role_review=sorted(projected-set(gold)) if k else None,
                document=s["description"],flow_arguments=[a['label'] for a in e["steps"] if a["source"].startswith("Decision")],
                translation_family=s["translated_from"],same_document_message=e["duplicate_group"])
            linked.append(row)
            if k and (e["turn"] in lookup or row["only_in_gold"] or row["only_in_role_review"]):
                typ,note,conf=lookup.get(e["turn"],("F","Role inventory and populated keys differ. Review scope and context before judging the target.","low"))
                issues.append(dict(category=typ,interpretation=note,confidence=conf,**row))
    return linked,issues


def availability(s,e):
    leo=s["collection"]=="Leo"
    chat=bool(e["message"])
    later=e["index"]>1
    ops=e["operations"]
    step=e["turn"]
    out=[]
    def add(names,level,why):
        for name in names.split():
            out.append(dict(scenario=s['scenario'],turn=step,input=name,level=level,reason=why,anchor=s["reference"]))
    add("current_message",1 if step=="L2.1" else 2 if chat else 7,"L2 explicitly extracts from this message, model payload unknown" if step=="L2.1" else "conversation bubble" if chat else "typed control or event")
    add("original_message",2 if chat and e["kind"]!="voice" else 7,"bubble wording only, no audio or preprocessing evidence")
    add("language time_zone",2 if leo else 3,"Leo profile read convention" if leo else "transfer from Leo unconfirmed")
    add("locale",7,"no wire contract")
    add("current_date current_time",3 if leo else 4,"fixture clock or relative timing, no extractor timestamp")
    add("intent_name",2 if e["kind"]=="button" else 7,"typed chip only" if e["kind"]=="button" else "no pre-call intent ID")
    add("intent_description intent_category",7,"scenario labels do not define runtime metadata")
    add("operation objective domain operation_type target_object",4,"behavioural interpretation from wording and flow")
    add("follow_up",3 if later else 7,"order is observable, continuation needs a decision")
    add("agent_name task_name",7,"downstream lanes do not establish prior selection")
    add("requested_fields field_descriptions semantic_types cardinality allowed_values",7,"no model job schema in HTML")
    add("business_roles",4 if e["extract"] else 7,"reviewed source cues only")
    add("required_optional conditional_requirements",4 if set(ops)&{"create","interview","draft","book","move"} else 7,"behavioural gates, not documented model flags")
    add("defaults validation_rules",4 if set(ops)&{"remind","meeting_setting","invite","assign","propose","schedule"} else 7,"policy or configuration dependency")
    add("previous_messages previous_responses",3 if later or "current" in ops else 7,"turn sequence or F31, transmission unconfirmed")
    add("previous_extractions confirmed_values",7,"no serialised state")
    add("pending_question active_objects previous_results",3 if later else 7,"prior flow could supply context, no payload")
    add("user_profile",2 if leo else 3,"profile read convention or possible access")
    add("working_hours weekend",3 if leo else 7,"simulated configuration, transmission unconfirmed")
    for field,lanes in {"contacts":{"Calendar","Email","Ontology","Onboarding"},"calendar_events":{"Calendar"},
                        "existing_tasks":{"Tasks"},"email_records":{"Email"},"preferences":{"Profile","Ontology"}}.items():
        add(field,4 if set(s["lanes"])&lanes else 7,"possible dependency, lane presence is insufficient for timing")
    add("document_references",2 if e["kind"]=="file" else 3 if "document" in ops else 7,"attachment convention or prior reference")
    add("execution_result linked_ids",5,"result of execution or lookup when applicable")
    add("expected_values scenario_title",6,"review metadata")
    return out

def output_origin(a):
    src,dst,label=a["source"],a["target"],a["label"].lower()
    if src in ("Chat","Voice"):
        return "F" if label.startswith(("pick","approve","cancel","edit")) else "J"
    if src=="Backend trigger":return "H"
    if src=="Personal Agent":return "I"
    if src in ("DB","Profile","Ontology","Backend store","Document tools","Conversations"):return "G"
    if dst in ("DB","Profile","Backend store","Ontology"):return "F"
    if dst in ("Scheduler","Notifications"):return "E"
    if src in ("Email","Calendar","Tasks","Documents","Brief","Intake"):
        if "which" in label or "contact" in label:return "D"
        if "summary" in label or "draft" in label:return "I"
        return "J"
    if dst=="Personal Agent":return "I"
    if dst in ("Email","Calendar","Tasks","Documents","Brief","Intake","Conversations","Onboarding"):return "H"
    return "J"

def inventory(ss,es,ops,defs):
    scenarios=[]
    readiness=[]
    upstream=[]
    for s in ss:
        turns=s["turns"]
        key=s['scenario']
        actions=[v for t in turns for v in t["steps"]]
        for e in turns:
            upstream.extend(availability(s,e))
            for a in e["steps"]:
                a["primary_function_hypothesis"]=output_origin(a)
            e["prior_turn_exists"]=e["index"]>1
            e["context_review"]=next((category for category,turns_ in {
                "explicit topic switch":{"L1.3","L6.2"},
                "filter previous answer":{"L1.2"},
                "carry question to new date":{"L7.4","L8.4","L9.2"},
                "derive from previous result":{"L5.2","F3.2","F14.2"},
                "prior file":{"L44.2"},
                "draft revision":{"L20.3","L21.3","F15.2"},
                "change previous attributes":{"L28.1","L39.1"},
                "send existing draft":{"F15.3"}
            }.items() if e["turn"] in turns_),
                "interview answer" if "interview" in e["operations"] and e["index"]>1
                else "typed control or event" if not e["message"] else "no explicit dependency coded")
            e["user_role"]="event" if e['kind']=="backend" else "control" if not e["message"] else "first" if e["index"]==1 else "subsequent"
            e['training_review']="G" if e["dev_matches"] else "C" if e["extract"] else "E" if e["kind"]=="selection" else "D"
        utter=[e for e in turns if e['message']]
        candidates=[x for x in turns if x["extract"]]
        ids=unique(k for t in turns for k in t["dev_matches"])
        roles=unique(z for e in turns for z in e["operations"])
        def steps(predicate):
            return [a["label"] for a in actions if predicate(a)]
        row=dict(scenario=key,collection=s["collection"],title=s["title"],language=s["language"],release=s["release"],
            domain=s['domain'] if s["collection"]!="Leo" else "Personal / "+ops[roles[0]]["intent"],
            translated_from=s['translated_from'],turns=len(turns),messages=len(utter),candidate_turns=len(candidates),
            triggers=unique(e['trigger'] for e in turns),first_message=utter[0]['message'] if utter else "",
            subsequent=[e['message'] for e in utter[1:]],selections=[e['raw'] for e in turns if e['kind'] in ('approval','edit_choice','selection','cancellation','button')],
            agents=[a for a,t in s['lanes'].items() if t=='Agent'],operations=roles,
            expected=s['description'],responses=[y for e in turns for y in e["responses"]],
            decision=steps(lambda a:a["source"].startswith("Decision")),
            backend=steps(lambda a:s["lanes"][a["target"]]=="Backend" or s["lanes"][a["source"]]=="Backend"),
            db=steps(lambda a:{a['source'],a['target']}&{"DB","Backend store","Ontology","Profile"}),
            approval_steps=steps(lambda a:re.search(r"approv|confirm|cancel",a["label"],re.I)),
            outcome=actions[-1]["label"],constraints=[n for t in turns for n in t['notes']],fake_refs=s['fake_refs'],
            dev_ids=ids,reference=s['reference'],source=s['source'],
            business_domain="Personal" if key!="F23" else "Personal to Sites",
            actual_flow_owners=unique(a["target"] for a in actions if s["lanes"][a["target"]]=="Agent"),
            scheduled_subflows=unique(a["phase"] for a in actions if a["phase"].startswith("Scheduled")))
        scenarios.append(row)
        s["inventory"]=row
        s["domain"]=row["domain"]
        explicit=key in ("L2","F1")
        classification="B" if explicit else "C" if candidates else "E" if key in ("F3","F19","F28","F31") else "D"
        readiness.append(dict(scenario=key,messages=len(utter),candidate_turns=len(candidates),class_primary=classification,
            contamination="G" if ids else "unchecked outside exact screen",integration="F",
            explicit="partial values in description" if explicit else "no exhaustive field labels",
            implied_roles=unique(d["key"] for d in defs if key in d["scenario_ids"]),
            expected_evidence=s["description"],absences="due unstated" if key in ("L25","L26","F2") else "not enumerated",
            negatives=row['constraints'],multiple=key in ("F9","L37","L38","F27","F22"),offsets=False,
            ambiguous_roles=unique(d['key'] for d in defs if key in d["scenario_ids"] and d['mapping']!="Semantic match"),
            translation=s["translated_from"],dev_ids=ids,
            duplicate_turns=[t["turn"] for t in turns if len(t["duplicate_group"])>1],
            needs="independent lineage review, complete masks, role boundaries, ordered offsets, reviewed negatives, state and adjudication"))
    return scenarios,readiness,upstream

def errors(rows,mappings,es):
    touched={i for e in es for i in e["dev_matches"]}
    history={a['id'] for a in records(ERR/'request_errors.csv') if a['model']=="Saudi" and a['history']=="True"}
    gaps={(a["code"],a["slot"]) for a in mappings if a["status"]=="Missing from document" and a["dataset"]=="personal"}
    masks=defaultdict(set)
    for r in rows.values():
        masks[tuple(sorted(r["requested"].items()))].add((r["agent"],r["task"]))
    data=[]
    for a in records(ERR/"slot_errors.csv"):
        i,z,t=a["id"],a["slot"],a["type"]
        r=rows[i]
        req=r["requested"]
        data.append(dict(id=i,model=a["model"],failed=a["outcome"] not in ("exact","correct_absence"),
             missing=a["outcome"]=="missing",false_fill=a["outcome"]=="unexpected",all_fields=True,
             personal=i.startswith("personal"),matched_document=i in touched,shared_type=list(req.values()).count(t)>1,
             shared_task_mask=len(masks[tuple(sorted(req.items()))])>1,prior_available=i in history,
             cross_role=bool(json.loads(a["cross"])),free_text=t in ("text","title"),
             list_type=t.startswith("list<"),no_role_example=(i.split("-")[0],z) in gaps,
             profile_task=r['task'] in ("profile_update","interview"),
             parser_family=(i.startswith("personal") and t in ("date","time","datetime","due","duration","recurrence","priority","person","list<person>"))
              or (i.startswith("site") and t in ("location","list<location>","city","distance","count","category","list<money_figure>"))))
    assert len(data)==7*1262
    output=[]
    for name in ("Saudi","Multi","pooled"):
        for flag in list(data[0])[5:]:
            cohort=[x for x in data if (name=="pooled" or x["model"]==name) and x[flag]]
            failed=[x for x in cohort if x["failed"]]
            output.append(dict(model=name,indicator=flag,requests=len({x["id"] for x in cohort}),fields=len(cohort),
                error_requests=len({x["id"] for x in failed}),errors=len(failed),
                missing=sum(x["missing"] for x in failed),false_fills=sum(x["false_fill"] for x in failed)))
    return output

def analyse():
    cfg=review()
    ss,es,manifest=parse_doc(cfg)
    if manifest["sha256"]!=cfg["SOURCE_SHA256"]:
        raise ValueError("Review source revision before using the local crosswalk")
    rows,fields,bc=benchmark()
    labels(fields,rows)
    ops,defs,maps=reconstruct(cfg,ss,es,fields,rows)
    mm,issues=compare(cfg,ss,es,rows,ops,defs)
    inv,ready,up=inventory(ss,es,ops,defs)
    err=errors(rows,maps,es)
    return locals()


def coverage(rows,maps,mm,ops):
    summaries=[]
    schema=[]
    for zone in ["personal","site","all"]:
        r={k:x for k,x in rows.items() if zone=="all" or k.startswith(zone+"/")}
        fields=[x for x in maps if zone=="all" or x["dataset"]==zone]
        possible={o['task'] for o in ops.values()}
        hits={x["dev_id"] for x in mm if x["dev_id"] in r}
        def subset(key,supported):
            return len({x[key] for x in fields if not supported or x["roles"]})
        def pairs(filter_fn):
            return len({(x["agent"],x["task"]) for x in r.values() if filter_fn(x)})
        for metric,n,d in [
            ("functional task",pairs(lambda x:x["task"] in possible),pairs(lambda x:True)),
            ("task with role evidence",subset("task",True),pairs(lambda x:True)),
            ("slot name",subset("slot",True),subset("slot",False)),
            ("semantic type",subset("semantic_type",True),subset("semantic_type",False)),
            ("task-field declaration",sum(bool(x["roles"]) for x in fields),len(fields)),
            ("field decisions under supported roles",sum(int(x["requested_dev"]) for x in fields if x["roles"]),sum(len(x["requested"]) for x in r.values())),
            ("message match after envelopes",len(hits),len(r))]:
            summaries.append(dict(domain=zone,measure=metric,n=n,total=d,percent=round(n/d*100,2)))
        if zone!="all":continue
        groups=defaultdict(list)
        for k,v in r.items():groups[tuple(sorted(v["requested"].items()))].append(k)
        for mask,ks in groups.items():
            schema.append(dict(task=r[ks[0]]['task'],agent=r[ks[0]]['agent'],schema=dict(mask),requests=len(ks),
                 matched_messages=len(set(ks)&hits),dev_ids=ks,task_count=len({(r[k]["agent"],r[k]["task"]) for k in ks})))
    return summaries,schema

def turn_variants(es,ss,rows):
    variants=[]
    by={e["turn"]:e for e in es}
    for s in ss:
        partner=s['translated_from']
        if partner:
            for e in s["turns"]:
                target=by[f"{partner}.{e['index']}"]
                variants.append(dict(turn=e["turn"],other=target["turn"],relation="translation family, compare wording",score=None,
                                     related_dev=target['dev_matches']))
    for e in es:
        if not e["message"] or e["dev_matches"]:continue
        a=signature(e["message"])
        for k,r in rows.items():
            b=signature(r["message"])
            if min(len(a),len(b))<12:continue
            ratio=SequenceMatcher(None,a,b,autojunk=False).ratio()
            if ratio>=.80:
                variants.append(dict(turn=e["turn"],other=k,relation="loose text similarity only",score=round(ratio,4),related_dev=[k]))
    return variants

def design():
    specs="""current_message|string|core|anchor verbatim spans|chat or ASR|2|message|high|preserve approved offsets
requested_fields|ordered string[]|core|scope keys even if empty|pre-call mask builder|7|to_extract|high|never derive from expected or outcomes
semantic_types|map string to type|core|interpret shape and role|versioned registry|7|input_types|high|no gold counts
intent|string|optional|scope operation|router|7|no|high|only existing prediction or typed chip
agent|string|optional|scope roles|dispatch|7|no|medium|no final executed agent
task|string|optional|disambiguate target|planner|7|no|high|no fixture target or completed job
field_descriptions|map string to text|optional|state inclusions and exclusions|reviewed registry|7|no|high|freeze before evaluation
cardinality|map to shape and nullable bounds|optional|list completeness|registry|7|type hint|high|never true list length
required_status|map to enum|optional|clarification policy|pack|4|no|medium|required does not imply present
previous_values|map to value and source|optional|identify changes|pre-turn snapshot|7|previously_extracted|high|no corrected state
resolved_fields|map to value and evidence|optional|skip completed roles|earlier parser or router|7|no|high|only independent earlier outputs
pending_fields|string[]|optional|focus answer|dialogue controller|3|indirect|high|do not derive from future answers
conversation_context|bounded prior turns and active references|optional|disambiguate ellipsis|session|3|no|medium|remove future turns and private records
locale|string|optional|language policy|profile|7|no|low|avoid gold language
time_zone|string|optional|resolver context|profile|2|no|low|no canonical targets
reference_datetime|timestamp|optional|relative dates outside raw model|clock|3|no|low|as of request"""
    parsed=[dict(zip("field type status purpose source evidence benchmark relevance risk".split(),x.split("|"),strict=True)) for x in specs.splitlines()]
    return dict(status="proposal only",inputs=parsed,minimum=[x["field"] for x in parsed if x["status"]=="core"],
                enrichment="optional inputs only when approved, versioned and timed before model invocation",
                output=dict(request_status=["ok","failed"],fields="map keyed by requested name",
                    field_status=["present","not_stated","explicit_none","ambiguous","invalid"],
                    mentions="ordered array of literal text with half-open Unicode character start/end, evidence source and optional calibrated confidence",
                    provenance="request and component IDs, version and timestamp, no future state",
                    alternatives="optional ambiguous source occurrence arrays",
                    missing="not_stated has no mentions. Clarification policy and confirmed null are separate state outputs",
                    legacy="omit unfilled keys, preserve ordered mentions and overlaps, raise for inference failure"))

def write_tables(a):
    ss,es,ops,defs,rows,maps,mm=[a[k] for k in "ss es ops defs rows maps mm".split()]
    cov,schemas=coverage(rows,maps,mm,ops)
    agents=[]
    aliases={"Email":"Email and Calendar","Calendar":"Email and Calendar","Intake":"Brief",
             "Decision layer":"Decision","Decision":"Decision","Onboarding":"Onboarding","Documents":"Documents",
             "Brief":"Brief","Conversations":"Conversations","Tasks":"Tasks"}
    for name in sorted({n for s in ss for n in s["lanes"]}):
        subset=[s for s in ss if name in s["lanes"]]
        comp=subset[0]["lanes"][name]
        agents.append(dict(component=name,kind=comp,scenarios=[s["scenario"] for s in subset],
            benchmark=aliases.get(name,""),mapping="Exact match" if aliases.get(name)==name else
              "Partial match" if name=="Intake" else "Semantic match" if name in aliases else
              "Missing from benchmark" if comp=="Agent" else "outside agent comparison"))
    for agent in sorted({x['agent'] for x in rows.values()}-set(aliases.values())):
        agents.append(dict(component="",kind="benchmark only",scenarios=[],benchmark=agent,mapping="Missing from document"))
    tasks=list(ops.values())
    intents=[dict(intent=x["intent"],operation=x["operation"],scenarios=x["scenarios"],hint=x["benchmark_hint"],
                  mapping=x["status"],basis="analyst grouping, no verified intent ID") for x in tasks]
    for x in unique(v["intent_hint"] for v in maps if v["dataset"]=="site"):
        intents.append(dict(intent="",hint=x,mapping="Missing from document",basis="site-specific"))
    for agent,task in sorted({(r["agent"],r["task"]) for r in rows.values() if r["task"] not in {x["task"] for x in tasks}}):
        tasks.append(dict(benchmark_agent=agent,task=task,status="Missing from document"))
    for name,data in dict(scenario_inventory=a['inv'],agent_inventory=agents,intent_inventory=intents,
        task_inventory=tasks,slot_inventory=defs,upstream_input_inventory=a["up"],schema_coverage=cov,
        observed_schemas=schemas,benchmark_mapping=mm,slot_mapping=maps,annotation_discrepancies=a["issues"],
        training_data_suitability=a["ready"],error_reassessment=a["err"],related_turns=turn_variants(es,ss,rows)).items():
        emit(name+".csv",data)
    emit("scenarios.jsonl",ss)
    emit("conversation_turns.jsonl",es)
    emit("reconstructed_schema.json",dict(status="inferred inventory, not the requested schema",operations=ops,fields=defs))
    emit("proposed_slot_descriptions.json",{d["key"]:{k:d[k] for k in ("meaning_proposed_en","formal_ar_description","scenario_ids","confidence")} for d in defs})
    emit("proposed_interface.json",design())
    manifest=a["manifest"]
    manifest["benchmark"]=a["bc"]
    manifest["source_policy"]="Static embedded content, only development archives for example comparisons"
    manifest["collection_counts"]=dict(Counter(s["collection"] for s in ss))
    manifest["event_kinds"]=dict(Counter(e["kind"] for e in es))
    manifest["reviewed_candidates"]=sum(e["extract"] for e in es)
    manifest["inputs"]={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in [
        PREV/"business_slot_inventory.csv",PREV/"audit_counts.json",DEV/"configuration_manifest.json",DEV/"request_traces.jsonl",
        DEV/"Saudi_best.jsonl",DEV/"Multi_best.jsonl",ERR/"request_errors.csv",ERR/"slot_errors.csv",
        ROOT/"models/label_mapping.py",ROOT/"models/questions_v1.json",OUT/"review.py",OUT/"chapters.txt",Path(__file__)]}
    emit("evidence_manifest.json",manifest)
    a.update(cov=cov,schemas=schemas,agents=agents)


def table(data,columns):
    names=columns.split()
    def row(values):
        return "| "+" | ".join(escape(str(v)).replace("|","&#124;").replace("\n"," ") for v in values)+" |"
    return "\n".join([row(names),row(["---"]*len(names))]+[row([x[k] for k in names]) for x in data])

def chart(name,title,pairs,caption):
    body=[]
    def label(x,y,s,size=16,color="#19354c"):
        body.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(str(s))}</text>')
    label(26,37,title,23)
    label(26,65,caption,15)
    for i,(key,n,total) in enumerate(pairs):
        y=104+38*i
        label(26,y,key)
        body.append(f'<rect x="375" y="{y-15}" width="380" height="17" rx="4" fill="#e2e9ed"/>')
        body.append(f'<rect x="375" y="{y-15}" width="{380*n/total:.1f}" height="17" rx="4" fill="#107972"/>')
        label(773,y,f"{n} / {total}")
    h=125+38*len(pairs)
    emit(name+".svg",f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{h}" font-family="sans-serif"><title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'+''.join(body)+'</svg>')

def diagram(name,title,paths):
    h=72+111*len(paths)
    body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{h}" font-family="sans-serif"><title>{escape(title)}</title><rect width="100%" height="100%" fill="#f5f8fb"/><text x="24" y="37" font-size="24" fill="#19354c">{escape(title)}</text>']
    for i,(caption,*stages) in enumerate(paths):
        y=72+i*111
        body.append(f'<text x="24" y="{y}" font-size="17" fill="#006761">{escape(caption)}</text>')
        for j,s in enumerate(stages):
            x=24+255*j
            body.append(f'<rect x="{x}" y="{y+12}" width="221" height="60" rx="6" fill="#16354b"/>')
            for k,p in enumerate(s.split("|")):
                body.append(f'<text x="{x+110}" y="{y+37+k*19}" text-anchor="middle" fill="white" font-size="15">{escape(p)}</text>')
            if j<len(stages)-1:
                body.append(f'<text x="{x+226}" y="{y+49}" font-size="21">→</text>')
    emit(name+".svg","".join(body)+"</svg>")

def visuals(a):
    diagram("workflow","Intended paths • selected documented flows",[
        ["L2 · task creation","Chat|compound request","Decision layer|task arguments","Tasks → DB via layer|create and keep Undo","Personal Agent|offer call, no booking"],
        ["L25 and L26 · due missing","Chat|title only","Decision layer|prompt with options","User choice|this week","Tasks via layer|save and offer Undo"],
        ["F2 · different write order","Chat|title only","Decision → Tasks|draft","Backend store|save first","Personal Agent|offer due choices"],
        ["F9 · calendar","Chat → Decision","Calendar|propose windows","Select then approve","Create event|present outcome"],
        ["F20 · scheduled execution","Backend trigger","Decision","Email or Brief","Scheduled delivery|no chat approval"]])
    diagram("hierarchy","Examples of inferred hierarchy • read left to right",[
        ["L2 · primary","Personal","Tasks","Create","title, due, priority"],
        ["L2 · secondary possibility","Personal","Decision layer","Offer a call","person, date, time"],
        ["L12 · change request","Personal","Calendar","Request move","organiser, event|new date and time"],
        ["L5 · chained objectives","Personal","Email → Tasks","Summarise → derive","scope, person|new tasks from result"],
        ["F23 · later","Personal","EDIX Sites agent","Handover","no site mask shown"]])
    diagram("boundaries","Where the evidence comes from",[
        ["L2 · one expression, several responsibilities","A · literal wording","B/C · convert and|resolve clock","H · decide task|versus offer","E/F · Undo and|pending action"],
        ["L4 · entity resolution","A · sender name","G · contacts","D · candidate choice","F · selected identity"],
        ["F3 · summary to task","A · mail sender","G · email retrieval","I · summary","F · use prior result"]])
    chart("upstream",f"Evidence across {len(a['es'])} entries × {len(a['up'])//len(a['es'])} features",[(k,n,len(a["up"])) for i,k in enumerate(
        ["Explicit extraction source","Available upstream","Potentially prior","Behavioural inference","Downstream only","Evaluation metadata","Unknown"],1)
        for n in [sum(v["level"]==i for v in a["up"])]],"Evidence classifications include controls and backend events. No feature count implies model access.")
    chart("coverage","Coverage of Personal development",[(r["measure"],r["n"],r["total"]) for r in a["cov"] if r["domain"]=="personal"],"Semantic links include partial and ambiguous cases. An exact wording match is counted once per development ID.")
    chart("slot_coverage","Role evidence per benchmark task",[(k,sum(bool(x["roles"]) for x in a["maps"] if x["task"]==k),sum(x["task"]==k for x in a["maps"])) for k in unique(x["task"] for x in a["maps"])],"Supported task-field declarations / header declarations. The two analyse contexts are combined.")
    chart("missing","Roles without a matching task-field declaration",[(d["key"],len(d["turns"]),len(a["ops"][d["operation"]]["source_turns"])) for d in a["defs"] if not d["benchmark_slot"]],"Turns mentioning the role / turns of the operation. Some belong outside extraction.")
    events=a["es"]
    candidates=[e for e in events if e["extract"]]
    chart("readiness","From documented events to possible annotation work",[(k,n,len(events)) for k,n in [
        ("All listed events",len(events)),("Natural-language inputs",sum(bool(e["message"]) for e in events)),
        ("Potential extraction turns",len(candidates)),("Distinct candidate wordings",len({e["message"] for e in candidates})),
        ("No exact development wording",len({e["message"] for e in candidates if not e["dev_matches"]})),
        ("Verified independent labels",0)]],"Counts after removing envelopes. The last two steps do not establish rights or independence.")

def render(a):
    tables={
        'inventory':table(a['inv'],"scenario title language release turns messages candidate_turns operations translated_from"),
        'ops':table(a['ops'].values(),"operation owner_hint intent task status scenarios"),
        'coverage':table(a['cov'],"domain measure n total percent"),
        'agents':table(a['agents'],"component kind benchmark mapping"),
        'definitions':table(a['defs'],"key benchmark_slot type scenario_ids meaning_proposed_en"),
        'issues':table(a['issues'],"turn dev_id category confidence interpretation"),
        'errors':table(a['err'],"model indicator requests fields error_requests errors missing false_fills"),
        'contract':table(design()["inputs"],"field type status purpose source evidence benchmark relevance risk"),
        'upstream':table([x for x in a['up'] if x["turn"]=="L2.1"],"input level reason")}
    chapters=(OUT/"chapters.txt").read_text().strip().split("\n@@ ")
    for chapter in chapters:
        name,body=chapter.split("\n",1)
        for tag,val in tables.items():body=body.replace("{{"+tag+"}}",val)
        assert re.fullmatch("[a-z_]+",name) and "{{" not in body
        emit(name+".md",body.strip()+"\n")

def main():
    a=analyse()
    write_tables(a)
    visuals(a)
    render(a)
    print("Reviewed",len(a["ss"]),"scenarios and",len(a["es"]),"events.")

if __name__=="__main__":
    main()

