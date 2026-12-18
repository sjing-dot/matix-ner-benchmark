"""Render local tables, charts and example comparisons from measured Stage 4.1.2 results."""
from collections import Counter, defaultdict
from html import escape
import json
import math
from statistics import mean
from experiments.schema_enriched_extraction import OUT, ARMS, TRACKS, read, rows, csvread, lines, cap, save
from experiments.schema_enriched_analysis import dump, TRACK, KS

MODELS=cap.MODELS
def parse(v):
    if v=="":return None
    try:return float(v)
    except ValueError:return v

def load(name):
    return [{k:parse(v) for k,v in x.items()} for x in csvread(OUT/(name+".csv"))]

def index(name,**criteria):
    return {(r["model"],r["arm"]):r for r in load(name) if all(r[k]==v for k,v in criteria.items())}

def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"

def pp(x):
    return f"{100*x:+.2f}"

def fmt(x):
    if x is None:return "—"
    return f"{x:.0f}" if isinstance(x,float) and x.is_integer() else f"{x:.4f}" if isinstance(x,float) else str(x)

def table(seq,cols):
    names=cols.split()
    def row(values):
        return "| "+" | ".join(escape(str(v)).replace("|","&#124;").replace("\n"," ") for v in values)+" |"
    return "\n".join([row([k.strip("%") for k in names]),row(["---"]*len(names))]+
        [row([pct(r[k[1:]]) if k.startswith("%") else fmt(r[k]) for k in names]) for r in seq])

def doc(name,title,*blocks):
    (OUT/(name+".md")).write_text("# "+title+"\n\n"+"\n\n".join(x.strip() for x in blocks)+"\n")

def chart(name,title,indexes,measure,unit="%",labels=ARMS,note=""):
    colors=["#164565","#008376","#b44728","#77439b","#9a6517"]
    width=1120
    h=146+len(labels)*37
    items=[]
    def text(x,y,v,color="#1c3545",size=15):
        items.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}">{escape(str(v))}</text>')
    text(24,34,title,size=24)
    text(24,61,note,size=15)
    for j,(label,idx) in enumerate(indexes):
        x=160+940*j/len(indexes)
        text(x,98,label,colors[j],17)
        vals=[idx[k][measure] or 0 for k in labels]
        maximum=max(vals) or 1
        for i,(k,v) in enumerate(zip(labels,vals)):
            y=126+i*37
            if not j:text(24,y,k,size=16)
            w=(940/len(indexes)-92)
            items.append(f'<rect x="{x}" y="{y-16}" width="{w}" height="18" rx="3" fill="#edf2f6"/>')
            items.append(f'<rect x="{x}" y="{y-16}" width="{w*v/maximum}" height="18" rx="3" fill="{colors[j]}"/>')
            text(x+w+8,y,pct(v) if unit=="%" else fmt(v))
    (OUT/(name+".svg")).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" width="{width}" height="{h}"><title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'+''.join(items)+'</svg>')

def scatter(name,title,X,Y,xkey,ykey,xlabel):
    parts=[]
    def txt(x,y,v,size=15,color="#244459"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}">{escape(v)}</text>')
    txt(22,34,title,24)
    txt(22,61,"Each dot is one frozen strategy. A = original. Orange outlines identify diagnostic task / intent conditions.")
    for j,m in enumerate(MODELS):
        color=["#18587e","#007866"][j]
        ox=90+j*590
        xx=[X[m,a][xkey] for a in ARMS]
        yy=[Y[m,a][ykey]*100 for a in ARMS]
        l,h=min(xx)*.95,max(xx)*1.04
        lo,hi=math.floor(min(yy)-1),math.ceil(max(yy)+1)
        txt(ox,104,m+" · F1 (%)",17,color)
        for i in range(6):
            y=135+i*75
            parts.append(f'<path d="M{ox} {y}h460" stroke="#ccd9df"/>')
            txt(ox-52,y+5,f"{hi-(hi-lo)*i/5:.1f}")
            txt(ox+92*i-15,534,f"{l+(h-l)*i/5:.3f}" if xkey=="fpr" else f"{l+(h-l)*i/5:.1f}",13)
        txt(ox,570,xlabel,16)
        for a,x,y in zip(ARMS,xx,yy):
            px=ox+460*(x-l)/(h-l)
            py=510-375*(y-lo)/(hi-lo)
            stroke="#d86125" if TRACK[a]==3 else "white"
            parts.append(f'<circle cx="{px}" cy="{py}" r="{8 if a=="A" else 6}" fill="{color}" stroke="{stroke}" stroke-width="2"><title>{a} · {x:.4f}, {y:.2f}%</title></circle>')
            if a=="A" or y==max(yy):txt(px+9,py-6,a,14)
    (OUT/(name+".svg")).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="600" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>'+''.join(parts)+'</svg>')

def figures(metrics):
    def columns(idx):
        return [(m,{a:idx[m,a] for a in ARMS}) for m in MODELS]
    for metric,title in (("f1","Normalised micro F1"),("recall","Value recall"),("slot","Overall slot accuracy"),("em","Request exact match")):
        chart(metric,title,columns(metrics),metric,note="Frozen thresholds · 273 development requests · bars scaled to the maximum within each model")
    chart("recovery","Originally missing fields now exact",columns(index("missing_recovery")),"fixed","count",
          note="Counts from 186 Saudi and 197 Multi omissions. Each column scales independently.")
    chart("role","Wrong field with a sibling value",columns(index("capability_metrics",group="all")),"cross","count",
          note="Lower is better. Cross-field value matches are a proxy for role confusion. Each column scales independently.")
    chart("free","Text and title field F1",columns(index("capability_metrics",group="free")),"f1",note="All requested text/title fields, including absence. Each column scales independently.")
    for m in MODELS:
        chart("languages_"+m,m+" · language breakdown",[(lang,{a:index("language_metrics",language=lang)[m,a] for a in ARMS})
            for lang in ("en","ar","mixed")],"f1",note="Normalised micro F1 · 177 English / 76 Arabic / 20 mixed requests · read numbers across columns")
        idx=index("candidate_metrics",group="all")
        chart("candidates_"+m,m+" · correct candidate recall",[(f"K = {k}",{a:dict(score=idx[m,a]["r"+str(k)]) for a in ARMS})
            for k in KS],"score",note="516 target values · each column scales independently · before threshold and overlap filtering")
    cost=index("cost")
    scatter("tradeoff","Extraction F1 versus absent-field false fills",metrics,metrics,"fpr","f1","Absent FPR (fraction)")
    scatter("latency","Extraction F1 versus latency",cost,metrics,"mean_ms","f1","CPU mean ms per request")
    scatter("length","Extraction F1 versus schema length",cost,metrics,"schema_tokens","f1","Mean schema subword tokens per request")

def examples():
    data=rows()
    pred={(x["model"],x["arm"],x["id"]):x for x in lines(OUT/"predictions.jsonl")}
    fields={(x["model"],x["arm"],x["id"],x["slot"]):x for x in lines(OUT/"field_evidence.jsonl")}
    selected={}
    for (m,a,k,z),f in fields.items():
        if a=="A":continue
        r=data[k]
        b=fields[m,"A",k,z]
        p=pred[m,a,k]
        q=pred[m,"A",k]
        own=f["changed"]
        def keep(title,explanation,baseline="A"):
            if title not in selected:
                orig=pred[m,baseline,k]
                selected[title]=dict(model=m,reference=baseline,arm=a,dev_id=k,message=r["message"],requested=r["requested"],
                    field=z,original_schema=orig["labels"],alternative_schema=p["labels"],expected=r["gold"],
                    original=orig["prediction"],alternative=p["prediction"],
                    reference_candidates=fields[m,baseline,k,z]["members"],
                    alternative_candidates=f["members"],explanation=explanation)
        if not own:continue
        if f["previous"]=="missing" and f["state"]=="exact" and a in ("D","E","I","F"):
            keep("Recovered omission","The previously absent prediction now matches the whole field.")
        if a=="J" and fields[m,"I",k,z]["bad"] and not f["bad"]:
            if fields[m,"I",k,z]["cross"] and f["positive"] and f["description"]!=fields[m,"I",k,z]["description"]:
                keep("Task context and a competing role","The task prefix changes a wrong field to a correct result. This is a diagnostic comparison to I.","I")
        if a in ("F","E","N","D","I") and b["flags"] and not f["bad"] and "free" in f["groups"]:
            keep("Recovered text boundary","A previously overlong search field now agrees with the annotated boundary under business-role wording.")
        if a=="G" and b["state"]=="unexpected" and not f["bad"]:
            keep("Presence wording","The explicit mention instruction removes a false fill.")
        if a=="I" and b["state"]=="exact" and f["bad"]:
            keep("Regression","Previously correct evidence is no longer returned exactly.")
        if a=="D_ar" and r["language"]=="ar":
            ref=fields[m,"D",k,z]
            if ref["bad"] and not f["bad"]:keep("Arabic gain","Arabic wording solves this field compared with English D.","D")
            if not ref["bad"] and f["bad"]:keep("Arabic loss","Arabic wording breaks a correct English D result.","D")
        for v in f["members"]:
            if a in ("D","I","N","F") and v["old_score"] and v["score"] and v["old_score"]-v["score"]>.2 and p["schema_tokens"]>q["schema_tokens"]:
                keep("Longer prompt and reduced confidence","The strongest matching pair loses over 0.20 probability. Length is confounded with wording.")
            if a in ("D","I","N","F") and v["rank"] and v["old_rank"] and v["rank"]<v["old_rank"] and p["prediction"]==q["prediction"]:
                keep("Better rank without a final change","The matching candidate moves up the list but decoding produces the same output.")
            if f["bad"] and p["prediction"]==q["prediction"] and a=="I":
                keep("No recovery","Both variants still fail on this role.")
    lookup={}
    for title,x in selected.items():
        for key in ("reference","arm"):
            lookup.setdefault((x["model"],x[key],x["dev_id"],x["field"]),[]).append((x,key))
    for a in lines(OUT/"candidate_diagnostics.jsonl"):
        for x,key in lookup.get((a["model"],a["arm"],a["id"],a["slot"]),[]):
            x[key+"_highest_ranked"]=[
                dict(rank=r,start=l,end=h,text=x["message"][l:h],score=s,decision=d,matches=indices)
                for r,l,h,s,d,indices in a["hits"][:3]]
    assert len(selected)==10, list(selected)
    save("examples",selected)
    blocks=[]
    for title,x in selected.items():
        blocks.append("## "+title+"\n\n"+x["explanation"]+"\n\n~~~json\n"+json.dumps(x,ensure_ascii=False,indent=2)+"\n~~~")
    doc("representative_examples","Local development examples","Illustrative paired cases selected after evaluation. Labels are [native field name, optional description]. An absent field has no correct candidate. The highest_ranked lists include distractors and their rejection status for either side. Member old_score and old_rank always point to A, including comparisons to D or I. Rank and score refer to the strongest normalised match. Null denotes unavailable evidence. No example was used to edit the registry.",*blocks)


def methods():
    manifest=read(OUT/"configuration_manifest.json")
    reg=read(OUT/"schema_registry.json")["slots"]
    desc=[dict(slot=z,source=v["evidence"],en=v["short"],ar=v["arabic"],roles=len(v["scenario_ids"])) for z,v in reg.items()]
    doc("schema_registry","Description registry · "+manifest["version"],
        """Each row in schema_registry.json joins the original checkpoint queries, applicable task, intent hint, input type, source paths and operation-specific proposals to reusable wording. Scenario IDs are evidence links. The roles column below counts these links, not independent tests. Context entries preserve earlier proposals for provenance only. A null boundary means that strategy F keeps the original label. Detailed text defaults to role or short text when no additional distinction is supported. The final per-request schema_mappings.json is authoritative for disambiguation, language, preserved context markers and fallbacks.""",
        """36 Personal names have evidence somewhere in the 92 reconstructed fields. This does not cover every use of that name. Only 76 of 114 Personal task-field declarations map to documented roles. Twelve Sites terms draw on the separate Sites README. The Personal scenarios establish no Sites definitions. Fourteen names keep frozen wording in enrichment arms including event_date, event_time and cc. For these, missing evidence limits even the diagnostic treatments. Translations and boundary constraints are proposals with medium confidence where supported. No wording is certified by a production owner.""",
        table(desc,"slot source roles en ar"),"## Frozen SHA-256",table([dict(file=k,digest=v) for k,v in manifest["hashes"].items()],"file digest"))
    doc("schema_strategies","Frozen matrix and control comparisons",
        """Both checkpoints received all 18 variants. The freeze command wrote the full design and every effective field mapping before inference. Hashes were checked on load. Primary comparisons use the original English policy. A previous Saudi Arabic-first language result came from a separate setting. Only the D family varies language here.""",
        table([dict(track=TRACK[a],arm=a,representation=msg) for a,msg in {
            "A":"Exact original query and context prefix.",
            "B":"Input type, rendered as words. Numeric suffixes prevent collisions between identical labels.",
            "C":"Literal business key with underscores expanded. No task prefix.",
            "D":"Concise business meaning as the native field label.",
            "E":"Role wording. A sibling event date or time can qualify a replacement. A paired end date can qualify a start. Other cues use requested fields or type.",
            "F":"Boundary wording only for the listed text, place, edit, schedule or amount concepts. Retain A elsewhere.",
            "G":"Explicitly stated + D. No presence signal.",
            "H":"Single or list wording from the declared type + D. Scalar types can still return multiple spans.",
            "I":"Compact role or boundary wording, with each for lists.",
            "N":"Keep A as the field name and pass D through the native description argument.",
            "D_ar":"Arabic D where available.",
            "D_en_ar":"D then Arabic, separated by a slash.",
            "D_ar_en":"Arabic then D.",
            "D_script":"Use Arabic D for any Arabic letter in the message, otherwise English D.",
            "R":"I plus required/optional wording from the static evaluation header.",
            "J":"I plus the annotated task name.",
            "K":"I plus the distinct intent_hint field in the source header. Names sometimes coincide.",
            "L":"I plus task, intent hint, header requiredness and explicit input type."
        }.items()],"track arm representation"),
        """All proposals use fixed fallbacks. B and C are information controls that can also replace unsupported labels. Compare R, J, K and L to I for the incremental metadata effect. L changes several inputs together. N versus D tests two encodings with different retained names and token counts. D_script preserves English context markers. No language annotation controls rendering.""")
    doc("interface_compatibility","Encoder and interface audit",
        """In models/gliner2.py, schema_fields builds the ordered mapping from native query to requested field and optional description. The experimental runner replaces only this function during a call and restores it immediately. The unmodified adapter builds one structure named request and adds record.field(name, dtype="list", description=desc) for each query. All outputs are projected to requested slots and deduplicated by source offsets. Empty schemas skip extraction. The adapter can return a list for a scalar type when multiple spans survive.""",
        """In the installed GLiNER2 2.2.0 processor, structured names occupy [C] query positions under [P] request. For N, field descriptions are serialized in the parent's [DESC] text with the field name. The schema precedes [SEP_TEXT] and the current message. The processor also supports entity descriptions in entity mode and structure-level description text. Those paths would change the frozen adapter call or parent. Task and intent therefore enter through literal query words. See processor.py around 1014–1157 and 1295–1339, and the captured schema, tokens, markers and queries in each arm archive.""",
        """The current extraction path has no requiredness, absent label, negative example or hard single-value constraint. A description can influence scores but cannot impose a count. No arbitrary JSON is forwarded. Thresholds, flat span resolution, native multi-label behaviour and output shaping stay fixed. Changing dtype, forcing presence, introducing a new routing component or switching to entity mode would invalidate this contrast.""",
        """Track 1 uses message, requested names, input types, list convention and the original permitted context markers. Track 2 adds one unverified production input from static schema metadata. Track 3 uses task and/or intent annotations. Static declarations were joined by source code for R/K/L, with task and type checked. No reverse schema-to-task mapping, message classification or agent selection is involved. No expected value, sample ID, example text, answer count, actual presence or outcome was inserted into queries. Mapping keys are local audit identifiers only.""")
    doc("methodology","Matched development study",
        """The source is the ordered development manifest and Stage 3.4 development traces. Exactly 273 requests include 254 nonempty requests, 1,262 requested fields, 493 populated and 769 absent, 516 expected values, 62 names and 29 input types. No mixed full-dataset file or held-out prediction was needed. All inference ran locally with frozen weights, four CPU threads, fp32 and batch size one. The manifest pins model and source hashes.""",
        table([dict(model=m,checkpoint=x[0],revision=x[1],**manifest["settings"][m]) for m,x in manifest["model_ids"].items()],
              "model checkpoint revision labels language threshold preprocessing context overlap_policy"),
        """Saudi uses digit preprocessing with original offset restoration. Multi uses raw text and the original aware labels. Its exact new/updated prefix was replayed from the archived field map after verifying the context-free suffix. The aware policy does not prepend any history. No previous value was reconstructed. A reproduced every development output and passed archived confidence checks. Each timed adapter call was repeated under Stage 3.4 instrumentation. Native results, final predictions, query counts, source grounding, word coverage, schema markers and threshold replay were checked. Only the timed pass contributes latency.""",
        """evaluation.metrics scores the original strict and normalised predictions, with dataset- and slot-specific matching and one-to-one value assignment. Recall is recovered values divided by 516. FPR counts any fill on the 769 absent fields, distinct from value FP. Exact populated accuracy counts whole fields. Partial means a multi-value field has hits and missing members. Incorrect including partial retains the evaluator's original count. Complete means every requested field matches. Partial requests have at least one TP and an error. Missed nonempty requests have zero TP, including those with incorrect output. False empty requires no prediction at all. Failed empty requests are a separate group.""",
        """Paired percentile intervals use 5,000 draws of 225 connected components, seed 412. Each draw resamples whole components and pools counts. Components join identical messages globally and chain IDs within dataset. For F1 versus A, a simultaneous 95% band uses the 95th percentile of the maximum absolute centred difference across 34 contrasts. All other intervals and direct metadata comparisons are exploratory. No adjustment can undo previous development selection, repeated review or common templates. Selection procedures and conditional OOF uncertainty are detailed in calibration.md.""",
        """To reproduce from the project root in the existing offline environment, use python -B -m experiments.schema_enriched_extraction with freeze once in an empty study directory, then Saudi and Multi separately. The runner refuses a second freeze. Run python -B -m experiments.schema_enriched_analysis Saudi and repeat for Multi, then run that module without arguments. Finally run python -B -m experiments.schema_enriched_reports. Per-model JSONL archives permit all scoring and reporting without repeating inference. Do not reuse this development protocol as an independent test.""")


def diagnostics(metrics):
    def focus(name,groups,arms):
        return [r for r in load(name) if r["group"] in groups and r["arm"] in arms]
    def summary(name,group,arms):
        idx=index(name,group=group)
        return " · ".join(m+" "+" / ".join(a+" "+pct(idx[m,a]["f1"]) for a in arms) for m in MODELS)
    chartset=lambda names:"\n\n".join("!["+n+"]("+n+".svg)" for n in names.split())
    key="model arm "
    cols=key+"track %strict_precision %strict_recall %strict_f1 tp fp fn %precision %recall %f1 %pop %slot %em %nonempty_em extra %fpr missing"
    doc("model_comparison","Frozen comparisons",
        "The 516 target values belong to 493 populated fields. FPR uses all 769 absent fields. Request denominators are 273 overall and 254 nonempty. See model_metrics.csv for strict counts, incorrect and partial lists, empty predictions and correction counts.",
        *["## Track "+str(t)+"\n\n"+table([x for x in metrics.values() if x["track"]==t],cols) for t in TRACKS],
        "## F1 changes versus A","Fractions below are signed differences, with pointwise and family-wide 95% intervals.",
        table([r for r in load("bootstrap") if r["metric"]=="f1" and r["arm"]!="A"],key+"delta low high simultaneous_low simultaneous_high"),
        "## Incremental effects","Preserving the original label and using the native description N outperformed replacing the label with the same text D by 3.41 points on Saudi and 5.84 on Multi. This is a comparison between encodings. It includes the retained baseline name. Neither N effect versus A establishes an improvement. Adding the requiredness suffix R to I changed F1 by −1.96 points on Saudi and −0.91 on Multi.",
        "J, K, L and R share I as reference. D is the reference for language and native-channel comparisons.",
        table([r for r in load("direct_contrasts") if r["metric"]=="f1"],key+"reference delta low high"),
        chartset("f1 recall slot em tradeoff"))
    cc=key+"values available %r1 %r3 %r5 %r10 %r20 mrr median_rank median_correct median_wrong median_gap above below suppressed entered5 left5"
    doc("candidate_analysis","What changed before decoding",
        """For every gold member we take the first valid matching span from the Stage 3.4 native probability order. Ranks include invalid positions. Missing matches contribute zero to reciprocal rank and recall. Median rank and probability condition on availability. Wrong is the strongest nonmatching valid candidate per field, repeated for each target member. Gap is the paired median difference. median_all_wrong instead pools all incorrect candidates. Above and below split the strongest matches at the model threshold, with suppression counted separately within eligible hits.""",
        table(focus("candidate_metrics",["all"],ARMS),cc),
        """Saudi N raises the count of best correct matches at or above threshold from 278 to 290. Yet top-five entries minus exits are 5 − 9. Availability remains 515/516. Candidate AUC moves from 0.744 to 0.757 and presence AUC from 0.867 to 0.876, while the fixed threshold generates more absent-field errors. Multi F makes three additional correct members available and moves 14 into the top five while losing eight. The above-threshold count stays at 253. Its candidate AUC falls from 0.740 to 0.733 and presence AUC from 0.861 to 0.854.""",
        """Multi L retains 513 available members but only 17 above threshold. Its median best correct score falls from 0.352 under I to 0.020, below the median strongest distractor of 0.029. This explains why its very low false-fill rate accompanies a collapse in recall. The observed failure concerns this exact representation with repeated prefixes. It cannot rule out other task encodings.""",
        "## Fixed omissions",
        """For original omissions Saudi N loses three top-five hits (135 → 132 of 192) while recovering 18 target values at the fixed cutoff. Multi F adds two hits (151 → 153 of 202) and recovers nine. A change in rank alone does not explain final recovery.""",
        table(focus("candidate_metrics",["baseline_missing"],ARMS),cc),
        """candidate_metrics.csv also includes baseline_wrong_all, partial and incorrect separately, plus shared, long, free, en, ar and mixed. new_wrong counts newly generated incorrect intervals relative to A. wrong_above includes incorrect pairs above the cutoff even if subsequently suppressed. The distribution can change both by new intervals and by movement within the same pool.""",
        "## Separation and pool composition",
        """Candidate AUC compares each best correct score with every best wrong field score, with half credit for ties. Presence AUC compares the maximum valid field score on populated versus absent slots. These exploratory summaries have different denominators. Missing candidates are excluded from the first comparison. An empty field pool scores zero in the second.""",
        table([{**r,**index_all,**cost} for r,index_all,cost in zip(load("separation"),focus("candidate_metrics",["all"],ARMS),load("cost"),strict=True)],
              key+"candidate_auc presence_auc median_absent wrong_above new_wrong newly_available unavailable_now pool_changed"),
        "## Candidate ceiling",
        """All ten baseline cells at K = 1, 3, 5, 10 and 20 match the original Stage 3.5 correct-value and complete-request counts. At K = 5, Saudi D raises the ceiling from 92.28% to 93.17% despite worse actual extraction. N reduces the ceiling to 91.82%. Multi F raises it from 93.06% to 93.72%. The main opportunity remains distinguishing which candidates to keep. A new reranker would need separate validation for each changed distribution.""",
        """The oracle knows occupancy and chooses only correct distinct source intervals within K, with one-to-one matching. This duplicates the Stage 3.5 oracle A definition. It can bypass native suppression. No fitted reranker was trained or applied. For the full K sweep see oracle.csv. Improved ceilings alone do not imply calibrated selection.""",
        table([x for x in load("oracle") if x["k"]==5],key+"correct %recall %f1 complete"),
        chartset("candidates_Saudi candidates_Multi"),
        """candidate_diagnostics.jsonl stores [native rank, character start, exclusive end, probability, decision, matching gold member indices]. Decode text against the original development message. The raw arm archives retain proposal offsets, token IDs rendered as tokens, endpoint scores, pair logits and native output. field_evidence.jsonl links membership, prediction state, source-based flags and baseline changes. No diagnostic label was passed to the model.""")
    doc("missing_extraction_analysis","Omission recovery and regressions",
        """Saudi starts with 186 omitted fields and 192 omitted values, including 135 in the top five. Multi starts with 197 and 202, including 151 in the top five. These sets stay fixed across arms. The separate cohort counts whole requests whose original errors were recoverable by a perfect missing-field intervention. Recovered requires exact output across all requested fields.""",
        table(load("missing_recovery"),key+"original_missing fixed partial wrong still_missing newly_missing cohort recovered long_hits long_em"),
        """Saudi N restores 17 whole missing fields, adds one partial and five incorrect fills, and creates 12 new omissions. It gains 24 correct values while losing 11, and gains nine complete requests while losing six. Multi F restores nine whole fields and introduces 23 new omissions. It gains 12 correct values but loses 14, with three complete requests gained and three lost. Its tiny F1 increase comes from six fewer false-positive values.""",
        "The new missing total equals still_missing plus newly_missing. Fixed, partial and wrong all leave the omission state.",
        "## Correct values and spurious predictions",
        table(load("value_transitions"),key+"initial missing_recovered incorrect_recovered partial_recovered partial_lists_corrected newly_correct lost net tp added_fp removed_fp fp"),
        """The same one-to-one matching reconciles original TP plus gains less losses. Unmatched predictions are compared by field and raw surface as multisets. A changed spurious surface can count as a removal and an addition. slot_transitions.csv includes all 36 cells per run, including zero counts. Partial lists are separated before tabulation.""",
        "## Complete requests",table(load("request_transitions"),key+"gained lost net complete changed"),chartset("recovery"))
    cats="original_replacement start_end person_organiser sender_recipient title_content query_action city_location multiple_people multiple_dates multiple_locations multiple_money".split()
    roles=focus("capability_metrics",cats,ARMS)
    dump("role_metrics",roles)
    doc("semantic_role_analysis","Competing fields and assignment errors",
        """Repeated types are literal repeated semantic types in one requested schema. Cross counts fields with an unmatched output that matches a different populated field under that sibling's normaliser. This confirms a value collision, without proving a causal role swap. cross_fixed includes new omissions. cross_to_correct requires an actually correct field. exact_to_cross counts newly broken correct fields including correct absences.""",
        table(focus("capability_metrics",["shared","all"],ARMS),key+"group fields baseline_errors errors fixed broken cross cross_fixed cross_to_correct cross_new exact_to_cross %r5 median_rank gained_requests lost_requests"),
        """Saudi N changes the total number of sibling-value collisions from 35 to 42. Five originally colliding fields become correct and 14 new collisions appear. Multi F reduces shared-type errors from 89 to 84. The dedicated E wording leaves 93 Saudi and 97 Multi shared-type errors, above both baselines. A lower collision count under the long Multi L prompt coincides with 474 missing fields.""",
        "## Role families",
        """role_metrics.csv covers all available families and arms. Families are overlapping stress tests. Original/replacement requires an event_date or event_time sibling. The time family includes windows, duration and date_to. Person/organiser covers person and manager. Sender/recipient uses email tasks and participant or relationship keys. Title/content includes subject. Query/action includes title. City/location covers city, place and places. Multiple families require two annotated members within the specified keys. No distinct organiser, start_time, end_time, sender or recipient label was inferred. Family errors include missing and spurious values. Direct role attribution beyond the observed sibling matches is unavailable.""",
        "Families with no qualifying field are excluded. Observed families are "+", ".join(sorted({r["group"] for r in roles}))+".",
        table([r for r in roles if r["arm"] in ("A","E","I","J","N")],key+"group fields baseline_errors errors fixed broken cross cross_to_correct cross_new %r5 median_rank gained_requests lost_requests"),chartset("role"))
    long=defaultdict(dict)
    for x in lines(OUT/"long_values.jsonl"):
        long[x["id"],x["slot"],x["index"]][x["model"],x["arm"]]=x
    assert len(long)==26
    missed=[v for v in long.values() if all(not v[m,"N"]["old_hit"] for m in MODELS)]
    recovery=[dict(model=m,arm=a,both_missed=len(missed),rescued=sum(x[m,a]["hit"] for x in missed),
              recovered_ids=[x[m,a]["id"] for x in missed if x[m,a]["hit"]]) for m in MODELS for a in ARMS if a!="A"]
    dump("long_recovery",recovery)
    bc="fields positive tp recovered lost_values errors missing partial_span overlong shifted_overlap action_hint object_hint recipient_hint %r5 median_correct complete requests"
    doc("free_text_analysis","Text, boundaries and long answers",summary("capability_metrics","free","AFIN"),
        """The Stage 3.3 free-text definition selects text and title input types. The named fields below also include other semantic types. The original boundary helper tests unique literal gold offsets and overlapping unmatched predictions. Partial_span is too short, overlong contains the target, shifted_overlap crosses a boundary. Prefix, object and recipient hints are heuristic and can overlap. A wholly missing span contributes to missing without a boundary flag. No parser or new annotation has been introduced.""",
        table(focus("capability_metrics",["free"],ARMS),key+bc),
        "## Named fields",
        table(focus("slot_metrics","title query content text recurrence focus person_role place action".split(),["A","F","I","N"]),key+"group "+bc),
        "## All 26 long members in 24 requests",
        """None of the 26 was extracted exactly in any arm. Both baselines already have a matching candidate for every long member. Only one best long match across all experimental runs cleared the threshold, under Multi D_ar on email content, and it was suppressed. F raised top-five hits from four to seven for Saudi and from five to seven for Multi. This is a ranking signal without actual recovery.""",
        """Long means more than five Stage 3.3 tokens. candidate_metrics.csv limits long to the relevant members. Field and request tables count the entire containing field or request. long_values.jsonl retains every alternative paired to A. long_recovery.csv lists recoveries from the intersection of baseline misses.""",
        table([{**r,**x} for r,x in zip([k for k in load("missing_recovery") if k["arm"]!="A"],recovery,strict=True)],key+"long_hits long_em both_missed rescued"),chartset("free"))


def secondary(metrics):
    key="model arm "
    lang=load("language_metrics")
    cand={(x["model"],x["arm"],x["group"]):x for x in load("candidate_metrics")}
    for x in lang:
        c=cand[x["model"],x["arm"],x["language"]]
        for k in ("median_rank","median_correct","median_gap","mrr","values","hits5"):x[k]=c[k]
    dump("language_candidates",lang)
    doc("language_analysis","Language controls",
        """Question language is an evaluation stratum only. D uses English. D_ar uses Arabic, D_ar_en and D_en_ar vary order, and D_script chooses the language using only the current message. Undocumented names and Multi context markers retain the frozen English policy. Compare D variants directly for language, and D versus A for English relabelling. These translations preserve intended general meanings, with no claim of professional equivalence.""",
        table(lang,key+"language n %precision %recall %f1 %pop %em %nonempty_em extra absent %fpr %missing_rate %r5 median_correct median_rank mrr ms"),
        """For Arabic requests, D_ar_en scores 60.53% versus 61.02% for D on Saudi and 33.90% versus 34.34% on Multi. English-first bilingual D_en_ar reaches 63.72% and 35.87%. Arabic-only D trails D for both models. Saudi N transfers to English and Arabic in this sample. Multi N improves Arabic but loses English F1. Comparing D_en_ar with D on repeated types, errors decline from 101 to 90 and 112 to 99, while top-five hits decline from 71 to 68 and 74 to 67. This trade-off gives no consistent advantage to either order.""",
        "## Repeated-type ambiguity under translation",
        table([x for x in load("capability_metrics") if x["group"]=="shared" and x["arm"].startswith("D")],key+"errors cross %f1 %r5 median_correct"),
        """Personal and Sites have unequal evidence and language mixes. Domain-by-language member performance is in capability_metrics.csv, with groups such as personal_ar and site_en. The mixed subset is particularly small and several messages come from the same chains. No language-specific deployment decision follows from these slices.""",
        "![Saudi language](languages_Saudi.svg)\n\n![Multi language](languages_Multi.svg)")
    coverage=load("schema_coverage")
    subset=load("subset_metrics")
    for x in coverage:
        for side in ("baseline","evaluated"):
            r=next(t for t in subset if t["model"]==x["model"] and t["arm"]==x["arm"] and t["group"]=="exposed" and t["side"]==side)
            x[side]=r["f1"]
    doc("coverage_analysis","Where the label actually changed",
        """Unique changes count distinct new (slot, name, description) triples. Names counts changed business keys. Fields and requests are occurrences. The two F1 columns rescore A and its alternative on the same exposed requests for each contrast, including unchanged siblings. Field-only performance is in capability_metrics.csv. A has an empty exposure set.""",
        table(coverage,key+"unique_changes names fields populated absent requests %fraction %request_fraction %baseline %evaluated unchanged_prediction_changes"),
        "## Domains and exact document matches",
        """Saudi N changes 1,106 of 1,262 fields and affects all 270 nonempty schemas. Its F1 gain is concentrated on document matches (55.61% → 60.34%). Outside exact matches F1 moves from 62.41% to 62.95% and complete requests fall from 67 to 64. Personal improves overall but Sites falls from 66.89% to 66.45%. Multi F changes 276 fields across 196 requests. Its exposed F1 moves from 54.11% to 54.15%. Among the 193 requests without known overlap it falls from 56.93% to 56.08%. Multi F changes 41 outputs with unchanged local wording, versus six under Saudi N. Both effects show why an edited field cannot be evaluated in isolation.""",
        table([x for x in subset if x["side"]=="evaluated" and x["group"] in ("personal","site","exact_overlap","no_exact_overlap","personal_without_overlap")],
              key+"group n tp fp fn %f1 %pop %em %fpr"),
        """Eighty unique Personal requests have exact source overlap across 88 document occurrences. The remaining 193 include all 84 Sites cases. Personal_without_overlap isolates 109 requests and avoids that domain shift. None is an independent holdout. Parallel wording, translated variants, scenario families and prior use in development can still inflate apparent effects.""",
        "## Evidence and wording",
        """document_supported_role identifies 584 field occurrences directly linked by Stage 4.1.1. Proposed denotes Personal names with reusable wording even if the current use lacks a role match. site_documented uses Sites README evidence. Fallback indicates insufficient evidence for enrichment. Actual unchanged labels are counted independently. Task_context is a changed field under J or L. No deployed business definition was independently verified. These overlapping groups are for auditing coverage only.""",
        table([x for x in load("capability_metrics") if x["group"] in ("document_supported_role","proposed","site_documented","fallback","task_context","unchanged","changed") and x["arm"] in ("A","F","I","J","N")],
              key+"group fields positive negative %f1 errors fixed broken %r5"),
        """Unchanged_prediction_changes counts a change to the returned value with identical local query wording. The shared encoder and common proposal pool make such interference possible. Zero truncations rule out one mechanical explanation. This experiment does not identify attention weights as the cause.""")
    cost=load("cost")
    runtimes=[dict(model=m,**read(OUT/("runtime_"+m+".json"))) for m in MODELS]
    for r in cost:r["f1"]=metrics[r["model"],r["arm"]]["f1"]
    doc("computational_efficiency","CPU cost and sequence capacity",
        """One offline process per checkpoint, fp32, four PyTorch CPU threads, one request at a time. Load and ten warm-up calls below are in seconds. The clean timings in milliseconds cover adapter.predict including pre-processing, structured schema construction, model execution and grounding. Mapping preparation, hooks, replay, scoring and disk writes are excluded. Three empty schemas short-circuit per arm. Encoder calls count single core batches on nonempty schemas, excluding the separate diagnostic duplicate. RSS is the cumulative process high-water mark in MiB, shared across arms.""",
        table(runtimes,"model torch gliner2 load warmup max_words"),
        table(cost,key+"%f1 description_chars schema_tokens message_tokens total_tokens max_tokens encoder_calls schema_truncations message_truncations pool_changed mean_ms median_ms p95_ms p99_ms peak_process_mib"),
        """Description characters use the description when present and otherwise the field name. Encoded counts include all schema components and include the separator in total length. Unencoded requests contribute zero tokens. The maximum here is measured in subwords. The configured max_words uses a different unit. Captures verify complete word lists and query markers and compare the message subwords against A. Longer labels consume capacity even where no truncation occurs. Pool_changed counts requests with changed sets of proposed word pairs. The order was fixed and arms were timed once. Load variation and thermal effects may confound small differences.""",
        "![CPU latency](latency.svg)\n\n![Schema length](length.svg)")
    ts=load("threshold_metrics")
    folds=load("fold_metrics")
    for r in ts:
        if r["scope"]=="oof":
            siblings=[x for x in folds if all(r[k]==x[k] for k in ("model","menu","objective"))]
            r["outer_fpr_max"]=max(x["fpr"] for x in siblings)
            r["over"]=sum(x["fpr"]>.05 for x in siblings)
    subset=[x for x in ts if x["menu"] in ("A","N","F","track1","track2","track3")]
    doc("calibration","Secondary threshold selection",
        """The primary runs never change thresholds. Separately, Stage 3.4 replay scores 22 cutoffs per arm including both original thresholds. threshold_grid.csv contains pooled counts and threshold_metrics.csv covers each individual arm and three within-track menus. A fixed menu picks only its threshold. Track 1 also permits the original A. Track 2 contains R alone. Track 3 permits J/K/L. Each menu is evaluated separately. No best model across menus is claimed.""",
        """After linking exact duplicate messages and conversation chains transitively, the 225 groups were shuffled with seed 412, sorted by size and assigned to the smallest of five folds. groups.csv retains historical assignments including the old split duplicate. Each outer fold is untouched during selection. For a fixed arm/threshold there is no fit. Every other fold acts as inner validation once and the pooled counts select the highest objective, breaking ties by lower FPR then declared order. The 5% constraint uses inner counts only. Apparent rows reuse all development labels.""",
        """Under unconstrained F1, joint Track 1 selection yields 61.80% versus 59.63% for threshold-only A on Saudi and 53.26% versus 54.89% on Multi. Under the 5% FPR objective, all five outer folds choose A for Saudi and N for Multi. Multi gains 2.14 percentage points over threshold-only A, with a paired conditional interval of −0.83 to +5.10 points. Its 36/769 aggregate hides 14/133 false fills in fold 3. Saudi has 11/133 in that fold. No stable 5% guarantee is established.""",
        "## Apparent maxima",
        table([x for x in subset if x["scope"]=="apparent"],"model menu objective arm threshold %f1 %recall %em %nonempty_em extra absent %fpr"),
        "## Grouped out-of-fold performance",
        table([x for x in subset if x["scope"]=="oof"],"model menu objective %f1 %f1_low %f1_high %recall %em %nonempty_em extra absent %fpr %fpr_low %fpr_high over %outer_fpr_max"),
        """Over counts outer folds exceeding 5%. See fold_metrics.csv for every chosen threshold, arm and fold denominator. The pooled budget permits at most 38 false fills out of 769. Meeting this in development cannot guarantee operating FPR. Percentile intervals resample fixed out-of-fold outputs with the same paired groups. calibration_deltas.csv compares each OOF procedure to frozen A and objective-matched OOF A. These intervals omit the variability of repeating the entire selection procedure and are exploratory.""",
        "## Fold variation for interface-compatible joint selection",
        table([x for x in folds if x["menu"]=="track1"],"model objective outer arm threshold requests %f1 %recall %em %nonempty_em extra absent %fpr"))


def contract():
    evidence=[
        ("message","Essential","Current evidence and source of the returned spans."),
        ("to_extract","Essential","Upstream supplies the only permitted keys and their order."),
        ("input_types","Essential","Existing rendering, disambiguation and output shape use these types. B shows the limits of type-only labels."),
        ("business descriptions","Potentially useful","A local reusable registry suffices for N. No required upstream transfer is justified."),
        ("cardinality","Essential","Keep existing list typing for output shape. Extra H wording has no established advantage."),
        ("required / optional","No demonstrated benefit","R uses evaluation schema metadata. Required does not establish presence in the message."),
        ("intent","No demonstrated benefit","K tests only the provided intent_hint as a diagnostic prefix."),
        ("task","No demonstrated benefit","J tests the supplied task name as a diagnostic prefix."),
        ("agent","Insufficient evidence","No isolated agent-identity comparison."),
        ("previously_extracted","Insufficient evidence","Retain existing context when permitted. Multi uses presence markers only. History was held fixed.")]
    definition=dict(status="proposal, unchanged benchmark contract",
        input=dict(message="string",to_extract="ordered list of requested keys",
            input_types="map from requested key to declared semantic type, including list<T>",
            previously_extracted="map from slot to {value, source} or empty map"),
        output="map from requested keys to nonempty raw string or list of raw strings in message order",
        absent="omit missing keys, return {} on successful empty extraction",
        failure="raise inference exception separately",constraints=[
            "surface spans in the current message only","no unrequested keys","no resolution, rewriting or history carryover",
            "allow overlap and multiple mentions of scalar fields","list types retain list shape for a single match"],
        classification=[dict(field=k,classification=v,reason=d) for k,v,d in evidence])
    save("proposed_extraction_interface",definition)
    doc("proposed_extraction_interface","Minimum extraction contract",
        """Retain the current NERInput and NEROutput. The first three fields are the essential upstream evidence and scope. Supply an empty previous-value map if there is no permitted context. The benchmark requires this argument. Existing list information is part of input_types. No new required field is supported by the paired study.""",
        table(definition["classification"],"field classification reason"),
        "~~~json\n"+json.dumps({k:v for k,v in definition.items() if k!="classification"},indent=2)+"\n~~~",
        """No additional metadata field clears the bar for demonstrably beneficial across this study. This is an extraction-only boundary. The caller owns the requested field set. An unrelated action mentioned in a request does not license extra keys. In particular, the Stage 4.1.1 L2 secondary call supplies no extraction target beyond the incoming mask. Scoring always follows the actual annotations.""")
    doc("recommendations","Ranked next steps",
        """Retain A as the reproducible reference. Keep experimental descriptions versioned locally. Do not require task, intent or optionality in the extraction API on this evidence. Require independent evaluation of the absent-slot budget before any rollout.""",
        """1. **E · Independent annotation collection.** Highest evidence value. Collect independent, source-grounded examples with requested masks, genuine empty fields, multilingual long answers, repeated roles and separate conversation families. Moderate annotation and review cost. This addresses the shared-source bias and weak precision of the current reliability estimates.
2. **A · Schema plus reranking.** Moderate engineering cost given existing diagnostics. The Stage 3.5 Multi result of 62.54% motivates testing selection with refreshed candidates. Its historical folds differ and its score cannot be added to a schema delta. Fit and validate on new data with the chosen descriptions frozen if separately authorised.
3. **B · Saudi supervised fine-tuning.** Higher effort. The strongest original F1 and residual missing and role errors make it a reasonable single-checkpoint learning baseline after data collection. Check training rights and keep source spans and abstention explicit.
4. **C · Multi supervised fine-tuning.** Similar cost and lower frozen starting point. Its candidate coverage supports first evaluating whether selection is sufficient. There is no head-to-head training result to establish which checkpoint learns faster.
5. **D · Dedicated supervised slot filling.** Largest interface, data and maintenance effort. Reserve for persistent role or boundary errors after a controlled comparison on independently annotated requests.""",
        """The order weighs evidence quality and engineering effort. Training outcomes remain unknown. No new training, fitted reranking, annotation, production integration or further research stage was started.""")


def executive(metrics):
    free=index("capability_metrics",group="free")
    shared=index("capability_metrics",group="shared")
    allfields=index("capability_metrics",group="all")
    cand=index("candidate_metrics",group="all")
    miss=index("missing_recovery")
    cost=index("cost")
    bands=index("bootstrap",metric="f1")
    selected={"Saudi":"N","Multi":"F"}
    def compare(idx,fn):
        return " ".join(m+" A → "+a+" gives "+fn(idx[m,"A"])+" → "+fn(idx[m,a])+"." for m,a in selected.items())
    def constrained(menu):
        return " ".join(x["model"]+" "+pct(x["f1"])+" F1, "+fmt(x["extra"])+"/769 false fills ("+pct(x["fpr"])+")." for x in load("threshold_metrics")
            if x["menu"]==menu and x["scope"]=="oof" and x["objective"]=="f1_5")
    def contrast(m,a):
        b=bands[m,a]
        return f'{pp(b["delta"])} pp, paired 95% interval [{pp(b["low"])}, {pp(b["high"])}], simultaneous [{pp(b["simultaneous_low"])}, {pp(b["simultaneous_high"])}] pp'
    def result(i,title,body):
        return f"## {i}. {title}\n\n{body}"
    doc("executive_summary","Stage 4.1.2 · Executive findings",
        """Decision for extraction only. Keep the current interface. Treat the Saudi native-description result as a development lead. Neither checkpoint establishes a reliable, general improvement over the frozen baseline. Selection, repeated development use and shared templates limit the estimates.""",
        table([x for x in metrics.values() if x["arm"] in ("A","F","N","I","R","J","K","L")],
            "model track arm %f1 %recall %pop %nonempty_em complete %em missing extra %fpr"),
        result(1,"Saudi Arabic","N retains the name and adds a native description. F1 rose from 60.75% to 62.30% ("+contrast("Saudi","N")+"). Exact populated fields rose from 254 to 266 out of 493. Complete requests rose from 91 to 94 out of 273. False fills rose from 67 to 76 out of 769."),
        result(2,"GLiNER2.5 Multi","Boundary wording F changed F1 from 55.29% to 55.33% ("+contrast("Multi","F")+"). Complete requests stayed at 77. Exact populated fields fell from 229 to 225. Native N reduced false fills to 52, with lower F1 and 74 complete requests."),
        result(3,"Best strategy","By frozen development F1, select N for Saudi and F for Multi only as descriptive winners. The latter is effectively tied with A. For exact requests the best observed counts are "+
            " and ".join(m+" "+fmt(max(metrics[m,a]["complete"] for a in ARMS))+" ("+", ".join(a for a in ARMS if metrics[m,a]["complete"]==max(metrics[m,b]["complete"] for b in ARMS))+")" for m in MODELS)+"."),
        result(4,"Current interface","Both observed F1 maxima are available under Track 1. The margins are "+", ".join(m+" "+pp(bands[m,a]["delta"])+" pp" for m,a in selected.items())+". Selection among arms uses the same development data. See calibration for independent outer-fold decisions."),
        result(5,"Task and intent increments","J and K relative to matched I, in F1 points. "+
            " ".join(m+" task "+pp(metrics[m,"J"]["f1"]-metrics[m,"I"]["f1"])+", intent hint "+pp(metrics[m,"K"]["f1"]-metrics[m,"I"]["f1"])+"." for m in MODELS)+" These estimates apply only to the tested prefix encoding."),
        result(6,"Completely missing fields",compare(metrics,lambda x:fmt(x["missing"]))+" "+compare(miss,lambda x:fmt(x["recovered"])+"/"+fmt(x["cohort"])+" recoverable requests solved")+" New omissions offset some rescues."),
        result(7,"Ranking and confidence","Top-five coverage and median correct probability among available matches. "+compare(cand,lambda x:pct(x["r5"])+" and "+fmt(x["median_correct"]))+" Under Saudi N, 18 originally omitted values cross the threshold even as their cohort loses three top-five matches. A higher score need not survive overlap resolution or distinguish a true field from an absent one."),
        result(8,"Absent fields",compare(metrics,lambda x:fmt(x["extra"])+"/769")+" Explicit presence G leaves 84 Saudi and 78 Multi false fills. It does not reliably enforce abstention."),
        result(9,"Text and boundaries","Free-text F1 and error counts. "+compare(free,lambda x:pct(x["f1"])+" with "+fmt(x["errors"])+" errors")+" The boundary-only F arm gives "+", ".join(m+" "+fmt(free[m,"F"]["partial_span"])+" short and "+fmt(free[m,"F"]["overlong"])+" long compared to "+fmt(free[m,"A"]["partial_span"])+" and "+fmt(free[m,"A"]["overlong"])+" under A" for m in MODELS)+"."),
        result(10,"Role assignment","Errors among repeated types. "+compare(shared,lambda x:fmt(x["errors"]))+" Cross-field matches across all requested fields. "+compare(allfields,lambda x:fmt(x["cross"]))+" A disappearing collision can be an omission. See semantic_role_analysis for true corrections."),
        result(11,"Long spans",compare(miss,lambda x:fmt(x["long_hits"])+"/26 values and "+fmt(x["long_em"])+"/24 complete requests")+" Of "+fmt(load("long_recovery")[0]["both_missed"])+" long members missed by both baselines, the largest number rescued in any one arm was "+fmt(max(t["rescued"] for t in load("long_recovery")))+"."),
        result(12,"Language transfer","Saudi N increased English and Arabic F1 from 60.03% and 61.75% to 61.24% and 63.68%. Multi F nudged English up but Arabic fell from 39.41% to 38.19%. Arabic-first D_ar_en trailed English D on Arabic for both models. English-first bilingual D improved the Arabic slice over D for both. The mixed group has only 20 requests."),
        result(13,"Five percent FPR","With F1 maximised subject to the inner budget, grouped OOF A returned "+constrained("A")+" Joint Track 1 selection returned "+constrained("track1")+" Saudi selected A in every fold. Multi selected N in every fold, a gain of 2.14 points over calibrated A (paired interval −0.83 to +5.10). More than 38 false fills misses the pooled objective. These estimates cannot certify a production limit."),
        result(14,"Cost","Clean mean CPU milliseconds and schema tokens per request. "+compare(cost,lambda x:f'{x["mean_ms"]:.2f} ms and {x["schema_tokens"]:.1f} tokens')+" No truncation was observed. Native descriptions cost more because the original names and additional wording both reach the encoder."),
        result(15,"Upstream contract","Use the current message, ordered requested names and semantic types including list typing. Preserve permitted previous context for compatibility. Keep optional reusable wording in a versioned extraction registry."),
        result(16,"Additional metadata","Only R and L need the extra requiredness information. J and L use task. K and L use intent_hint. No overall F1 advantage here warrants making these required inputs. Production availability remains unverified."),
        result(17,"Need for supervised work","No evidence that wording eliminates the need for better selection or supervision. Candidate ceilings depend on perfect knowledge of absence and correctness. The historical Multi reranker reached 62.54% on different folds. This stage provides no fine-tuning estimate."),
        result(18,"Priority","E independent annotation, A schema with refitted reranking, B Saudi fine-tuning, C Multi fine-tuning, D dedicated slot filling. See [rationale](recommendations.md). No follow-on stage has begun."))


def overview(metrics):
    files="executive_summary methodology schema_registry schema_strategies interface_compatibility model_comparison candidate_analysis missing_extraction_analysis semantic_role_analysis free_text_analysis language_analysis coverage_analysis calibration computational_efficiency representative_examples proposed_extraction_interface recommendations".split()
    links="\n".join("- ["+s.replace("_"," ").capitalize()+"]("+s+".md)" for s in files)
    verification="Verification pending."
    if (OUT/"verification.json").exists():
        v=read(OUT/"verification.json")
        n=v["tests"]-sum(len(v[k]) for k in ["errors","failures","skipped"])
        verification=f"""The offline test suite ran {v["tests"]} tests, of which {n} passed. Failures {len(v["failures"])}, errors {len(v["errors"])}, runtime skips {len(v["skipped"])}. Excluded {len(v["excluded"])} before execution to avoid mixed or full datasets, unrelated live runtimes and reranker fitting. See [verification.json](verification.json) for individual IDs and [test_results.log](test_results.log) for raw outcomes. Run python -B results/schema_enriched_extraction/test_suite.py from the repository root to repeat.

The Stage 3.5 exact-directory integrity test compares the entire current file list with a historical dictionary. The independent subset check compared all {v["original"]} original files, finding {len(v["changed"])} changed or missing and {len(v["added"])} additional paths. New scripts are listed separately. No snapshot was rewritten. Frozen weights, adapters, evaluator, selected historical files and inputs also passed the pre/post manifest check. Original dataset files were outside the experiment write path. Full-data hashing would read held-out records and was intentionally avoided."""
    doc("report","Stage 4.1.2 · Schema-enriched data extraction",
        """**Decision** · Keep the existing input contract and frozen references. Saudi gained 3 complete requests with native descriptions but added 9 false fills. Multi gained no complete requests with its best F1 alternative. A better candidate rank is useful only if the right span survives decoding on populated fields and absent fields remain empty.""",
        table([x for x in metrics.values() if x["arm"] in ("A","N","F")],"model arm %f1 %pop %nonempty_em %em complete missing extra %fpr"),
        "A is the historical reference, F changes selected boundaries and N preserves the label while adding a native description. [Executive answers](executive_summary.md) include grouped uncertainty, reliability, trade-offs and the ranked research options.",
        """**Reliability** · When optimising F1 with an inner 5% false-fill budget, Saudi chose its original labels in every outer fold and reached 58.30% F1 at 4.42% pooled FPR. Multi chose native descriptions in every fold and reached 54.01% at 4.68%. Both FPR intervals extend past 5%. A rollout guarantee would require independent evidence.""",
        """**Limits of the gain** · Among the 193 messages without known exact document overlap, Saudi N improved F1 by just 0.54 points and lost three complete requests. Multi F fell by 0.85 points. Across all 36 conditions the models proposed a correct span for each of the 26 long answers but returned none exactly. The appropriate next priority is independent annotation.""",
        "![F1 by strategy](f1.svg)","## Reading guide",links,
        "## Verification",verification,
        """The 36 development runs cover 9,828 adapter requests with zero inference failures, each matched against the instrumented path. The existing loader reports model-type compatibility warnings and legacy token metadata for Multi. Exact baseline outputs, confidence checks and full replay provide local evidence for these pinned versions only. No model was downloaded or trained. All artifacts including real messages, private schema information and local examples remain in the ignored study directory.""",
        """CSV files contain fractions. model_metrics.csv, candidate_metrics.csv, slot_metrics.csv, capability_metrics.csv and subset_metrics.csv carry the main counts. Paired uncertainty is in bootstrap.csv and direct_contrasts.csv. The mapping, population and environment are pinned in configuration_manifest.json. Raw model-arm archives preserve tokens and logits. predictions.jsonl, candidate_diagnostics.jsonl and out_of_fold_predictions.jsonl are the combined outputs. Local .part files are completed per-checkpoint scoring intermediates. Do not publish or commit the private study folder.""")
    from xml.etree import ElementTree
    import re
    for path in OUT.glob("*.svg"):ElementTree.parse(path)
    for name in files+["report"]:
        body=(OUT/(name+".md")).read_text()
        for dst in re.findall(r"\]\(([^)]+)\)",body):
            assert (OUT/dst).exists(),dst

if __name__=="__main__":
    metrics=index("model_metrics")
    methods()
    diagnostics(metrics)
    secondary(metrics)
    figures(metrics)
    examples()
    contract()
    executive(metrics)
    overview(metrics)

