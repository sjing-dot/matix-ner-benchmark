"""Deterministic, descriptive diagnostics on the private pilot. No model calls."""
from collections import Counter, defaultdict
import re
from statistics import mean

from experiments.synthetic import check, width
from experiments.synthetic_validate import bucket, masked, normalize, table, development
from experiments.synthetic_splitter import arabic_v2
from experiments.synthetic_convert import arabic_edges

RUN = re.compile("[A-Za-z]+|[ء-ي]+")
ENTITY = set("people person manager team cc assistant_name brand brands place places city location file_ref figures radius floor_area".split())
INDICATOR = re.compile(r"(?:\b(?:title|subject|content|message|body|notes?|details|called|named|titled|labelled|name|description|topic|heading)|(?:ال)?(?:عنوان|موضوع|محتوى|نص|اسم|ملاحظات|ملاحظة)|بعنوان|باسم|بموضوع|سمها|سمّه|سمّها)(?:\s+(?:is|it|to|as|of|اكتب|هو))?[\W_]*$",re.I)
CUE = r"ignore|forget|leave|skip|exclude|don't|not|instead|actually|لا|ما أبي|مو|تجاهل|استثن|غير|بدل|خلاص|بس"
PUNCT = r'[^\w\s]'
ARABIC = r"أبي|أبغى|وش|بكرة|عشان|تقدر|خلها|ممكن|اللي|وين|عندي|خل|الحين|دقايق"
FORMAL = r"يرجى|فضلا|أود|هل|أرغب|نرجو|الرجاء|من فضلك|بعد غد|غدا|الرجاء"


def code(v):
    return "en" if v[0].isascii() else "ar"


def script(s):
    languages = set(map(code,RUN.findall(s)))
    return ("mixed" if len(languages)>1 else next(iter(languages),"neutral"))


def outside(text,spans):
    chars=list(text)
    for s in spans:
        chars[s["start"]:s["end"]]=" "*(s["end"]-s["start"])
    return "".join(chars)


def switches(words):
    return sum(a!=b for a,b in zip(words,words[1:]))


def mixed(r,spans):
    text=r["message"]
    runs=list(RUN.finditer(text))
    langs=[code(w[0]) for w in runs]
    lexical=outside(text,[s for s in spans if s["slot"] in ENTITY])
    lexical=re.sub(r"\b(?:SAR|sqm|km|m|am|pm|pdf|xlsx|k)\b|(?<!\w)[وبلكف](?=\s{2,})"," ",lexical,flags=re.I)
    shape=[code(w) for w in RUN.findall(lexical)]
    edges=[i for i in range(1,len(runs)) if langs[i]!=langs[i-1]]
    punctuation=["".join(re.findall(PUNCT,text[runs[i-1].end():runs[i].start()])) or "plain" for i in edges]
    pct=langs.count("ar")/len(langs)
    frame=RUN.search(outside(text,spans))
    # Earliest directive, including exclusions, or question cue. Fragments
    # and declarations without such a cue are counted separately.
    cue=re.search(r"(?<!\w)(?:can|could|would|will|what|when|where|how|any|is|do|does|did|are|which|want|need|please|skip|ignore|leave|drop|book|set|send|show|open|give|move|remind|use|change|include|check|find|compare|clear|decline|mark|schedule|add|draft|list|let|write|repeat|tell|rank|start|notify|update|estimate|reply|summari[sz]e|recap|ask|pause|cost|watch|pull|recommend|review|profile|map|benchmark|أبي|أبغى|ممكن|هل|وش|كم|كيف|متى|شوف|خل|وين|عطيني|اكتب|جهز|أرسل|لا|ورني|نبهني|احجز|ذكرني|حط|رتب|طلع|ضيف|قارن|أضف|ارسل|أرسل|لخص|اعتذر|نبي|احسب|شيل|أحتاج|أبيك|علمنا|فض|سم|غير|ابغى|نحتاج|سجل|رشح|خلها|رد|اقترح|تقدر|اجمع|عدّل|تأكد|فتش|غيّر)(?!\w)",text,re.I)
    return dict(first=langs[0],instruction_proxy=code(cue[0]) if cue else "unknown",
                first_nonvalue=code(frame[0]) if frame else "unknown",
                dominant="ar" if pct>.60 else "en" if pct<.40 else "balanced",
                ar_share=pct,en_share=1-pct,switches=len(edges),lexical_switches=switches(shape),
                direction="-".join([langs[0]]+[langs[i] for i in edges]),
                positions=" ".join(str(i) for i in edges),tokens=len(langs),
                gaps=" ".join(punctuation),arabic_commas=text.count("،"),
                value_scripts=" ".join(s["slot"]+"="+script(s["value"]) for s in spans))


def boundaries(r,m,spans,s):
    left=r["message"][:s["start"]].rstrip()
    right=r["message"][s["end"]:].lstrip()
    first,last=left[-1:],right[:1]
    quote=(first,last) in zip('"“‘«‹\'','"”’»›\'')
    indicator=bool(INDICATOR.search(left))
    clause=lambda x:not x or x in ',،.!?؟:؛;—'
    l=left[:-1].rstrip() if quote else left
    u=right[1:].lstrip() if quote else right
    alone=clause(l[-1:]) and clause(u[:1])
    prior=[v for v in spans if v["end"]<=s["start"]]
    return dict(slot=s["slot"],start=s["start"],length=bucket(width(s["value"])),
                quote=quote,guillemet=quote and first in "«‹",colon=l.endswith(":"),
                explicit=indicator,implicit=not (indicator or quote),begin=not l,end=not u.strip(".,،?!؟"),
                punctuation=bool(re.search(PUNCT,first+last)),standalone=alone,embedded=not alone,
                following=any(v["start"]>=s["end"] and v["slot"]!=s["slot"] for v in spans),
                earlier_entity=any(v["slot"] in ENTITY for v in prior),
                prior_distractor_proxy=m["contrast"] and bool(re.search(r"\w",outside(left,prior))),
                overlapping=any(v["slot"]!=s["slot"] and v["start"]<s["end"] and v["end"]>s["start"] for v in spans))


def outcome(r):
    if not r["to_extract"]:
        return "control"
    if not r["expected"]:
        return "empty"
    return "partial" if r["absent"] else "full"


def describe(version,rows):
    free,langs,requests=[],[],[]
    for r,m,a in rows:
        text=r["message"]
        spans=a["spans"]
        common=dict(version=version,split=m["partition"],id=r["id"],lang=r["language"],task=r["file"])
        if r["language"]=="mixed":
            langs.append(dict(**common,**mixed(r,spans)))
        for s in spans:
            if r["input_types"][s["slot"]] in ("title","text"):
                free.append(dict(**common,**boundaries(r,m,spans,s)))
        def mask(group):
            return masked(text,[(s["start"],s["end"]) for s in group])
        norm=normalize(text)
        words=norm.split()
        cue=re.search(r"(?<!\w)("+CUE+r")(?!\w)",text,re.I)
        e=r["expected"]
        check(not any(re.search(r"[٪%]",v) for v in e.get("figures",[])),r["id"])
        check(not ("place" in e and "places" in e),r["id"])
        check(not any(v["value"].startswith("حي ") for v in spans if v["slot"] in ("place","places")),r["id"])
        for k,ov in r["overrides"].items():
            check(ov["old"]==r["previously_extracted"][k]["value"],r["id"])
        requests.append(dict(**common,domain=m["task_key"][0],state=outcome(r),
            contrast=m["contrast"],hard=m["flags"]["hard_negative"],follow=m["flags"]["follow_up"],
            cue=cue[0].lower() if cue else "-",prefix=" ".join(words[:2]),suffix=" ".join(words[-2:]),
            punctuation="".join(re.findall(PUNCT,text)) or "-",
            connector=" ".join(re.findall(r"(?<!\w)(?:and|then|but|before|after|instead|with|about|عشان|قبل|بعد|ثم|لكن|مع|بس|عن|اللي)(?!\w)",norm)) or "-",
            colloquial=bool(re.search(r"(?<!\w)("+ARABIC+r")(?!\w)",text)),
            formal=bool(re.search(r"(?<!\w)("+FORMAL+r")(?!\w)",text)),
            indic=bool(re.search("[٠-٩]",text)),western=bool(re.search("[0-9]",text)),
            contractions=bool(re.search(r"\w['’](?:s|t|ll|m|d|re|ve)\b",text,re.I)),
            short=len(words)<=6,question=text.endswith(("?","؟")),two_clause=bool(re.search(r"[.!?؟]\s",text)),
            requested=len(r["to_extract"]),absent=len(r["absent"]),length=bucket(len(words)),
            order=" ".join(s["slot"] for s in spans),scenario=m["scenario_family"],
            entity_mask=mask([s for s in spans if s["slot"] in ENTITY]),slot_mask=mask(spans)))
    return requests,langs,free


def grouped(items,*fields):
    groups=defaultdict(list)
    for x in items:
        groups[tuple(x[k] for k in fields)].append(x)
    for key,group in groups.items():
        yield dict(zip(fields,key)),group


def concentration(group):
    for label in ("slot_mask","entity_mask","prefix","suffix","connector","punctuation","order","scenario"):
        counts=Counter(x[label] for x in group)
        top=counts.most_common(50)
        yield dict(feature=label,n=len(group),unique=len(counts),largest=top[0][1],
                   top10=sum(n for _,n in top[:10]),top50=sum(n for _,n in top),
                   frequent=" | ".join(f"{k or '-'} ({n})" for k,n in top[:3]))


def shortcuts(samples):
    """Conditional frequency probes, trained only on synthetic training keys."""
    train=defaultdict(lambda:defaultdict(Counter))
    scores=defaultdict(Counter)
    names=defaultdict(Counter)
    for r,m,a in samples:
        split=m["partition"]
        words=normalize(r["message"]).split()
        prefix=" ".join(words[:2])
        punct="".join(re.findall(PUNCT,r["message"]))
        order=tuple(s["slot"] for s in a["spans"])
        task=m["task_key"]
        def predict(label,key,target):
            lookup=train[label]
            if split=="train":
                lookup[key][target]+=1
                lookup[None][target]+=1
            else:
                hist=lookup.get(key) or lookup[None]
                scores[label].update(n=1,seen=int(key in lookup),correct=int(hist.most_common(1)[0][0]==target),
                                     majority=int(lookup[None].most_common(1)[0][0]==target))
        predict("task_prefix",prefix,task)
        predict("task_language",r["language"],task)
        if not r["to_extract"]:
            continue
        predict("empty_prefix",prefix,not order)
        predict("order_schema",tuple(r["to_extract"]),order)
        for k in r["to_extract"]:
            base=(task,k)
            for key,val in [("task_slot",()),("prefix",prefix),("length",bucket(len(words))),
                            ("language",r["language"]),("punctuation",punct),("schema",tuple(r["to_extract"]))]:
                predict("presence_"+key,(base,val),k in r["expected"])
        for z in a["spans"]:
            k=z["slot"]
            position=(z["start"]==0,z["end"]==len(r["message"]),int(4*z["start"]/len(r["message"])))
            predict("position_task_slot",(task,k),position)
            if split=="train" and k in ("person","people","cc","manager","team"):
                names[normalize(z["value"])][k]+=1
    return scores,names


def pairs_by_bigram(samples):
    # An inverted index gives exact token-bigram Jaccard >= .6 counts.
    index=defaultdict(list)
    sizes=[]
    owners=[]
    counts=Counter()
    texts=[("dev",t) for t,_ in development().values()]
    texts.extend((m["partition"],r["message"]) for r,m,_ in samples)
    for j,(part,text) in enumerate(texts):
        seq=normalize(text).split()
        grams=set(zip(seq,seq[1:]))
        if part!="dev" and len(grams)>=3:
            for i,n in Counter(i for g in grams for i in index[g]).items():
                if sizes[i]>=3 and n/(sizes[i]+len(grams)-n)>=.6:
                    counts["/".join(sorted((part,owners[i])))]+=1
        for g in grams:
            index[g].append(j)
        sizes.append(len(grams))
        owners.append(part)
    return counts


def tokenizer_checks(original,current):
    from gliner2.processing.word_splitter import WhitespaceTokenSplitter
    results=[]
    for label,splitter in (("default",WhitespaceTokenSplitter()),("v1",arabic_edges),("v2",arabic_v2)):
        for source,group in (("v1",original),("v2",current),("development",None)):
            stats=Counter()
            items=([(r["message"],a["spans"],bool(r["to_extract"])) for r,m,a in group]
                   if group else [(t,[],False) for t,_ in development().values()])
            for text,spans,eligible in items:
                tokens=list(splitter(text,False))
                ends=set()
                starts=set()
                idx=0
                rebuilt=""
                for w,i,j in tokens:
                    gap=text[idx:i]
                    check(i>=idx and not gap.strip() and w==text[i:j],source)
                    rebuilt+=gap+w
                    starts.add(i)
                    ends.add(j)
                    idx=j
                check(not text[idx:].strip() and rebuilt+text[idx:]==text,source)
                check(list(splitter(text))==[(w.lower(),i,j) for w,i,j in tokens],source)
                if script(text)=="en":
                    check(tokens==list(WhitespaceTokenSplitter()(text,False)),"English changed")
                ok=[z["start"] in starts and z["end"] in ends for z in spans]
                stats.update(reconstructed=1,eligible=int(eligible),aligned=int(eligible and all(ok)),
                             targets=len(ok),projectable=sum(ok),words=len(tokens))
            results.append(dict(source=source,splitter=label,**stats))
    return results


def metrics(out,original,current,pair_counts):
    files=defaultdict(list)
    comparison={}
    for version,group in zip(("v1","v2"),(original,current)):
        records,mixes,free=describe(version,group)
        files["requests"].extend(records)
        files["mixed"].extend(mixes)
        files["free_text"].extend(free)
        probes,names=shortcuts(group)
        for k,v in probes.items():
            files["shortcuts"].append(dict(version=version,probe=k,**v))
        for name,v in names.items():
            files["name_roles"].append(dict(version=version,name=name,total=v.total(),roles=len(v),counts=str(dict(v))))
        grams=pairs_by_bigram(group)
        for pair,c in pair_counts[version].items():
            fields=("pairs","exact","normalized","tokens","grams","same_mask","same_lexical_frame","template")
            files["pair_checks"].append(dict(version=version,pair=pair,**{k:int(c.get(k,0)) for k in fields},
                                             token_bigram=grams[pair]))
        for keys in [(),("lang",),("domain",),("task",),("state",),("hard",),("lang","state")]:
            for info,sub in grouped(records,"version","split",*keys):
                dim="/".join(keys) or "all"
                name=" ".join(str(info[k]) for k in keys)
                for row in concentration(sub):
                    files["families"].append(dict(version=version,split=info["split"],dimension=dim,group=name,**row))
        for keys in [(),("lang",),("task",),("length",),("slot",),("lang","task","length")]:
            for info,sub in grouped(free,"version","split",*keys):
                files["boundaries"].append(dict(version=version,split=info["split"],
                    dimension="/".join(keys) or "all",group=" ".join(info[k] for k in keys),targets=len(sub),
                    **{k:sum(row[k] for row in sub) for k,v in sub[0].items() if isinstance(v,bool)}))
        for info,sub in grouped(records,"split"):
            split=info["split"]
            mix=[z for z in mixes if z["split"]==split]
            vals=[z for z in free if z["split"]==split]
            def total(k,count):
                comparison.setdefault((split,k),{})[version]=count
            total("requests",len(sub))
            for lang in ("en","ar","mixed"):
                langrows=[z for z in sub if z["lang"]==lang]
                total(lang,len(langrows))
                for k in ("formal","colloquial","indic","western","short","question","contractions","two_clause"):
                    total(lang+"_"+k,sum(z[k] for z in langrows))
            for k in ("full","partial","empty","control"):
                total(k,sum(z["state"]==k for z in sub))
            for k in ("contrast","hard","follow","absent","requested"):
                total(k,sum(z[k] for z in sub))
            for k in ("slot_mask","entity_mask"):
                total("unique_"+k,len(set(z[k] for z in sub)))
            for k in ("first","instruction_proxy","dominant"):
                for label in ("ar","en","balanced" if k=="dominant" else "unknown"):
                    total(k+"_"+label,sum(z[k]==label for z in mix))
            check(min(sum(z['first']==c for z in mix) for c in ('ar','en'))>=.35*len(mix) or version=='v1',split)
            check(sum(z['lexical_switches']>=2 for z in mix)>=.25*len(mix) or version=='v1',split)
            for k in ("ar_share","en_share","switches"):
                total("mean_"+k,round(mean(z[k] for z in mix),5))
            for k in ("switches","lexical_switches"):
                total("multi_"+k,sum(z[k]>=2 for z in mix))
                total("zero_"+k,sum(z[k]==0 for z in mix))
            total("comma_messages",sum(z["arabic_commas"]>0 for z in mix))
            total("comma_switches",sum(z["gaps"].count("،") for z in mix))
            total("free_targets",len(vals))
            for k,v in vals[0].items():
                if isinstance(v,bool):
                    total(k,sum(z[k] for z in vals))
            for b in ("1-5","6-10","11-15","16-25","26+"):
                total("free_"+b,sum(z["length"]==b for z in vals))
            for cue in ["all","any","none"]+CUE.split("|"):
                g=[z for z in sub if z["requested"] and (cue=="all" or cue==z["cue"]
                   or cue=="any" and z["cue"]!="-" or cue=="none" and z["cue"]=="-")]
                files["negatives"].append(dict(version=version,split=split,cue=cue,n=len(g),
                    empty=sum(z["state"]=="empty" for z in g),any_absence=sum(z["absent"]>0 for z in g),
                    absent=sum(z["absent"] for z in g),requested=sum(z["requested"] for z in g)))
    files["v1_vs_v2"]=[dict(split=p,metric=k,**v) for (p,k),v in comparison.items()]
    files["splitter_checks"]=tokenizer_checks(original,current)
    for name,rows in files.items():
        table(out/(name+".csv"),rows)
