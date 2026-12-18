"""Build the offline pilot from the local, annotated bilingual authoring batches."""
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/synthetic/source_v1"
DATA = ROOT / "data/synthetic/v1"
REPORT = ROOT / "results/synthetic_data_v1"
SPLITS = ("train", "validation")
LANGS = ("en", "en", "ar", "ar", "mixed")
DOMAINS = {"p":"personal", "s":"site"}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in lines(path)]


def write(path, objects, single=False):
    with path.open("x", encoding="utf-8") as f:
        for item in [objects] if single else objects:
            print(json.dumps(item, ensure_ascii=False, indent=2 if single else None, allow_nan=False), file=f)


def registry():
    # Read a byte at a time. Never buffer past the key introducing original examples.
    tasks = {}
    for d, name in DOMAINS.items():
        folder = ROOT / "data/slot_eval" / name
        for path in sorted((folder / "examples").glob("*.json")):
            head = bytearray()
            with path.open("rb", buffering=0) as f:
                while len(head) < 32000 and not head.endswith(b'"examples"'):
                    byte = f.read(1)
                    check(byte, path)
                    head.extend(byte)
            check(head.endswith(b'"examples"'), path)
            h = json.loads(head + b':null}')
            key = d + path.name[:2]
            tasks[key] = {k:h[k] for k in ("id", "agent", "task", "intent_hint", "inputs")}
            tasks[key].update(domain=name, path=str(path.relative_to(ROOT)),
                              header_sha256=hashlib.sha256(head).hexdigest())
    fields = [(k,v["type"]) for h in tasks.values() for k,v in h["inputs"].items()]
    check((len(tasks),len(fields),len(set(k for k,_ in fields)),len(set(t for _,t in fields)))
          == (33,145,62,29), "Review changed task headers")
    return tasks


def checker(domain):
    p = ROOT / "data/slot_eval" / domain / "check.py"
    spec = importlib.util.spec_from_file_location("check_" + domain, p)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def blocks(name, width):
    data = lines(SRC / (name + ".txt"))
    check(len(data) % width == 0, name)
    for i in range(0, len(data), width):
        yield data[i], data[i+1:i+width]


def inventory():
    return {(k,lang,split):v.split("|") for k,values in blocks("lexicon",3)
            for lang,line in zip(("en","ar"),values)
            for split,v in zip(SPLITS,line.split(";"),strict=True)}


def expand(text, lex, lang, part, rng):
    used = set()
    topics = {}

    def fill(match, base=None):
        key = match[0][1:]
        language = {"E":"en", "A":"ar"}.get(key[0], base or ("en" if lang=="en" else "ar"))
        options = lex[key.lstrip("EA"), language, part]
        val = rng.choice([x for x in options if x not in used] or options)
        used.add(val)
        if key.lstrip("EA")=="name":
            for other in ("en","ar"):
                used.add(lex["name",other,part][options.index(val)])
        if key.lstrip("EA")=="topic":
            if language in topics and ("@content:body" in form or "@query:topic" in form and "@title:job" in form or "[action " in form):
                return topics[language]
            topics[language]=val
        return re.sub(r"~[A-Za-z_]+", lambda m:fill(m,language), val)

    form = text
    while "(" in text:
        new = re.sub(r"\(([^()]*)\)", lambda m:rng.choice(m[1].split("|")),text)
        check(new != text, text)
        text = new
    text = re.sub(r"@([a-z_]+)(?::([a-zA-Z_]+))?",lambda m:f"[{m[1]} ~{m[2] or m[1]}]",text)
    text = re.sub(r"~[A-Za-z_]+", fill, text)
    text = re.sub(r" +\]", "]", text)
    text = re.sub(r"\bon (?=(?:\[(?:event_)?date )?(?:tomorrow|next|this)\b)", "", text)
    text = re.sub(r" +([.,،?؟])", r"\1", " ".join(text.split()))
    text = re.sub(r"\b(a|A) (?=(?:\[\w+ )?[aeiouAEIOU])",r"\1n ",text)
    return text.replace("، ،","،").replace("..",".").replace(",,",",").replace("؟؟","؟")


def parse(marked, task):
    """Capture exact positions while stripping nested [slot surface] marks."""
    buf, stack, spans = [], [], []
    for match in re.finditer(r"\[([a-z_]+) |.",marked):
        token = match[0]
        if match[1]:
            stack.append((match[1],len(buf)))
        elif token == "]":
            key, start = stack.pop()
            check(key in task["inputs"], (marked,key))
            spans.append(dict(slot=key, start=start, end=len(buf), value="".join(buf[start:])))
        else:
            buf.append(token)
    check(not stack and "[" not in buf, marked)
    return "".join(buf), sorted(spans,key=lambda s:(s["start"], -s["end"]))


def qualities(rec, spans):
    types = rec["input_types"]
    values = rec["expected"]
    return dict(free_text=any(types[k] in ("text","title") for k in values),
                long=any(width(s["value"])>5 for s in spans),
                shared=len(types)!=len(set(types.values())),
                multiple=any(isinstance(v,list) and len(v)>1 for v in values.values()),
                overlap=any(b["start"] < a["end"] for a,b in zip(spans,spans[1:])),
                follow_up=bool(rec["previously_extracted"]), empty=not values)


def width(s):
    return len(re.findall(r"\w+(?:[-_]\w+)*|\S",s))


def compose(marked, task, key, lang, split, batch, family, rid):
    prior = {}
    turns = marked.split(" ^ ")
    for step,text in enumerate(turns,1):
        distractor = text.startswith("! ")
        message, spans = parse(text.removeprefix("! "),task)
        expected = {}
        for span in spans:
            k,v = span["slot"],span["value"]
            if task["inputs"][k]["type"].startswith("list<"):
                expected.setdefault(k,[]).append(v)
            else:
                check(k not in expected, text)
                expected[k]=v
        inputs = {k:v["type"] for k,v in task["inputs"].items() if k not in prior or k in expected}
        overrides = {}
        for k in expected:
            if k in prior:
                old, val = prior[k],expected[k]
                add = k=="people" and not re.search("replace|instead|wrong",message,re.I)
                overrides[k]=dict(op="add" if add else "replace",old=old,new=old+val if add else val)
        rec = dict(id=f"{rid}-{step}",file=task["id"],agent=task["agent"],task=task["task"],
                   intent_hint=task["intent_hint"],language=lang,message=message,
                   previously_extracted={k:dict(value=v,source="turn") for k,v in prior.items()},
                   to_extract=list(inputs),input_types=inputs,expected=expected,expected_resolved={},
                   absent=[k for k in inputs if k not in expected],overrides=overrides)
        if len(turns)>1:
            rec.update(chain=rid,step=step)
        flags = qualities(rec,spans)
        # Require an explicit contrast cue and a genuinely absent requested field.
        flags["hard_negative"] = bool(rec["absent"] and distractor)
        cues = [k for k,v in flags.items() if v and k not in ("free_text","shared","empty")]
        if step>1:
            cues.append("update" if overrides else "fill")
        rec.update(hard=bool(cues),notes=", ".join(cues))
        meta = dict(id=rec["id"],partition=split,task_key=key,batch=batch,
                    scenario_family=family,translation_family=batch,source_scenario=family,
                    contrast=distractor,flags=flags)
        yield rec,meta,dict(id=rec["id"],spans=spans)
        prior=expected


def assemble():
    tasks,lex = registry(),inventory()
    negatives = dict(blocks("negatives",6))
    edits = read(SRC/"edits.json")
    context = {k:v[0].split("|") for k,v in blocks("context",2)}
    seen = set()
    samples = []
    for b,(key,forms) in enumerate(blocks("frames",11),1):
        for f,form in enumerate(forms):
            part = SPLITS[f//5]
            lang = LANGS[f%5]
            family = f"v1-{b:02}-{f}"
            for v in range(5 if part=="train" else 1):
                rid = f"{family}-{v}"
                negative = v==4 and key in negatives and " ^ " not in form
                template = negatives[key][f] if negative else form
                if rid[3:7] in context and not negative:
                    opening=context[rid[3:7]][v].strip()
                    template="! "+opening.removeprefix("! ")+" "+template.removeprefix("! ")
                for attempt in range(500):
                    rng = random.Random(f"edix-v1/{rid}/{attempt}")
                    marked = edits.get(rid) or expand(template,lex,lang,part,rng)
                    sample = list(compose(marked,tasks[key],key,lang,part,f"{part}-{key}-{b:02}",
                                          family if not negative else rid+"-neg",rid))
                    messages = set(" ".join(re.findall(r"\w+",x[0]["message"].casefold())) for x in sample)
                    if not messages & seen:
                        break
                else:
                    raise ValueError((rid,marked))
                seen.update(messages)
                samples.extend(sample)
        if " ^ " not in forms[0]:
            negatives.pop(key,None)
    check(not negatives, negatives.keys())
    check(set(edits) <= {r["id"].rsplit("-",1)[0] for r,_,_ in samples},"unused edits")
    return tasks, samples


def build(path):
    tasks,samples = assemble()
    path.mkdir(exist_ok=False,parents=True)
    write(path/"schema_registry.json",tasks,True)
    for split in SPLITS:
        write(path/f"{split}.jsonl",(r for r,m,a in samples if m["partition"]==split))
    write(path/"generation_metadata.jsonl",(m for r,m,a in samples))
    write(path/"span_alignments.jsonl",(a for r,m,a in samples))
    print(Counter((m["partition"],r["language"]) for r,m,a in samples))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DATA)
    build(parser.parse_args().out)

