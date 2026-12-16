"""Offline, sequential GLiNER study. Run as python -m experiments.runner."""
import json
import platform
import time
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version

import torch

from evaluation.evaluator import build_input, build_report, evaluate, load_dataset
from experiments.partition import OUT, ROOT, data
from models.base import BaseNERModel
from models.gliner import GLiNERModel, MODEL_ID, REVISION
from models.label_mapping import build_labels
from run import WARMUP

GRID = (.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.70,.80,.90)
FLAGS = {"A": (True, False), "B": (True, True), "C": (False, False), "D": (False, True)}


@dataclass(frozen=True)
class Config:
    labels: str = "readable"
    threshold: float = .5
    decoder: str = "D"
    language: str = "english"
    context: str = "off"

    def name(self):
        return f"{self.labels}_{self.language}_{self.context}_{self.decoder}_{self.threshold:.2f}"


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)


def mapping(x, c):
    if c.labels in ("raw", "readable") and c.language == "english" and c.context != "aware":
        return {v:k for k,v in build_labels(x.to_extract,x.input_types,c.labels).items()}
    from experiments.labels import translate
    return translate(x, c)


def prepare(x, mode, splitter, limit):
    if mode not in ("prepend", "append") or not x.previously_extracted:
        return x.message, 0
    history = json.dumps({k:v.value for k,v in x.previously_extracted.items()},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    while history:
        prefix = "Previous context: " + history + "\nCurrent message: "
        text, offset = ((prefix + x.message, len(prefix)) if mode == "prepend"
                        else (x.message + "\nPrevious context: " + history, 0))
        if len(list(splitter(text))) <= limit:
            return text, offset
        history = history[:len(history)//2]
    return x.message, 0


def current(entities, offset, length):
    return [dict(e, start=e["start"]-offset, end=e["end"]-offset)
            for e in entities if offset <= e["start"] < e["end"] <= offset+length]


class Trial(BaseNERModel):
    name = MODEL_ID

    def __init__(self, adapter, config):
        self.adapter = adapter
        self.config = config
        self.trace = []

    def encoded(self, module, args, kwargs):
        self.trace[-1]["encoded"] = kwargs["input_ids"].shape[-1]

    @torch.inference_mode()
    def predict(self, inputs):
        c = self.config
        model = self.adapter.model
        labels = mapping(inputs, c)
        text, offset = prepare(inputs, c.context, model.data_processor.words_splitter, model.config.max_len)
        row = dict(labels=labels, offset=offset, native=[], kept=[], encoded=0)
        self.trace.append(row)
        if not labels:
            return {}
        flat, multi = FLAGS[c.decoder]
        row["native"] = model.predict_entities(text, list(labels), threshold=c.threshold,
                                                flat_ner=flat, multi_label=multi)
        row["kept"] = current(row["native"], offset, len(inputs.message))
        return self.adapter.format_spans(inputs, labels, row["kept"])


def rank(report):
    m = report["normalised"]
    return (m["inference_failure_count"] == 0, m["micro_f1"], -m["absent_slot_fpr"],
            m["sample_exact_match_accuracy"], -report["latency"]["mean_ms"])


def run(adapter, config, records, part, metadata):
    dest = OUT / part / config.name()
    dest.mkdir(parents=True)
    trial = Trial(adapter, config)
    labels = [mapping(build_input(r),config) for r in records.values()]
    save(dest/"mapping-v1.json", labels)
    flat, multi = FLAGS[config.decoder]
    info = dict(metadata, **asdict(config), partition=part, experiment_id=part+"/"+config.name(),
                flat_ner=flat, multi_label=multi, mapping_version="v1")
    handle = adapter.model.model.register_forward_pre_hook(trial.encoded, with_kwargs=True)
    start = time.perf_counter()
    try:
        results = []
        for d in ("personal","site"):
            results.extend(evaluate(trial, [r for (ds,_),r in records.items() if ds==d], dataset=d))
    finally:
        handle.remove()
    info["runtime_seconds"] = time.perf_counter()-start
    save(dest/"config.json",info)
    report = build_report(results)
    with (dest/"predictions.jsonl").open("x") as pred, (dest/"native.jsonl").open("x") as diag:
        for r, trace, frozen in zip(results,trial.trace,labels,strict=True):
            assert trace["labels"] == frozen
            print(json.dumps(dict(key=r.sample_id, **asdict(r.inference)),ensure_ascii=False), file=pred)
            print(json.dumps(dict(key=r.sample_id, **trace),ensure_ascii=False), file=diag)
    save(dest/"report.json",report)
    m = report["overall"]["normalised"]
    print(part,config.name(),m["tp"],m["fp"],m["fn"],m["micro_f1"],m["absent_slot_fpr"],
          'failures',report["overall"]["failure_count"],flush=True)
    return report["overall"]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    adapter = GLiNERModel()
    for _ in range(10):
        adapter.predict(WARMUP)
    metadata = dict(model=MODEL_ID, revision=REVISION, seed=42, device="cpu", threads=4,
                    precision="FP32", batch_size=1, warmup=10, python=platform.python_version(),
                    platform=platform.platform(), packages={p:version(p) for p in
                    ("torch","gliner","transformers","sentencepiece","protobuf","huggingface-hub","tokenizers")})
    manifest = json.loads((OUT/"split.json").read_text())
    rows = data()
    def subset(part):
        return {tuple(k):rows[tuple(k)] for k in manifest[part]}
    dev = subset("dev")
    scores = {}

    def measure(c):
        if c not in scores:
            scores[c] = run(adapter,c,dev,"dev",metadata)
        return scores[c]

    def best(configs):
        return max(configs, key=lambda c: rank(measure(c)))

    baseline = Config()
    for c in [Config("raw"),baseline]:
        measure(c)
        old = next((ROOT/"results").glob(f"urchade*all_{c.labels}_*/predictions.jsonl"))
        previous = {(r["dataset"],r["id"]):r["prediction"] for r in load_dataset(old)
                    if (r["dataset"],r["id"]) in dev}
        assert previous == {tuple(r["key"]):r["prediction"] for r in
                            load_dataset(OUT/"dev"/c.name()/"predictions.jsonl")}
    print("Both saved baselines reproduced on development",flush=True)
    sweep = best([Config(threshold=t) for t in GRID])
    decoded = best([Config(threshold=t,decoder=d) for t in (.5,sweep.threshold) for d in FLAGS])
    labelled = best([replace(decoded,labels=l) for l in
                     ("raw","readable","simple","role","descriptive","hybrid")])
    translated = best([replace(labelled,language=l) for l in ("english","arabic","both","separate")])
    final = best([replace(translated,context=l) for l in ("off","prepend","append","aware")])
    best([replace(final,threshold=t) for t in GRID])
    winners = {"baseline":baseline,"best":best(scores)}
    safe = [c for c,m in scores.items() if m["normalised"]["absent_slot_fpr"] <= .05]
    if safe:
        winners["low"] = best(safe)
    save(OUT/"frozen.json",{k:asdict(c) for k,c in winners.items()})
    save(OUT/"stages.json",[asdict(c) for c in (sweep,decoded,labelled,translated,final)])
    for c in dict.fromkeys(winners.values()):
        run(adapter,c,subset("test"),"test",metadata)


if __name__ == "__main__":
    main()
