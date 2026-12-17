"""Run the frozen CPU baseline once. No test partition inference."""
import hashlib
import json
import platform
import resource
import sys
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

import psutil
import torch
from transformers import AutoConfig, AutoTokenizer

from evaluation.evaluator import build_input, build_report, evaluate
from evaluation.metrics import values_match
from experiments.partition import ROOT, data, partition_ids
from models.extractive_qa import CHECKPOINT, MAPPING, MODEL_ID, QUESTIONS, REVISION, ExtractiveQA, decode
from run import WARMUP

OUT = ROOT / "results/extractive_qa_baseline"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save(filename, content):
    with (OUT/filename).open("x") as f:
        json.dump(content, f, ensure_ascii=False, indent=2, allow_nan=False)


def preflight():
    cfg = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True, trust_remote_code=False)
    assert cfg.architectures == ["DebertaV2ForQuestionAnswering"]
    assert cfg.max_position_embeddings == 512 and cfg.num_labels == 2
    tok = AutoTokenizer.from_pretrained(CHECKPOINT, use_fast=True, local_files_only=True,
                                       trust_remote_code=False)
    assert tok.is_fast
    for text in ("Meet Alex.", "موعد بالرياض؟", "Call علي، ٣ pm"):
        enc = tok("Who?", text, return_offsets_mapping=True)
        assert enc.input_ids[0] == tok.cls_token_id
        spans = [p for i,p in enumerate(enc.offset_mapping) if enc.sequence_ids()[i] == 1]
        assert spans and max(b for a,b in spans) == len(text)
        assert all(0 <= a <= b <= len(text) for a,b in spans)
    print(type(tok).__name__, "CLS", tok.cls_token_id)


@torch.inference_mode()
def verify(qa, results, traces):
    counts = dict(strict=0, normalised=0, values=0, independent=0, identical=0)
    seen = set()
    for r,trace in zip(results,traces,strict=True):
        row = r.record
        text = row["message"]
        if r.normalised.failed or not trace:
            continue
        single = row["language"] not in seen and len(trace)>1
        if single:
            seen.add(row["language"])
        for z,t in trace.items():
            assert text[t["start"]:t["end"]] == t["answer"]
            assert t["prediction"] == r.inference.prediction.get(z)
            if z not in row["expected"] and not single:
                continue
            enc = qa.encode([t["question"]], text)
            context = [i for i,s in enumerate(enc.sequence_ids()) if s==1]
            offsets = enc.pop("offset_mapping")[0].tolist()
            enc.pop("special_tokens_mask")
            if single:
                logits = qa.model(**enc)
                span = decode(text, offsets, context, 0, logits.start_logits[0].tolist(),
                              logits.end_logits[0].tolist())
                counts["independent"] += 1
                counts["identical"] += (span["answer"] == t["answer"] and
                                        (span["margin"]>0)==(t["margin"]>0))
            if z in row["expected"]:
                gold = row["expected"][z]
                spans = {text[offsets[i][0]:offsets[j][1]] for i in context for j in context
                         if i<=j and offsets[i][0]<offsets[i][1] and offsets[j][0]<offsets[j][1]}
                for v in gold if isinstance(gold,list) else [gold]:
                    counts["values"] += 1
                    counts["strict"] += v in spans
                    counts["normalised"] += v in spans or any(values_match(
                        v,p,slot_name=z,dataset=r.sample_id[0],mode="normalised") for p in spans)
    return counts


def main():
    rows = data()
    keys = sorted(partition_ids("dev"))
    assert len(keys)==273 and set(keys).isdisjoint(partition_ids("test"))
    assert set(QUESTIONS)=={z for k in keys for z in rows[k]["to_extract"]}
    assert digest(MAPPING)=="7d6c5d64a7aaea2169fbcdef97f6cd20c486b8487e5c8bc99371477d49193d66"
    torch.set_num_threads(4)
    torch.manual_seed(42)
    preflight()
    weights = CHECKPOINT/"model.safetensors"
    meta = dict(model=MODEL_ID, revision=REVISION, device="cpu", precision="FP32",
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                seed=42, platform=platform.platform(), python=platform.python_version(),
                ram_bytes=psutil.virtual_memory().total, cores=psutil.cpu_count(),
                packages={p:version(p) for p in ("torch","transformers","tokenizers","safetensors")},
                mapping="questions_v1", questions_sha256=digest(MAPPING),
                split_sha256=digest(ROOT/"results/study/split.json"), partition="dev",
                weight_bytes=weights.stat().st_size, weight_sha256=digest(weights),
                threshold=0, max_answers=1, history=False, language="English",
                batch="all questions within one request", preprocessing=False, truncation=False)
    start = perf_counter()
    qa = ExtractiveQA()
    meta.update(loading_seconds=perf_counter()-start, max_pair_tokens=qa.limit,
                parameters=sum(p.numel() for p in qa.model.parameters()),
                tokenizer=type(qa.tokenizer).__name__)
    assert not qa.model.training and all(p.dtype==torch.float32 for p in qa.model.parameters())
    OUT.mkdir()
    (OUT/"questions.json").write_bytes(MAPPING.read_bytes())
    start = perf_counter()
    for _ in range(10):
        qa.predict(WARMUP)
    meta.update(warmup=10,warmup_seconds=perf_counter()-start)
    before = qa.forward_calls
    results, traces = [], []
    start = perf_counter()
    for d,i in keys:
        result, = evaluate(qa,[rows[d,i]],dataset=d)
        results.append(result)
        traces.append(qa.trace)
    meta.update(benchmark_seconds=perf_counter()-start, forward_passes=qa.forward_calls-before,
                questions=sum(len(rows[k]["to_extract"]) for k in keys),
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
                (1 if sys.platform=="darwin" else 1024))
    with (OUT/"predictions.jsonl").open("x") as calls, (OUT/"diagnostics.jsonl").open("x") as diag:
        for r,trace in zip(results,traces,strict=True):
            print(json.dumps(dict(key=r.sample_id,**asdict(r.inference)),ensure_ascii=False),file=calls)
            for slot in r.record["to_extract"]:
                entry = dict(key=r.sample_id,slot=slot,expected=r.record["expected"].get(slot),
                             strict=r.strict.slots[slot].status,**asdict(r.normalised.slots[slot]),
                             **trace.get(slot,{}))
                print(json.dumps(entry,ensure_ascii=False),file=diag)
    report = build_report(results)
    save("report.json",report)
    print(report["overall"],flush=True)
    meta["verification"] = verify(qa,results,traces)
    save("configuration.json",meta)
    print(meta)


if __name__ == "__main__":
    main()
