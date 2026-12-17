"""Alternate tokenizer order on identical test turns within a single loaded checkpoint."""
import torch

from evaluation.evaluator import build_input, load_dataset, run_inference
from experiments.gliner2_report import write_csv
from experiments.gliner2_study import records
from experiments.gliner_x_profile import X, SHA, load
from experiments.runner import Trial, save
from experiments.stanza_study import OUT, frozen, make_splitter
from run import WARMUP


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    splitters={k:make_splitter(k) for k in ("builtin","stanza")}
    rows=records("test")
    model,meta=load(X,SHA,words_splitter=splitters["builtin"])
    processor=model.model.data_processor
    processor.words_splitter=splitters["stanza"]
    for r in rows.values():
        list(processor.words_splitter(r["message"]))
    for _ in range(10):
        model.predict(WARMUP)
    saved=[]
    for pick,c in frozen().items():
        reference={k:{tuple(p["key"]):p for p in load_dataset(OUT/k/"test"/c.name()/"predictions.jsonl")}
                   for k in splitters}
        trial=Trial(model,c)
        for iteration in range(2):
            for i,(key,r) in enumerate(rows.items()):
                reverse=(iteration+i)%2
                for kind in list(splitters)[::-1 if reverse else 1]:
                    processor.words_splitter=splitters[kind]
                    call=run_inference(trial,build_input(r))
                    old=reference[kind][key]
                    assert (call.prediction,call.error_type)==(old["prediction"],old["error_type"])
                    saved.append(dict(pick=pick,iteration=iteration,dataset=key[0],id=key[1],kind=kind,
                                      latency_ms=call.latency_ms,failed=call.error_type is not None))
        print(pick,len(saved),flush=True)
    save(OUT/"timing_config.json",dict(meta,order="alternate per turn, reversed on pass two",stanza_warmup=10))
    write_csv("alternating.csv",saved,OUT)


if __name__=="__main__":
    main()
