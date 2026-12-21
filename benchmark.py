"""Evaluate pinned baseline models on the original development split."""
import argparse
import gc
import os

from evaluation.development import ROOT, MODELS, development
from evaluation.runner import export, measure, output_folder, write_csv

NAMES = {"saudi":"Saudi","gliner2":"Multi","gliner":"v2.1","gliner_x":"X",
         "mdeberta":"mDeBERTa","xlm_r":"XLM-R","uie_m":"UIEM"}


def load(name):
    cfg = MODELS[name]
    if name == "UIEM":
        from models.uie_m import UIEMModel
        return UIEMModel(fold_padding=True, threshold=cfg["threshold"], policy="schema")
    checkpoint, revision = cfg["checkpoint"], cfg["revision"]
    if name in ("mDeBERTa","XLM-R"):
        from models.extractive_qa import ExtractiveQA
        return ExtractiveQA(ROOT/"models/cache"/checkpoint/revision)
    if name in ("Saudi","Multi"):
        from models.gliner2 import GLiNER2Model, Settings
        model = GLiNER2Model(checkpoint, revision=revision)
        model.settings = Settings(**cfg["settings"])
        return model
    from gliner.data_processing.tokenizer import WordsSplitter
    from models.gliner import GLiNERModel
    return GLiNERModel(checkpoint, revision=revision, threshold=cfg["threshold"],
                       label_strategy=cfg["settings"]["labels"], flat_ner=True, multi_label=False,
                       words_splitter=WordsSplitter("whitespace") if name=="X" else None)


def run(names, folder):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    records = development()
    rows = []
    for key in names:
        name = NAMES[key]
        model = load(name)
        try:
            results = measure(model,records)
            scores = export(folder/key,name,results,MODELS[name])
            rows.append(dict(model=name,threshold=MODELS[name]["threshold"],**scores))
        finally:
            if hasattr(model,"close"):
                model.close()
            del model
            gc.collect()
    write_csv(folder/"comparison.csv",rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=[*NAMES,"all"])
    key = parser.parse_args().model
    folder = output_folder("baseline")
    print("Development outputs",folder,flush=True)
    run(NAMES if key=="all" else [key],folder)
