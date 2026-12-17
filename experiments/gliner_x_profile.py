"""Measure one offline checkpoint per process on identical public warm-up and dev inputs."""
import platform
from pathlib import Path
import resource
import sys
import time
from importlib.metadata import version

import psutil
import torch
from huggingface_hub import hf_hub_download

from evaluation.evaluator import build_input
from experiments.gliner2_study import records
from experiments.runner import Config, Trial, save
from experiments.partition import ROOT
from experiments.tables import read
from models.gliner import GLiNERModel
from models.gliner2 import GLiNER2Model, Settings
from run import WARMUP

OUT = ROOT/"results/gliner_x_study"
X = "knowledgator/gliner-x-large"
SHA = "4a4437f439a78d67c87781b42e8c45373d2adcb0"


def timed(fn, x):
    start = time.perf_counter()
    fn(x)
    return 1000*(time.perf_counter()-start)


def load(model, revision, **options):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rss = lambda: psutil.Process().memory_info().rss
    before = rss()
    cls = GLiNER2Model if 'gliner2' in model else GLiNERModel
    start = time.perf_counter()
    adapter = cls(model, revision=revision, **options)
    seconds = time.perf_counter()-start
    after = rss()
    assert not adapter.model.training
    weights = hf_hub_download(model,"model.safetensors",revision=revision,local_files_only=True)
    meta = dict(model=model, revision=revision, loading_seconds=seconds,
                rss_before=before, rss_loaded=after, weight_bytes=Path(weights).stat().st_size,
                parameters=sum(p.numel() for p in adapter.model.parameters()),
                device="cpu", precision="FP32", batch_size=1, seed=42, warmup=10,
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                python=platform.python_version(),platform=platform.platform(),
                packages={p:version(p) for p in ("torch","gliner","gliner2","transformers",
                          "sentencepiece","protobuf","huggingface-hub","tokenizers","psutil","peft")})
    meta["warmup_ms"] = [timed(adapter.predict,WARMUP) for _ in range(10)]
    return adapter,meta


def profile(adapter,meta,config):
    if isinstance(config,Config):
        model = Trial(adapter,config)
    else:
        adapter.settings = config
        model = adapter
    inputs = [build_input(row) for row in records("dev").values()][:40]
    times = [timed(model.predict,x) for x in inputs]
    save(OUT/(meta["model"].split("/")[-1]+".json"),
         dict(meta, configuration=config.name(), dev_ms=times,
              peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
              (1 if sys.platform=="darwin" else 1024)))


if __name__=="__main__":
    root = OUT.parent/sys.argv[1]
    cls = Config if root.name=="study" else Settings
    config = cls(**read(root/"frozen.json")["best"])
    info = read(root/"dev"/config.name()/"config.json")
    profile(*load(info["model"],info["revision"]),config)
