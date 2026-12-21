"""PaddleNLP UIEM. Parent runs in benchmark Python, worker in a local venv."""

import hashlib
import json
import math
import os
import resource
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from models.base import BaseNERModel, NERInput, NEROutput
from models.label_mapping import build_labels

if __name__ == "__main__":
    # Only the worker has Paddle installed. Isolate its imports from the JSON stream
    # and block network access before PaddleNLP initialises.
    def offline(*args, **kwargs):
        raise OSError("Offline inference")

    socket.socket.connect = socket.getaddrinfo = offline
    stream, sys.stdout = sys.stdout, sys.stderr

    import paddle
    from paddlenlp.taskflow.information_extraction import UIETask
    from paddlenlp.taskflow.utils import get_id_and_prob
    from paddlenlp.transformers import UIEM, ErnieMTokenizer
    from paddlenlp.utils.tools import get_bool_ids_greater_than, get_span

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models/cache"
WEIGHTS = CACHE / "uie-m-base"
ENV = CACHE / "uie-runtime"


def decode(row, text, threshold=0.5):
    """Taskflow's greedy get_span, restricted to source-grounded outputs."""
    start = None
    hits = []
    for i, (a, b) in enumerate(zip(row["start"], row["end"], strict=True)):
        if a > threshold:
            start = i
        if b > threshold and start is not None:
            left, right = row["offsets"][start][0], row["offsets"][i][1]
            if start >= row["first"] and i < len(row["offsets"]) - 1:
                if not 0 <= left < right <= len(text):
                    raise ValueError("Invalid source offset")
                hits.append(dict(text=text[left:right], start=left, end=right,
                                 probability=row["start"][start] * b,
                                 start_prob=row["start"][start], end_prob=b))
            start = None
    return hits


def convert(inputs, labels, hits, policy="native"):
    output = {}
    for slot, prompt in labels.items():
        values = hits[prompt]
        if not values:
            continue
        multiple = inputs.input_types[slot].startswith("list<")
        if policy == "single" or (policy == "schema" and not multiple):
            values = [max(values, key=lambda x: x["probability"])]
        strings = [v["text"] for v in values]
        output[slot] = strings if multiple or len(strings) > 1 else strings[0]
    return output


class UIEMModel(BaseNERModel):
    name = "uie-m-base"

    def __init__(self, schema=None, fold_padding=False, threshold=.5, policy="native"):
        self.threshold = threshold
        self.policy = policy
        self.fold_padding = fold_padding
        self.schema = schema
        self.verify = False
        env = dict(os.environ, GLOG_minloglevel="2", HOME=str(ENV), HF_HUB_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="4",
                   VECLIB_MAXIMUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        self.proc = subprocess.Popen(
            [str(ENV / "bin/python"), "-B", "-m", "models.uie_m"], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.info = self.read()

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("UIEM worker exited")
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def predict(self, inputs: NERInput) -> NEROutput:
        if not inputs.to_extract:
            return {}
        self.labels = getattr(self,"prompt_labels",None) or (self.schema(inputs) if self.schema else
                       build_labels(inputs.to_extract, inputs.input_types, "readable"))
        prompts = list(dict.fromkeys(self.labels.values()))
        start = perf_counter()
        print(json.dumps([inputs.message, prompts, self.verify, self.fold_padding]), file=self.proc.stdin, flush=True)
        self.last = self.read()
        self.last["bridge_ms"] = (perf_counter() - start)*1000 - self.last["worker_ms"]
        self.hits = {p: decode(r, inputs.message, self.threshold) for p, r in self.last["rows"].items()}
        return convert(inputs, self.labels, self.hits, self.policy)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()


def worker(stream):
    def send(data):
        print(json.dumps(data, allow_nan=False), file=stream, flush=True)

    paddle.set_device("cpu")
    paddle.set_flags({"FLAGS_paddle_num_threads": 4})
    with (WEIGHTS / "model_state.pdparams").open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "eb00c06bd7144e76343d750f5bf36ff6":
            raise ValueError("Wrong UIEM weights")
    t = perf_counter()
    tok = ErnieMTokenizer.from_pretrained(str(WEIGHTS))
    model = UIEM.from_pretrained(str(WEIGHTS))
    model.eval()
    send(dict(load_s=perf_counter()-t, parameters=sum(int(p.numel()) for p in model.parameters()),
              device=paddle.get_device(), threads=paddle.get_flags(["FLAGS_paddle_num_threads"])))

    @paddle.no_grad()
    def infer(text, prompts, verify, fold_padding):
        rows = {}
        if not prompts:
            return dict(rows=rows, forward_ms=0)
        pairs = [tok(p, text_pair=text, return_offsets_mapping=True, truncation=False,
                     return_position_ids=True) for p in prompts]
        width = max(len(x["input_ids"]) for x in pairs)
        if width > 512:
            raise ValueError("UIEM input exceeds 512 tokens")
        # ERNIE-M masks ID 0, while UIEM pads with 1. Match Taskflow exactly.
        # Every pad has the same token and position. In eval mode their
        # keys/values stay identical at every layer. One copy with log(count)
        # added to its attention score has the same total softmax weight.
        width = min(512, width+1) if fold_padding else 512
        mask = None
        if fold_padding:
            bias = []
            for pair in pairs:
                tokens = pair["input_ids"]
                n = len(tokens)
                weights = [-1e4 if i == 0 else 0. for i in tokens]
                if n < 512:
                    weights += [math.log(512-n)] + [-1e4]*(width-n-1)
                bias.append([[weights]])
            mask = paddle.to_tensor(bias, dtype="float32")
        ids = paddle.to_tensor([x["input_ids"]+[tok.pad_token_id]*(width-len(x["input_ids"])) for x in pairs])
        pos = paddle.to_tensor([x["position_ids"]+[0]*(width-len(x["input_ids"])) for x in pairs])
        t = perf_counter()
        starts, ends = [x.numpy().tolist() for x in model(ids, position_ids=pos, attention_mask=mask)]
        ms = (perf_counter()-t)*1000
        for prompt, pair, a, b in zip(prompts, pairs, starts, ends):
            offsets = pair["offset_mapping"]
            n = len(offsets)
            first = offsets.index((0, 0), 1)+2
            if any(not 0 <= l < r <= len(text) for l,r in offsets[first:-1]):
                raise ValueError("Invalid tokenizer offset")
            row = dict(start=a[:n], end=b[:n], first=first, offsets=offsets,
                       ids=pair["input_ids"], unk=pair["input_ids"][first:-1].count(tok.unk_token_id))
            # Compare cached replay against the installed Taskflow functions on live scores.
            for threshold in (0.01, 0.1, 0.5, 0.9):
                spans = get_span(*(get_bool_ids_greater_than(v, limit=threshold, return_prob=True)
                                   for v in (a,b)), with_prob=True)
                spans = [(s,e) for s,e in spans if first <= s[0] <= e[0] < n-1]
                coords, probs = get_id_and_prob(spans, list(map(list, offsets)))
                expected = sorted((l,r,p) for (l,r),p in zip(coords,probs))
                actual = [(h["start"],h["end"],h["probability"]) for h in decode(row,text,threshold)]
                if actual != expected:
                    raise ValueError("Taskflow decoding mismatch")
            rows[prompt] = row
        if verify:
            # Run the official single-stage reader, pairing, slicing and joiner
            # independently, injecting the same dynamic model as predictor.
            class Predictor:
                def run(self, _, inputs):
                    return [v.numpy() for v in model(**{k:paddle.to_tensor(a) for k,a in inputs.items()})]
            task = object.__new__(UIETask)
            task.__dict__.update(_tokenizer=tok, _init_class="UIEM", _summary_token_num=4,
                _max_seq_len=width, _split_sentence=False, _dynamic_max_length=None,
                _lazy_load=False, _batch_size=len(prompts), _num_workers=0,
                _predictor_type="dynamic", predictor=Predictor(), _position_prob=.5)
            # Taskflow splits by character count before encoding.
            task._max_seq_len = width
            native = task._single_stage_predict([dict(text=text,prompt=p) for p in prompts])
            for p, items in zip(prompts,native,strict=True):
                expected = sorted((v["start"],v["end"],v["text"]) for v in items if "start" in v)
                actual = [(v["start"],v["end"],v["text"]) for v in decode(rows[p],text)]
                if expected != actual:
                    raise ValueError(f"Official pipeline mismatch {expected} {actual}")
        return dict(rows=rows, forward_ms=ms)

    for line in sys.stdin:
        try:
            t = perf_counter()
            data = infer(*json.loads(line))
            send(dict(**data, worker_ms=(perf_counter()-t)*1000,
                      rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        except Exception as e:
            send({"error": repr(e)})


if __name__ == "__main__":
    worker(stream)
