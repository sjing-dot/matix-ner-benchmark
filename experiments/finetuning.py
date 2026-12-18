"""Local GLiNER2 boundary training and evaluation primitives. No network access."""
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import psutil
import torch
from gliner2 import AutoExtractor
from gliner2.processor import SamplingConfig

from evaluation.evaluator import evaluate
from evaluation.metrics import aggregate_metrics, latency_metrics
from experiments.synthetic import ROOT, read, rows
from experiments.synthetic_convert import native
from experiments.synthetic_splitter import arabic_v2
from experiments.synthetic_validate import load
from models.gliner2 import GLiNER2Model, Settings

RESULTS = ROOT / "results"
RUNS = RESULTS / "finetuning"
V2 = ROOT / "data/synthetic/v2"
NATIVE = RESULTS / "synthetic_data_v2/native"
REFERENCE = RESULTS / "readme_interface_study/experimental_configurations.json"
MODELS = ("saudi", "multi")
GIB = 1024**3


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def append(path, row):
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)


def memory(device):
    vm = psutil.virtual_memory()
    result = dict(rss_mib=round(psutil.Process().memory_info().rss/2**20),
                  available_mib=round(vm.available/2**20), system_percent=vm.percent,
                  swap_mib=None, mps_mib=None, mps_driver_mib=None)
    try:
        result["swap_mib"] = round(psutil.swap_memory().used/2**20)
    except OSError:
        pass
    if device == "mps":
        result.update(mps_mib=round(torch.mps.current_allocated_memory()/2**20),
                      mps_driver_mib=round(torch.mps.driver_allocated_memory()/2**20))
    return result


def select_device(choice):
    if choice == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    require(choice != "mps" or torch.backends.mps.is_available(),
            "MPS unavailable. Use --device cpu or check native ARM64 PyTorch.")
    return choice


def environment(device, directory):
    return dict(python=sys.version, executable=sys.executable, conda=os.getenv("CONDA_DEFAULT_ENV"),
                system=platform.platform(), architecture=platform.machine(),
                versions={x:importlib.metadata.version(x) for x in
                          ("torch","gliner2","transformers","peft","numpy","psutil","tqdm")},
                mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available(),
                device=device, memory_gib=psutil.virtual_memory().total/GIB,
                disk_free_gib=round(shutil.disk_usage(directory).free/GIB, 2),
                cpu_threads=torch.get_num_threads(), **memory(device))


def assets(model):
    meta = read(REFERENCE)["models"][model.title()]
    path = Path.home()/".cache/huggingface/hub"/("models--"+meta["checkpoint"].replace("/", "--"))
    path = path/"snapshots"/meta["revision"]
    hashes = {}
    for name in ("config.json","encoder_config/config.json","tokenizer.json",
                 "tokenizer_config.json","model.safetensors","special_tokens_map.json"):
        if name=="special_tokens_map.json" and not (path/name).exists():
            continue
        require((path/name).is_file(), f"Missing cached model file {path/name}. Restore the pinned snapshot.")
        hashes[name] = digest(path/name)
    info = read(NATIVE/"configurations.json")[model.title()]
    require(all(info[k]==meta[k] for k in ("revision","checkpoint","settings"))
            and hashes["tokenizer.json"]==info["tokenizer_sha256"]
            and hashes["config.json"]==info["config_sha256"], "Cached model or native settings changed")
    return path, dict(model=model, checkpoint=meta["checkpoint"], revision=meta["revision"],
                      settings=meta["settings"], hashes=hashes,
                      splitter_hash=digest(Path(__file__).with_name("synthetic_splitter.py")))


def dataset(info):
    manifest = read(V2/"generation_manifest.json")
    require(manifest["version"]=="v2" and manifest["scripts"]["synthetic_splitter.py"]==info["splitter_hash"],
            "V2 tokenizer or dataset version changed")
    hashes = {}
    for root, files in [(V2,manifest["files"]),(NATIVE,manifest["native"])]:
        for name, expected in files.items():
            if root == NATIVE and name.endswith(".jsonl") and not name.startswith(info["model"].title()):
                continue
            actual = digest(root/name)
            require(actual==expected, f"Hash mismatch for {root/name}. Restore the original V2 files.")
            hashes[str((root/name).relative_to(ROOT))] = actual
    tasks, all_rows = load(V2)
    data, stats = {}, {}
    for part, size, count, empty in (("train",1500,1475,108),("validation",300,295,25)):
        group = [(r,m,a) for r,m,a in all_rows if m["partition"]==part]
        kept = [(r,m,a) for r,m,a in group if r["to_extract"]]
        items = rows(NATIVE/f"{info['model'].title()}_{part}.jsonl")
        require(len(group)==size and len(kept)==len(items)==count, f"{part} count mismatch")
        records = []
        for (r,m,a),item in zip(kept,items,strict=True):
            expected,_ = native(r,a["spans"],Settings(**info["settings"]))
            require(item==expected and list(fields(item))==list(fields(expected)),
                    f"V2 native schema or offsets changed for {r['id']}")
            records.append((tasks[m["task_key"]]["domain"],r))
        flags = Counter(k for _,m,_ in kept for k,v in m["flags"].items() if v)
        require(flags["empty"]==empty, "Negative coverage changed")
        stats[part] = dict(canonical=size, compatible=count, excluded=size-count,
                           languages=Counter(r["language"] for _,r in records), flags=flags,
                           spans=sum(len(a["spans"]) for _,_,a in kept))
        data[part] = records, items
    return data, dict(version="v2",hashes=hashes,counts=stats)


def initialise(path, tokenizer, method, checkpointing=False):
    base = AutoExtractor.from_pretrained(str(path), local_files_only=True,
                                        word_splitter=arabic_v2 if tokenizer=="v2" else "whitespace")
    require(base.config.architecture=="boundary" and base.enable_records, "Unsupported GLiNER2 architecture")
    base.processor.sampling_config = SamplingConfig(remove_json_structure_prob=0,
        shuffle_json_fields=False, remove_json_field_prob=0, synthetic_entity_label_prob=0)
    model = base
    if method == "lora":
        model = base.apply_lora(r=8, alpha=16, dropout=.05, targets=["encoder"])
    elif method in ("partial","frozen"):
        base.encoder.requires_grad_(False)
        if method=="partial":
            for layer in base.encoder.encoder.layer[-2:]:
                layer.requires_grad_(True)
    else:
        require(method=="full","Use full, partial, frozen or lora")
    if checkpointing:
        require(method!="frozen" and base.encoder.supports_gradient_checkpointing,
                "Checkpointing needs a trainable, supported encoder. Omit --gradient-checkpointing.")
        base.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.float()
    require(any(p.requires_grad for p in model.parameters()), "No trainable weights")
    return model, base


def fields(item):
    return item["output"]["json_structures"][0]["request"]


def collate(base, items, inference_check=False):
    """Verify the actual batched supervision including negative queries and nested spans."""
    processor = base.processor
    batch = processor.collate_fn_train([(x["input"],deepcopy(x["output"])) for x in items],
        max_len=None, architecture="boundary", error_policy="raise",
        max_gold_per_query=base.boundary_settings.max_gold_per_query)
    require(batch.input_ids.shape[1]<=512 and len(batch.text_tokens)==len(items),
            "Encoder capacity exceeded or row lost")
    targets = batch.targets
    for i,item in enumerate(items):
        require(len(batch.text_tokens[i])<=base.config.max_len, "Word capacity exceeded")
        spec = batch.record_specs[i][0]
        record, = targets.records[i]
        require([f.name for f in spec.fields]==list(fields(item)), "Dropped or reordered field")
        for f,rf in zip(spec.fields,record.fields,strict=True):
            wanted = [(s["start"],s["end"]) for s in fields(item)[f.name]]
            q = f.query_id
            pairs = targets.mention_pairs[i,q][targets.mention_mask[i,q]].tolist()
            observed = [(batch.start_mappings[i][a],batch.end_mappings[i][b-1]) for a,b in pairs]
            record_pairs = [pair for choices in rf.values for pair in choices]
            require(observed==wanted and rf.query_id==q and record_pairs==list(map(tuple,pairs)),
                    f"Unrepresentable supervision for {f.name}. Use --tokenizer v2.")
    if inference_check:
        examples = []
        for item in items:
            schema = base.create_schema()
            request = schema.structure("request")
            for name in fields(item):
                request.field(name, dtype="list", description=None)
            examples.append((item["input"],schema.build()))
        bare = processor.collate_fn_inference(examples, max_len=None, architecture="boundary",
                                              build_targets=False, error_policy="raise")
        require(all(getattr(batch,k)==getattr(bare,k) for k in ("text_tokens","start_mappings","end_mappings"))
                and torch.equal(batch.input_ids,bare.input_ids), "Train and inference tokenization differ")
    return batch


def preflight(base, data, batch_size, tokenizer):
    for part,(records,items) in data.items():
        for i in range(0,len(items),batch_size):
            try:
                collate(base,items[i:i+batch_size],inference_check=True)
            except Exception as exc:
                ids = [r["id"] for _,r in records[i:i+batch_size]]
                raise ValueError(f"{part} {ids} ({tokenizer}) {exc}") from exc


class Adapter(GLiNER2Model):
    """Use the existing source-offset projection and full historical request schema."""
    def __init__(self, base, settings, threshold):
        self.model = base.eval()
        self.name = type(base).__name__
        self.settings = replace(Settings(**settings),threshold=threshold)


def predict(base, settings, threshold, records):
    adapter = Adapter(base,settings,threshold)
    results = []
    for domain,r in records:
        result, = evaluate(adapter,[r],dataset=domain)
        call = result.inference
        if call.error_type:
            raise RuntimeError(f"{domain}/{r['id']} {call.error_type}: {call.error_message}")
        results.append(result)
    return results


def metrics(results):
    m = aggregate_metrics(x.normalised for x in results)
    strict = aggregate_metrics(x.strict for x in results)
    n = m["expected_slot_count"] + m["observed_absent_slot_count"]
    correct = m["exact_slot_count"]+m["observed_absent_slot_count"]-m["unexpected_slot_count"]
    nonempty = aggregate_metrics(x.normalised for x in results if not x.normalised.expected_empty)
    return dict(requests=len(results),tp=m["tp"],fp=m["fp"],fn=m["fn"],
                precision=m["micro_precision"],recall=m["micro_recall"],f1=m["micro_f1"],
                strict_f1=strict["micro_f1"],all_slot_accuracy=correct/n if n else None,
                populated_accuracy=m["exact_slot_accuracy"],complete=m["exact_sample_count"],
                request_accuracy=m["sample_exact_match_accuracy"],nonempty_accuracy=nonempty["sample_exact_match_accuracy"],
                fpr=m["absent_slot_fpr"],false_empty_rate=m["false_empty_prediction_rate"],
                **latency_metrics([x.inference.latency_ms for x in results]))


def load_weights(model, path):
    require(path.is_file(), f"Checkpoint missing at {path}")
    try:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        return state
    except Exception as exc:
        raise RuntimeError(f"Cannot restore {path}. Check run configuration, package versions and free memory.") from exc
