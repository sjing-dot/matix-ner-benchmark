"""Run one offline, context-free GLiNER experiment."""

import argparse
import json
import platform
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from evaluation.evaluator import build_report, evaluate, load_dataset
from models.base import NERInput
from models.gliner import GLiNERModel, MODEL_ID, REVISION
from models.label_mapping import build_labels

ROOT = Path(__file__).resolve().parent
WARMUP = NERInput("Meet Alex tomorrow.", ["person", "date"], {"person": "person", "date": "date"}, {})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--dataset", choices=["personal", "site", "all"], default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--label-strategy", choices=["raw", "readable"], default="readable")
    parser.add_argument("--flat-ner", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--multi-label", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def prediction_record(result, strategy):
    row = result.record
    call = result.inference
    return {
        "dataset": result.sample_id[0],
        **{k: row[k] for k in ("id", "file", "message", "language", "agent", "task", "kind",
                               "hard", "to_extract", "input_types", "expected", "absent")},
        "chain": row.get("chain"),
        "step": row.get("step"),
        "labels": build_labels(row["to_extract"], row["input_types"], strategy),
        "prediction": call.prediction,
        "strict": asdict(result.strict),
        "normalised": asdict(result.normalised),
        "latency_ms": call.latency_ms,
        "error_type": call.error_type,
        "error_message": call.error_message,
    }


def main():
    args = parse_args()
    timestamp = datetime.now(timezone.utc)
    name = (f"{args.model.replace('/', '_')}_{args.dataset}_{args.label_strategy}_{args.device}"
            f"_t{args.threshold}_flat{int(args.flat_ner)}_multi{int(args.multi_label)}"
            f"_{timestamp:%Y%m%dT%H%M%S%fZ}")
    directory = args.output_dir / name
    revision = REVISION if args.model == MODEL_ID else Path(
        snapshot_download(args.model, local_files_only=True)
    ).name
    torch.manual_seed(42)
    start = time.perf_counter()
    model = GLiNERModel(args.model, revision=revision, device=args.device, threshold=args.threshold,
                        label_strategy=args.label_strategy, flat_ner=args.flat_ner, multi_label=args.multi_label)
    load_seconds = time.perf_counter() - start
    for _ in range(10):
        model.predict(WARMUP)

    datasets = ["personal", "site"] if args.dataset == "all" else [args.dataset]
    results = []
    for dataset in datasets:
        records = load_dataset(ROOT / "data" / "slot_eval" / dataset / "all.jsonl")
        results.extend(evaluate(model, records, dataset=dataset))
    report = build_report(results)
    config = {
        **{k: v for k, v in vars(args).items() if k != "output_dir"},
        "revision": revision, "timestamp": timestamp.isoformat(), "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "gliner", "transformers", "sentencepiece",
                                              "protobuf", "huggingface-hub", "tokenizers")},
        "model_loading_seconds": load_seconds, "warmup": {"calls": 10, "input": asdict(WARMUP)},
        "precision": "FP32", "batch_size": 1, "context": "message_only",
        "seed": 42, "threads": torch.get_num_threads(),
        "max_len": model.model.config.max_len, "max_width": model.model.config.max_width,
    }
    directory.mkdir(parents=True, exist_ok=False)
    for filename, data in (("config.json", config), ("report.json", report)):
        (directory / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(prediction_record(result, args.label_strategy), ensure_ascii=False) + "\n")
    print(directory)
    print(report["overall"])


if __name__ == "__main__":
    main()
