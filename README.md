# Standalone data extraction benchmark

This repository compares multilingual models that extract raw values from the current user message. Every model receives the complete list of requested fields. We evaluate English, Arabic and mixed-language requests. Intent recognition, routing, parsing, fallback, workflow execution and deployment are outside this benchmark.

## Contract

[NERInput](models/base.py) requires all four fields. An empty history is valid. Each history entry is a `PreviousValue(value, source)`. The example shows the serialized representation.

```json
{
  "message": "Meet Alex on Monday at noon",
  "to_extract": ["person", "date", "time", "location"],
  "input_types": {"person": "person", "date": "date", "time": "time", "location": "text"},
  "previously_extracted": {}
}
```

A valid result is `{"person":"Alex","date":"Monday","time":"noon"}`. Return raw strings or ordered lists under requested keys. Omit absent values, preserve overlapping spans and use prior values only as context. Return `{}` for successful empty extraction. A failed call raises an exception. Resolution, normalization and accumulated conversation state do not belong in model output.

## Local setup and execution

Use the existing `matix-ner-benchmark` Conda environment (Python 3.11.18) and [pinned dependencies](requirements.txt). UIE-M uses its separate local Paddle 2.6.2 / PaddleNLP 2.8.1 worker under `models/cache/uie-runtime`. Use the existing local weights. The private development bundle, source specifications and archives under `results/` are required even for replay. Git alone does not contain them. The [reproduction guide](docs/research.md#reproduction) lists required inputs.

From the repository root, use `--replay` to score stored predictions without loading weights. Omit it to run the frozen adapters on CPU. The new entry point is development-only and writes each invocation under a fresh `results/benchmark/dev-*` directory.

```sh
python -B benchmark.py --model all --replay
python -B benchmark.py --model saudi
python -B benchmark.py --model gliner2 --interface original
python -B benchmark.py --model gliner_x --interface readme
python -B benchmark.py --model saudi --interface hybrid
python -B benchmark.py --model saudi --config conservative --replay
python -B verify_dev.py
```

The original interface is the default. `readme` uses reconstructed label, question and shape metadata. `hybrid` also exposes semantic type. The conservative option reuses the five recorded training-fold choices for the specified model and interface. It is an out-of-fold evaluation procedure. It supplies no single deployment threshold. The historical `run.py` and study scripts have other partition defaults. Use `benchmark.py` for development work.

## Data and scoring

Private specifications and annotations live in `data/slot_eval/{personal,site}`. Preserve the source READMEs, task definitions, validators and split manifests. Identify requests by dataset and ID. The development subset has 273 requests in 202 corrected groups, 1,262 requested fields, 493 populated fields and 516 target values. The remaining 769 fields must stay empty. The 117 held-out requests are reserved.

[Scoring](evaluation/metrics.py) uses maximum one-to-one matching for values, with strict and dataset-aware normalized comparisons. Exact list assessment respects ordering. Report precision, recall, micro F1, slot and request exactness, absent-field false-positive rate, false-empty rate and failures. Compare timing within the same CPU protocol. Each run contains predictions, an error ledger and pooled metrics.

## Selected development baselines

| CLI model | Checkpoint | Normalized micro F1 | Exact requests |
|---|---|---:|---:|
| `gliner` | urchade/gliner_multi-v2.1 | 52.21% | 73/273 |
| `gliner2` | fastino/gliner2.5-multi-v1 | 55.29% | 77/273 |
| `saudi` | Elafnawaf/gliner2-arabic-saudi | 60.75% | 91/273 |
| `gliner_x` | knowledgator/gliner-x-large, built-in whitespace splitter | 57.24% | 88/273 |
| `mdeberta` | timpal0l/mdeberta-v3-base-squad2 | 36.13% | 35/273 |
| `xlm_r` | deepset/xlm-roberta-base-squad2-distilled | 23.48% | 27/273 |
| `uie_m` | PaddleNLP uie-m-base v1.1 | 43.91% | 58/273 |

These are previously selected configurations rescored on development data. The [research report](docs/research.md) separates fixed controls, grouped out-of-fold estimates, exploratory reranking maxima and theoretical oracles. No held-out results enter this table. Request exactness does not measure operational bypass. The [source and interface review](docs/interface.md) explains why the reconstructed payload cannot establish production performance.

Future studies should prioritize independent annotations for long spans, confusing field roles, list completeness and abstention. Verify the actual serving metadata before selecting a training input. Keep related examples together across partitions.
