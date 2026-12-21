# Multilingual data extraction

Extract raw text spans for requested fields in English, Arabic and mixed-language messages. This repository supports local CPU benchmarking, synthetic data generation, supervised fine-tuning and error analysis. The caller supplies the full list of slots. Intent recognition, routing, deterministic parsers, LLM fallback, workflows and downstream actions are outside scope.

## Input and output

[NERInput and NEROutput](models/base.py) define the Python interface. This illustrative request asks for three fields.

```python
from models.base import NERInput

request = NERInput(
    message="Meet Alex on Monday",
    to_extract=["people", "date", "location"],
    input_types={"people": "list<person>", "date": "date", "location": "location"},
    previously_extracted={},
)
expected = {"people": ["Alex"], "date": "Monday"}
```

`model.predict(request)` returns spans from the current message, preserving list order and allowing overlap. Prior values provide context only. Omit missing fields such as `location`. An empty dictionary means successful extraction with no relevant spans. An exception indicates inference failure.

## Repository and data

| Path | Purpose |
|---|---|
| `data/slot_eval/` | Original private Personal and Sites datasets, schema headers, validators and READMEs |
| `data/development/` | Frozen development export, split membership, groups, prompts and checksums |
| `data/synthetic/` | V1 inputs required for regeneration, V2 sources, final data and native training records |
| `models/` and `schemas/` | Adapters, span projection, field labels and [pinned models](schemas/models.json) |
| `training/` | Generation, validation, Arabic V2 tokenisation and fine-tuning utilities |
| `evaluation/` | Scoring, grouped metrics, reports and [error analysis](evaluation/error_analysis.py) |
| `tests/` | Unit and local asset regression tests |
| `checkpoints/` | Private frozen model bundles A–D |
| `results/` | Private outputs created by the root commands |

The benchmark has 390 requests across 33 tasks. Evaluation loads only the 273 development requests. The remaining 117 are reserved. Synthetic V2 contains 1,500 training and 300 validation requests. Native training excludes controls with no requested slots, leaving 1,475 and 295 examples.

## Setup

Run from the repository root in a Python 3.11 environment. For a new environment, install the main dependencies with `python -m pip install -r requirements.txt`. The verified setup uses a Unix-like environment and CPU inference.

A Git checkout alone lacks the private inputs. Obtain authorised copies of the data directories and the entire `checkpoints/` directory, including `checksums.json`. Keep generated predictions and logs private. Provision these local assets before running the corresponding models.

- Cache the pinned GLiNER and GLiNER2 revisions in the default Hugging Face Hub cache. Generation and controlled training use both GLiNER2 snapshots.
- Place the two extractive QA snapshots in `models/cache/<checkpoint>/<revision>/` using the owner and model name in the checkpoint ID.
- Paddle UIE-M runs in a separate Python 3.11 environment at `models/cache/uie-runtime/bin/python` with PaddlePaddle 2.6.2 and PaddleNLP 2.8.1. It requires the `uie-m-base` v1.1 files in `models/cache/uie-m-base/`. Provision this worker separately from the main environment.

## Validate and regenerate

```sh
python -B validate_dataset.py
python -B -m unittest discover -s tests -v
python -B generate_dataset.py --output results/generated
```

Validation checks split membership, schemas, conversation chains, alignments, coverage, checksums and potential leakage against development. Generation reads the original task headers and frozen synthetic sources. It writes a fresh `v2/` and `checks/native/` under the chosen output directory. Use a new directory for each run. The frozen inputs stay in place.

## Benchmark pretrained models

```sh
python -B benchmark.py --model saudi
python -B benchmark.py --model all
```

Single-model choices are `saudi` (Saudi Arabic), `gliner2` (GLiNER2.5 Multi), `gliner` (GLiNER v2.1), `gliner_x` (GLiNER-X Large), `mdeberta`, `xlm_r` and `uie_m` (Paddle UIE-M).

## Fine-tune and evaluate

The first command checks the data, weights, tokenisation and batching without training. The second starts a full five-epoch run and evaluates it after calibration.

```sh
python -B train.py --model saudi --schema descriptive --device cpu --dry-run
python -B train.py --model saudi --schema descriptive --device cpu --evaluate-after-training
```

Choose `saudi` or `multi` and explicitly pass `--schema readable` or `--schema descriptive` for the controlled runs. The default training recipe uses full parameters, Arabic V2 tokenisation and seed 42. Allow at least 8.5 GiB of free disk space per active run for checkpoint replacement. Monitor the terminal and `status.json` under `results/finetuning/<model>/run_NNN/`. To resume an interrupted run with a saved checkpoint, repeat the same training command with `--resume latest`.

Evaluate the frozen groups directly, or use `--run-dir` with a completed training directory containing `selection.json`.

```sh
python -B compare_models.py --group all --policy both
python -B compare_models.py --group C --policy calibrated
```

`fixed` uses 0.60. `calibrated` uses the threshold chosen on synthetic validation. Each bundle contains `config.json`, `selection.json` and epoch-five weights. C uses `state.pt` because its best validation checkpoint was epoch four. A, B and D use `weights.pt`. The original configs retain historical path names in their checksum records. Training reads `data/synthetic/native/` and generation reproduces the optional `compatibility.csv` diagnostic.

Evaluation creates a new directory under `results/` with comparison CSV, per-model reports, predictions and slot errors. Multi-group comparisons also include paired differences and bootstrap intervals.

## Metrics

- **Precision, recall and micro F1** pool matched values, false positives and misses. Strict matching requires exact strings. Normalised matching applies [dataset and slot rules](evaluation/metrics.py). Lists use maximum one-to-one matching so duplicates count separately.
- **Slot accuracy** requires a complete field match. Reports cover all requested slots, populated slots and absent slots separately. Failed calls get no correct fields. **Absent-slot FPR** divides unwanted fills by observed absent fields on successful calls.
- **Request exact match** requires every field to be correct with no extras. **Non-empty exact match** restricts the denominator to requests with target values.
- **Latency** reports mean, median and p95 for successful predictions after warmup. Failures are counted separately. The table below uses normalised scoring.

## Calibrated development results

| Group | Model | Schema | Threshold | Micro F1 | All slots | Populated | Exact | FPR |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | Saudi Arabic | Readable | 0.60 | 80.24% | 87.64% | 77.28% | 61.54% | 5.72% |
| B | GLiNER2.5 Multi | Readable | 0.70 | 76.17% | 85.90% | 72.41% | 58.24% | 5.46% |
| C | Saudi Arabic | Descriptive | 0.80 | 81.26% | 88.35% | 76.27% | 60.81% | 3.90% |
| D | GLiNER2.5 Multi | Descriptive | 0.80 | 80.00% | 87.80% | 74.44% | 60.44% | 3.64% |

Synthetic data may bias these estimates. Long spans and similar field roles remain difficult. Held-out and production performance are unknown. Exact match does not establish safe LLM replacement rates. See [Experiments](EXPERIMENTS.md) for baseline comparisons, methodology and trade-offs.
