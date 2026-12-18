# Standalone extraction research

Keep the original request contract as the reference. Saudi Arabic leads the frozen development controls. GLiNER-X is a useful comparator for free text. Candidate reranking merits a separate cost and accuracy comparison. The main open problems are omissions, span boundaries and role disambiguation.

## Selected development controls

All rows use the same 273 requests, 493 populated fields, 769 absent fields and 516 gold values. These figures were reproduced from saved predictions with the unchanged scorer. Percentages are normalized micro F1 except for the final two columns. The free-text slice has 124 values of type text or title. Language sample sizes are 177 English, 76 Arabic and 20 mixed.

| Model | Overall | English | Arabic | Mixed | Free text | Exact requests | Mean / P95 CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLiNER v2.1 | 52.21 | 51.62 | 50.24 | 61.90 | 23.47 | 73 | 37 / 43 |
| GLiNER2.5 Multi | 55.29 | 60.29 | 39.41 | 56.41 | 23.67 | 77 | 47 / 58 |
| Saudi Arabic | 60.75 | 60.03 | 61.75 | 63.41 | 19.23 | 91 | 45 / 55 |
| GLiNER-X | 57.24 | 58.66 | 52.13 | 59.46 | 29.56 | 88 | 56 / 73 |
| mDeBERTa | 36.13 | 37.88 | 31.21 | 39.02 | 23.48 | 35 | 84 / 121 |
| XLM-R | 23.48 | 27.83 | 15.29 | 4.26 | 12.12 | 27 | 35 / 55 |
| UIE-M | 43.91 | 47.24 | 33.18 | 43.75 | 17.95 | 58 | 222 / 402 |

Timing comes from the matched interface study on one host with four CPU threads and warm models. It includes native decoding and instrumentation. Replaying saved outputs cannot estimate new inference cost. The small mixed slice is particularly uncertain. There is no language-based routing policy.

## Errors and candidate availability

Saudi has 277 TP, 119 FP and 239 FN. Its 91 exact requests include 74 of 254 nonempty targets. X completes 75 nonempty requests. Saudi omits 186 fields and returns an inexact answer on 53 others. It fills 67 absent fields (8.71%). Of 124 free-text values it recovers 15. Recall is 27/98 among keys sharing a type in the same request and 0/26 on targets longer than five benchmark tokens. Boundaries, shifted roles, list omissions and added values can coexist. The [error ledger generator](../analysis/errors.py) reports original scoring status separately from diagnostic clues.

| Completely omitted fields | Saudi | Multi |
|---|---:|---:|
| Fields / target members | 186 / 192 | 197 / 202 |
| Members present in the native pool | 191 | 198 |
| Top 1 / 5 / 10 coverage, % | 34.38 / 70.31 / 79.17 | 39.60 / 74.75 / 86.63 |
| Median best matching probability | 0.0132 | 0.0205 |
| Wrong span ranked above the target | 122 | 117 |

One Arabic boundary was unavailable for both models. Three additional Multi targets were lost during pool generation. Eligibility was the first loss for 185 Saudi and 195 Multi fields. Respectively 89 and 81 omitted values scored below .01. Among scored omissions, 100 and 111 survive flat replay at a matching score. Correct candidate availability gives an oracle bound. Lower thresholds also admit fragments, wrong roles and absent-field hits. Partial lists and low-confidence plausible distractors remain significant. Detailed traces, probabilities, oracle tables and local examples are retained.

The seven primary models can solve 141 requests by choosing an entire correct output with hindsight. A hypothetical oracle selecting complete fields reaches 180/273. Neither oracle is a trained selector or an estimate of LLM bypass. The Stanza supplement tested multilingual word splitting for X. Under matched best settings the built-in splitter scores 57.24% with zero failures. Stanza scores 56.56% with two failures. Arabic expanded words can lack source offsets, preventing reliable projection. Keep the built-in whitespace splitter. Stanza resources are untouched. UIE-M retains its isolated worker and folded padding because simply shortening padding changed outputs.

## Schema and candidate reranking

Original fixed labels remain a control. In the earlier enriched development comparison, Saudi native descriptions N reached 62.30% against 60.75%. Multi boundary wording F reached 55.33% against 55.29%. The Saudi F1 difference has a pointwise 95% interval from −0.72 to +3.82 percentage points. Task or intent prefixes reduced Saudi F1 by 12.09 and 13.37 points relative to matched I and reduced Multi by 29.63 and 29.38 points. Only the evaluated encodings support that conclusion. These probes are excluded from the active CLI.

The corrected study groups duplicate messages, conversation chains, source scenarios and translations into 202 units. Candidate pools are scored out of fold. Hyperparameters and thresholds are selected in inner training splits. The earlier 225 groups were superseded for this purpose. The old Multi 62.54% figure used access to both checkpoints. On corrected groups, selection again uses dual policies and scores 63.79%. Multi using only its own candidates reaches 55.78% against the native 55.29%.

| Corrected grouped development procedure | F1 | Exact /273 | False hits /769 |
|---|---:|---:|---:|
| Saudi original candidates, single C | 62.41% | 94 | 80 |
| Saudi N with richer features, one checkpoint | 63.70% | 99 | 84 |
| Saudi F@em with Multi evidence, original schemas | 64.89% | 100 | 65 |
| Saudi F_enriched@em with Multi evidence | 64.14% | 104 | 56 |
| Saudi F_enriched@em5 with Multi evidence | 61.12% | 96 | 38 |

These are selected research examples from 553 evaluated rows. Every row was rechecked from the retained outer predictions. The maxima are exploratory. Different objectives optimize different quantities. The best observed exactness is 104/273 (38.10%). The last row's 4.94% FPR has an estimated grouped interval of 3.37–6.78%, with two folds over the target. An extra encoder incurs additional cost. The enriched single-checkpoint variant averaged 52.44 ms under the smaller reranking timing protocol. A matched comparison of enrichment plus reranking D versus original reranking C changes F1 by −0.05 points on Saudi and −0.17 on Multi, both with intervals spanning zero. Confidence and rank, span geometry, competing candidates and schema cues remain relevant feature groups. Preserve the feature inventory, fitted artifacts and fold-specific choices.

## Reconstructed interface comparison

| Fixed normalized F1 | Original | README keys | Plus type |
|---|---:|---:|---:|
| v2.1 | 52.21% | 25.79% | 27.27% |
| Multi | 55.29% | 49.77% | 49.45% |
| Saudi | 60.75% | 58.13% | 56.83% |
| X | 57.24% | 36.41% | 33.58% |
| mDeBERTa | 36.13% | 5.27% | 4.33% |
| XLM-R | 23.48% | 0.77% | 0.39% |
| UIE-M | 43.91% | 15.56% | 11.17% |

[Source coverage](interface.md) limits interpretation. Six of 145 definitions have an original label, none has an original question or verified shape. The mapping control preserved every prediction. With the reconstructed payload Saudi gained 31 values, lost 40, and moved from 91 to 80 exact requests. Mean latency rose from 44.95 to 71.47 ms. The original-to-README F1 change is −2.61 points with a 95% interval of −5.86 to +0.66. Explicit type gave no consistent gain. The QA probes produced more empty answers while UIE produced many more false positives. Authentic production questions remain untested.

Grouped threshold calibration on the original Saudi interface yields 59.69% F1. Joint conservative selection chose Saudi original at .90 in four folds and .85 in one, achieving 58.30% F1, 237/516 values, 79 exact requests and 34/769 false hits (4.42%). The X name-plus-label exploration at .40 achieved 291/516 recovery and 88 false hits. These rows involve different selection policies from the frozen table.

## Limitations and next decisions

The interface study used 5,000 paired group resamples. Intervals are pointwise across many metrics and comparisons. Historical choices already used development data. Eighty requests overlap a source document and 193 are outside that exact overlap. Saudi scores 55.61% and 62.41% respectively. Neither slice establishes independence. No held-out evaluation was performed during consolidation. No production FPR, latency or bypass guarantee follows.

Prioritize source-independent annotation, explicit span boundaries, negative examples, role distinctions, ordered lists and multilingual coverage. Retain corrected grouping. Resolve serving schema ambiguities before choosing future training features. No training data was generated in this work.

## Reproduction

Run the [development commands](../README.md#local-setup-and-execution) with the local archive. The authoritative sources below are relative to `results/`. Preserve their private status.

- The `development_sweeps.csv` table preserves settings, precision, recall, F1, FPR, failures and original file digests for 191 development configurations. The 176 non-selected run directories are stored in the recovery ZIP.
- `readme_interface_study/experimental_configurations.json` pins checkpoints, revisions, frozen thresholds and grids. `run_manifest.json` records the original interface run. `schema_registry.json`, `schema_provenance.csv` and `coverage.csv` distinguish evidence and reconstruction. `summary.csv`, `language_metrics.csv`, `capability_metrics.csv`, `statistical_comparison.csv` and `fold_choices.csv` support the tables here. Its seven model JSONL files preserve predictions and threshold changes.
- `study/split.json`, `comprehensive_error_analysis/configuration_manifest.json`, `gliner_missing_analysis/request_traces.jsonl` and `schema_reranking_study/fold_assignments.json` establish the development keys and grouping. QA and UIE diagnostics, pinned GLiNER development maps and local weights support fresh inference. Historical awareness labels preserve the effective prior-membership signal, without fabricating a missing raw prior-value payload.
- Keep `comprehensive_error_analysis/{slot_errors,request_errors,oracle}.csv`, `gliner_missing_analysis/{missing_values,missing_slots}.csv` and native candidate traces for diagnostics. The `candidate_reranking_study` folder retains earlier folds and selection. `schema_enriched_extraction` retains merged evidence, frozen schema variants and native traces. `schema_reranking_study` retains the corrected model metrics, feature and selection tables, fitted objects, bootstrap and `out_of_fold_predictions.jsonl`. The same short arm identifiers can have different meanings across studies.
- Use `python -B research_archive.py` to check recovery contents and `python -B research_archive.py --restore NEW_DIRECTORY` to reconstruct retired paths in isolation. Original file layouts, machine-specific paths and report scripts are historical. Never run historical full-dataset commands for a development replay.
