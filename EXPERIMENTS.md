# Multilingual data extraction experiments

## 1. Research objective

Can a small multilingual model recover explicitly stated values from a message when the caller already knows which fields to request? Reliable CPU extraction could reduce dependence on large language models for routine requests. We measured two different risks. Missing a supplied value leaves work unfinished. Filling a field the user never mentioned can introduce a silent error. We therefore measured both individual values and complete requests, including fields that should remain empty.

## 2. Benchmark overview

The original Personal and Sites benchmark contains 390 requests. The frozen split assigns 273 to development and reserves 117 for held-out evaluation. The schema covers 33 business tasks, 62 distinct slot names and 29 semantic types. A slot can have a different role across tasks, yielding 145 task-specific field definitions.

Development contains 177 English, 76 Arabic and 20 mixed-language messages. Its 1,262 requested fields comprise 493 populated and 769 absent slots. Lists bring the total to 516 target values. Nineteen requests have no target values, including three with no requested fields. Because absent fields account for 61% of the total, all-slot accuracy can conceal weak extraction on populated fields. For paired comparisons we kept related messages, conversation turns, source scenarios and translations together in 202 groups.

## 3. Baseline model comparison

All seven pretrained models received the same development requests and requested fields. Each used its selected adapter, prompts and decoding settings. Precision, recall and micro F1 use normalised one-to-one value matching. Exact match requires the entire request to be correct. FPR measures unwanted predictions on absent fields. All rates are percentages.

| Model | Precision | Recall | F1 | All slots | Populated | Exact | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLiNER v2.1 | 55.58 | 49.22 | 52.21 | 71.00 | 43.41 | 26.74 | 11.31 |
| GLiNER2.5 Multi | 64.03 | 48.64 | 55.29 | 73.61 | 46.45 | 28.21 | 8.97 |
| Saudi Arabic | 69.95 | 53.68 | 60.75 | 75.75 | 51.52 | 33.33 | 8.71 |
| GLiNER-X Large | 64.63 | 51.36 | 57.24 | 74.72 | 48.48 | 32.23 | 8.45 |
| mDeBERTa | 36.42 | 35.85 | 36.13 | 58.64 | 37.12 | 12.82 | 27.57 |
| XLM-R | 43.46 | 16.09 | 23.48 | 62.84 | 16.84 | 9.89 | 7.67 |
| Paddle UIE-M | 43.45 | 44.38 | 43.91 | 63.95 | 43.00 | 21.25 | 22.63 |

Saudi Arabic led on F1 and completed 91 requests. XLM-R had the lowest baseline FPR but recovered only 16.09% of target values. A low false-positive rate alone gives little assurance that the model is useful.

## 4. Key findings from error analysis

Saudi Arabic omitted 186 populated fields entirely, gave inexact answers on another 53 and filled 67 absent fields. Free text was particularly difficult. The model recovered just 15 of 124 text or title values, often clipping the requested phrase or extending beyond its boundary. It missed all 26 targets longer than five benchmark tokens.

Similar fields in one message created role confusion. For example, an existing date and a proposed date can both look valid in isolation. The model recovered 27 of 98 values where fields shared a semantic type. Partial lists also earned credit for individual members while failing the complete field.

Of 192 values in omitted fields, 191 appeared somewhere in the Saudi candidate pool. Only 34% ranked first and 89 scored below 0.01. Lowering the cutoff admitted plausible distractors and fragments. Combining evidence from two models in grouped reranking reached 64.89% F1. These inference changes helped, but candidate availability substantially overstated what a selector could recover reliably.

## 5. Synthetic dataset development

We built multilingual scenarios around the task definitions, varying slot presence, natural phrasing, list length, distractors and conversation history. V2 retains the original scenario families and split assignments. Authored replacements and span repairs changed 474 of 1,800 requests. Training contains 1,500 requests and validation contains 300. Each split has 40% English, 40% Arabic and 20% mixed-language messages, with positive and absent examples for every field definition.

Automated checks cover character offsets, conversation continuity, family isolation, duplicates and possible overlap with development. The native training conversion excludes 25 training and five validation controls that request no fields. It keeps requests where fields were requested but no value was supplied. The resulting 1,475 training and 295 validation examples contain 4,230 and 663 annotated spans respectively. Automated checks cannot establish naturalness or replace full human review, which remains incomplete.

## 6. Fine-tuning methodology

We crossed two pretrained checkpoints with two English label profiles. For example, the same `event_date` field becomes “existing event date” under Readable and “date identifying the original meeting” under Descriptive. Readable converts Arabic and Persian digits and omits history markers. Descriptive keeps the original text and marks new or updated fields when prior context exists. The profiles therefore test several changes together. Both use the Arabic V2 splitter to preserve alignment with raw message spans. It resolved 125 alignment failures per profile relative to whitespace splitting.

Each run started from its pretrained weights and updated all 287,355,159 parameters in FP32 on four CPU threads. We used AdamW with learning rate 0.00002, weight decay 0.01, 10% linear warmup followed by linear decay, gradient clipping at 1 and seed 42. Batches of two accumulated over four steps give an effective batch size of eight.

All comparisons use epoch five, after 925 optimiser steps. Group C reached its best intermediate validation score at epoch four. Its final training state supplies the controlled weights. We compared a common 0.60 threshold with thresholds selected separately on synthetic validation. The grid covered 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85 and 0.90. Ties on F1 favoured lower FPR, then higher exact match, then the larger threshold.

## 7. Final model comparison

The table shows **calibrated** development results. Rates are percentages. CPU latency is the original mean per request after warmup, in milliseconds. Hardware and load affect timing. A fresh evaluation reproduced the saved predictions for all seven baselines and both policies for all four groups, with zero inference failures.

| Group and profile | Threshold | Precision | Recall | Normalised F1 | All slots | Populated | Exact | FPR | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Saudi Readable | 0.60 | 82.28 | 78.29 | 80.24 | 87.64 | 77.28 | 61.54 | 5.72 | 45.78 |
| B · Multi Readable | 0.70 | 78.44 | 74.03 | 76.17 | 85.90 | 72.41 | 58.24 | 5.46 | 40.18 |
| C · Saudi Descriptive | 0.80 | 85.62 | 77.33 | 81.26 | 88.35 | 76.27 | 60.81 | 3.90 | 51.85 |
| D · Multi Descriptive | 0.80 | 84.48 | 75.97 | 80.00 | 87.80 | 74.44 | 60.44 | 3.64 | 47.08 |

At the **fixed 0.60 threshold**, F1 was 80.24% for A, 76.09% for B, 80.92% for C and 79.56% for D. Raising C to 0.80 prevented five false fills but cost four correct populated fields. Complete requests fell from 169 to 166.

## 8. Main conclusions

With matched input profiles, fine-tuning plus calibration improved F1 by 19.49 percentage points for Saudi Readable and 24.71 points for Multi Descriptive over their respective baselines. Switching profiles only at inference reduced fixed-threshold F1 by 2.04 to 4.70 points across the four groups.

C leads on calibrated F1 and all-slot accuracy. A recovers the most values and completes the most requests after calibration. D produces the fewest false fills. The calibrated all-slot advantage of C over D was 0.55 points, with a 95% paired bootstrap interval of −0.79 to +1.93 points across 5,000 grouped resamples. The ranking remains uncertain. At 0.60, C recovered 87 of 124 free-text values and 16 of 26 long targets. Long phrases, overlapping spans and similar semantic roles still warrant targeted review.

## 9. Limitations and next steps

These are development results. The fine-tuned models have yet to be evaluated on the held-out partition. Synthetic wording and language proportions may bias the models, and the mixed-language development sample is small. Next steps are independent annotation review, a frozen model and threshold decision, and a separately authorised held-out evaluation. Production performance remains unknown. Integration falls outside this project. Request exact match cannot estimate the share of LLM calls that can safely be removed because it does not identify which individual predictions are trustworthy.
