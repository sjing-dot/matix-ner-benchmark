"""Local Stage 3.4 reports and self-contained figures."""
from html import escape
from unittest.mock import patch

from experiments import comprehensive_error_analysis as old
from experiments.gliner_missing_capture import MODELS, OUT, settings


def doc(name,title,*paragraphs):
    (OUT/(name+".md")).write_text("\n\n".join(["# "+title,*paragraphs])+"\n",encoding="utf8")


def grid(rows,cols):
    def fmt(k,v):
        if not isinstance(v,float):
            return v
        if k in ("estimate","low","high","median_rank","per_added_fp"):
            return f"{v:.2f}"
        if k=="t" or k.startswith(("p_","correct_","wrong_","gap_","omitted_p_")):
            return f"{v:.5g}"
        return old.pct(v)
    return old.table([{k:fmt(k,v) for k,v in row.items()} for row in rows],cols)


def figure(name):
    return f"![{name.replace('_',' ')}]({name}.svg)"


def curve(name,title,xlabel,ylabel,series,xmax,ymax):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="830" height="435" viewBox="0 0 830 435" font-family="Arial,sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>']
    def text(x,y,s,size=13,anchor="start",color="#17324a"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
    text(25,32,title,21)
    text(25,64,ylabel)
    text(420,420,xlabel,15,"middle")
    for i in range(6):
        y = 364-i*55
        parts.append(f'<path d="M75 {y} H780" stroke="#d8e3ea"/>')
        text(63,y+4,f"{i*ymax/5:g}",anchor="end")
        text(75+141*i,387,f"{i*xmax/5:g}",anchor="middle")
    for j,(m,points) in enumerate(series.items()):
        color = ("#036d78","#c35228")[j]
        text(545+j*126,62,m,16,color=color)
        coords = [(75+705*x/xmax,364-275*y/ymax) for x,y in points]
        pts = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        parts.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in coords)
    (OUT/(name+".svg")).write_text("".join(parts)+"</svg>")


def charts(out):
    def heat(name,title,rows,keys,labels,headers,unit="Count",factor=1):
        with patch.object(old,"OUT",OUT):
            old.chart(name,title,labels,headers,[[None if a[k] is None else a[k]*factor for k in keys.split()]
                                                for a in rows],unit)
    misses = [a for a in out["candidate_ranks"] if a["group"]=="missing" and a["mode"]=="best"]
    dist = [a for a in out["score_distributions"] if a["group"]=="missing"]
    heat("root_causes","First loss of omitted values",[{**a,**b} for a,b in zip(misses,dist)],
         "M2 M5 competitive weak compound",MODELS,["Alignment","Pool","M6 top 5*","M6 weak","M6 + overlap"])
    curve("top_k","Correct candidate coverage in omitted fields","Rank cutoff per field","Recall (%)",
          {a["model"]:[(k,100*a[f"R{k}"]) for k in (1,2,3,5,10,20,50)] for a in misses},50,100)
    heat("scores","Omitted fields • candidate probability quantiles",dist,
         "correct_10 correct_50 correct_90 wrong_10 wrong_50 wrong_90",MODELS,
         ["Hit P10","Hit P50","Hit P90","Other P10","Other P50","Other P90"],"Basis points of probability",10000)
    for name,title,x,y,xlabel,ylabel,scale in [
        ("threshold","Recovery at a single flat threshold","t","recovered_values","Confidence cutoff","Originally omitted values recovered",1),
        ("tradeoff","Cost of increasing recall","fpr","recall","Absent fields incorrectly filled (%)","All expected values recovered (%)",100)]:
        series = {m:[(a[x]*scale,a[y]*scale) for a in out["threshold_recovery"] if a["model"]==m] for m in MODELS}
        curve(name,title,xlabel,ylabel,series,1 if scale==1 else 50,100)
    stages = [a for a in out["ceilings"] if a["mode"]=="best" and a["stage"] in ("normal_source","word","candidate")]
    with patch.object(old,"OUT",OUT):
        old.chart("survival","Value survival from source to output",MODELS,
            ["Source","Aligned","In pool","Eligible","Native","Adapter"],
            [[a["values"] for a in stages if a["model"]==m]+
             [sum(x["candidate_above"] for x in out["representability"] if x["mode"]=="best" and x["model"]==m)]+
             [x["tp"] for x in out["output_stages"] if x["model"]==m and x["mode"]=="best"] for m in MODELS],"Values")
        fields = sorted([a for a in out["slot_analysis"] if a["model"]=="Saudi" and a["populated"]],key=lambda a:-a["populated"])
        old.chart("fields","Omissions by field", [f'{a["slot"]} ({a["populated"]})' for a in fields],MODELS,
                  [[b["missing_rate"]*100 for b in out["slot_analysis"] if b["slot"]==a["slot"]] for a in fields])
        funnel = [a for a in out["recovery_funnel"] if a["stage"] in
                  ("all","representable","candidate","top10","top5","clean_recovery","oof_f1","oof_expanded_f1")]
        old.chart("funnel","Request recovery",[a["stage"] for a in funnel if a["model"]=="Saudi"],MODELS,
                  [[a["n"] for a in funnel if a["stage"]==s["stage"]] for s in funnel if s["model"]=="Saudi"],"Requests")
    lang = out["language_analysis"]
    heat("languages","First observed loss by language",lang,"omitted_n omitted_M2 omitted_M5 omitted_M6 omitted_M8 omitted_M11",
         [a["model"]+" / "+a["language"] for a in lang],["Omitted","Alignment","Pool","Cutoff","Overlap","Adapter"])
    rows = [a for a in out["practical_recovery"] if a["scenario"] in ("base","oof_f1","oof_expanded_f1","oof_f1_5")]
    heat("models","Frozen configurations", [a for a in rows if a["scenario"]=="base"],
         "precision recall f1 em populated_accuracy fpr",MODELS,["Precision","Recall","F1","Exact","Populated","FPR"],"%",100)
    comparisons = rows+[a for a in out["oracle_metrics"] if a["oracle"] in ("O1","O2_5","O7","O8")]
    heat("oracle","Recovery and oracle ceilings",comparisons,"recovered_values recovered_fields complete",
         [a["model"]+" / "+a.get("scenario",a.get("oracle")) for a in comparisons],["Values +","Fields +","Exact total"])


def examples(out):
    blocks = ["Local development messages only. Word and character intervals are half-open. Word entries pair the native token with its character bounds. Subword starts index the complete schema and message sequence. The lower-cutoff comparison uses flat resolution at 0.10. No adapter rejection example exists."]
    suggestions = {"M2":"Review clitic-aware boundary alignment while preserving the original text.",
                   "M5":"Check proposal retention with the same wording and a larger verified pool in a future study.",
                   "M8":"Compare allow with flat and audit extra overlapping values.",
                   "ranking":"Investigate role-aware reranking with abstention.",
                   "new FP":"Retain absent-field controls when reducing the cutoff.",
                   "near cutoff":"Test a calibrated cutoff and track new false positives."}
    for a in out["examples"]:
        key,x = a["case"],a["trace"]
        if key=="M6":
            continue
        info = (f'{x["stage"]} • {x["detail"]}. Source intervals {x["positions"]}, aligned word options {x["options"]}, '
                f'subword ranges {x["subword_ranges"]}. Secondary flags {x["secondary"]}.' if x else
                "Gold marks this field absent. Lowering the threshold introduces an incorrect fill.")
        candidates = [{**h,"prob":f'{h["prob"]:.7g}',"logit":f'{h["logit"]:.6g}'} for h in a["candidates"]]
        blocks.extend([f'## {a["model"]} · {key} · {a["language"]} · {a["id"]}',
            "> "+escape(a["message"]).replace("\n","\n> "),
            f'Agent {a["agent"]} · task {a["task"]} · slot {a["slot"]} · type {escape(a["type"])} · native label {a["label"]} · cutoff {a["threshold"]}.',
            f'Expected {old.js(a["expected"])}. Final field {old.js(a["original"].get(a["slot"]))}. {info}',
            f'Words {old.js(a["words"])}. Subword starts {a["subword_starts"]}.',
            old.table(candidates,"rank text words chars logit prob correct decision"),
            f'Frozen output {old.js(a["original"])}. Lower cutoff output {old.js(a["low"])}. Adapter rejections {a["adapter_rejections"]}.',
            suggestions.get(key,"Audit competitive spans against similar absent fields." if key=="M6 competitive" else
                            "Supervise exact boundaries and competing roles. Lowering the cutoff alone can add distractors.")])
    doc("representative_examples","Local traces from real development requests",*blocks)


def render(out):
    charts(out)
    examples(out)
    manifest = old.read(OUT/"configuration_manifest.json")
    def subset(name,**filters):
        return [x for x in out[name] if all(x[k] in choice.split() for k,choice in filters.items())]
    def view(name,cols,**filters):
        return grid(subset(name,**filters),cols)
    def ci(scenarios,metrics,models):
        return grid([x for x in out["intervals"] if x["scenario"] in scenarios.split()
                     and x["metric"] in metrics.split() and x["model"] in models.split("|")],
                    "model scenario metric estimate low high")
    def intervals(scenarios,metrics):
        return ci(scenarios,metrics,"Saudi|Multi")
    main = "model scenario tp fp fn precision recall f1 populated_accuracy em nonempty_em fpr"
    costs = "model scenario recovered_fields recovered_values new_fp lost_tp gained lost net fpr"
    baseline = view("practical_recovery",main,scenario="base low baseline")
    doc("model_internals","What actually runs",
        "Both pinned local checkpoints load through gliner2/auto.py AutoExtractor.from_pretrained into gliner2.models.boundary.engine.BoundaryExtractor. The installed version is "+manifest["packages"]["gliner2"]+". Both use the shared boundary head. Checkpoint config.json and runtime settings agree on the active route.",
        old.table([dict(model=m,checkpoint=manifest[m]["checkpoint"],revision=manifest[m]["revision"]) for m in MODELS],"model checkpoint revision"),
        old.table([dict(model=m,run=k,**cfg) for m in MODELS for k,cfg in manifest[m]["configs"].items()],
                  "model run extraction_mode labels language preprocessing context threshold overlap_policy"),
        "Best, low and baseline are frozen. Wording and entity are controlled probes. English labels carry the description directly. None attaches an extra field description. The conservative settings also change digit preprocessing for Saudi and context for Multi. Baseline is the historical simple-label reference.",
        baseline,
        """## Source map

1. models/base.py defines NERInput and the output contract. models/gliner2.py GLiNER2Model.predict calls schema_fields and experiments/labels.py translate, then models/text_offsets.py preprocess and models/context.py prepare. Saudi converts digits length-preservingly. Multi uses new or updated prefixes on applicable requests. Neither primary route inserts historical text.
2. GLiNER2Model.extract uses create_schema, structure("request") and field with dtype list, or extract_entities with the same ordered labels in the entity probe. gliner2/inference/runtime.py ExtractorRuntimeMixin.extract, extract_entities and batch_extract use the inference collator in training/trainer.py. No training routine runs.
3. processor.py SchemaTransformer._transform_record, _normalize_text and _format_input_with_mapping combine schema markers, a separator and text. processing/word_splitter.py WhitespaceTokenSplitter uses regex tokens with original offsets, including combining marks, hyphens, URLs and punctuation. Boundary routing uses the first subword of each word and the query markers. See schema, markers, tokens and word_indices in each capture.
4. models/boundary/model.py _encode_core and BoundaryHead.forward consume contextual word and query states. The head calculates query-conditioned start, end and inside evidence. models/boundary/pool.py DocumentCandidatePool.forward builds the shared list. SharedPoolScorer.forward combines endpoint, content, length, proposal and query interaction features with boundary evidence. Boundary and pair dimensions are both 128, content dimension 64. Training budget fields and the alternative start_top_k of 24 do not control this shared inference pool.
5. models/boundary/engine.py _extract_from_batch sets per-query thresholds. Pair probability is sigmoid(pair_logit / 1.0). models/boundary/model.py _group_scored_candidates applies float32 probability >= cutoff. The count and null heads expose log rates and logits. Their effects depend on decoding mode.
6. engine.py _resolve_spans calls inference/overlap.py resolve_overlaps. _decode_legacy_structures groups the surviving spans under request. The configuration enables record support, but record_specs is empty. _decode_records, event queries, relation and classification branches do not choose these values. _decode_entities adds a null gate. No independent multi-label toggle or maximum final entity count applies.
7. GLiNER2Model.predict maps native labels, validates text and confidence, restores original coordinates and emits source slices. evaluation/metrics.py score_sample and aggregate_metrics determine the final metrics. Full settings and package versions are in configuration_manifest.json.""")
    doc("inference_pipeline","Path of a value through both checkpoints",
        """~~~text
Request + ordered slot types + archived context prefixes
                         |
             preprocess + schema labels
                         |
      schema markers + text words + subwords
                         |
       shared encoder and routed query states
                         |
        boundary logits and inside features
                         |
     document endpoint shortlist (32 x 32)
                         |
          shared pool (at most 192 spans)
                         |
    per-query pair logits -> sigmoid -> cutoff
                         |                 ^
                         |          optional count additions
                         |
             independent span resolution
                  /                   \\
      request list fields          entity output
      no presence gate             null > 0.5 veto
                  \\                   /
            native spans + source offsets
                         |
      grounding -> mapping -> deduplication
                         |
         original normalised benchmark scorer
~~~""",
        "The branch diagram shows the logical gates. An entity veto can skip resolution for its label. Only the request branch is active in the primary runs. A value counts as eligible when any matching interval clears the cutoff.",
        figure("survival"))
    doc("instrumentation","Read-only capture and reproducibility",
        "Run from the repository root in the existing benchmark environment. The first command refreshes only this diagnostic directory using local files. The second replays the saved scores without loading weights.",
        "~~~sh\npython -B -m experiments.gliner_missing_capture\npython -B -m experiments.gliner_missing_analysis\n~~~",
        "Four CPU threads, FP32, single-request batches, evaluation mode, seed 42 and local-only loading. Frozen checks ran before diagnostic calls for each checkpoint. All 1,638 predictions across six configurations matched. Both strict and normalised aggregates agreed. Maximum observed difference for retained confidences was zero, with an absolute acceptance tolerance of 1e-5. Loader compatibility warnings had no observed effect on these outputs.",
        "Development inputs come from archived context, schema and gold via comprehensive_error_analysis.development. Only the development keys and the corresponding leading metadata block were used. Multi aware labels were restored inside a scoped schema_fields replacement using the exact archived ordered prefix per slot. No earlier values were fabricated. Per-request mappings were checked against mapping-v1.json and native traces. There is no separate check of reconstructing prefix membership from unarchived history.",
        "gliner_missing_capture.instrument wraps _encode_core for routing metadata and attaches temporary forward hooks to boundary_head and shared_pool_builder. It clears state and removes hooks on exit. The primary instrumented calls matched all 546 archived outputs and kept scores. All three instrumented routes matched offline decoding at their actual cutoffs. The native scalar and per-field probes each matched 18 cases per checkpoint. The count probe used a temporary settings replacement and full native calls.",
        "Independent native validation covered three requests per language plus a long message at 14 flat thresholds and three alternative overlap policies at 0.01. All 170 comparisons per model passed. Validation of the remaining combinations uses the inspected native resolver and the threshold-independent forward computation. Pre-filter logits have no historical reference.",
        "Each best, entity and wording JSONL stores tokens, query routing, endpoints, proposals where returned, indices, start/end logits, pair logits, probabilities, null and log-rate signals. Candidate diagnostics join these to original character slices and decisions. Empty schemas bypass the model. No dense hidden states, scores for spans outside the pool, causal explanations of learned scores or independent structured presence classifier are available.",
        "SHA-256 snapshots cover installed GLiNER2 Python sources, benchmark modules, frozen development assets and Stage 3.3 files. All checks passed. Tests ran with restricted file access and offline mode. 148 applicable tests passed, including 15 Stage 3.4 regressions. Fourteen exclusions cover three FullDatasetTests, all_schemas, GLiNER2 persistence and frozen_ids, Saudi save_and_partition, five Stanza NativeTests, UIE live_worker and XLM-R live_offsets. They require mixed or held-out data or other live model resources.")
    doc("representability","Ceilings before learned selection",
        "Each row counts supported values out of 516, complete populated fields out of 493 and complete requests out of 273. Structural ceilings assume perfect rejection of extras, including on 19 empty requests. The recovered row uses the actual scorer with all errors.",
        view("ceilings","model stage values value_rate slots slot_rate requests request_rate",mode="best"),
        "Literal matching uses the original message. For nonliteral targets all trimmed intervals were checked with the original normaliser. The word audit independently enumerates every word pair and tests the original surface. A complete field requires an ordered disjoint witness for all members. Overlaps across fields are permitted. Three targets require normalisation. One Arabic priority value begins inside a word with an attached conjunction. That same value is unavailable to both models.",
        "The processor can append a terminal period and clip its end back to source length. The resulting empty interval cannot supply an answer. Word spans use [i,j) and characters use [start[i],end[j−1]). Subword ranges in representability.csv index the joint sequence. A boundary inside a word remains inaccessible even if a subword begins there.",
        "Primary maxima were 78 words and 154 Saudi or 178 Multi joint tokens against max_len 4096. Routing and final text offsets were intact. No truncation, span-width restriction or list cap was active. The pool budget operates after these structural tests. Native representability here means a legal interval before learned pruning.")
    doc("candidate_generation","Which spans reach pair scoring?",
        "DocumentCandidatePool takes maxima across active queries. proposal.py select_top_boundaries retains up to 32 starts and 32 ends. Only end > start is legal. The proposal combines endpoint compatibility with marginal evidence. The pool reserves up to eight proposals per query and fills the remaining positions with unique document proposals, up to 192. Every field then scores the same intervals separately.",
        view("modes","model mode volume available rank1 null_gated tp fp fn"),
        "Volume counts field–span pairs including terminal padding-like empty slices. Usable volume appears separately in candidate_scores.csv. Raw proposal sets have no committed output precision or exact match. A shared interval can score very differently across roles.",
        "Saudi loses no aligned answer before scoring. Multi loses three members of a single English figures field. Both endpoints survived for those pairs, but the bounded pool omitted the combinations. Alternate wording makes the missing pairs available. The observed pool is conditional on the whole encoded schema.",
        figure("root_causes"),
        "M6 top 5* means rank at most five, probability at least 0.01 and survival under flat replay at a matching cutoff. Weak survivors fail at least one of those criteria. Compound cases remain suppressed at all tested matching cutoffs. This split describes competition and score, without asserting that an individual choice is deployable.",
        view("score_distributions","model group fields values competitive weak compound low crossing flat_hits null_high zero_count",group="missing"),
        "Low and flat_hits were audited for complete omissions only. Crossing uses counterfactual thresholds down to the actual matching probabilities. Flat_hits counts the union over the specified flat grid. Null and count summaries here are per value. No primary count or presence veto occurs.",
        view("failure_attribution","model unit stage count total share",stage="M2 M5 M6 M8"),
        "A slot takes its earliest documented loss across members. Each value takes one primary stage. A higher-scoring wrong span, a sibling hit and a related surface are secondary evidence. M4, M12 and M13 cannot be inferred causally from those similarities. All 14 categories including zeros are in failure_attribution.csv.")


    cohorts = "all missing incorrect partial_fn all_fn free structured en ar mixed shared multi list long missing/free missing/structured missing/long missing/shared"
    doc("candidate_ranking","How far down the list is the answer?",
        "Each query ranks the document pool independently by descending sigmoid probability with start and end tie breaks. Rank includes clipped empty proposals. Each value uses its best normalised witness. Missing proposals contribute zero to recall and reciprocal rank. Medians and probability gaps condition on availability. Incorrect denotes all values in nonempty incorrect fields. Partial_fn isolates unmatched members with a correct sibling in that field.",
        figure("top_k"),
        view("candidate_ranks","model group n available R1 R2 R3 R5 R10 R20 R50 mrr median_rank",mode="best",group=cohorts),
        "There were 239 and 265 missed members in total. Of these, 192 and 202 came from complete omissions, 3 and 2 from partially matched lists and 44 and 61 from other incorrect nonempty fields. All partial list misses reached pair scoring and fell below cutoff. Related shorter or longer output surfaces were present for 32 and 48 false negatives. The substring check cannot establish the intended boundary.",
        "## Score separation",
        "Gaps subtract the active cutoff or the highest valid incorrect probability from the best correct probability. The second table counts all valid proposals against every gold member of their own populated field. Matching variants contribute separately to these proposal quantiles.",
        view("candidate_ranks","model group n top1_below beyond50 structural wrong_higher p_10 p_50 p_90 gap_threshold_50 gap_wrong_50",mode="best",group=cohorts),
        figure("scores"),
        view("score_distributions","model group correct_n correct_10 correct_50 correct_90 wrong_n wrong_10 wrong_50 wrong_90",group=cohorts),
        "## Whole-list coverage",
        "Cells show fields with every required member in the first K results. Declared covers every list field with gold, multi restricts to at least two answers. Exact includes any penalty for surplus answers.",
        view("list_coverage","model mode group n R1 R2 R3 R5 R10 R20 R50 available exact"))
    doc("threshold_analysis","What changes when the cutoff moves?",
        "The cutoff enters after proposal generation, ranking scores and count prediction. Replaying threshold eligibility before native resolution allows earlier spans to be displaced. This matters when several shorter spans compete with one long interval. Flat recovery counts at 0.01 are 72 and 80, while the unions across all 14 thresholds are 72 and 82. At least one cutoff makes 53 and 61 previously empty fields exact. Different fields may require incompatible cutoffs.",
        figure("threshold"),figure("tradeoff"),
        view("threshold_recovery","model t precision recall f1 em nonempty_em populated_accuracy fpr"),
        "Restored fields must be exact. Recovered values are individual hits in previously omitted fields. New FP counts additional unmatched literal values by field with multiplicity. Lost TP measures formerly matched gold members. Gained and lost count exact requests. Net is their difference out of 273. A dash marks an undefined ratio.",
        view("threshold_recovery","model t recovered_fields recovered_values all_fn_recovered new_fp per_added_fp lost_tp lost_fields gained lost net"),
        "## Apparent frontier under 5% absent FPR",
        "Every distinct flat float32 decision point down to 0.01 plus the endpoint at 1 was scored, 9,454 for Saudi and 4,449 for Multi. The table optimises each objective separately on development. The 769 absent fields permit at most 38 false fills under the strict cap. Values below 0.01 already encounter excessive false fills on this path. See practical_recovery.md for fold-selected results.",
        view("apparent_frontier","model objective t recall f1 em fpr recovered_values"),
        "Paired group bootstrap estimates in percent and changes in percentage points at a fixed low cutoff.",
        intervals("threshold_0.1","recovered delta_em delta_fpr"))
    doc("decoding_analysis","Effects of native decoding choices",
        "All policies use independent field queries. Flat maximises total nonoverlapping probability within a label. Nested admits containment. Allow keeps distinct overlapping spans. Longest drops contained spans. No switch forces one role per source word. A scalar probe keeps the first surviving span per field. This also restricts true lists, so it tests a deliberately narrower output contract.",
        grid([x for x in out["decoding_recovery"] if x["t"]==settings(x["model"])["best"].threshold],
             "model policy t tp fp fn f1 em fpr recovered_values lost_tp"),
        "The native count probe temporarily enabled adaptive_threshold. It can add top-ranked proposals toward the rounded exponential count when threshold hits fall short. It never imposes a hard upper limit on frozen extraction. It recovered 7 and 11 omitted values with 48 and 63 new false positives. No frozen omission can be attributed to a count restriction.",
        view("practical_recovery",costs,scenario="count entity wording"),
        "The full policy by threshold grid is in decoding_recovery.csv. Expanded candidates and individual policy results are in expanded_grid.csv. Independent validation details are in instrumentation.md.",
        intervals("allow count","recovered delta_em delta_fpr"))
    doc("overlap_analysis","What suppression can explain",
        "A fully omitted field contains no surviving output to block a correct eligible span. Across all false negatives, only one Saudi and two Multi values cleared the cutoff and were suppressed. All three return under allow. Switching to allow adds two and ten false positives and solves no additional complete request. At a lower cutoff 91 and 87 further omitted targets face interval competition at their own score.",
        "The 16 archived flat-tagging conflicts contain 50 targets. Allow leaves 12 Saudi and 13 Multi hits and zero complete requests for either checkpoint. These encoders can use an interval in more than one field. Cross-field suppression cannot explain these failures.",
        "Counts cover full turns in overlapping subsets. Multi means any multivalue field, long means any answer with more than five benchmark tokens, people and locations require multiple targets of those kinds, dates includes temporal types and identical requires a repeated literal across roles.",
        view("overlap_subsets","model subset policy n tp fp fn complete recovered_values lost_tp",policy="flat allow"))
    doc("adapter_analysis","From native output to benchmark values",figure("survival"),
        "The first stage is a pool of 76,756 scored field–span pairs per model. It covers 515 and 512 of 516 targets. Of these, 278 and 253 clear threshold and 277 and 251 reach the final native output.",
        "Native comparison maps labels to business keys, orders offsets and restores the original source digits for a common representation before deduplication. Exact and wrong count populated fields, missing counts entirely empty populated fields and extra counts absent fields filled. Value FP includes errors on populated fields.",
        view("output_stages","model mode stage tp fp fn exact wrong missing extra precision recall f1 em"),
        "Every primary requested field was checked, including absent ones. No lost correct spans, changed outputs or ungrounded results were observed. Counts attributable to invalid offsets, grounding, history, type filtering, duplicates, field mapping, list conversion, overlap and other adapter steps are all zero. adapter_losses.csv retains all 2,524 comparisons including zeros. The adapter validates source intervals and finite confidence. It does not run a second overlap or business type classifier. No defect or patch is indicated.")
    doc("structured_vs_entity","Same labels, different native routes",
        "Entity uses identical label strings, thresholds, context and preprocessing for each primary comparison. Schema markers, query conditioning, proposal scores and null handling can all change. Entity abstains when sigmoid(null_logit) exceeds 0.5. Bypassing that gate in replay restores 7 and 9 eligible hits. The primary request path never consults it.",
        view("modes","model mode available rank1 null_gated role_hits tp fp fn missing f1 em fpr"),
        "Changing modes altered 92 Saudi and 151 Multi fields. Entity offers two more pool hits on Multi and improves its free-text and multivalue hit counts. It raises false positives enough to erase the F1 benefit. Saudi structured leads on free text, multiple values and same-type fields. A role hit flags a missed target returned in a sibling field. That sibling can itself be legitimate.",
        view("mode_groups","model mode group n candidates top5 hits roles"),
        "The wording control swaps readable and descriptive labels with all other best settings fixed. It changes 136 Saudi and 151 Multi outputs, recovers 23 and 11 omitted values and loses 26 and 44 previous hits. This tests existing phrasing only. The large sibling and free-text gaps warrant explicit role supervision. Adding more business context remains untested.")
    doc("language_analysis","Alignment and scoring by message language",
        "Language is assigned to the message. Support differs substantially, especially for the 20 mixed turns. Missing counts fields. Omitted counts refer to individual values in those fields. Role flags allow legitimate duplicate roles.",
        figure("languages"),
        view("language_analysis","model language requests populated missing values aligned candidate omitted_n omitted_available omitted_R1 omitted_R5 omitted_p_50 omitted_role_hits missed_long missed_free"),
        "Median omitted probabilities are lower on Arabic than English for both models. Only one Arabic boundary is impossible. A possible attached prefix is a literal beginning one to three Arabic prefix letters inside a native word. This includes possible conjunctions and prepositions and is a screening heuristic. Other occurrences may align. The word audit compares every target against the same text before and after imposing the native boundaries.",
        "The prefix screen identifies 19 targets per model, of which 18 have a valid word representation. The following cohorts overlap. Digits, punctuation, script and diacritic flags describe the original message, while date_time is a target type. Saudi digit preprocessing retains original coordinates. A comparison between different models cannot isolate a digit-normalisation effect. No additional preprocessing was introduced.",
        view("candidate_ranks","model group n available structural R5 p_50 M6 M8 M11 role_hits",mode="best",
             group="ar en mixed arabic_digits western_digits arabic_punctuation diacritics mixed_scripts possible_clitic date_time"))
    doc("field_analysis","Business fields with support and failure rates",
        "The clearest difference is between long answers and conventional entities. Neither model gets any of 26 answers over five benchmark tokens. Both rank all 21 query targets in the first five but omit 19 and 21. Title has 32 and 23 omissions out of 34. Investigate abstention and reranking for query, title and place. Exact boundaries need targeted supervision for content, text, recurrence and person_role. Content is missing in all ten cases despite very different ranks. The five focus and five person_role examples are too few for stable individual estimates.",
        "Conventional dates have 4 and 8 omissions in 54 fields, and person has 0 and 2 in 22. City and time show strong top-five coverage. Review Multi figures proposals before calibration. There is no field-level evidence for adapter changes. Treat all fields with fewer than ten observations as case studies.",
        figure("fields"),
        "Populated and missing count fields. Availability, ranking, structural losses and the median best probability use values. Cutoff, decode and adapter rates divide primary counts by omitted fields. Cutoff includes compound cases. cutoff_only requires every member to survive its own crossing, potentially at different cutoffs. A dash indicates no support.",
        view("slot_analysis","model slot populated missing missing_rate n available R1 R5 p_50 structural cutoff_only threshold_rate decoding_rate adapter_rate unresolved"))


    doc("oracle_analysis","Ground-truth diagnostics only",
        "All rows use privileged knowledge. They are overlapping counterfactuals and cannot be summed or used as production estimates. The pool is fixed to each primary capture. Candidate oracles preserve complete source spans. They retain matched output, use one-to-one normalised matching and replace fields gaining hits with just the witnessed correct values. This can also remove errors within an improved field. Unrelated false positives remain.",
        """* O1 admits only subthreshold matches surviving native flat replay at a matching probability. This permits separate cutoffs per witness and discards extra predictions using gold. A single deployed threshold has different costs.
* O2 chooses a gold match among the first 1, 3, 5 or 10 candidates. It relaxes threshold and suppression. O7 uses the entire pool. These operate on all missing members, including wrong nonempty answers. They can therefore solve more turns than O8.
* O3 restores verified above-threshold overlap losses. O4 and O5 leave outputs unchanged because the primary runs have no observed cardinality or adapter losses.
* O6 moves unmatched output strings with a unique other gold destination and retains matched values in improved fields. It can remove redundant wrong-role predictions even if the destination already has a hit. It uses original output spans without fragmenting them.
* O8 directly fills only completely omitted fields from gold. It can add unavailable targets and leaves incorrect nonempty fields and absent errors untouched. It reproduces Stage 3.3.
* Absence perfectly removes absent-field predictions. Presence also forces the best usable candidate into each omitted field. Both require gold occupancy.""",
        figure("oracle"),
        view("oracle_metrics","model oracle all_fn_recovered recovered_values recovered_fields tp fn fp exact gained lost"),
        view("oracle_metrics","model oracle f1 recall slot_accuracy populated_accuracy em nonempty_em fpr"),
        "O7 leaves one and four missing values. Its exact request score still reflects other errors. O8 adds 81 and 88 complete requests. O1 and O3 intervals reflect resampling of fixed diagnostic rules.",
        intervals("O1 O3 O7 O8","recovered delta_em"))
    doc("practical_recovery","What can be recovered without training?",
        "The primary search covers 14 native cutoffs crossed with flat, nested, allow and longest. A secondary search adds 196 flat pairs for text/title versus remaining semantic types, plus the matched entity, alternate wording and count probes at their frozen cutoffs. Each strategy uses only query metadata and model outputs at prediction time.",
        "The five archived group folds partition 218 conversations. Each outer iteration excludes one fold from every selection decision. Within the other four, each policy tunes its cutoff on three folds and predicts the fourth. Pooled inner validation chooses the policy. Its cutoff is refit on all four training folds before evaluating the untouched outer fold. The fixed probes have a single choice. The strict cap is checked in each tuning or selection sample. Ties prefer fewer absent errors, then more hits, then grid order. No feasible choice triggers abstain-all.",
        "The objectives are unrestricted F1 or F1, recall and request exact match subject to FPR < 5%. Each pooled result covers all 273 development requests exactly once. selection.csv records all masks and choices. The underlying best configurations were selected previously on this development set, so this comparison estimates additional tuning conditional on those choices. It cannot provide an independent final test estimate.",
        view("practical_recovery",main,scenario="base low oof_f1 oof_f1_5 oof_recall_5 oof_em_5 oof_expanded_f1 oof_expanded_f1_5 oof_expanded_recall_5 oof_expanded_em_5"),
        view("practical_recovery",costs,scenario="base low oof_f1 oof_f1_5 oof_recall_5 oof_em_5 oof_expanded_f1 oof_expanded_f1_5 oof_expanded_recall_5 oof_expanded_em_5"),
        "The wider unrestricted search recovers 4/186 and 13/197 fields, or 6/192 and 14/202 values. It loses 15 and 17 previously correct values. Complete requests fall by 9 and 6. Every capped search recovers zero original omissions. Compared with the frozen conservative configuration, capped F1 improves by 0.25 and 0.24 percentage points. Its FPR is lower for Saudi and higher for Multi.",
        "## Where the remaining losses sit",
        "This partition counts matched members first. The next column counts still-missed values that a perfect selector could recover from the original pool. Outside_pool counts remaining members requiring a different candidate set or representation. These are conditional ceilings. Some could also be recovered by costlier practical policies.",
        view("recovery_partition","model objective subset total oof_hits remaining_in_pool outside_pool",objective="f1 expanded_f1 f1_5"),
        "The separate frozen low-FPR Multi reference happens to restore one omitted value while dropping 54 previous hits. Its context policy also differs. The zero cap result applies to the nested strategies. The best observed configuration should never be selected by inspecting pooled validation results.",
        "## Uncertainty",
        "Paired percentile 95% intervals use 5,000 draws of whole conversation groups with replacement, seed 42. The same group weights apply to both models and all scenarios. Estimates are percentages, differences are percentage points. Recovered refers to values in completely omitted fields. The bootstrap conditions on fitted out-of-fold outputs and does not repeat selection. A zero-width interval for a zero observed event gives no bound on unseen cases.",
        intervals("base oof_f1 oof_f1_5 oof_expanded_f1","f1 em fpr missing recovered delta_f1 delta_em delta_fpr"),
        "## Paired Saudi minus Multi",
        ci("base missing all","candidate top5 f1 em missing fpr","Saudi minus Multi"),
        "The comparison of omitted candidates uses different model-specific denominators on paired requests. Full intervals, including all threshold and decoding probes, are in intervals.csv.")
    doc("recoverable_requests","Tracing the Stage 3.3 recovery cohorts",
        "Every cohort ID matches the earlier request error ledger. The first five tests are nested. Later tests are independent of rank. All fractions use the original cohort sizes. Recovering all missing fields can introduce a new error on another field. Clean requires exact match of the entire request.",
        figure("funnel"),
        view("recovery_funnel","model stage n total fraction"),
        "Any_recovery means at least one of 56 grid configurations restores the omitted fields. Clean_flat uses only the 14 flat cutoffs. Clean_recovery admits any of the 56. Any_flat extends the flat search to every recorded decision boundary at or above 0.01. Expanded_clean also permits split and fixed probes on the expanded grid. Under-cap variants test each setting's full development FPR. These are per-request hindsight results. A single setting need not solve the same requests.",
        "The core out-of-fold F1 strategy leaves 81 and 88 cases unresolved. The expanded one leaves 81 and 83. No capped out-of-fold choice solves a cohort case. The three Multi pool-pruned values occur outside its cohort. The detailed CSV includes each ID, required corrections, candidate evidence, solutions and selection outcomes. Training signals are hypotheses.",
        view("recoverable_requests","model id needed fields representable candidate top10 top5 clean_recovery clean_under_cap oof_expanded_f1 training_signal"))
    doc("recommendations","Recommended next experiments in priority order",
        """1. **Business-supervised GLiNER adaptation.** High expected benefit and medium to high effort. Acquire independent labelled examples including near-miss roles, explicit absent fields, corrections, Arabic prefixes and complete free-text boundaries. Both models miss every long answer. Measure recall, request accuracy and FPR jointly. The evidence supports testing supervision but cannot prove training is necessary.
2. **Top-five reranking with abstention.** Medium to high potential at moderate effort. Query and title are strong targets. Use hard negatives from neighbouring roles and absent slots. Compare against a presence-only control. Gold reranking is an upper bound. Confirm improvements on untouched groups before adoption.
3. **Dedicated schema-conditioned slot filling.** Potentially substantial benefit for long content, broad roles and instructions, with high implementation and evaluation cost. Prioritise if supervised boundary extraction still fails these cohorts. Compare at equal absence risk.
4. **Narrow decoding and schema checks.** Low effort and limited measured aggregate upside. Check the single clitic case and the Multi figures pool. Keep existing safeguards. Global threshold reduction, overlap changes and forced count guidance have weak evidence as general fixes.""",
        "These are proposed studies only. Development data should remain evaluation material. Neither the restoration ceilings nor the training recommendations authorise a new experiment.")
    doc("executive_summary","Stage 3.4 · Why populated fields disappear",
        "**The correct text usually reaches the scorer. The score rarely distinguishes it well enough to return it safely.** All paired figures below use Saudi then Multi. Unless stated otherwise, a missed value is a member of a completely omitted field.",
        figure("models"),
        """1. **Saudi.** It omitted 186 of 493 populated fields. Of 192 member values, 191 scored below 0.65. The median best matching probability was 0.0132. One Arabic boundary was inaccessible.
2. **Multi.** It omitted 197 fields containing 202 values. Of these, 198 scored below 0.60 with median best probability 0.0205. Three figures targets fell out of the pool and one Arabic boundary was inaccessible.
3. **Candidate availability.** 191/192 (99.48%) and 198/202 (98.02%). Across all false negatives the counts were 238/239 and 261/265, including 3 and 2 missing members of partially matched lists.
4. **Rank.** Top 1/3/5/10 coverage was 34.38%, 58.85%, 70.31%, 79.17% for Saudi and 39.60%, 64.36%, 74.75%, 86.63% for Multi.
5. **Threshold.** First verified loss was eligibility for 185 and 195 fields. Of their 191 and 198 scored missing values, 100 and 111 survive flat replay at a matching score, including 72 and 82 with rank ≤5 and probability ≥0.01. The other 91 and 87 also encounter competition. In total 89 and 81 are below 0.01. A low score alone does not establish practical recovery.
6. **Ranking.** Zero direct final top-K losses. A wrong span outranked the correct one for 122 and 117 omitted values. Earlier pool pruning removed 0 and 3.
7. **Overlap.** Zero direct whole-field omissions. Among all false negatives, 1 and 2 eligible values were suppressed.
8. **Cardinality.** Zero direct primary losses. Count guidance added 7 and 11 hits from omissions but 48 and 63 new false positives.
9. **Structured decoding.** Zero verified reconstruction losses. Entity abstention separately blocked 7 and 9 eligible correct values.
10. **Adapter.** Zero losses across 2,524 field comparisons.
11. **Structural limits.** One unaligned Arabic target per checkpoint. No verified truncation or width failures.
12. **Unexplained.** Zero unlocated first losses. The underlying reason for each weak learned score, and how many require training, remain unidentified.
13. **Practical recovery.** Nested grouped threshold and overlap selection recovered 0% on both models. Adding field-type cutoffs, wording, entity and count probes recovered 3.13% and 6.93% of missed values with 27 and 55 new false positives. F1 fell to 58.98% and 54.18%. The primary pools still contained 185 and 184 unrecovered targets. No tested selection improved both recovery and overall quality.
14. **Under 5% FPR.** Pooled constrained F1 selection gave FPR 4.16% and 4.55%, F1 58.17% and 51.20%, request accuracy 28.94% and 21.98%. Neither restored an omission. The FPR intervals extend to 5.80% and 6.46%, so the cap is uncertain. The best apparent flat F1 under the cap was 59.42% and 53.24%, measured in sample.
15. **Complete requests.** Of 81 and 88 gold-restorable requests, 80 and 88 have every candidate. Per-request hindsight over the 56 settings solves 18 and 20. Core selection solved zero. Expanded unrestricted selection solved 0 and 5, capped selection zero. Gold restoration alone reaches 63.00% and 60.44% exact match.
16. **Presence.** Perfect absent rejection alone adds 13 and 15 complete requests. Forcing a top candidate with perfect occupancy raises exact match to 52.38% and 50.92% but adds 120 and 117 wrong values. This supports a controlled presence experiment. No measured classifier benefit follows from perfect occupancy.
17. **Reranking.** Worth testing. Gold top-five selection recovers 135 and 151 omitted values. It also fixes some nonempty fields, adding 69 and 100 complete requests overall.
18. **Schema information.** Wording changes recover 23 and 11 omitted values but lose 26 and 44 old hits. Additional task information may help. Existing controls give no evidence for a large net gain from phrasing alone.
19. **Supervision.** Neither primary model recovers any of 26 long values. Only 15 and 20 of 124 free-text targets match. Weak boundaries, ambiguous roles and absent-field distractors are priority supervision cases.
20. **Next experiment.** Prioritise supervised GLiNER adaptation, then reranking with abstention, dedicated schema-conditioned extraction and finally narrow decoding changes. No new stage has started.""",
        "All findings use the original 273 development requests. The practical estimates are conditional on previously selected configurations. Gold interventions are theoretical diagnostics. See [the full report](report.md) for the evidence and limitations.")
    sections = ["executive_summary","model_internals","inference_pipeline","instrumentation","representability",
                "candidate_generation","candidate_ranking","threshold_analysis","decoding_analysis","overlap_analysis",
                "adapter_analysis","structured_vs_entity","language_analysis","field_analysis","oracle_analysis",
                "practical_recovery","recoverable_requests","representative_examples","recommendations"]
    doc("report","Stage 3.4 · Missing extraction in two GLiNER2 checkpoints",
        "Read the [executive summary](executive_summary.md) first. The principal limitation is scoring and selection under false-fill risk. Observing an answer in the shared pool supplies no rule for choosing it in production.",
        "Development only · 273 requests · 218 conversation groups · 254 nonempty requests · 1,262 requested fields · 493 populated · 769 absent · 516 expected values. No held-out examples, reference changes, training, additional weights or external inference were used.",
        baseline,figure("survival"),
        "The report uses the original normalised one-to-one scorer. F1 is micro-averaged over values. EM requires an exact complete request. Absent FPR counts filled absent fields divided by 769. Missing slots are empty populated fields. Missing values include all false negatives. Questions about whole omissions use the missing status only.",
        "## Reading guide","\n".join(f"- [{s.replace('_',' ').capitalize()}]({s}.md)" for s in sections),
        "## Audit trail",
        "Join local records by model, dataset-qualified ID, slot and zero-based member index. The best capture holds the raw scores and labels. candidate_diagnostics.jsonl records ranked interval decisions. request_traces.jsonl contains the exact request and native output. representability.csv spans all three instrumented modes. missing_slots.csv and missing_values.csv reconcile to the Stage 3.3 ledger. See failure_attribution.csv for the exclusive counts.",
        "Use selection.csv and out_of_fold_predictions.jsonl to audit the conditional cross-validation estimates. intervals.csv contains paired bootstrap results. decision_boundaries.csv records the dense flat sweep. Configuration identities, verification evidence and hashes are in configuration_manifest.json and protected.json. All outputs are private local diagnostics excluded from Git.")

