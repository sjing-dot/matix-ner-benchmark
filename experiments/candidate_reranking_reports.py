"""Self-contained local Markdown reports and SVG charts."""
import json
from collections import Counter,defaultdict
from html import escape
from unittest.mock import patch

import numpy as np
from experiments.candidate_reranking_study import OUT,MODELS,SOURCES,old,records,read,write,lines


def rows(name,**filters):
    return [r for r in records(OUT/(name+".csv")) if all(r[k] in choices.split() for k,choices in filters.items())]


def doc(name,title,*blocks):
    (OUT/(name+".md")).write_text("\n\n".join(["# "+title,*blocks])+"\n")


def table(data,columns):
    rates = set("precision recall f1 strict_f1 em pop slot fpr nonempty_em lower upper point recovery new_precision gain_precision fill_precision fill_accuracy pool_recovery original accuracy oracle delta hit_rate complete_multi request_coverage ap fit_ap prevalence auc recall_sacrificed".split())
    def fmt(k,v):
        if v in ("",None):
            return "—"
        if k in rates and v not in ("A","B","C","D","E"):
            return f"{float(v):.2%}"
        if k in "features mean median p95 replay_mean replay_median replay_p95 size_kib fit_seconds candidates mrr mean_size".split():
            return f"{float(v):.3f}"
        return v
    return old.table([{k:fmt(k,x.get(k)) for k in columns.split()} for x in data],columns)


def view(name,cols,**filters):
    return table(rows(name,**filters),cols)


def render():
    build_reports()


def picture(name):
    return f"![{name.replace('_',' ')}]({name}.svg)"


def plot(name,title,xaxis,yaxis,series,maxx=100,maxy=100):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="440" viewBox="0 0 850 440" font-family="Arial,sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>']
    def label(x,y,s,size=12,color="#142d45",align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" font-size="{size}">{escape(str(s))}</text>')
    label(22,32,title,21)
    label(22,62,yaxis,14)
    label(440,423,xaxis,15,align="middle")
    for j in range(6):
        y = 365-55*j
        svg.append(f'<path d="M65 {y} H805" stroke="#dbe2e9"/>')
        label(54,y+4,f"{maxy*j/5:g}",align="end")
        label(65+148*j,389,f"{maxx*j/5:g}",align="middle")
    for i,(tag,points) in enumerate(series.items()):
        color = ("#04796d","#d45522","#3c56ad","#903a7c")[i]
        label(335+125*i,62,tag,14,color)
        coords = [(65+740*x/maxx,365-275*y/maxy) for x,y in points]
        text = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        svg.append(f'<polyline points="{text}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        if len(coords)<30:
            svg.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in coords)
    (OUT/(name+".svg")).write_text("".join(svg)+"</svg>")


def charts():
    def heat(name,title,data,cols,headers,unit="%",factor=100,labels=None):
        with patch.object(old,"OUT",OUT):
            old.chart(name,title,labels or [x["source"]+" / "+x["run"] for x in data],headers,
                [[float(x[k])*factor for k in cols.split()] for x in data],unit)
    plot("coverage","Value recall before decoding","Native rank K per checkpoint","Coverage (%)",
         {m:[(int(x["k"]),100*float(x["recall"])) for x in rows("candidate_coverage",group="all",source=m)
             if int(x["k"])<=50] for m in SOURCES},50)
    plot("rank","How often each distinct span matches its own field","Native rank","Correct (%)",
         {m:sorted((int(x["bucket"]),100*float(x["precision"])) for x in rows("conditional",model=m,field="rank")
                   if int(x["bucket"])<=20) for m in MODELS},20,35)
    curves = {}
    for m in MODELS:
        items = rows("conditional",model=m,field="confidence")
        for key in ("right","wrong"):
            pts = sorted([(int(v["bucket"])*10+5,int(v["correct"]) if key=="right"
                        else int(v["count"])-int(v["correct"])) for v in items])
            curves[m+" "+key] = [(x,100*y/sum(q for _,q in pts)) for x,y in pts]
    plot("scores","Confidence distributions within each class","Native confidence bin midpoint (%)","Class mass (%)",curves)
    for y in ("f1","recall"):
        plot(y+"_fpr",y.upper()+" and observed false fills under six training budgets","Realised absent FPR (%)",
             y.upper()+" (%)",{m:[(float(x["fpr"])*100,float(x[y])*100) for x in rows("fpr_tradeoffs",source=m)
             if x["run"].startswith("selected.f1_")] for m in MODELS},15,80)
    for problem in ("candidate","presence","pool5","top"):
        plot("pr_"+problem,"Out-of-fold precision and recall · "+problem,"Recall (%)","Precision (%)",
             {m+" "+g:[(float(x["recall"])*100,float(x["precision"])*100) for x in
              rows("pr_curves",source=m,model=g,problem=problem)] for m in MODELS for g in ("native","R4")})
    main = rows("model_metrics",run="R0 selected.f1 selected.f1_5")
    heat("performance","Original and selected policies",main,"precision recall f1 pop em fpr",
         ["Precision","Recall","F1","Populated","Exact","FPR"])
    upper = [dict(x,run="A top 5") for x in rows("oracle_metrics",oracle="A",k="5",source="Saudi Multi")]
    heat("oracle","Gold selection and actual decisions",main+upper,"f1 recall pop em",["F1","Recall","Populated","Exact"])
    data = rows("model_metrics",run="single.f1 dual.f1 R4_A.f1 R4_C.f1")
    heat("recovery","Omission recovery and costs",data,"recovered recovered_fields lost_tp new_fp cohort",
         ["Values","Fields","Lost hits","New FP","Cohort"],"Counts",1)
    heat("dual","Source and feature comparisons",data,"f1 recall em fpr",["F1","Recall","Exact","FPR"])
    heat("requests","Change in solved requests",data,"gained lost net",["Gained","Lost","Net"],"Turns",1)
    data = rows("separability",problem="candidate",model="native R2 R3 R4 R5")
    heat("features","Candidate separation",data,"auc ap",["ROC AUC","AP"],labels=[x["source"]+" / "+x["model"] for x in data])
    data = rows("efficiency",k="5 20")
    heat("overhead","Replay overhead",data,"features mean replay_p95",["Features","Scoring*","Total P95"],
         "Milliseconds",1,[x["source"]+" "+x["model"]+" K"+x["k"] for x in data])


def build_reports():
    charts()
    config = read(OUT/"configuration_manifest.json")
    main = "model_metrics"
    core = "R0 Low single.f1 dual.f1 selected.f1 selected.f1_5"
    general = "source run precision recall f1 pop em nonempty_em extra fpr"
    recovery = "source run recovered recovered_fields lost_tp new_fp gain_precision fill_precision fill_accuracy cohort gained lost net"
    subgroup = "source group requests fields populated original accuracy oracle recovered damaged new_fp net"
    overall = view(main,general,run=core)
    doc("candidate_data_audit","Can these archives support a reranker?",
        "Yes, for exploratory development comparisons conditional on the frozen upstream choices. Both best captures contain one shared sparse pool per message and a score vector for every requested field. Neither extraction nor storage requires a gold match. Each sorted candidate was checked against every corresponding shared interval, native logit, sigmoid score and literal source slice before any supervision was attached.",
        "Each model has 76,756 raw field–span pairs across 1,262 fields, including all 769 absent fields. Invalid terminal slices were dropped. Aliases of one character interval retain the smallest original rank and the union of native acceptances. Different occurrences of the same string remain distinct. Native rank gaps are preserved. Saudi retains 69,366 unique usable rows and Multi 69,248. Two Saudi fields have no usable native rank one. Both have a usable proposal by rank three.",
        "Saudi covers 254 exact, 50 other incorrect, 3 partial-list, 186 entirely missed, 702 correctly empty and 67 incorrectly filled absent fields. Multi covers 229, 65, 2, 197, 700 and 69 respectively. inventory_summary.csv provides the reconciliation. Empty schemas remain in request metrics. The 192-span shared cap, endpoint pruning and development-selected schemas constrain what is observable. Confidence outside the observed pool is unavailable.",
        "candidate_inventory.csv contains source observations. union_provenance.csv records both original ranks for each combined interval. candidate_targets.csv joins by row only for supervision. A normalised own-role match can also match another role. No-match flags refer to the full observed pool. Only each isolated model's best schema has the required primary archive. Low-FPR recovery uses best-schema candidates alongside frozen low outputs and may require another inference pass.",
        "The two references match all archived predictions and strict and normalised reports. The old Multi configuration omits preprocessing. Its existing Settings default is raw.",
        view(main,general,run="R0 Low"))
    doc("feature_inventory","Features available before scoring against gold",
        """The deployable input is the message and requested slot types with saved native information. No supervised annotation enters feature construction. IDs and conversations identify rows and splits. Equal-request weighting uses request row counts during fitting. File, partition, dataset identity, agent, task, difficulty and annotated language are excluded.

* P uses probability, pair logit, margins to the threshold and leaders, within-field relative and distributional summaries, native acceptance, count and null signals. The confidence-only control uses just P_prob.
* R uses native position, reciprocal rank and a first-place indicator.
* S describes length, token and word counts, source position, coverage, punctuation, whitespace, digit, letter, Arabic-block and basic Latin ratios.
* C measures intersections, containment, competing boundaries and neighbours among the first 20 usable alternatives and literal occurrence counts.
* D includes slot and type categories, list status, shared type support, and same-interval competition across other requested roles among their first ten usable candidates.
* E uses the other checkpoint's own rank, score, acceptance, disagreement, interval equality, overlap with accepted spans and normalised agreement among the first five usable alternatives. The last feature uses the scorer's generic slot rules without a dataset identity. Raw checkpoint scores stay in separate columns. No comparison assumes common calibration.
* M covers observable message composition, input and prediction counts, pool size and the native updated label prefix. Historical messages and task context are unavailable.

Numeric columns use training means and standard deviations. Categorical encoders fit only on training rows and ignore unseen levels. Training and validation data never share fitted transforms. The actual feature list is in feature_definitions.csv.""")
    doc("candidate_coverage","How much information is available?",
        picture("coverage"),picture("rank"),
        "K is the original per-query rank, including gaps. Sentinel 200 includes every native proposal. Union takes the first K from each checkpoint before deduplication by request, field and exact source interval. Its count can exceed K. One-to-one normalised matches give value recall and precision. Hit rate covers populated fields with any hit. Complete coverage requires all members. Empty fields add no requirement to the theoretical request ceiling.",
        view("candidate_coverage","source k values hits recall hit_rate mrr median mean_size precision complete complete_multi request_coverage",group="all"),
        "For Saudi and Multi, 66 and 80 fields have a correct native first proposal that was rejected. A genuinely incorrect candidate outranks 169 and 182 expected values. The detailed CSV also separates completely omitted and nonempty incorrect fields, partial lists, long-answer fields, free text, shared types, languages and absent outcomes. Long denotes a field containing an answer longer than five benchmark tokens. Unavailable members contribute zero to MRR. Median is conditional on coverage.",
        "## Omissions only",
        view("candidate_coverage","source k values hits recall wrong_above full requests",group="missing",k="1 3 5 10 20 200"))
    doc("candidate_oracle","Retrospective gold-assisted diagnostics",
        "A uses perfect occupancy and selects all available correct members. B changes only accepted fields and retains the old answer if no witness exists. C only restores fully covered omissions. D corrects populated fields and preserves absent-field outputs. E rejects every incorrect candidate and keeps every match. A and E coincide because ground truth identifies both occupancy and all correct members. None of these interventions estimates deployment performance.",
        "All witnesses use complete archived source spans in message order and the existing one-to-one matcher. Changed fields may relax suppression and multiplicity limits. Strict metrics evaluate the same normalised selection. Original predictions preserved by B, C and D may lie beyond K. Union uses Saudi as the anchor.",
        picture("oracle"),
        view("oracle_metrics","source k oracle f1 strict_f1 recall pop em nonempty_em fpr gained lost",oracle="A",k="1 3 5 10 20 50 200"),
        view("oracle_metrics","source k oracle f1 recall em gained lost remaining",oracle="B C D E",k="5 10 20"),
        "## The 81 and 88 requests",
        "Saudi has 63 turns requiring one field, 14 requiring two and four requiring three. Multi has 69, 16 and three. All required spans exist for 80 and 88 turns, all rank within ten for 59 and 78, and within five for 51 and 71. C isolates the exact simultaneous recovery gain. cohort_members.csv holds ranks, scores, wrong alternatives and offsets. cohort_results.csv joins each request to its actual outer K and success.",
        "Under the selected F1 strategy Saudi solves 9/81. Of the remaining 72, one lacks coverage, 29 have coverage only beyond the selected K and 42 have all required candidates inside K. Multi solves 20/88. Of the remaining 68, seven require deeper ranks and 61 have all needed candidates available. Every unsolved turn has a low native score. Among them 18 and 19 require multiple fields, 53 and 47 contain free text and 1 and 2 have sibling-role matches. These flags overlap and do not establish causation.")
    doc("separability_analysis","Can the models distinguish a usable answer?",
        "Presence is any populated field. Pool5 asks whether any member appears in its native top five. Candidate is individual correctness among top-20 interval rows. Top asks whether the first usable proposal is a correct member. A populated field with no witness remains positive for presence and negative for Pool5. Predictions are grouped outer-fold scores. AP is average precision. Fit AP is the unweighted mean of apparent training AP across outer fits.",
        view("separability","source problem model positive negative prevalence auc ap fit_ap",model="native R2 R3 R4 R5 R3_unweighted"),
        picture("pr_candidate"),picture("pr_presence"),picture("pr_pool5"),picture("pr_top"),picture("scores"),
        "High ROC AUC coexists with modest candidate AP because only about 3% of rows match. Raw confidence is a ranking signal. It has no validated probability interpretation here. distributions.csv records conditional means, medians and histogram overlap for each task. conditional.csv reports empirical correctness by rank and score bin. pr_curves.csv includes all feature comparisons.")
    doc("reranking_experiments","Grouped out-of-fold reranking",
        "R0 reproduces the archive. R1 applies a cross-validated threshold to native confidence using this study's source-span decoder. R2 adds score distribution, native decisions and rank in logistic regression. R3 adds single-model span, competition, schema and message features. R4 adds the peer. R5 uses shallow histogram-boosted trees on single-source features.",
        "Each model sees the first 20 native positions during candidate fitting. Every request has equal total training weight. K restricts output eligibility, while the scorer can use competition evidence from the archived pool. Full mode C takes the best acceptable scalar or independent list members in learned score order with nonoverlap, then restores message order. Multiple distinct occurrences are retained. An empty answer is always possible.",
        "The single search chooses R2, R3 or R5 and modes A–D. Dual chooses R4 and modes A–D, N, P or G. Selected chooses among both menus on inner folds only. These are predefined searches. R1, the conservative overlay L and the union are separate controls. See rejection_analysis.md for decoder definitions.",
        overall,picture("performance"),
        view(main,general,run="R1_C.f1 R2_C.f1 R3_C.f1 R4_C.f1 R5_C.f1 K3.f1 K5.f1 K10.f1 K20.f1"),
        "Top five already obtains most of the full-mode improvement on these data. The broader search can underperform a fixed family because inner rankings vary across small training folds. The main comparison always uses selected.f1.",
        view(main,recovery,run="selected.f1 selected.f1_5 single.f1 R3_C.f1 R4_C.f1 R5_C.f1"),
        "Metric files use strict and normalised scoring on the same predictions. Recovery is recall among originally empty populated fields' values. Pool recovery divides by available members at the chosen K. New precision counts matched newly introduced literal occurrences. Gain precision credits newly matched gold identities per new hit or new unmatched prediction. Fill precision covers all values returned into previously empty fields. Fill accuracy requires exact fields among new fills, including false fills. Net100 counts net exact turns per hundred.")


    doc("rejection_analysis","Recovery and false-fill risk",
        """A fills only originally empty fields and cannot reduce baseline FPR. B may only suppress original predictions. C reconsiders all fields. D uses distinct thresholds for accepted and empty fields. L repeats A starting from frozen conservative outputs. Its recovery counts use that lower-recall reference. B can also suppress an accepted value outside K.

N uses a separate learned null option at K=5. The model predicts whether any valid candidate exists. If its score is below 0.5 the decoder abstains. P instead gates on predicted gold-field presence at 0.5 and uses independent correctness scores. G retains an accepted output unless the best eligible candidate exceeds the strongest accepted score by more than 0.10. Otherwise the usual acceptance threshold applies.""",
        view(main,general,run="R4_A.f1 R4_B.f1 R4_C.f1 R4_D.f1 R4_N.f1 R4_P.f1 R4_G.f1 R4_L.f1_5"),
        view(main,recovery,run="R4_A.f1 R4_B.f1 R4_C.f1 R4_D.f1 R4_N.f1 R4_P.f1 R4_G.f1 R4_L.f1_5"),
        picture("recovery"),
        "Mode A with R4 adds 43 and 55 missed values and loses no accepted hits. It also introduces 55 and 79 false positives. N and P reduce overfilling compared with C but still exceed 5%. Separate gates can miss valid candidates. Lists can remain incomplete under every design.",
        "## Budget experiments",
        "Every FPR denominator is 769 absent fields. The 5% cap permits 38 false fills. Both selected F1 searches targeting 5% reached 39. Restricting the search to single-model policies yielded 38 each. The conservative L overlay achieved 38 and 36 with R4, recovering 10 and 28 values relative to the corresponding conservative outputs. These are exploratory operating points. No deployment bound is established.",
        view("fpr_tradeoffs","source run f1 recall recall_sacrificed em nonempty_em extra absent fpr",run="selected.f1 selected.em selected.nonempty_em selected.recall5 selected.em5 selected.f1_1 selected.f1_2 selected.f1_5 selected.f1_10 selected.f1_15 selected.f1_20"),
        picture("f1_fpr"),picture("recall_fpr"),
        "Recall sacrificed is the change from the same family's unconstrained F1 selection to the operating point, positive for a reduction. The six budget points can have non-monotonic realised risk. See fold_metrics.csv and intervals.csv for all policies.")
    drops = defaultdict(list)
    for x in rows("feature_importance",statistic="permutation_AP_drop"):
        drops[x["source"],x["model"],x["group"]].append(float(x["value"]))
    impact = [dict(source=s,model=g,group=f,drop=f"{np.mean(a):.4f}") for (s,g,f),a in drops.items()]
    doc("feature_importance","Feature evidence on outer groups",
        picture("features"),
        view("separability","source model n positive auc ap fit_ap",problem="candidate"),
        "Permutation drops are mean decreases in held-fold candidate AP after jointly permuting each feature block across validation rows. This destroys dependencies and is descriptive only. No permutation informed model selection.",
        table(impact,"source model group drop"),
        "Native score features dominate Saudi. Peer evidence has the largest R4 drop on Multi. Competition and shape add some discrimination. Schema alone has weak AP. Identity effects may not transfer to unseen slots. R5's training advantage shrinks sharply on validation. Equal-request weighting limits the influence of large pools, although unweighted R3 has slightly higher pooled candidate AP here.",
        "feature_importance.csv includes standardised numeric logistic coefficients per fold and ordinary one-hot effects. Probability and its threshold margin are redundant. The leading candidate gap and relative score share the same reference. correlations.csv records numeric pairs with absolute correlation at least 0.8. Coefficient signs cannot identify causes.")
    doc("cross_model_analysis","Does the second encoder pay for itself?",
        picture("dual"),
        view(main,general,run="R0 single.f1 dual.f1 R3_C.f1 R4_C.f1"),
        "Assembling the first five proposals from each checkpoint adds 31 targets beyond Saudi and 24 beyond Multi. Union uses the minimum native rank for eligibility, with distinct source columns and no cross-checkpoint raw-score sorting. Shared intervals use Saudi as the primary source. Multi-only intervals use missing Saudi indicators. The union is anchored to Saudi for deltas.",
        "Multi dual improves F1 over its single-model search by 7.14 points. Saudi dual trails its single search by about 0.15 points. Union achieves 63.01% F1 and 34.07% request accuracy, at 14.82% FPR. It offers no clear advantage over Saudi with agreement features. Two encoders would be required for either dual approach.",
        view("intervals","source run vs metric point lower upper",vs="single",metric="delta_em delta_f1 delta_fpr"),
        "Relative to the stronger Saudi baseline, Multi's selected gain in F1 is 1.79 points with a paired interval spanning zero. This comparison matters more to adoption than improvement over Multi alone.")
    doc("language_analysis","Performance by message language",
        "Field accuracy includes correct rejections. Oracle uses the chosen K for each fold. The selected policy gains two English and one Arabic field on Saudi, versus 16 and 18 on Multi. Saudi Arabic candidate AP barely changes with R4. Multi gains substantially on Arabic. Gains vary in magnitude. Only 20 requests are mixed, making precise transfer claims inappropriate.",
        view("language_metrics",subgroup,run="selected.f1"),
        view("language_ablation","source model language n positive ap",problem="candidate",model="native R3 R4"),
        "All principal strategies and sample counts are in language_metrics.csv. Gold language is used for evaluation only.")
    doc("capability_analysis","Business fields and request composition",
        "Support counts requested fields unless the cohort is defined by populated answers. Short and long use the maximum expected member length and split at five benchmark tokens. Multiple requires two or more expected values. Shared uses requested semantic types. Overlap includes every requested field from the 16 previously identified conflict turns.",
        view("capability_metrics",subgroup,run="selected.f1"),
        "For Multi, time gains 13 exact fields without a single missing-field restoration. Query gains seven, including ten restorations offset by three newly damaged fields. Business type gains six. Saudi query gains four and city gains five. Title loses eight. No model solves any of the 26 long fields. Review sparse fields individually. Multiple comparisons and low counts preclude stable per-slot conclusions.",
        view("slot_metrics",subgroup,run="selected.f1",group=" ".join("slot/"+z for z in
            "title query content text place recurrence person_role focus person city date time figures business_type".split())))
    errors = Counter((x["source"],x["reason"]) for x in rows("remaining_errors",run="selected.f1"))
    cases = {}
    for a in lines(OUT/"recovery_examples.jsonl"):
        if a["run"]=="selected.f1":
            cases.setdefault(a["category"],a)
    blocks = []
    for key,a in cases.items():
        blocks.extend([f'### {key.capitalize()} · {a["source"]} · {a["id"]}',"> "+escape(a["message"]).replace("\n","\n> "),
            f'Field {a["slot"]} · K {a["k"]}. Expected {old.js(a["expected"])}. Original {old.js(a["original"])}. Reranked {old.js(a["final"])}. Peer {old.js(a["peer"])}.',
            old.table(a["candidates"][:5],"rank text chars p accepted")])
    doc("remaining_errors","What still fails after reranking?",
        table([dict(source=m,reason=g,fields=n) for (m,g),n in errors.items()],"source reason fields"),
        "Each incorrect field has one observable outcome. Outside K means no member is available in the shortlist. Valid alternative rejected includes empty predictions despite a witness. Wrong selection means an answer is returned and a required value is missed. Partial lists and surplus or misordered values are separate. Flags for overlapping targets, same-type fields, sibling-role matches and low rank can overlap.",
        "In Stage 3.3 complete omissions dominated errors. Stage 3.4 located nearly all omitted targets in the pool. The present study recovers some but still rejects 95 and 109 fields with at least one viable candidate. There is no direct test here of task metadata, contextual representations or neural supervision. Consider new role annotations for same-type confusion and boundary supervision for long text before changing architectures.",
        "## Local examples","The table shows at most five entries. High wrong denotes a nonmatching candidate at or above 0.90 and low correct a matching candidate below 0.10. The full chosen shortlist and decisions are in recovery_examples.jsonl.",*blocks)
    doc("efficiency","Local replay cost",
        f'The full analysis process peaked at {config["peak_analysis_mib"]:.1f} MiB through evaluation, including archives and diagnostics. Timed phases in seconds were preparation and fitting {config["timings"]["prepare"]:.2f}, nested selection {config["timings"]["selection"]:.2f} and evaluation {config["timings"]["evaluate"]:.2f}. Individual fit durations are in fits.csv.',
        "For each outer-fold logistic fit, scoring was measured per request over its unseen groups. Mean, median and P95 are milliseconds for transformation, scoring and a 0.5 selection probe. Features measure calculation from in-memory indexed spans. Replay sums those separately timed components per request. Scoring* includes probe decoding. Fit seconds and serialised KiB are means across five outer fits. Models stayed in memory.",
        view("efficiency","source model k candidates features mean median p95 replay_mean replay_median replay_p95 fit_seconds size_kib"),
        picture("overhead"),
        "Historical encoder timings are reported separately below in milliseconds. The probe excludes file input, native candidate export, model loading, initial index construction and potential device transfer. Native extraction may introduce additional unmeasured cost. The dual and union approaches need both encoders. No end-to-end latency has been measured.",
        view("references","model mean_ms median_ms p95_ms"))
    doc("statistical_reliability","Validation and uncertainty",
        "These 273 requests form 218 conversation groups held together across turns, candidates and checkpoints. One of five archived folds is reserved for evaluation. Within the other four, three train the estimator and the fourth provides scores, rotating four ways. Each excluded pair can share one estimator for both validation directions. Pooled inner predictions select models, features, decoder, K and thresholds. A four-fold fit then scores the untouched outer groups. No extra probability calibration or hyperparameter search was used.",
        "Selections maximise the declared objective on the training-side predictions, subject to the requested budget. Ties prefer fewer false fills, higher F1, then smaller K. All 175 prediction sets cover every request. The same development material influenced upstream frozen configurations. Nesting controls new choices only. The best observed policy among many cannot be treated as an independent estimate.",
        "The paired bootstrap resamples whole conversations with replacement 5,000 times at seed 42. Each draw shares multiplicities across models. Intervals are percentile 95% and condition on fixed out-of-fold predictions. Differences below are percentage-point changes expressed on a percentage scale. Recovery denominators use each run's reference omissions.",
        view("intervals","source run metric point lower upper",run="selected.f1 selected.f1_5 single.f1_5",vs="reference",
             metric="delta_f1 delta_recall delta_pop delta_em delta_nonempty_em recovery fpr delta_fpr"),
        "## Individual validation folds",
        view("fold_metrics","source run fold n f1 recall em extra absent fpr",run="selected.f1 selected.f1_5 single.f1_5"),
        "All objectives are in fold_metrics.csv and intervals.csv. Group variation and the small number of false fills near 5% make fixed deployment budgets especially uncertain.")


    doc("recommendations","Next work ranked by expected value",
        """1. **E · Independent data collection.** High value, medium effort, strong evidence. Obtain fresh conversation groups, with explicit annotations for null roles, same-type roles, long boundaries and corrections. Reserve an untouched evaluation slice before model development.
2. **C · Business-specific GLiNER supervision.** High potential, medium to high effort, indirect evidence from persistent long-span and semantic failures. Compare against the frozen Saudi reference at matched risk.
3. **B · Semantic reranking.** Moderate to high potential, high effort. The existing pools have broad coverage. Context-aware discrimination might reduce false fills and resolve role ambiguity, but shortlist coverage limits recall.
4. **A · Further lightweight reranking.** Modest potential, low effort. Prioritise a fixed single-encoder operating policy, conservative rejection and independent calibration over further development sweeps.
5. **D · Dedicated schema-conditioned extraction.** Potentially useful for instructions and long content, highest implementation cost and limited direct comparative evidence. Revisit if simpler supervised options fail.""",
        "Do not implement production routing on this evidence. The dual strategy improves Multi but has uncertain value over Saudi and requires another encoder. None of these proposed studies has begun.")
    perf = rows("efficiency",k="5")
    doc("executive_summary","Stage 3.5 · Candidate reranking feasibility",
        "**Lightweight reranking improves Multi, especially with Saudi agreement. The comparison with the stronger frozen Saudi model remains inconclusive, and false fills increase.** These are exploratory results from development conversations.",
        view(main,general,run="R0 selected.f1 selected.f1_5"),
        """1. **Data sufficiency.** Both archives contain complete native sparse pools for all 1,262 requested fields, independent of gold matches. They support this study, conditional on earlier model selection.
2. **Theoretical F1.** With perfect presence and selection at K of 1, 3, 5, 10 and 20, Saudi reaches 77.73%, 89.15%, 92.28%, 94.48% and 96.49%. Multi reaches 75.66%, 90.10%, 93.06%, 96.07% and 97.52%. These ceilings require the answers.
3. **Before decoding.** The primary pools contain 515 and 512 of 516 targets. The first five contain 442 and 449. Their union contains 473.
4. **Discrimination.** Dual logistic candidate AP rises from native 54.66% to 57.96% on Saudi and from 50.56% to 56.42% on Multi. Positive rows represent about 3% of top-20 proposals.
5. **Features.** Native score evidence and peer agreement contribute most. Overlap competition, rank and span shape provide secondary information. Schema identity alone is weak.
6. **Practical outcome.** Nested F1 selection improves Saudi by 0.31 F1 points with a 95% interval of −2.28 to +2.95. Complete turns increase by three. Multi gains 7.25 points with an interval of +4.11 to +10.40 and 25 net complete turns. Both selected all five outer policies from the dual menu.
7. **Recovery cohorts.** Selected policies solve 9/81 Saudi and 20/88 Multi turns. Saudi's pre-specified recovery-only R4 strategy solves 11/81. Gold top-five restoration could solve 51/81.
8. **Preservation.** The selected runs recover 31/192 and 45/202 missed values, lose 18 and 10 previously correct values and introduce 63 and 85 new false positives. Recovery-only preserves accepted answers but can damage previously correct empty fields.
9. **Five percent.** The main constrained selections miss by one false fill each, reaching 39/769. Single-model searches achieve 38/769 with recall of 48.84% and 40.12%. Both confidence intervals extend above 5%. No policy guarantees deployment compliance.
10. **Two encoders.** Dual selection beats single-model selection on Multi by 7.14 F1 points and trails it slightly on Saudi. Multi selected versus frozen Saudi gains only 1.79 points with a 95% interval of −0.90 to +4.60. Union increases coverage but reaches 14.82% FPR.
11. **Languages.** Net correct fields increase by two English and one Arabic for Saudi, and 16 English and 18 Arabic for Multi. The small mixed cohort limits inference.
12. **Fields.** Multi gains most on time, query and business type. Saudi improves city and query but loses eight title fields. Both fail every long field in this evaluation.
13. **Cost.** The table below gives K=5 replay milliseconds per request from indexed spans, excluding encoder inference and native export.
14. **Production.** The evidence does not justify production routing. Budget instability, extra encoder cost and prior development reuse require independent validation.
15. **Next study.** Prioritise independent labelled data, then supervised GLiNER adaptation, semantic reranking, targeted lightweight calibration and dedicated schema-conditioned extraction.""",
        table(perf,"source model candidates replay_mean replay_median replay_p95"),
        "See [the full report](report.md) for operating points, per-fold uncertainty and the reproducibility record.")
    sections = ("executive_summary candidate_data_audit feature_inventory candidate_coverage candidate_oracle "
                "separability_analysis reranking_experiments rejection_analysis feature_importance cross_model_analysis "
                "language_analysis capability_analysis remaining_errors efficiency statistical_reliability recommendations").split()
    doc("report","Stage 3.5 · Candidate reranking without encoder changes",
        "Start with the [executive summary](executive_summary.md). Reusing a second checkpoint's evidence helps the weaker reference. A reliable advantage over the stronger single checkpoint remains unproven.",
        "All 273 original development turns, 218 conversation groups, 254 nonempty turns, 1,262 requested fields, 493 populated fields, 769 absent fields and 516 expected members were reconciled. Only saved predictions and candidates were used. The original evaluator supplies strict and normalised results.",
        picture("performance"),picture("requests"),
        "## Reports","\n".join(f"- [{name.replace('_',' ').capitalize()}]({name}.md)" for name in sections),
        "## Reproducibility",
        "The project environment lacks scikit-learn. The installed comp0046 interpreter provided the statistical libraries without installation. From the repository root, the following command recomputes only this study using the archived inputs.",
        "~~~sh\nOMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 ~/miniconda3/envs/comp0046/bin/python -B -m experiments.candidate_reranking_study\n~~~",
        "Group assignments and actual fit exclusions are in fold_assignments.json and fits.csv. Hyperparameters and runtime information are in configuration_manifest.json. selection.csv contains inner choices. out_of_fold_predictions.jsonl contains outer predictions. Model, recovery, fold, subgroup and interval tables use the same run keys. All private artifacts remain local.",
        "The integrity check compares SHA-256 for both checkpoint weight files, existing model and evaluator sources, previous study reports and applicable archived configurations and development outputs. No encoder calls, training of neural models, dependency installation, downloads or held-out records were needed.",
        "## Verification",
        "The original Stage 3.4 test compared every current experiment filename with a historical snapshot. Its comparison now checks all 231 historical paths and hashes while allowing new runner files. The original snapshot is unchanged. The 148 applicable earlier tests use benchmark Python. The 17 new regressions use the statistical environment. Fourteen exclusions cover mixed-partition readers or unrelated live resources. These are FullDatasetTests, test_all_schemas, GLiNER2 persistence and frozen IDs, Saudi save_and_partition, Stanza NativeTests, UIE live_worker and XLM-R live_offsets.")

