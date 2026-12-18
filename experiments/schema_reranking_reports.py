"""Local Stage 4.1.3 report builder. Read only the frozen trial outputs."""
import os
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from experiments.schema_reranking_study import (
    MODELS,PRIMARY,OUT,ROOT,ARCH,records,read,save,digest,protected,legacy)

@lru_cache(None)
def load(name):
    return records(OUT/(name+".csv"))

def pick(name,**criteria):
    return [x for x in load(name) if all(x[k] in v if isinstance(v,(tuple,list,set)) else x[k]==v for k,v in criteria.items())]

def fmt(x):
    if x is None or x=="":return "—"
    try:
        f=float(x)
        return str(int(f)) if f.is_integer() else f"{f:.4f}"
    except ValueError:return str(x).replace("|","&#124;")

def table(data,fields):
    cols=fields.split()
    def cell(r,k):
        x=r[k.lstrip("%")]
        if k.startswith("%") and x!="":return f"{float(x)*100:.2f}%"
        return fmt(x)
    def line(values):
        return "| "+" | ".join(values)+" |"
    return "\n".join([line([x.lstrip("%") for x in cols]),line(["---"]*len(cols))]+
                     [line([cell(r,k) for k in cols]) for r in data])

def doc(name,title,*blocks):
    (OUT/(name+".md")).write_text("# "+title+"\n\n"+"\n\n".join(x.strip() for x in blocks)+"\n")

def figs(names):
    return "\n\n".join("!["+name.replace("_"," ")+"]("+name+".svg)" for name in names.split())

CORE=list("ABCD")
SHOW=CORE+["E","E_union","F","F_union","F_enriched","N_rich","F_rich","adaptive"]
PRIMARY_COLS="model config tp fp fn %f1 %recall %pop complete %em %nonempty_em extra %fpr"
T={} 

def figures():
    os.environ["MPLCONFIGDIR"]=str(OUT/"mplcache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.edgecolor":"#a1adb6","axes.labelcolor":"#385468",
        "xtick.color":"#385468","ytick.color":"#385468","text.color":"#14334a","svg.fonttype":"none",
        "svg.hashsalt":"413"})
    colors=["#174970","#008878","#d47931","#8c6191","#677689"]
    def begin(title,width=9,height=4.9):
        f,ax=plt.subplots(figsize=(width,height),layout="constrained")
        f.suptitle(title,fontsize=15,weight="bold",ha="left",x=.025)
        ax.grid(axis="y",color="#e7edf1")
        ax.set_axisbelow(True)
        return f,ax
    def finish(f,name):
        f.savefig(OUT/(name+".svg"),metadata={"Date":None})
        plt.close(f)
    def bars(name,title,labels,series,percent=True):
        f,ax=begin(title,max(8,len(labels)*1.15))
        x=np.arange(len(labels))
        w=.8/len(series)
        for i,(key,ys) in enumerate(series.items()):
            marks=ax.bar(x+w*(i-(len(series)-1)/2),ys,w*.94,label=key,color=colors[i])
            if len(labels)<=8:
                ax.bar_label(marks,fmt=("%.1f" if percent else "%.0f"),fontsize=8,padding=2)
        ax.set_xticks(x,labels)
        ax.legend(frameon=False,ncol=len(series),loc="upper center",bbox_to_anchor=(.5,1.12))
        if percent:ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.margins(y=.15)
        finish(f,name)
    for metric,title in [("f1","Normalised micro F1"),("pop","Populated fields exactly correct"),("em","Complete requests")]:
        bars("factorial_"+metric,title,["A · Native","B · Schema","C · Rerank","D · Both"],
            {m:[100*float(T[m,c][metric]) for c in CORE] for m in MODELS})
    bars("architecture","F1 by inference requirements",["Native","Schema","Rerank","Both","Two schemas","Two models","Enriched pair"],
        {m:[100*float(T[m,c]["f1"]) for c in ["A","B","C","D","E","F","F_enriched"]] for m in MODELS})
    bars("historical","Reproduction of original-schema reranking",["Saudi single","Saudi dual","Multi single","Multi dual"],
        {label:[100*float(pick("reproduction",model=m,config=c)[0][key]) for m in MODELS for c in ["C","F"]]
         for label,key in [("Stage 3.5","old_f1"),("Corrected folds","f1")]})
    bars("recovery","Recovery of originally omitted values",["Schema","Rerank","Both","Two schemas","Two models"],
        {m:[100*float(pick("recovery_metrics",model=m,config=c)[0]["recovery"]) for c in list("BCDEF")] for m in MODELS})
    bars("long","Long values recovered from 26 targets",["A","B","C","D","E","F","Oracle A @ 5","Oracle B @ 5"],
        {m:[int(pick("capability_metrics",model=m,config=c,group="long")[0]["tp"])
         for c in list("ABCDEF")+["oracle_A_5","oracle_"+PRIMARY[m]+"_5"]] for m in MODELS},False)
    for filename,source,groups,title in [("languages","language_metrics",["en","ar"],"English and Arabic F1"),
          ("overlap","subsets",["document","other"],"F1 by exact document overlap")]:
        bars(filename,title,[m+" "+c for m in MODELS for c in CORE],{g:[
            float(pick(source,model=m,config=c,group=g)[0]["f1"])*100 for m in MODELS for c in CORE] for g in groups})
    f,ax=begin("Candidate coverage before selection")
    for i,label in enumerate(["Saudi_A","Saudi_N","Multi_A","Multi_F","Saudi+Multi_A"]):
        row=pick("candidate_coverage",source=label)[0]
        ax.plot(range(5),[100*float(row["r"+k]) for k in ("1","3","5","10","20")],label=label,color=colors[i],marker="o")
    ax.set_xticks(range(5),["K = 1","3","5","10","20"])
    ax.set_ylabel("Recall (%)")
    ax.legend(frameon=False,ncol=2)
    finish(f,"coverage")
    f,ax=begin("Interaction   (D − C) − (B − A)   ·   grouped 95% intervals",10)
    for i,m in enumerate(MODELS):
        data=pick("interaction_effects",model=m)
        y,l,h=[np.array([float(x[k])*100 for x in data]) for k in ("delta","low","high")]
        ax.errorbar(np.arange(len(y))+(i-.5)*.13,y,yerr=[y-l,h-y],fmt="o",capsize=4,color=colors[i],label=m)
    ax.axhline(0,color="#566774")
    ax.set_xticks(range(7),["F1","Recall","Populated","Request","Nonempty","FPR","Recovery"])
    ax.set_ylabel("Percentage points")
    ax.legend(frameon=False,ncol=2)
    finish(f,"interaction")
    f,ax=begin("Feature group contribution to F1",10)
    for j,(m,arm) in enumerate((m,a) for m in MODELS for a in ["A",PRIMARY[m]]):
        data=pick("feature_importance",model=m,arm=arm)
        ax.bar(np.arange(7)+(j-1.5)*.2,[float(x["delta"])*100 for x in data],width=.18,
            label=m+" "+arm,color=colors[j])
    ax.set_xticks(range(7),["Score / rank","Span","Competition","Message","Schema","Weighting","Extra cues"])
    ax.set_ylabel("Percentage points")
    ax.legend(frameon=False,ncol=2)
    finish(f,"features")
    for metric in ("f1","recall"):
        f,ax=begin(("Normalised F1" if metric=="f1" else "Value recall")+" versus absent-field FPR")
        for i,(m,c) in enumerate((m,c) for m in MODELS for c in ("C","D")):
            data=[T[m,c+"@f1_"+str(v)] for v in (1,2,5,10,15,20)]
            ax.plot(*[[float(r[k])*100 for r in data] for k in ("fpr",metric)],marker="o",color=colors[i],label=m+" "+c)
        ax.axvline(5,ls="--",color="#61768b")
        ax.set_xlabel("Observed FPR (%) · connected in inner budget order")
        ax.set_ylabel(metric.upper()+" (%)")
        ax.legend(frameon=False)
        finish(f,metric+"_fpr")
    f,ax=begin("Matched end-to-end CPU latency and development F1")
    for i,m in enumerate(MODELS):
        for x in pick("efficiency",model=m):
            if not x["live_mean"]:continue
            c=x["config"]
            px,py=float(x["live_mean"]),100*float(T[m,c]["f1"])
            ax.scatter(px,py,color=colors[i],s=55,label=m if c=="A" else None)
            dx,dy={("Multi","A"):(-15,-12),("Multi","B"):(5,7),("Multi","C"):(5,5),("Multi","D"):(-13,7),
                   ("Saudi","B"):(-12,8)}.get((m,c),(4,6))
            ax.annotate(c,(px,py),xytext=(dx,dy),textcoords="offset points")
    ax.margins(x=.14,y=.18)
    ax.set_xlabel("Measured mean ms on 32 uncached requests")
    ax.set_ylabel("Normalised F1 on 273 requests (%)")
    ax.legend(frameon=False)
    finish(f,"latency")


def design():
    doc("methodology","Study design and reproducibility",
        """The unit of prediction is one requested schema on one current message. The order comes from the Stage 4.1.2 development manifest. The audit joined only the 273 development traces. It verified 254 nonempty requests, 1,262 fields, 493 populated, 769 absent, 516 values, 62 business keys and 29 declared types. All fields and raw offsets retain the original contract in models/base.py. Each successful empty result is {}. Previously extracted information enters only through the original Multi label prefixes. No task names, intent hints, human labels, file names or conversation IDs enter a predictor.""",
        """The design and input checksums were frozen before the first fit. schema_manifest.json pins both revisions and the Stage 4.1.2 mapping hashes. Saudi keeps the readable English queries, digit preprocessing, context off and 0.65 threshold. Multi keeps descriptive English, raw text, aware prefixes and 0.60. Both use the structured list path and flat overlap policy. Only prior Track 1 variants enter the model search. N preserves original names and passes native descriptions. F changes selected boundaries. E changes semantic roles, G adds explicit mention instructions and I combines role, boundary and list information. The primary B and D use Saudi N or Multi F, fixed exploratory choices from the previous development review. Static requiredness R in Track 2 and task or intent J/K/L in Track 3 are audited only.""",
        """A is original native, B enriched native, C original with single-pass reranking and D enriched with the same search. Roles E and F in architecture tables refer to additional passes. E uses the same checkpoint twice, first original and then enriched. F scores one anchor using evidence from the other checkpoint. F_enriched applies N and F on the respective checkpoints. A suffix such as D_E denotes the frozen schema E. The default selection objective is micro F1. @em and @nonempty_em choose complete or nonempty complete requests. @f1_5, @recall5 and @em5 impose 5% on the inner predictions. Low is the archived 0.90 conservative configuration, which also changes context or preprocessing. R1_A/B replays native decoding across 22 cutoffs without imposing a top-K limit.""",
        """Old internal names remain in the saved selections for comparability. R0 is native. R2 and R3 use logistic regression on confidence/rank and on all legacy single-pass features respectively. Legacy R5 is the requested R4 histogram gradient booster. The paired logistic study is R5. Legacy R4 is the requested R6 dual logistic. The two union experiments implement R7. Legacy P and N add a separately cross-fitted field presence or top-five availability gate. G preserves a filled answer unless a challenger clears the original candidate by 0.10. Those three policies are confined to the historical dual menu. The single menu allows A recovery only, B verification only, C full replacement and D separate thresholds for filled and unfilled fields. The anchor for each mode is its own schema's output. Same-field nonoverlap and source order apply. List members can be accepted independently. The historical full decoder retains only the highest survivor for scalar types. No fragments are joined.""",
        """Nested selection uses five outer folds. An outer model fits on the other four. Each inner fit excludes both the outer and one inner validation fold. One symmetric fit serves the two possible exclusion directions. The other four held-out blocks are pooled for inner selection. No validation data fit the standardisation, category vocabulary, weights or classifiers. Request weights are inverse training row counts, rescaled to mean one. No class reweighting is applied. Training includes all valid top-20 rows. K limits decoding to 3, 5, 10 or 20 because K=20 retains additional true candidates at modest replay cost. Validation selects from the historical 21 cutoffs, with seven empty-field cutoffs in mode D. The menu breaks ties by fewer false fills, higher F1 then smaller K. Fixed logistic C=0.15 and the 45-round, 9-leaf boosted tree use historical settings. The adaptive search takes the best inner choice across N, F, E, G and I. It is kept separate from the primary factorial analysis.""",
        """Strict and normalised outputs use evaluation.metrics with dataset- and field-aware one-to-one matching. Counts are pooled. Exact field correctness requires a whole ordered answer or a correct absence. A partial field has at least one match and one missed member. Partial is included in wrong_incl_partial. FPR counts fields with any unexpected value over all absent fields. Value FP also counts wrong values on populated fields. False empty is computed on nonempty requests. Correction counts use erroneous fields.""",
        "## Reproduction",
        """Run the modules from the benchmark root with -B and offline settings. The existing comp0046 environment has Python 3.11.15, scikit-learn 1.8.0 and NumPy 2.4.4. Set OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS and OPENBLAS_NUM_THREADS to one. The model environment is matix-ner-benchmark with GLiNER2 2.2.0 and torch 2.8.0. Its timing and test processes append the existing comp0046 site-packages directory to access the already installed statistical learner.""",
        """1. In a fresh study directory run experiments.schema_reranking_study audit once. The freeze guard rejects an existing manifest. The historical, primary and secondary arguments run in that order. Completed choices are reused.
2. In the model environment run experiments.schema_reranking_runtime replay, then Saudi and Multi separately. Repeat each model argument with rich for the supplementary timings. In the statistical environment run the same module with overhead.
3. Run experiments.schema_reranking_analysis in the statistical environment. In the model environment run the local test_suite.py in this directory. Generate the documents and figures with experiments.schema_reranking_reports in the statistical environment. All fitted objects, caches and private outputs remain local.
4. training.csv records each fit, exclusion set, training and validation groups, rows, class counts, time and size. selection.csv records training-only menu winners. fold_metrics.csv contains outer outcomes. Per-trial scores include NaN masks for excluded outer labels. out_of_fold_predictions.jsonl includes fixed reference outputs assigned to the same folds.""")
    inv=load("candidate_inventory")
    summary=[]
    for m in MODELS:
        for a in "ANFEGI":
            rows=[x for x in inv if x["model"]==m and x["schema"]==a]
            summary.append(dict(model=m,arm=a,**{k:sum(int(x[k]) for x in rows) for k in ("raw","invalid","aliases","unique","accepted")},
                **Counter(x["state"] for x in rows)))
    doc("candidate_data_audit","Candidate availability before fitting",
        """The raw Stage 4.1.2 archives contain the complete recorded sparse pools for 36 runs. All 45,432 field instances reconcile to the original masks. The two original archives reproduce the Stage 3.4 proposal coordinates, query scores, source boundaries and outputs exactly. Across all runs there are 2,763,216 raw field-candidate observations, 30,696 invalid blank intervals and 237,236 repeated source intervals, leaving 2,495,284 unique valid rows. The original Saudi and Multi counts are 69,366 and 69,248. No extraction rerun was needed for training.""",
        table(summary,"model arm raw invalid aliases unique accepted exact incorrect missing partial correct_absence unexpected"),
        """Each archive records the checkpoint, arm and development ID. The requested type comes from the same trace. Candidate text is the original message slice over the stored start/end mapping. Pair logits, probabilities, null/count features and all competing intervals precede thresholding. Rank is descending probability with word offsets as tie-breakers. Blank intervals and aliases leave rank gaps. The earliest alias supplies features and acceptance propagates from any retained occurrence. Reassembly matches adapter predictions for every field. Native acceptance and rank were checked against the separate diagnostics. candidate_inventory.csv covers every arm and state.""",
        """The Stage 3.4 hooks capture a bounded, shared proposal pool before labels are joined. The export contains outcomes for all requested fields including true absences. No archived correct-index vector enters feature construction. 2,844 field instances reached the native cap of 192. This limits the possible spans even with complete export. Earlier token and query checks found no input truncation. Neither this audit nor an oracle assumes that every possible substring is available.""")
    doc("corrected_grouping","Connected components and source equivalence",
        """Stage 3.5 used 218 historical groups and sometimes bundled distinct chains by source file. Stage 4.1.2 used 225 connected components of dataset-scoped conversation chains and exact message equality. The identical pair site/01-32 and site/03-16 previously spanned folds 3 and 4. Joining their chains keeps all five turns together in fold 2. The current study also joins exact matches to the same documented scenario and its explicitly linked translation family. This conservative source block may group distinct turns within the same scenario. The resulting 202 components move 20 requests relative to Stage 4.1.2 and 210 relative to Stage 3.5. Prior fold and group IDs remain in fold_assignments.json.""",
        table(load("fold_support"),"fold groups n en ar mixed positive negative"),
        """Outside the documented links, the prior Stage 4.1 audit reports 272 distinct text signatures and zero unequal near pairs under its casefolded, digit-masked SequenceMatcher screen (minimum length 12 and similarity 0.90). No weak short-message, semantic-neighbour or inferred translation links were added. Twenty-nine requests fall in scenario families with documented translation links. That does not make them all translated copies. Reassignment retains the majority previous fold for a merged component, breaking ties by current fold size then ID. This uses no outcomes. Different models, arms, fields and candidates use that same request assignment.""")
    doc("stage_3_5_reproduction","Historical results and corrected-group reproduction",
        """The Stage 3.5 headline was selected.f1, which could use both checkpoints. After correction it again chooses dual policies for all five folds by F1. Multi reaches 63.79% compared with 62.54% historically. Its single-model score rises only from 55.40% to 55.78%. The single-model Saudi 5% selection changes from 38/769 to 41/769 false fills. The duplicate itself remains exactly correct in both historical and current selected predictions on both checkpoints. There is one extra solved turn in its five-turn component on Saudi and none on Multi. These differences also reflect new training composition, validation support and thresholds.""",
        table(load("reproduction"),"model config %old_f1 %f1 %delta_f1 %old_recall %recall old_complete complete old_extra extra"),
        """parameter_changes.csv stores the old and corrected learner, mode, K, accepted cutoff and empty cutoff for every fold. historical_requests.csv tracks selected outcomes. A and Low remain fixed. The historical Multi value gain reconciles as 45 omitted members, 20 corrections of wrong answers and two partial-list members, less 10 lost values, giving 57. Its original 102 complete requests become 100 under corrected dual selection despite the F1 increase.""",
        figs("historical"))


def findings():
    doc("factorial_comparison","Single-checkpoint factorial comparison",
        """A and B are fixed native predictions. C and D choose from the same lightweight single-pass menu within the outer training data. Saudi N and Multi F had already been identified using development results. The five folds protect new reranker fitting but cannot undo previous choice of these descriptions.""",
        table(load("factorial_metrics"),PRIMARY_COLS),
        """On Saudi, D versus C gains 11 true values and three complete requests but adds 25 value FP and 15 false fills. On Multi, D loses ten true values, removes 23 value FP and solves four more requests. The small F1 differences hide substantial changes in the selected answers.""",
        figs("factorial_f1 factorial_pop factorial_em"),
        "## Frozen alternatives and within-fold schema selection",
        table(pick("model_metrics",config=SHOW+["B_"+a for a in "NFEGI"]+["D_"+a for a in "NFEGI"]),PRIMARY_COLS),
        """B_suffix and D_suffix use the indicated Stage 4.1.2 schema. Unsuffixed B and D are the primary schemas. Adaptive selected Saudi N in every fold and Multi F in three folds and N in two. Its Multi F1 is 54.96%. No additional schema role was selected from outer performance. N_rich and F_rich are pre-specified full logistic ablations using extra schema and competition features. They are separate from the primary single menu.""")
    doc("interaction_analysis","Schema and reranking interaction",
        """For each outcome the interaction is (D − C) − (B − A). Positive values favour complementarity on accuracy and recovery. On FPR a positive difference is harmful. Rates below are fractions. Pointwise intervals are paired. F1 also has a family-wide interval in bootstrap.csv.""",
        table(load("interaction_effects"),"model metric delta low high"),
        """Saudi F1 shows diminishing returns at the point estimate, −1.60 percentage points with interval −3.77 to +0.56. Multi is close to additive at −0.22 points with interval −2.58 to +2.16. Neither supports a claim of complementarity or a conclusive conflict. Request exactness and omitted-member recovery are distinct outcomes. An interaction near zero can coexist with different individual recoveries.""",figs("interaction"))
    doc("feature_importance","Controlled feature comparisons",
        """The control is legacy R3 full-mode logistic, fitting top-20 examples and reselecting cut and K inside the training folds. Each comparison removes a feature group or request weighting. The final row for each schema adds description availability, character and lexical token length, marker spacing, pool size and span-width diversity. Positive delta means full minus ablated F1, or augmented minus control for extra cues. AP is candidate average precision and positive_folds counts its gains. No outer importance statistic drives selection.""",
        table(load("feature_importance"),"model arm group %control %alternative %delta mean_ap_delta positive_folds"),
        """Confidence and rank dominate all four comparisons. Removing them costs 10.47–14.91 F1 points and loses AP in every outer fold. Business features including the field and type one-hot variables contribute 0.80–2.14 points, with AP gains in four or five folds. Extra schema and competition features help F1 on enriched schemas but have inconsistent AP. Request weighting trades candidate AP for equal request representation. No general advantage is established for message features alone.""",
        figs("features"),
        "## Agreement across additional passes",
        """The paired-schema comparison holds augmented original-anchor logistic features fixed and adds interval agreement, same-checkpoint probability and rank drift, presence or absence in each pool, top-five consistency and selection stability. The cross-model comparison adds peer rank, probability, selection, overlap and normalised agreement to R3. Probabilities from different checkpoints enter separate training-standardised columns. No cross-checkpoint confidence subtraction is used.""",
        table(load("agreement_ablation"),"model group fold base_ap agreement_ap ap_delta permutation_drop"),
        """Multi gains mean AP of 0.0422 in all five folds with Saudi evidence. Saudi gains 0.0097 on average in three. Paired-schema agreement gains less than 0.004 on either anchor and improves two folds each. feature_diagnostics.csv contains per-fold coefficients and permutation AP drops for trained logistic models. Continuous coefficients correspond to training-standardised inputs. One-hot categories are unscaled. E represents agreement, with source distinguished by tag.""")
    doc("candidate_analysis","Generation, ranking and rejection",
        """Candidate hits use normalised matching before any acceptance filter. An unavailable member contributes zero reciprocal rank. Confidence summaries condition on availability. The gap compares each best correct candidate to the strongest wrong candidate for that field. Union ranks use the minimum native rank. Confidence summaries are omitted for mixed pools. K bounds native rank per source and may yield more than K distinct union intervals.""",
        table(load("candidate_coverage"),"source targets available %r1 %r3 %r5 %r10 %r20 mrr median_rank median_correct median_wrong median_gap"),
        figs("coverage"),
        """Saudi N leaves availability at 515 and increases the median gap from 0.593 to 0.701, while losing four top-five hits. Multi F raises availability from 512 to 515 and top-five hits from 449 to 455. Its median gap rises from 0.212 to 0.271. These changes do not translate into a D advantage over C. Under Saudi D the acceptance policy gains recall while raising false fills. Under Multi D it gives up recall and removes some false fills.""",
        "## Gold-assisted upper bounds only",
        """Perfect presence and a one-to-one source-interval witness define the oracle. It can choose overlapping or multiple candidates. No new string is inserted. At K=5 the original cross-checkpoint union reaches 95.65% F1. Enriching both increases the ceiling to 96.18%. The practical two-pass selectors remain far below it. candidate_oracles.csv includes K=1, 3, 5, 10, 20 and all 192 possible ranks.""",
        table(pick("candidate_oracles",k="5"),"source tp %f1 %recall %pop complete %em %nonempty_em"))
    doc("missing_recovery","Recovery of the fixed omissions",
        """Every method is evaluated on the same original omissions for its anchor. Fixed means the entire previously missing field is now exact. Recovery counts matched individual values. Precision divides recovered values by all predicted members on originally omitted fields. Solved counts exact requests within the Stage 3.4 recoverable cohort. Every metric row has a corresponding recovery ledger.""",
        table(pick("recovery_metrics",config=SHOW),
            "model config original_missing fixed missing_values recovered %recovery %recovery_precision cohort solved lost net exact_broken new_false_fills"),
        figs("recovery"),
        "## Which missing values changed",
        """Each mutually exclusive column names the systems that recover an omitted member. BD means B and D succeeded and C failed. D alone identifies gains unique to the combination. None means all three missed the member.""",
        table(load("omission_overlap"),"model none B C D BC BD CD BCD"),
        """Saudi B and C share six hits and Multi share two. D alone finds eleven Saudi and five Multi members. D still misses 157/192 and 184/202. Original omission coverage at full native pool size is 191 Saudi N and 201 Multi F. The combined methods realise 18.32% and 8.96% respectively. potential.csv additionally measures realisation within the top five and twenty and net use of value headroom.""",
        "## Value accounting",
        table(pick("value_transitions",config=SHOW+["historical_selected"]),"model config initial missing incorrect partial gain lost new_fp removed_fp delta_tp delta_fp delta_fn"),
        """Changed false positives are unmatched raw surfaces counted as multisets within each field. Corrections reconcile one-to-one against the original evaluator. slot_transitions.csv includes every one of the 36 cells, with explicit zeroes. error_ledger.csv contains per-field witnesses for the principal contrasts.""",
        table(pick("request_transitions",config=SHOW),"model config preserved damaged recovered remaining net complete"))
    doc("conservative_analysis","Reliability at low false-fill budgets",
        """The inner budget is a training-time constraint. The pooled 5% threshold permits 38 false fills in 769 absent fields. Both primary combined methods exceed it. Saudi C/D record 41/45, Multi C/D record 42/44. Saudi D gains F1 over C under this objective but has higher FPR. Recovery-only mode A cannot remove existing false fills. Independently calibrated thresholds and verification allow rejection.""",
        table(pick("fpr_tradeoffs",budget="0.05",config=["Low","A","B"]+[c+"@"+obj for c in ["R1_A","R1_B","C","D","F","F_enriched","D_F","adaptive"] for obj in ["f1_5","recall5","em5"]]),
              "model config %f1 %recall %em extra absent %fpr %fpr_low %fpr_high over %peak %f1_cost %recall_cost"),
        """Observed leader below 5% is Saudi F_enriched@em5, with 61.12% F1, 50.58% recall and 96 complete requests. Its fold counts are 5/123, 4/174, 10/130, 6/188 and 13/154. Two folds exceed 5%. A one-pass alternative, Saudi D_F@f1_5, reaches 60.71% F1 at 35/769. The 95% intervals for both include rates above the target. These leaders were identified after comparing OOF results.""",
        """fpr_tradeoffs.csv reports six budget settings plus the special 5% recall and EM objectives. Over counts outer folds exceeding the budget. Cost is the unconstrained F1-selected run minus its budgeted counterpart in each outcome. Negative costs are possible. Actual outer results need not be monotonic.""",figs("f1_fpr recall_fpr"))
    doc("language_analysis","Question language",
        """Saudi D increases English and Arabic F1 over A by about 1.04 and 3.21 points. Arabic improves less than with C. Multi D loses a little English and improves Arabic from 39.41% to 41.95%. The dual Multi F moves Arabic to 62.01%. Mixed has only 20 requests. Language labels are evaluation strata only.""",
        table(pick("language_metrics",config=SHOW+["F@em"]),"model config group n tp fp fn %f1 %recall %pop complete %em %nonempty_em extra absent %fpr"),
        figs("languages"))
    doc("capability_analysis","Field and request capabilities",
        """The original text/title type grouping supplies 357 free-text fields. Saudi A → D F1 rises from 19.23% to 33.33% and Multi from 23.67% to 35.29%. Saudi fixes 22 such fields and breaks 18. Multi fixes 19 and breaks eight. Saudi query gains six net fields. Multi title gains six, but place loses six and time loses four. Neither result supports a general boundary solution.""",
        table(pick("capability_metrics",config=CORE+["oracle_N_5","oracle_F_5"],group=[
            "free","structured","shared","multiple","short","long","overlapping_fields","nested_fields",
            "reviewed_distractor","multi_turn","single_turn","site","personal"]),
              "model config group requests fields positive %slot %pop %f1 fixed broken net"),
        """Capability sets overlap. Nested and overlapping fields use literal source intervals for different gold roles. The reviewed distractor subset comes from the limited Stage 3.3 review. A field is long if any target exceeds five Stage 3.3 tokens. Multiple requires multiple expected members. Whole-request outcomes for each relevant slice are in subsets.csv. The oracle rows are gold-assisted. Full per-field data include original and enriched oracles at K=5 and all available ranks.""",
        "## Selected fields",
        table(pick("slot_metrics",config=CORE,group="title query content text place recurrence person_role focus person date time city figures business_type".split()),
            "model config group fields positive %slot %pop %f1 fixed broken net"))
    doc("long_span_analysis","Long spans and rejection decisions",
        """There are 26 long members across 24 requests. All are representable by actual native word pairs under both primary schemas of each checkpoint. The oracle can recover all 26 at full pool size. The original and enriched native decoders get zero. Under original-schema C, Multi recovers one email content member. Both primary D systems still recover zero.""",
        figs("long"),
        """Saudi D excludes 21 by the chosen rank limit, rejects three by score and preserves an earlier answer twice. Multi D excludes 19 and rejects seven by score. The median native rank is 14.5 under Saudi N and 10.5 under Multi F. A shorter incorrect candidate outranks the matching span on 26 and 25 members respectively. The correct median native probability is below 0.004 for both D sources. long_spans.csv gives original offsets, lengths, shorter competitors, chosen cut, score, mode and outcomes. No score is imputed outside the top-20 fitted rows.""",
        """Across all logged variants long_hits.csv records only four distinct recovered targets, all on Multi. No individual configuration recovers more than one. These are sensitivity results, not a pooled predictor. The outer fits have only 20–22 long target members each before top-K filtering. Low support, competing plausible fragments and learned length preferences are consistent with the pattern. The evidence cannot separate missing semantic knowledge from scoring bias. Input truncation is not supported as the cause.""",
        """For future supervised preparation collect independent whole-action, email-body, recurrence and qualified-place answers in English, Arabic and mixed messages. Annotate complete source offsets, competing shorter spans, associated roles and genuinely empty fields. Preserve surrounding instructions and realistic negatives. Keep each scenario, translation and conversation in one partition. Track recall beyond five tokens and both sides of each boundary. No training examples were generated.""")
    doc("document_overlap","Document overlap and transfer",
        """The 80 exact matches are all Personal. The remaining 193 include Sites. Excluding every component that touches a known match leaves 189. The stricter slice evaluates the same OOF predictions and is not a fresh train/test split. Translation-family support is also recorded separately.""",
        table(pick("subsets",config=SHOW,group=["document","other","clean_components","translated_family"]),
              "model config group n tp delta_tp %f1 %delta_f1 %recall %pop complete delta_complete %em %nonempty_em extra %fpr"),
        """Saudi D gains 5.87 F1 points on document matches and 0.24 elsewhere. It loses three complete requests outside exact overlap and four on clean components. Multi D is essentially unchanged outside the document. Multi F gains 7.83 points on the 193 and 7.74 on the 189 relative to its weaker native anchor. Saudi N_rich gains 2.13 and 1.96 points respectively. These subsets can still share style, domain, templates or prior development decisions.""",figs("overlap"))


def decisions():
    doc("computational_efficiency","One versus two encoder passes",
        """Offline timings start at already loaded sparse tensors represented as arrays in the archive. Each request reconstructs and deduplicates source intervals, prepares up to 20 candidate ranks per source, builds features, evaluates the fold's lightweight learner or learners and decodes. All replayed answers matched the corresponding OOF predictions. The table includes the three zero-field requests per trial. max_bytes is the largest serialised active fold bundle. training.csv records per-fit seconds and bytes. train_menu_s sums fitting time across a saved search including any shared classifiers. Do not sum duplicated menus.""",
        table(load("efficiency"),"model config calls raw candidates prepare_ms feature_ms score_ms decode_ms mean_ms median_ms p95_ms max_bytes train_menu_s offline_peak"),
        """The matched live sample uses the first 32 nonempty schemas, four CPU threads, fp32, one request at a time and ten warm-ups after model load. It is an early Personal slice for cost comparison. Maps and fitted classifiers were resident. Each uncached adapter call includes native schema construction, tokenisation, inference and normal postprocessing. The reranked path captures only the core batch and boundary output needed to export scores. It omits diagnostic endpoint enumeration and label matching. The extra-feature trial ran separately on the same messages. Each native and reranked result was compared with the archive. The Multi loader reported model-type and legacy token metadata compatibility warnings. All matched outputs agreed.""",
        table(load("efficiency"),"model config calls estimated_ms live_n live_mean live_median live_p95 live_peak"),
        """live_* gives actual elapsed milliseconds with process peak RSS in MiB. Peak memory is a cumulative high-water mark. It cannot isolate per-request allocations. Estimated_ms adds the historical mean extraction cost per source to offline replay, excluding unmeasured export and integration costs. Two-pass rows have no live timing. A and B only need the GLiNER runtime. C and D also need sparse export, feature code and the fitted statistical runtime. E reuses one loaded model with two passes and interval alignment. F needs two sets of weights and agreement features. Union adds deduplication and provenance. Calls are per nonempty schema. The simultaneous RSS of two loaded checkpoints was not measured. The architecture with four passes was not warranted given the paired-schema results.""",
        """C was measured a little faster than A for Saudi in separate runs. This is timing variability. The independently measured reranking work is positive. Do not infer a speed-up. Dual-model logistic reaches 63.79% on Multi but costs an estimated 88.47 ms per request compared with 46.53–52.44 ms measured for the separate augmented one-pass trials.""",
        figs("latency architecture"))
    doc("statistical_reliability","What the intervals support",
        """We resampled 202 connected components with replacement, paired across all compared predictions, 5,000 replicates and seed 42. Counts are pooled within each draw. The point estimate uses the original counts. The intervals are two-sided percentile intervals conditional on fixed OOF predictions. They omit variation from refitting, redesigning schemas and selecting earlier checkpoints. Cross-model omission contrasts use the same Saudi omission population. Other omission contrasts use each anchor's own original misses.""",
        """The family-wide F1 intervals use the 95th percentile of the largest absolute centred difference across the 30 core contrasts including interactions. Other endpoints and exploratory_contrasts.csv are descriptive. The 553 recorded system/objective outputs include equivalent predictions. Post-hoc winners across them have no independent ranking guarantee.""",
        table(pick("bootstrap",metric="f1"),"model comparison delta low high sim_low sim_high"),
        """Multi F versus its own native baseline gains 8.50 points and vs C gains 8.01. Both simultaneous intervals exclude zero. Multi F versus Saudi A has a 3.04 point lead with a simultaneous interval from −1.72 to +7.80. Neither primary D versus C contrast supports superiority. The N_rich versus C pointwise interval also includes zero. No production guarantee or independent generalisation claim follows.""")
    doc("remaining_errors","Residual extraction errors",
        table(pick("model_metrics",config=SHOW),"model config missing wrong_incl_partial partial extra multi_exact multiple false_empty one two three_plus"),
        """The primary Saudi D still misses 145 populated fields, gives 64 wrong or partial answers and fills 95 absent fields. Multi D has 181, 74 and 75 respectively. Long content, exact action boundaries, competing place granularity and dates or times with similar roles remain important. A higher recovered count alone can hide rejected correct answers and new false fills.""",
        """Use error_ledger.csv for the local field IDs, missing and gained target indices, unmatched predicted surfaces and residual states. Keep these development cases out of a future independent evaluation. The counts are evidence for prioritising annotation categories only.""")
    doc("recommendations","Decision for the extraction component",
        """1. **Conclude inference-level optimisation.** Prepare a new independent training and evaluation collection before comparing further learners. Retain the frozen native outputs, the one-pass Saudi logistic variant and a dual-model reference as controls. Define false-fill and long-answer acceptance criteria before evaluating on new data.
2. **Keep lightweight reranking as an experimental option.** The strongest one-pass observed F1 comes from Saudi N_rich. For lower implementation effort, C uses the existing schema with lightweight inference. Its 80 false fills still exceed the historical 67. If reliability dominates, the original Saudi threshold-only calibration is a useful low-complexity comparator. No candidate here establishes a guaranteed 5% rate.
3. **Prioritise independent coverage of omissions, free-text boundaries, repeated roles and absent fields.** Include enough naturally long targets and genuine no-answer examples to distinguish presence calibration from candidate ranking. Group conversations, source-equivalent turns and translations before partitioning.
4. **Retain two-model agreement as a research benchmark.** It helps Multi substantially, but the observed incremental gain over competitive Saudi variants is uncertain and requires another encoder call. Two schemas alone give inconsistent gains. There is no case for four passes from these results.""",
        """Keep the existing message and requested field contract, including input types and permitted prior-value markers. No extra agent, intent or task metadata is required. No new annotation campaign, production integration or fine-tuning was started.""")
    ranked=[]
    for priority,model,c,reason in [
        ("Highest F1","Saudi","F@em","Two original-schema checkpoints, tuned for request exactness"),
        ("Highest request accuracy","Saudi","F_enriched@em","Two enriched checkpoints, tuned for request exactness"),
        ("Lowest FPR with recall at least 50%","Saudi","F_enriched@em5","Exploratory 50% recall floor, two passes"),
        ("Highest single-pass F1","Saudi","N_rich","Native descriptions plus augmented logistic"),
        ("Accuracy and latency balance","Saudi","C","Original labels, one pass and low replay overhead"),
        ("English F1","Saudi","F@em","64.24% within English"),
        ("Arabic F1","Saudi","E","67.54% within Arabic"),
        ("One pass below observed 5% FPR","Saudi","D_F@f1_5","Boundary labels, maximise constrained F1"),
        ("Highest populated accuracy, tied","Saudi","F_union","Original checkpoint union"),
        ("Highest populated accuracy and recall, tied","Saudi","D@nonempty_em","Enriched single pass tuned for nonempty requests"),
        ("Highest recall, tied","Saudi","F_union","314 of 516"),
        ("Highest recall, tied","Multi","F_enriched","314 of 516")]:
        ranked.append(dict(priority=priority,reason=reason,**T[model,c]))
    save("ranked_configurations.csv",ranked)
    doc("executive_summary","Stage 4.1.3 · Executive answers",
        """**Conclude the inference study.** Neither checkpoint shows reliable F1 complementarity between enrichment and single-model reranking. The strong historical Multi result depends on Saudi evidence. The best one-pass development result is promising but was identified across a large set of previously informed comparisons.""",
        "## Leaders by objective",
        """All metrics in the table use the whole development set. For the two language objectives the reason column gives the language-specific F1. The 50% recall floor is an explicit descriptive interpretation of competitive recall. The balance choice is a judgement about single-pass cost and accuracy. These are exploratory rankings.""",
        table(ranked,"priority model config %f1 %recall %pop complete %em extra %fpr reason"),
        """1. **Does Multi survive corrected grouping?** Yes for cross-model reranking. The selected historical result changes from 62.54% to 63.79%. Multi alone achieves 55.78% versus its native 55.29%.
2. **Does enrichment improve practical reranking?** Saudi C → D is 62.41% → 62.36%. Multi is 55.78% → 55.60%. Both gain complete requests, but neither improves F1.
3. **Do the methods complement each other?** The Saudi F1 interaction is −1.60 points and the Multi interaction −0.22 points. Both intervals cross zero. Saudi suggests overlap in the gains. Multi is close to additive on this scale.
4. **Highest F1?** Saudi F@em, 64.89%. This uses both original-schema checkpoints.
5. **Highest value recall?** The maximum is 314/516, 60.85%. Tied policies include Saudi D@nonempty_em, its adaptive counterpart, N_noS, Saudi original union and Multi enriched dual.
6. **Highest populated accuracy?** Saudi original union and Saudi D@nonempty_em including its adaptive counterpart tie at 296/493 or 60.04%, with 105 and 109 false fills respectively.
7. **Highest complete request accuracy?** Saudi enriched dual tuned for either exactness objective, 104/273 or 38.10%.
8. **Strongest below 5% observed FPR?** Saudi enriched dual tuned for constrained exactness reaches 61.12% F1 with 38/769 false fills. The grouped 95% FPR interval is 3.37–6.78%. Two folds exceed the target.
9. **Original missing fields restored?** D exactly restores 33/186 Saudi fields and 18/197 Multi fields, recovering 35/192 and 18/202 individual members.
10. **Damage?** D loses 14 and 17 previously correct values, breaks 11 and 16 exact populated fields and loses 11 and eight complete requests. It newly fills 38 and 21 originally correct absent fields.
11. **Recoverable requests?** D solves 12/81 Saudi and 9/88 Multi. The original dual comparison solves 11 and 20 respectively.
12. **Free text?** Saudi F1 rises from 19.23% to 33.33%, Multi from 23.67% to 35.29%. Considerable boundary errors remain.
13. **Long values?** Neither primary D recovers any of 26. Multi C recovers one. Across all secondary procedures four distinct targets are ever recovered and no procedure gets more than one.
14. **Language consistency?** Saudi D gains English and Arabic F1. Multi D improves Arabic modestly and loses English. No language policy is inferred.
15. **Beyond exact document overlap?** Saudi D gains only 0.24 points outside the document and loses three complete requests. Multi D is approximately flat there. The dual Multi result is more consistent. Independence remains unproven.
16. **Are extra passes justified?** A second checkpoint is useful for Multi as a research reference. The gain over a strong Saudi system is uncertain. An extra schema pass alone has weak evidence.
17. **Measured overhead?** Offline additional work averages 1.47 ms for Saudi D and 1.48 ms for Multi D. Matched live totals average 49.02 and 46.95 ms on 32 uncached requests.
18. **Practical single checkpoint?** Saudi N_rich reaches 63.70% F1, 99 complete requests and 84/769 false fills. Its measured mean is 52.44 ms. The original-schema Saudi C is simpler and nearly as accurate.
19. **Retain reranking?** Retain it for controlled comparison. Multi's dual gain survives simultaneous inference against its own baseline. The evidence is insufficient for unconditional replacement or a production FPR claim.
20. **Why consider supervised adaptation?** Missing long answers despite representability, partial actions, wrong competing roles, absent-field errors and poor rejection of plausible fragments persist.
21. **Next decision?** Close this optimisation stage and prioritise independent annotation before a future supervised study. No subsequent stage has begun.""")


def overview():
    files="""executive_summary methodology candidate_data_audit corrected_grouping stage_3_5_reproduction factorial_comparison interaction_analysis feature_importance candidate_analysis missing_recovery conservative_analysis language_analysis capability_analysis long_span_analysis document_overlap computational_efficiency statistical_reliability remaining_errors recommendations""".split()
    required="""configuration_manifest.json schema_manifest.json fold_assignments.json model_metrics.csv factorial_metrics.csv interaction_effects.csv candidate_coverage.csv candidate_oracles.csv feature_importance.csv slot_transitions.csv value_transitions.csv request_transitions.csv recovery_metrics.csv fpr_tradeoffs.csv fold_metrics.csv language_metrics.csv slot_metrics.csv capability_metrics.csv bootstrap.csv out_of_fold_predictions.jsonl""".split()
    tests=read(OUT/"verification.json")
    assert not tests["errors"] and not tests["failures"] and not tests["changed"]
    before=read(OUT/"protected.json")
    after=protected()
    # Only the new sources of this study are outside the historical integrity comparison.
    excluded={str(ROOT.parent/"experiments"/f"schema_reranking_{module}.py") for module in ("study","analysis","runtime","reports")}
    assert {k:v for k,v in before.items() if k not in excluded}=={k:v for k,v in after.items() if k not in excluded}
    original_count=len(before.keys()-excluded)
    save("integrity.json",dict(historical_checked=original_count,changed=[],source_exclusions=sorted(excluded),
        final_sources={k:after[k] for k in excluded},development_count=273))
    links="\n".join("- ["+n.replace("_"," ").capitalize()+"]("+n+".md)" for n in files)
    doc("report","Stage 4.1.3 · Schema enrichment and candidate reranking",
        """**Close inference-level optimisation and prepare independent annotations next.** In the matched, single-inference comparison, enriched labels plus reranking raised whole-request accuracy but did not beat reranking alone on micro F1. The clearest incremental benefit comes from supplying Saudi evidence to Multi, with a second encoder call. The [executive summary](executive_summary.md) answers all 21 research questions.""",
        "## One encoder call on the same 273 development requests",
        """A uses original native extraction. B uses the previously selected schema with native decoding. C reranks the original candidates. D reranks candidates from the enriched schema. Saudi uses native descriptions N and Multi uses boundary labels F. C and D use the same training and validation procedure.""",
        table([T[m,c] for m in MODELS for c in CORE],PRIMARY_COLS),figs("factorial_f1"),
        """Saudi D solves six more requests than A but adds 28 false fills. Multi D solves four more and adds six. Neither D–C F1 difference nor the factorial interaction is conclusive. Among the 189 requests whose entire component avoids known document overlap, D changes F1 by less than 0.1 percentage point for either anchor.""",
        "## Decision alternatives",
        """The best observed single-pass score is Saudi N_rich at 63.70% F1. It uses an augmented logistic feature set. The best two-checkpoint F1 is 64.89%. The strongest observed configuration under 5% reaches 61.12% F1, but the upper interval exceeds the budget. These are exploratory rankings after reuse of the development set. There is no independent validation here.""",
        "## Reading guide",links,
        "## Verification",
        f"""All {tests["tests"]} applicable tests passed. The {len(tests["excluded"])} exclusions cover mixed or full partitions and unrelated live runtimes. The earlier Stage 3.5 snapshot test compared the entire growing experiment directory. The revised test requires all 207 original entries to be present with identical hashes and permits additions only at eight explicitly named later experiment source paths. Other additions still fail. Its fixture setup now intercepts the legacy fold re-export and verifies the exact intended payload so tests cannot overwrite the historical assignment file.""",
        f"""The pre/post check covered {original_count} historical inputs, including the checkpoint weights, adapters, scorer and archived outputs. The four new study modules are separately hashed. No mixed full-data file or held-out prediction was needed. Dataset files were outside the study write path. A full dataset rehash would read held-out examples and was intentionally avoided. The original references and every scored replay use development-only data. An early analysis filename split failed on pair_union and was corrected before final scoring. No failed fit or failed extraction was scored as an empty answer.""",
        """[Test log](test_results.log) · [Test exclusions](verification.json) · [Integrity audit](integrity.json) · [Ranked alternatives](ranked_configurations.csv). There are 553 system/objective rows and 150,969 request-level outputs. The rows include duplicates of selected policies under different objectives. They are not independent trials. Files with witnesses, predictions, schemas, local paths, model parameters or business text must stay in this ignored directory.""")
    for name in required:assert (OUT/name).stat().st_size
    for name in files+["report"]:
        for link in re.findall(r"\]\(([^)]+)\)",(OUT/(name+".md")).read_text()):assert (OUT/link).is_file(),link
    for svg in OUT.glob("*.svg"):ET.parse(svg)
    print(len(files)+1,"documents",len(list(OUT.glob("*.svg"))),"figures",original_count,"historical files")

if __name__=="__main__":
    T.update({(x["model"],x["config"]):x for x in load("model_metrics")})
    figures()
    design()
    findings()
    decisions()
    overview()

