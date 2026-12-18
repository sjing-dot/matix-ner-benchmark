"""Grouped cross-fitting for the local candidate experiment."""
import pickle
from itertools import combinations
from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

FOLDS = (1,2,3,4,5)
SINGLE = "PRSCDM"
ALL = SINGLE+"E"
GROUPS = {"confidence":"P","rank":"R","R2":"PR","span":"S","competition":"C","schema":"D",
          "message":"M","agreement":"E","R3":SINGLE,"R4":ALL,"R5":SINGLE}
PRACTICAL = ("R2","R3","R4","R5")
PROBLEMS = ("presence","pool5","candidate","top")


class Fit:
    def __init__(self,b,indices,y,kind,weight=True):
        groups = GROUPS[kind]
        self.cols = [i for i,n in enumerate(b.names) if n[0] in groups and
                     (kind!="confidence" or n=="P_prob")]
        self.names = [b.names[i] for i in self.cols]
        self.scaler = StandardScaler().fit(b.X[indices][:,self.cols])
        self.encoder = None
        if "D" in groups:
            self.encoder = OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit(b.cats[indices])
            self.names.extend(self.encoder.get_feature_names_out(["D_slot","D_type"]))
        X = self.transform(b,indices)
        req = b.req[b.ids[indices]]
        w = 1/np.bincount(req)[req] if weight else np.ones(len(req))
        w *= len(req)/w.sum()
        if kind=="R5":
            self.clf = HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=9,min_samples_leaf=20,
                learning_rate=.1,l2_regularization=1,early_stopping=False,random_state=42)
        else:
            self.clf = LogisticRegression(C=.15,solver="lbfgs",max_iter=350,tol=1e-5)
        self.clf.fit(X,y,sample_weight=w)

    def transform(self,b,idx):
        x = self.scaler.transform(b.X[idx][:,self.cols])
        if self.encoder is not None:
            x = np.column_stack((x,self.encoder.transform(b.cats[idx])))
        return x

    def score(self,b,idx):
        return self.clf.predict_proba(self.transform(b,idx))[:,1]


def task(b,problem):
    if problem=="candidate":
        return np.arange(len(b.y)),b.y
    if problem=="presence":
        return b.first,b.present
    if problem=="pool5":
        return b.first,np.maximum.reduceat(b.y*(b.ranks<=5),b.first)
    if problem=="top":
        return b.first,b.y[b.first]
    raise KeyError(problem)


def evaluate_problem(st,b,problem,kind,y,p,ap_train):
    info = dict(source=b.source,problem=problem,model=kind)
    st.output["separability"].append(dict(**info,n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),
        prevalence=float(y.mean()),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),fit_ap=np.mean(ap_train) if np.isfinite(ap_train).all() else None))
    precision,recall,t = precision_recall_curve(y,p)
    for j in np.unique(np.linspace(0,len(t),101,dtype=int)):
        st.output["pr_curves"].append(dict(**info,precision=precision[j],recall=recall[j],
                                            cutoff=t[j] if j<len(t) else None))
    idx,_ = task(b,problem)
    for lang in ("en","ar","mixed"):
        mask = np.array([st.rows[st.fields[i][0]]["language"]==lang for i in b.ids[idx]])
        st.output["language_ablation"].append(dict(**info,language=lang,n=int(mask.sum()),positive=int(y[mask].sum()),
                                                   ap=average_precision_score(y[mask],p[mask])))


def importance(st,b,fit,idx,y,fold,kind):
    X = fit.transform(b,idx)
    baseline = average_precision_score(y,fit.clf.predict_proba(X)[:,1])
    rng = np.random.default_rng(42+fold)
    for group in GROUPS[kind]:
        mask = np.array([n[0]==group for n in fit.names])
        temp = X.copy()
        temp[:,mask] = X[rng.permutation(len(X))][:,mask]
        drop = baseline-average_precision_score(y,fit.clf.predict_proba(temp)[:,1])
        st.output["feature_importance"].append(dict(source=b.source,fold=fold,model=kind,group=group,
                                                      statistic="permutation_AP_drop",feature=group,value=drop))
    for name,coef in zip(fit.names,fit.clf.coef_[0]):
        st.output["feature_importance"].append(dict(source=b.source,fold=fold,model=kind,group=name[0],
            statistic="coefficient",feature=name,value=coef))


def crossfit(st,b):
    # One fit excluding two folds serves both directions of the corresponding inner rotation.
    cache = {}
    tasks = [(p,g) for p in PROBLEMS for g in GROUPS if g!="R5" or p=="candidate"]
    if b.source=="Union":
        tasks = [("candidate","R4")]
    for problem,kind in tasks:
        idx,y = task(b,problem)
        folds = b.folds[b.ids[idx]]
        nested = (problem=="candidate" and kind in PRACTICAL) or (problem in ("presence","pool5") and kind=="R4")
        sets = [(f,) for f in FOLDS]+(list(combinations(FOLDS,2)) if nested else [])
        oof,inner = np.full(len(y),np.nan),np.full((5,len(y)),np.nan)
        train_ap = []
        for excluded in sets:
            test = np.isin(folds,excluded)
            train = ~test
            start = perf_counter()
            fit = Fit(b,idx[train],y[train],kind)
            elapsed = perf_counter()-start
            score = fit.score(b,idx[test])
            st.output["fits"].append(dict(source=b.source,problem=problem,model=kind,excluded=excluded,
                training=sorted(set(FOLDS)-set(excluded)),rows=int(train.sum()),seconds=elapsed,
                size=len(pickle.dumps(fit)),requests=len(set(b.req[b.ids[idx[train]]]))))
            if len(excluded)==1:
                f = excluded[0]
                oof[test] = score
                train_ap.append(average_precision_score(y[train],fit.score(b,idx[train])))
                if problem=="candidate" and kind in ("R3","R4"):
                    importance(st,b,fit,idx[test],y[test],f,kind)
                    benchmark(st,b,fit,f,kind)
            else:
                for outer in excluded:
                    mask = folds[test]!=outer
                    inner[outer-1,np.flatnonzero(test)[mask]] = score[mask]
        assert np.isfinite(oof).all()
        evaluate_problem(st,b,problem,kind,y,oof,train_ap)
        if kind=="R3" and problem=="candidate":
            equal = np.empty(len(y))
            for outer in FOLDS:
                tr = folds!=outer
                unweighted = Fit(b,idx[tr],y[tr],kind,weight=False)
                equal[~tr] = unweighted.score(b,idx[~tr])
            evaluate_problem(st,b,problem,"R3_unweighted",y,equal,[np.nan])
        if nested:
            assert np.array_equal(np.isnan(inner),np.arange(1,6)[:,None]==folds[None,:])
            cache[kind if problem=="candidate" else problem] = (oof,inner)
    if b.source!="Union":
        for problem in PROBLEMS:
            idx,y = task(b,problem)
            for name,p in (("native",b.X[idx,0]),("native_rank",1/b.ranks[idx])):
                evaluate_problem(st,b,problem,name,y,p,[np.nan])
            for j,name in enumerate(b.names):
                x = b.X[idx,j]
                pos,neg = x[y==1],x[y==0]
                bins = np.linspace(x.min(),x.max()+1e-9,21)
                overlap = np.minimum(np.histogram(pos,bins)[0]/len(pos),np.histogram(neg,bins)[0]/len(neg)).sum()
                st.output["distributions"].append(dict(source=b.source,problem=problem,feature=name,
                    positive_mean=pos.mean(),negative_mean=neg.mean(),positive_median=np.median(pos),
                    negative_median=np.median(neg),overlap=overlap))
        with np.errstate(invalid="ignore",divide="ignore"):
            corr = np.corrcoef(b.X.T)
        for i,j in combinations(range(len(b.names)),2):
            if abs(corr[i,j])>=.8:
                st.output["correlations"].append(dict(source=b.source,a=b.names[i],b=b.names[j],r=corr[i,j]))
    return cache


def benchmark(st,b,fit,fold,kind):
    for req,k in enumerate(st.rows):
        if st.fold[k]!=fold:
            continue
        ids = np.flatnonzero(b.req[b.ids]==req)
        for limit in (3,5,10,20):
            idx = ids[b.ranks[ids]<=limit]
            start = perf_counter()
            scores = fit.score(b,idx) if len(idx) else []
            elapsed = perf_counter()-start
            begin = perf_counter()
            kept = {}
            for j,p in zip(idx,scores):
                if p>=.5:
                    i = b.ids[j]
                    kept.setdefault(i,[]).append((p,b.hits[j]["chars"]))
            for i,hs in kept.items():
                z = st.fields[i][1]
                if not st.rows[k]["types"][z].startswith("list<"):
                    hs = [max(hs)]
                kept[i] = [st.rows[k]["message"][l:r] for l,r in sorted(pos for _,pos in hs)]
            decode = perf_counter()-begin
            st.output["latency"].append(dict(source=b.source,model=kind,k=limit,id=st.rows[k]["id"],count=len(idx),
                score_ms=1000*elapsed,decode_ms=1000*decode,overhead_ms=1000*(elapsed+decode)))

