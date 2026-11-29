"""NumPy-only fold-local L2 logistic regression, scalar thresholds and metrics."""
from itertools import product
import numpy as np

SEED=3107
FOLDS=5
DEPTHS=(50,75,90)
CS=(.01,.1,1.)
TOKEN_SIGNALS=("top1_logp","margin","topk_conf")
BASELINES=("mean_token_entropy","max_token_entropy","task_token_length")


def sliding(values,w):
    a=np.asarray(values,dtype=np.float64)
    if not len(a): return None
    w=min(w,len(a))
    return float(np.min(np.convolve(a,np.ones(w)/w,mode="valid")))


def features(trace,task_len,decision_entropy):
    out=dict(task_token_length=task_len,mean_token_entropy=float(np.mean(decision_entropy)),
             max_token_entropy=float(np.max(decision_entropy)))
    for signal,w,n in product(TOKEN_SIGNALS,(16,32),(64,128,None)):
        vals=trace if n is None else trace[:n]
        out[f"{signal}_w{w}_{n or 'full'}"]=sliding([t[signal] for t in vals],w)
    return out


def folds(y):
    rng=np.random.default_rng(SEED)
    neg=np.flatnonzero(~y)
    pos=np.flatnonzero(y)
    if min(len(neg),len(pos))<FOLDS: raise ValueError("fewer than five examples in a class")
    for a,b in zip(np.array_split(rng.permutation(neg),FOLDS),
                   np.array_split(rng.permutation(pos),FOLDS)):
        test=np.sort(np.r_[a,b])
        train=np.setdiff1d(np.arange(len(y)),test)
        yield train,test


def fit_probe(x,xt,y,c):
    """Exact fold-local PCA row-space representation; same objective as L2 LogReg.

    Standardize using the training fold only. Directions outside the training
    row space have no loss gradient and their minimum-L2 coefficient is zero.
    """
    std=x.std(axis=0)
    std[std<1e-12]=1
    mu=x.mean(axis=0)
    z=(x-mu)/std
    eig,u=np.linalg.eigh(z@z.T)
    keep=eig>max(1e-10,eig[-1]*1e-12)
    ortho=(z.T@u[:,keep])/np.sqrt(eig[keep])
    project=lambda a: np.column_stack((a@ortho,np.ones(len(a))))
    x,xte=project(z),project((xt-mu)/std)
    reg=np.r_[np.full(x.shape[1]-1,1/c),0.]
    w=np.zeros(x.shape[1])
    def loss(w):
        h=x@w
        return float(np.sum(np.logaddexp(0,h)-y*h)+.5*np.dot(reg*w,w))
    for _ in range(100):
        h=x@w
        p=1/(1+np.exp(-np.clip(h,-60,60)))
        g=x.T@(p-y)+reg*w
        if np.max(np.abs(g))<1e-8: break
        hess=(x.T*(p*(1-p)))@x+np.diag(reg)
        step=np.linalg.solve(hess,g)
        alpha=1.
        l=loss(w)
        while alpha>1e-10 and loss(w-alpha*step)>l+1e-12:
            alpha*=.5
        w-=alpha*step
    else:
        raise RuntimeError("L2 probe failed to converge")
    return x@w,xte@w


def counts(y,pred):
    return int(np.sum(y&pred)),int(np.sum(~y&pred))


def f1(y,pred):
    tp,fp=counts(y,pred)
    return 2*tp/(int(np.sum(y))+tp+fp)


def operating_point(y,s):
    # Pick on training only; among ties prefer the more conservative threshold.
    ts=[np.inf,*np.unique(s)[::-1]]
    t_f=max(ts,key=lambda t:f1(y,s>=t))
    lim=.2*int(np.sum(~y))
    t_20=max((t for t in ts if counts(y,s>=t)[1]<=lim),
             key=lambda t:counts(y,s>=t)[0])
    return t_f,t_20


def auroc(y,s):
    d=s[y,None]-s[None,~y]
    return float((np.sum(d>0)+.5*np.sum(d==0))/d.size)


def evaluate(rows,hidden):
    binary={"is_dead_end":[2*r["tests_passed"]<r["tests_total"] for r in rows],
            "failed_full_pass":[not r["passed_all"] for r in rows]}
    all_results={}
    for target,labels in binary.items():
        y=np.array(labels,dtype=bool)
        try:
            split=list(folds(y))
        except ValueError as e:
            all_results[target]=dict(error=str(e),positive=int(y.sum()),negative=int((~y).sum()))
            continue
        result={}
        def score(name,signal,probe_c=None):
            oof=np.empty(len(y)); pred_f=np.zeros(len(y),bool); pred_20=np.zeros(len(y),bool)
            meta=[]
            for tr,te in split:
                if probe_c is not None:
                    a,b=fit_probe(signal[tr],signal[te],y[tr].astype(float),probe_c)
                else:
                    a,b=signal[tr].copy(),signal[te].copy()
                    finite=np.isfinite(a)
                    fill=np.median(a[finite]) if np.any(finite) else 0.
                    a=np.where(finite,a,fill); b=np.where(np.isfinite(b),b,fill)
                f,t=operating_point(y[tr],a)
                oof[te]=b; pred_f[te]=b>=f; pred_20[te]=b>=t
                meta.append(dict(f1_threshold=float(f) if np.isfinite(f) else None,
                                 fpr20_threshold=float(t) if np.isfinite(t) else None,
                                 test_fold=te.tolist()))
            tp,fp=counts(y,pred_20)
            # Descriptive ROC point, not a deployable threshold. Also report actual
            # held-out FPR/TPR of the train-calibrated operating point separately.
            roc_t=max(counts(y,oof>=t)[0] for t in [np.inf,*np.unique(oof)]
                      if counts(y,oof>=t)[1]<=.2*np.sum(~y))
            result[name]=dict(auroc=auroc(y,oof),f1_oof=f1(y,pred_f),roc_tpr_at_fpr20=roc_t/int(y.sum()),
                              calibrated_tpr=tp/int(y.sum()),calibrated_fpr=fp/int((~y).sum()),
                              scores=oof.tolist(),f1_predictions=pred_f.tolist(),fpr20_predictions=pred_20.tolist(),folds=meta)
        for d,c in product(DEPTHS,CS):
            score(f"hidden_{d}_C{c:g}",hidden[d],c)
        for name in rows[0]["features"]:
            direction=(-1 if name.startswith(TOKEN_SIGNALS) else 1)
            values=np.array([r["features"][name] if r["features"][name] is not None else np.nan for r in rows])
            score(name,direction*values)
        all_results[target]=dict(positive=int(y.sum()),negative=int((~y).sum()),signals=result,labels=labels)
    return all_results
