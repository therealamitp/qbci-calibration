"""Execute resumable participant/configuration jobs using cached source fits."""
import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from qbci.adaptation import KernelAdapter
from qbci.classical import WeightedLDA, fit_replay_classifier
from qbci.kernels import median_gamma
from qbci.protocol import BUDGETS,domain_weights
from qbci.quantum import CircuitSpec

G=json.loads(Path("configs/chronological_study.json").read_text())
CACHE=Path("outputs/development-cache")
JOBS=Path("outputs/study-jobs")
MAPS={"projected":"projected","rbf":"rbf","unentangled":"projected","product":"product"}

@lru_cache(maxsize=6)
def features(ds,sub,s):
    with np.load(CACHE/ds/str(sub)/f"{s}.npz") as f:
        return dict(f)

def fingerprint(*arrays):
    h=hashlib.sha256()
    for x in arrays:
        a=np.ascontiguousarray(x)
        h.update(str((a.shape,a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def encode(p):
    return np.packbits(p,bitorder="big").tobytes().hex()

def fit_source(ds,sub,kind,gamma,seed):
    folder=CACHE/ds/str(sub)/"fits"
    folder.mkdir(exist_ok=True)
    path=folder/f"{kind}-{gamma}-{seed}.pkl"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            return pickle.loads(path.read_bytes()),False
        src=features(ds,sub,1)
        model=KernelAdapter(kind=MAPS[kind],spec=CircuitSpec(entangle=kind not in ("product","unentangled")),
                            gamma_multiplier=gamma,seed=seed,source_steps=G["kernel"]["source_steps"],
                            target_steps=G["kernel"]["target_steps"],replay=G["kernel"]["replay"],
                            anchor=G["kernel"]["anchor"])
        model.fit_source(src["x"],src["labels"])
        temp=path.with_suffix(".tmp")
        temp.write_bytes(pickle.dumps(model))
        temp.replace(path)
        return model,True

def candidates(ds):
    for m in G["kernel"]["methods"]:
        masses=[0.5] if m=="projected_frozen" else G["kernel"]["target_mass"]
        for gamma,mass in itertools.product(G["kernel"]["gamma_multiplier"],masses):
            yield m,dict(gamma=gamma,mass=mass)
    for m in G["full_tangent"]["methods"]:
        priors=G["full_tangent"]["alignment_prior_trials"] if m=="riemann_alignment" else [None]
        for gamma,mass,prior in itertools.product(G["full_tangent"]["gamma_multiplier"],
                                                 G["full_tangent"]["target_mass"],priors):
            cfg=dict(gamma=gamma,mass=mass)
            if prior is not None: cfg["prior"]=prior
            yield m,cfg
    for pairs,shr,mass in itertools.product(([1] if ds=="004" else G["fbcsp"]["pairs"]),
                                            G["fbcsp"]["shrinkage"],G["fbcsp"]["target_mass"]):
        yield "fbcsp_lda",dict(pairs=pairs,shrinkage=shr,mass=mass)

def fit_budget(m,cfg,k,src,tgt,target_labels,model,source_gamma):
    # The model can access only the label slice formed here. Scoring is a separate process.
    yp=target_labels[:k]
    ys=src["labels"]
    mass=cfg["mass"]
    if m in G["kernel"]["methods"]:
        model.target_mass=mass
        model.C=1
        mode=m.rsplit("_",1)[1]
        model.adapt(tgt["x"][:k],yp,mode)
        e=model._representation(tgt["x"][32:],model.parameters_)
        cross=model._kernel(e,model.train_features_)
        gram=model._kernel(model.train_features_)
        n=0 if mode=="frozen" else k
        y=np.r_[ys,yp[:n]]
        weights=domain_weights(len(ys),n,mass)*len(ys)
        outputs=[]
        for c in G["kernel"]["C"]:
            clf=model.classifier_ if c==1 else SVC(kernel="precomputed",C=c).fit(gram,y,sample_weight=weights)
            state=fingerprint(model.source_parameters_,model.parameters_,model.train_features_,
                              clf.support_,clf.dual_coef_,clf.intercept_)
            outputs.append((dict(cfg,C=c),encode(clf.predict(cross)),state))
        return outputs,model.resources.objective_calls,model.update_reason_
    if m=="fbcsp_lda":
        feat=f"csp{cfg['pairs']}"
        x=np.vstack([src[feat],tgt[feat][:k]])
        y=np.r_[ys,yp]
        clf=WeightedLDA(cfg["shrinkage"]).fit(x,y,domain_weights(len(ys),k,mass))
        return [(cfg,encode(clf.predict(tgt[feat][32:])),fingerprint(clf.coef_,clf.intercept_))],0,"source_filters"
    train=src["zanini"] if m=="zanini_center" else src["full"]
    if m=="tangent_classifier":
        pre,test=tgt["full"][:k],tgt["full"][32:]
    else:
        key=f"ra{cfg['prior']}_{k}" if m=="riemann_alignment" else f"zanini_{k}"
        pre,test=tgt[key][:k],tgt[key][k:]
    out=[]
    for c in G["full_tangent"]["C"]:
        clf=fit_replay_classifier(train,ys,pre,yp,C=c,gamma=cfg["gamma"]*source_gamma,target_mass=mass)
        out.append((dict(cfg,C=c),encode(clf.predict(test)),
                    fingerprint(clf.support_vectors_,clf.dual_coef_,clf.intercept_,clf._gamma)))
    return out,0,"prefix_reference" if m!="tangent_classifier" else "source_reference"

def job_key(ds,sub,s,seed,m,cfg):
    return JOBS/ds/str(sub)/str(s)/(m+"-"+str(seed)+"-"+"-".join(map(str,cfg.values()))+".json")

def execute(args, challenge=False):
    ds,sub,s,seed,m,cfg=args
    path=job_key(*args)
    if path.exists() and not challenge:
        return
    start=time.perf_counter()
    src,tgt=features(ds,sub,1),features(ds,sub,s)
    model=None
    trained=False
    gamma=None
    if m in G["kernel"]["methods"]:
        model,trained=fit_source(ds,sub,m.rsplit("_",1)[0],cfg["gamma"],seed)
    elif m!="fbcsp_lda":
        gamma=median_gamma(src["zanini"] if m=="zanini_center" else src["full"])
    curves={}
    resources=[]
    for k in BUDGETS:
        begin=time.perf_counter()
        out,calls,reason=fit_budget(m,cfg,k,src,tgt,tgt["labels"],model,gamma)
        if challenge:
            # Invert every unavailable label, including the skipped prefix and entire suffix.
            changed=tgt["labels"].copy()
            changed[k:]=1-changed[k:]
            counterfactual=dict(tgt,labels=changed)
            test,_,_=fit_budget(m,cfg,k,src,counterfactual,changed,model,gamma)
            assert test==out,(m,k,"fit state or prediction changed")
        for setting,pred,state in out:
            key=json.dumps(setting,separators=(",",":"),sort_keys=True)
            curves.setdefault(key,[]).append([pred,state])
        resources.append([calls,round(time.perf_counter()-begin,5),reason,int(sum(tgt["labels"][:k]))])
    record=dict(ds=ds,sub=sub,s=s,seed=seed,method=m,curves=curves,budgets=list(BUDGETS),
                fits=resources,source_cache_miss=trained,physical_source_calls=(
                    model.source_resources_["objective_calls"] if trained else 0),
                seconds=time.perf_counter()-start,failures=0)
    if challenge: return record
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,separators=(",",":")))
    tmp.replace(path)

def run_task(args):
    # Domain jobs are deterministic. A transient failure is retried once.
    try:
        execute(args)
    except Exception:
        path=job_key(*args).with_suffix(".failure")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(traceback.format_exc())
        execute(args)

def init_worker():
    global _limits
    _limits=threadpool_limits(1)

def tasks():
    for sub in G["subjects"]:
        for ds,sessions in G["datasets"].items():
            for m,cfg in candidates(ds):
                seeds=G["seeds"] if m in G["kernel"]["methods"] else [0]
                for s,seed in itertools.product(sessions,seeds):
                    yield ds,sub,s,seed,m,cfg

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--challenge",action="store_true")
    a=p.parse_args()
    if a.challenge:
        init_worker()
        checked=[]
        for ds,s in [("001",2),("004",2),("004",3)]:
            for m in dict.fromkeys(m for m,_ in candidates(ds)):
                cfg=next(c for method,c in candidates(ds) if method==m)
                execute((ds,1,s,0,m,cfg),challenge=True)
                checked.append([ds,1,s,m,list(BUDGETS)])
        Path("study/isolation.json").write_text(json.dumps(checked,indent=1))
    else:
        todo=[x for x in tasks() if not job_key(*x).exists()]
        print(len(todo),"jobs pending",flush=True)
        with ProcessPoolExecutor(a.workers,initializer=init_worker) as pool:
            for i,_ in enumerate(pool.map(run_task,todo,chunksize=1),1):
                if i%300==0: print("Finished",i,"of",len(todo),flush=True)
